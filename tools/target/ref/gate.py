"""Judge a finished stream run of reference.py and summarize the differences.

gate.py <run dir> <prompts.json>; needs no card. Reads the PLE rows from the shard files
itself, so the rows the run used are checked by a second reader.
"""
import collections
import json
import os
import struct
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ngram_ids  # noqa: E402
from margins import margins  # noqa: E402

CKPT = os.environ.get("CKPT", "/ckpt")


def saved(path, key):
    with safe_open(path, "pt") as f:
        return f.get_tensor(json.loads(f.metadata()["alias"]).get(key, key))


def raw_rows(index, heads, rows):
    """Bytes of table rows, from plain seeks."""
    out = []
    per_shard = None
    for row in rows:
        if per_shard is None:
            per_shard = heads[shard_name(0)][1]["shape"][0]
        path, entry, base = heads[shard_name(row // per_shard)]
        with open(path, "rb") as f:
            f.seek(base + entry["data_offsets"][0] + (row % per_shard) * 128)
            out.append(list(f.read(128)))
    return torch.tensor(out, dtype=torch.uint8)


def shard_name(i):
    return f"{ngram_ids.PREFIX}ngram_embedding.shard_{i}.weight"


def main():
    run_dir, prompts_path = sys.argv[1:3]
    report = json.load(open(f"{run_dir}/run.json"))
    prompts = json.load(open(prompts_path))
    ok = True

    def check(name, passed, detail=""):
        nonlocal ok
        ok &= bool(passed)
        print("PASS" if passed else "FAIL", name, detail)

    print(json.dumps(report["run"] | {"prompts": None, "command": None}))
    logits = collections.defaultdict(dict)
    for entry in report["logits"]:
        logits[entry["prompt"], entry["step"]][entry["variant"]] = entry

    index = json.load(open(f"{CKPT}/model.safetensors.index.json"))["weight_map"]
    heads = {}
    for i in range(128):
        path = f"{CKPT}/{index[shard_name(i)]}"
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            heads[shard_name(i)] = path, json.loads(f.read(size))[shard_name(i)], 8 + size
    consts = ngram_ids.constants(CKPT)
    clear = margins(run_dir)

    for p in prompts:
        name = p["name"]
        base = logits[name, "prefill"]["base"]
        top = base["top"]
        vllm = dict(p["vllm_top"])
        ours = dict(top)
        shared = [abs(vllm[t] - ours[t]) for t in vllm if t in ours]
        gap = base["gap"]
        near = not clear[name, "prefill"]["clear"]
        check(f"{name}: logits size and finite", base["size"] == 248320 and base["finite"])
        check(f"{name}: token equals vLLM" + (" (near tie, not counted)" if near else ""),
              near or base["token"] == p["vllm_token"],
              f"token {base['token']} vLLM {p['vllm_token']} gap {gap:.3f} | shared top-20 {len(shared)}, "
              f"largest logprob difference {max(shared):.3f}, on the first token "
              f"{abs(vllm.get(top[0][0], float('nan')) - top[0][1]):.3f}")
        check(f"{name}: repeat is identical",
              logits[name, "prefill"]["repeat"]["logits_all"]["max_abs"] == 0
              and logits[name, "decode"]["repeat"]["logits_all"]["max_abs"] == 0)
        for step in ("prefill", "decode"):
            path = f"{run_dir}/{name}/{step}/layer_01.safetensors"
            got = saved(path, "layers.1.ple.ple_embedding.ngram_embedding.in.0")[0]
            tokens = p["ids"] if step == "prefill" else p["ids"] + [base["token"]]
            want = ngram_ids.ids(tokens, consts)[-got.shape[0]:]
            check(f"{name}: {step} N-gram ids", got.tolist() == want, f"{got.numel()} ids")
            rows = saved(path, "ple.raw_rows").reshape(-1, 128)
            check(f"{name}: {step} PLE rows", torch.equal(rows, raw_rows(index, heads, got.flatten().tolist())))

    counted = sum(clear[p["name"], "prefill"]["clear"] for p in prompts)
    check("at least half of the prompts have a clear first token", 2 * counted >= len(prompts), f"{counted} of {len(prompts)}")

    print("\nfirst-token margins:")
    for (name, step), v in clear.items():
        print(f"  {name:15} {step:8} margin {v['margin']:.3f} largest change {v['change']:.3f} "
              f"{'clear' if v['clear'] else 'NOT CLEAR'}")
    print("\nlogits against base (all positions): prompt, step, variant, max_abs, rel_l2, last-position max_abs, same argmax")
    for (name, step), variants in logits.items():
        for variant, e in variants.items():
            if variant not in ("base", "repeat") and "logits_all" in e:
                print(f"  {name:11} {step:8} {variant:9} {e['logits_all']['max_abs']:.4f} {e['logits_all']['rel_l2']:.5f} "
                      f"{e['logits_last']['max_abs']:.4f} {e['same_token_at'][0]}/{e['same_token_at'][1]} token {e['token']}")

    print("\nexperts block on the same input, all layers and prompts: variant, worst rel_l2, median, worst max_abs/max_ref")
    for variant in ("emulated", "noact"):
        block = [e for e in report["experts_block"] if e["variant"] == variant]
        rel = sorted(e["rel_l2"] for e in block)
        worst = max(block, key=lambda e: e["rel_l2"])
        print(f"  {variant:9} {rel[-1]:.6f} (layer {worst['layer']} {worst['prompt']}) {rel[len(rel) // 2]:.6f} "
              f"{max(e['max_abs'] / e['max_ref'] for e in block):.6f}")

    print("\nhidden state after a layer against base, worst prompt of the prefill: layer, rel_l2 by variant")
    for layer in (0, 1, 2, 3, 7, 15, 23, 31, 39):
        row = {}
        for e in report["layers"]:
            if e["layer"] == layer and e["step"] == "prefill" and e["variant"] != "repeat":
                row[e["variant"]] = max(row.get(e["variant"], 0), e["rel_l2"])
        print(f"  {layer:2}", " ".join(f"{k} {v:.5f}" for k, v in row.items()))

    print("\ncached step against a full recompute:")
    for name, e in report["cached_vs_full"].items():
        print(f"  {name:11} max_abs {e['max_abs']:.4f} rel_l2 {e['rel_l2']:.5f} tokens {e['tokens']}")
    print("GATE_OK" if ok else "GATE_BAD")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
