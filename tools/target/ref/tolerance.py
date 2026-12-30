"""Tolerance per block, from a finished stream run.

tolerance.py <run dir>. Every block gets exactly the input the run saved:
  replay  the same computation; must reproduce the saved output bit for bit, which shows the
          saved inputs and outputs are usable as test cases for another runtime
  alt     a second valid computation: linear layers, convolutions and attention in float32,
          experts in plain PyTorch, and the delta rule token by token instead of in chunks
  noact   the MoE block without activation quantization, to see whether the tolerance tells
          it apart
Covers the prefill and the cached step. Writes <run dir>/tolerance.json. Limits are twice
the worst difference of `alt`. Keys and values are compared on the new positions only. The
whole MoE block gets no limit: `alt` may route to another expert there.
"""
import collections
import copy
import json
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ngram_ids  # noqa: E402
import reference as ref  # noqa: E402


class Saved:
    def __init__(self, path):
        self.file = safe_open(path + ".safetensors", "pt", device=ref.DEV)
        self.alias = json.loads(self.file.metadata()["alias"])
        self.names = set(self.file.keys()) | set(self.alias)

    def __getitem__(self, key):
        return self.file.get_tensor(self.alias.get(key, key))


def measure(a, b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    d = ref.diff(a, b)
    return d["rel_l2"], d["max_abs"] / max(d["max_ref"], 1e-30)


def main():
    from transformers import DynamicCache
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    run_dir = sys.argv[1]
    report = json.load(open(f"{run_dir}/run.json"))
    prompts = [p["name"] for p in report["run"]["prompts"]]
    layers = report["run"]["layers"]
    model, loader, ckpt, config = ref.prepare(layers)
    table = ref.MappedTable(ckpt, ngram_ids.PREFIX + "ngram_embedding.")
    results = collections.defaultdict(list)
    replay_bad, replays, cut = [], 0, 0.0
    used = collections.defaultdict(collections.Counter)
    router = collections.Counter()
    qsa = collections.Counter()
    chunked, recurrent = m.torch_chunk_gated_delta_rule, m.torch_recurrent_gated_delta_rule

    def compare(kind, where, call, wanted):
        """call() returns {part: tensor}; wanted holds the saved tensors of the same parts."""
        nonlocal replays
        with ref.variant("base", model):
            for part, value in call().items():
                replays += 1
                if not torch.equal(value, wanted[part]):
                    replay_bad.append([kind, part, *where, *measure(value, wanted[part])])
        def by_token(*args, **kwargs):
            ref.SUBSTITUTED["delta rule by token"] += 1
            return recurrent(*args, **kwargs)
        m.torch_chunk_gated_delta_rule = by_token
        try:
            for name in ("alt", "noact") if kind in ("mlp", "experts") else ("alt",):
                before = ref.SUBSTITUTED.copy()
                with ref.variant(name, model):
                    for part, value in call().items():
                        results[f"{kind}.{part}", name].append((*measure(value, wanted[part]), *where))
                if name == "alt":
                    used[kind] += ref.SUBSTITUTED - before
        finally:
            m.torch_chunk_gated_delta_rule = chunked

    for i in range(layers):
        loader.load(f"model.layers.{i}.", skip=("ngram_embedding.",))
        layer = model.model.layers[i]
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = table
        for prompt, step in [(p, t) for p in prompts for t in ("prefill", "decode")]:
            s = Saved(f"{run_dir}/{prompt}/{step}/layer_{i:02d}")
            inputs = Saved(f"{run_dir}/{prompt}/{step}/inputs")
            at, where = f"layers.{i}.", (i, prompt, step)
            # The cached step starts from the state the base computation leaves after the prefill.
            start = DynamicCache(config=config)
            if step == "decode":
                p, q = (Saved(f"{run_dir}/{prompt}/prefill/{n}") for n in (f"layer_{i:02d}", "inputs"))
                if layer.ple is not None:
                    layer.ple(p[at + "ple.in.0"], p[at + "ple.in.1"], start)
                if layer.layer_type == "linear_attention":
                    layer.linear_attn(p[at + "linear_attn.in.0"], cache=start)
                else:
                    layer.self_attn(p[at + "self_attn.in.0"], (q["cos"], q["sin"]), attention_mask=q["mask"], cache=start)

            for name in ("attn_hyper_connection", "mlp_hyper_connection"):
                def hyper(block=getattr(layer, name), x=s[f"{at}{name}.in.0"]):
                    out = block(x)
                    return {"mixed": out[0], "injection": out[2]}
                compare("hyper_connection", where, hyper,
                        {"mixed": s[f"{at}{name}.out.0"], "injection": s[f"{at}{name}.out.2"]})

            states = {k[len("cache."):]: s[k] for k in s.names if k.startswith("cache.")}
            if layer.layer_type == "linear_attention":
                def delta(x=s[at + "linear_attn.in.0"]):
                    cache = copy.deepcopy(start)
                    out = layer.linear_attn(x, cache=cache)
                    got = ref.cache_tensors(cache, i)
                    return {"out": out, "state": got["recurrent_states.0"], "conv_state": got["conv_states.0"]}
                compare("linear_attn", where, delta, {
                    "out": s[at + "linear_attn.out"], "state": states["recurrent_states.0"],
                    "conv_state": states["conv_states.0"]})
            else:
                new = s[at + "self_attn.in.0"].shape[1]

                def attention(x=s[at + "self_attn.in.0"]):
                    cache = copy.deepcopy(start)
                    out, _ = layer.self_attn(x, (inputs["cos"], inputs["sin"]), attention_mask=inputs["mask"],
                                             cache=cache)
                    got = ref.cache_tensors(cache, i)
                    return {"out": out, "keys": got["keys"][..., -new:, :], "values": got["values"][..., -new:, :]}
                compare("self_attn", where, attention,
                        {"out": s[at + "self_attn.out.0"], "keys": states["keys"][..., -new:, :],
                         "values": states["values"][..., -new:, :]})
                picked = s[at + "self_attn.indexer.out"][0]
                for q, row in enumerate(picked):
                    past = inputs["mask"].shape[-1] - 1 - len(picked)
                    qsa["all past tokens" if sorted(row[row >= 0].tolist()) == list(range(past + q + 1)) else "fewer"] += 1

            compare("mlp", where, lambda x=s[at + "mlp.in.0"]: {"out": layer.mlp(x)}, {"out": s[at + "mlp.out"]})
            compare("experts", where, lambda: {"out": layer.mlp.experts(*[s[f"{at}mlp.experts.in.{n}"] for n in range(3)])},
                    {"out": s[at + "mlp.experts.out"]})
            compare("shared_expert", where, lambda: {"out": layer.mlp.shared_expert(s[at + "mlp.shared_expert.in.0"]),
                                                     "gate": layer.mlp.shared_expert_gate(s[at + "mlp.shared_expert.in.0"])},
                    {"out": s[at + "mlp.shared_expert.out"], "gate": s[at + "mlp.shared_expert_gate.out"]})
            with ref.variant("alt", model):
                logits, scores, index = layer.mlp.gate(s[at + "mlp.gate.in.0"])
            saved_logits = s[at + "mlp.gate.out.0"]
            results["router.logits", "alt"].append((*measure(logits, saved_logits), *where))
            want = s[at + "mlp.gate.out.2"]
            exact = s[at + "mlp.gate.in.0"].float() @ layer.mlp.gate.weight.float().T
            cut = max(cut, (exact - saved_logits.float()).abs().max().item(),
                      (logits.float() - saved_logits.float()).abs().max().item())
            same = (index.sort(-1).values == want.sort(-1).values).all(-1)
            router["same 8 experts"] += int(same.sum())
            router["different"] += int((~same).sum())
            if same.any():
                # In expert order, so that two tied experts may swap places.
                a = scores.gather(1, index.argsort(-1))[same]
                b = s[at + "mlp.gate.out.1"].gather(1, want.argsort(-1))[same]
                results["router.scores", "alt"].append((*measure(a, b), *where))

            if layer.ple is not None:
                def ple():
                    cache = copy.deepcopy(start)
                    out = layer.ple(s[at + "ple.in.0"], s[at + "ple.in.1"], cache)
                    return {"out": out, "conv_state": ref.cache_tensors(cache, i)["conv_states.1"]}
                compare("ple", where, ple, {"out": s[at + "ple.out"], "conv_state": states["conv_states.1"]})

        loader.unload(f"model.layers.{i}.")
        torch.cuda.empty_cache()
        print("layer", i, "replays", replays, "not identical", len(replay_bad), flush=True)

    for prompt, step in [(p, t) for p in prompts for t in ("prefill", "decode")]:
        s = Saved(f"{run_dir}/{prompt}/{step}/final")
        compare("final_mixer", (layers, prompt, step),
                lambda: {"out": model.model.hyper_connection_mixer(s["hyper_connection_mixer.in.0"])},
                {"out": s["last_hidden"]})
        compare("lm_head", (layers, prompt, step), lambda: {"out": model.lm_head(s["last_hidden"])[0]}, {"out": s["logits"]})

    # The stream run made the same experts comparison, on one step that is not saved as well.
    for e in report["experts_block"]:
        name = {"emulated": "alt", "noact": "noact"}[e["variant"]]
        results["experts.out", name].append((e["rel_l2"], e["max_abs"] / e["max_ref"], e["layer"], e["prompt"], e["step"]))

    table_out = {}
    print(f"\n{'block':28} {'variant':6} {'cases':>5} {'rel_l2 worst':>13} {'median':>10} {'least':>10} {'max/max_ref':>12}")
    for (kind, name), rows in sorted(results.items()):
        rel = sorted(r[0] for r in rows)
        peak = max(r[1] for r in rows)
        worst = max(rows, key=lambda r: r[0])
        table_out.setdefault(kind, {})[name] = {
            "cases": len(rows), "rel_l2_worst": rel[-1], "rel_l2_median": rel[len(rel) // 2], "rel_l2_least": rel[0],
            "max_abs_over_max_ref_worst": peak, "worst_at": worst[2:]}
        if name == "alt" and kind != "mlp.out":
            table_out[kind]["limit"] = {"rel_l2": 2 * rel[-1], "max_abs_over_max_ref": 2 * peak}
        print(f"{kind:28} {name:6} {len(rows):5} {rel[-1]:13.6f} {rel[len(rel) // 2]:10.6f} {rel[0]:10.6f} {peak:12.6f}")
    for kind, need in (("linear_attn", {"linear", "conv1d", "delta rule by token"}), ("ple", {"linear", "conv1d"}),
                       ("self_attn", {"linear", "scaled_dot_product_attention"}), ("hyper_connection", {"linear"}),
                       ("shared_expert", {"linear"}), ("lm_head", {"linear"})):
        print("float32 stand-ins used in", kind, dict(used[kind]))
        assert need <= set(used[kind]), (kind, used[kind])
    experts = table_out["experts.out"]
    apart = experts["noact"]["rel_l2_least"] > experts["limit"]["rel_l2"]
    print("experts limit", experts["limit"]["rel_l2"], "least noact", experts["noact"]["rel_l2_least"],
          "| tells noact apart:", apart)
    print("router logit limit (twice the largest change)", 2 * cut)
    print("router, alt against base:", dict(router))
    print("QSA selection:", dict(qsa))
    print("replays", replays, "not identical", len(replay_bad), replay_bad[:5])
    json.dump({"blocks": table_out, "router_logit_limit": 2 * cut, "noact_told_apart": apart, "router": router, "qsa": qsa, "replays": replays, "replay_bad": replay_bad},
              open(f"{run_dir}/tolerance.json", "w"), indent=1)
    ok = not replay_bad and apart
    print("TOLERANCE_OK" if ok else "TOLERANCE_BAD")
    return 0 if ok else 1


if __name__ == "__main__":
    with torch.inference_mode():
        sys.exit(main())
