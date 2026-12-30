"""What if a runtime keeps float32 inside a block and rounds once at its output? rounding.py <run dir>

tolerance.py's `alt` rounds to BF16 after every operation, as the reference does. Here each
block is a float32 copy that gets the saved input, and only its result is rounded. That is a
valid computation of the same model too. Prints the differences next to the limits of
tolerance.json and writes <run dir>/rounding.json. It changes no limit.
"""
import collections
import copy
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ngram_ids  # noqa: E402
import reference as ref  # noqa: E402
from tolerance import Saved, measure  # noqa: E402


def main():
    from transformers import DynamicCache

    run_dir = sys.argv[1]
    report = json.load(open(f"{run_dir}/run.json"))
    prompts = [p["name"] for p in report["run"]["prompts"]]
    layers = report["run"]["layers"]
    model, loader, ckpt, config = ref.prepare(layers)
    table = ref.MappedTable(ckpt, ngram_ids.PREFIX + "ngram_embedding.")
    wide_table = ref.MappedTable(ckpt, ngram_ids.PREFIX + "ngram_embedding.")
    wide_table.weight_scale = wide_table.weight_scale.float()
    results = collections.defaultdict(list)

    def note(kind, value, saved, where):
        # A value the reference keeps in BF16 is rounded here, once. The delta state stays float32.
        results[kind].append((*measure(value.to(saved.dtype), saved), *where))

    def widen(block):
        copied = copy.deepcopy(block).float()
        assert all(p.dtype == torch.float32 for p in copied.parameters())
        return copied

    def lower(v):
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            return v.to(torch.bfloat16)
        if isinstance(v, tuple):
            return tuple(map(lower, v))
        return {k: lower(x) for k, x in v.items()} if isinstance(v, dict) else v

    for i in range(layers):
        loader.load(f"model.layers.{i}.", skip=("ngram_embedding.",))
        layer = model.model.layers[i]
        linear = layer.layer_type == "linear_attention"
        mixer = layer.linear_attn if linear else layer.self_attn
        wide = {n: widen(getattr(layer, n)) for n in ("attn_hyper_connection", "mlp_hyper_connection")}
        wide_mixer, wide_shared = widen(mixer), widen(layer.mlp.shared_expert)
        if not linear:
            # The indexer only picks positions, and its cached tail is BF16: it keeps the reference's dtype.
            wide_mixer.indexer = copy.deepcopy(mixer.indexer)
            wide_mixer.indexer.register_forward_pre_hook(
                lambda _, args, kwargs: (lower(args), lower(kwargs)), with_kwargs=True)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = None
            wide_ple = widen(layer.ple)
            layer.ple.ple_embedding.ngram_embedding = table
            wide_ple.ple_embedding.ngram_embedding = wide_table
        for prompt, step in [(p, t) for p in prompts for t in ("prefill", "decode")]:
            s = Saved(f"{run_dir}/{prompt}/{step}/layer_{i:02d}")
            inputs = Saved(f"{run_dir}/{prompt}/{step}/inputs")
            at, where = f"layers.{i}.", (i, prompt, step)
            start = DynamicCache(config=config)
            if step == "decode":
                p, q = (Saved(f"{run_dir}/{prompt}/prefill/{n}") for n in (f"layer_{i:02d}", "inputs"))
                if layer.ple is not None:
                    layer.ple(p[at + "ple.in.0"], p[at + "ple.in.1"], start)
                if linear:
                    mixer(p[at + "linear_attn.in.0"], cache=start)
                else:
                    mixer(p[at + "self_attn.in.0"], (q["cos"], q["sin"]), attention_mask=q["mask"], cache=start)

            for name, block in wide.items():
                out = block(s[f"{at}{name}.in.0"].float())
                note("hyper_connection.mixed", out[0], s[f"{at}{name}.out.0"], where)
                note("hyper_connection.injection", out[2], s[f"{at}{name}.out.2"], where)

            cache = copy.deepcopy(start)
            if linear:
                out = wide_mixer(s[at + "linear_attn.in.0"].float(), cache=cache)
                got = ref.cache_tensors(cache, i)
                note("linear_attn.out", out, s[at + "linear_attn.out"], where)
                note("linear_attn.state", got["recurrent_states.0"], s["cache.recurrent_states.0"], where)
                note("linear_attn.conv_state", got["conv_states.0"], s["cache.conv_states.0"], where)
            else:
                x, mask = s[at + "self_attn.in.0"], inputs["mask"]
                out, _ = wide_mixer(x.float(), (inputs["cos"].float(), inputs["sin"].float()),
                                    attention_mask=mask.float() if mask.is_floating_point() else mask, cache=cache)
                got, new = ref.cache_tensors(cache, i), x.shape[1]
                note("self_attn.out", out, s[at + "self_attn.out.0"], where)
                for part in ("keys", "values"):
                    note(f"self_attn.{part}", got[part][..., -new:, :], s[f"cache.{part}"][..., -new:, :], where)

            hidden, index, weights = (s[f"{at}mlp.experts.in.{n}"] for n in range(3))
            for kind, quantize in (("experts.out", True), ("experts.out without act quant", False)):
                note(kind, ref.plain_experts(layer.mlp.experts, hidden.float(), index, weights.float(), quantize),
                     s[at + "mlp.experts.out"], where)
            note("shared_expert.out", wide_shared(s[at + "mlp.shared_expert.in.0"].float()),
                 s[at + "mlp.shared_expert.out"], where)
            if layer.ple is not None:
                cache = copy.deepcopy(start)
                out = wide_ple(s[at + "ple.in.0"], s[at + "ple.in.1"].float(), cache)
                note("ple.out", out, s[at + "ple.out"], where)
                note("ple.conv_state", ref.cache_tensors(cache, i)["conv_states.1"], s["cache.conv_states.1"], where)
        loader.unload(f"model.layers.{i}.")
        del wide, wide_mixer, wide_shared
        torch.cuda.empty_cache()

    wide_mixer = widen(model.model.hyper_connection_mixer)
    for prompt, step in [(p, t) for p in prompts for t in ("prefill", "decode")]:
        s = Saved(f"{run_dir}/{prompt}/{step}/final")
        note("final_mixer.out", wide_mixer(s["hyper_connection_mixer.in.0"].float()), s["last_hidden"], (layers, prompt, step))

    limits = json.load(open(f"{run_dir}/tolerance.json"))["blocks"]
    out = {}
    print(f"\n{'block':30} {'cases':>5} {'rel_l2 worst':>12} {'median':>9} {'least':>9} {'limit':>9} {'over':>5} | {'peak worst':>10} {'limit':>9} {'over':>5}")
    for kind, rows in sorted(results.items()):
        rel = sorted(r[0] for r in rows)
        peak = max(r[1] for r in rows)
        limit = limits.get(kind.split(" ")[0], {}).get("limit", {"rel_l2": 0.0, "max_abs_over_max_ref": 0.0})
        over = [sum(r[0] > limit["rel_l2"] for r in rows), sum(r[1] > limit["max_abs_over_max_ref"] for r in rows)]
        out[kind] = {"cases": len(rows), "rel_l2_worst": rel[-1], "rel_l2_median": rel[len(rel) // 2],
                     "rel_l2_least": rel[0], "max_abs_over_max_ref_worst": peak, "over_limit": over,
                     "worst_at": max(rows, key=lambda r: r[0])[2:]}
        print(f"{kind:30} {len(rows):5} {rel[-1]:12.6f} {rel[len(rel) // 2]:9.6f} {rel[0]:9.6f} {limit['rel_l2']:9.6f} {over[0]:5} | "
              f"{peak:10.6f} {limit['max_abs_over_max_ref']:9.6f} {over[1]:5}")
    json.dump(out, open(f"{run_dir}/rounding.json", "w"), indent=1)
    print("ROUNDING_DONE")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
