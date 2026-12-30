"""Attention and DeltaNet blocks past the 2,048 token budget, for rllm-replay-attention.

  long_blocks.py <long_prompts.json> <name> <out dir>

The first gate's prompts never fill the budget, so its blocks say nothing about which groups the
indexer drops. This saves the same tensors for a long prompt: a prefill whose length leaves half
a group open, then one cached token. Whole runs cannot be compared on such a prompt
(diagnose_long.py); one block on the reference's own input can.

<out dir>-256 and <out dir>-255 hold the same inputs read in pieces of 256 tokens, as rllm reads a
prompt, and of 255, which cut a group at almost every boundary. They are separate answers because
the matrix library rounds differently for a different number of rows, so a block read in pieces
can only be compared bit for bit with the reference reading the same pieces.

`self_attn.selection` is added to the tolerances by the rule of the router: a group may
be swapped when its score is within twice the largest change of any score between the reference
and `alt`, as a share of the query's best score. The share of queries that may select other
groups at all is twice that of `alt`. Only queries with more groups than the budget count for
either. All other limits are the first gate's.
"""
import json
import sys
from pathlib import Path

import torch
from transformers import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling

import reference as ref
from reference64 import Layers


def spread(a, b):
    d = ref.diff(a, b)
    return {"rel_l2": d["rel_l2"], "max_abs_over_max_ref": d["max_abs"] / max(d["max_ref"], 1e-30)}


def in_pieces(block, linear, args, kwargs, cache, size, scored):
    """The block's results when the same input and history arrive `size` tokens at a time."""
    outputs, picked, scores = [], [], []
    count, total = args[0].shape[1], None if linear else kwargs["attention_mask"].shape[1] - 1
    hook = None if linear else block.indexer.register_forward_hook(lambda _, x, y: picked.append(y))
    scored.clear()
    for a in range(0, count, size):
        b = min(a + size, count)
        if linear:
            outputs.append(block(args[0][:, a:b], **{**kwargs, "cache": cache}))
        else:
            rope = tuple(r[:, a:b] for r in args[1])
            mask = kwargs["attention_mask"][:, :total - count + b + 1]
            outputs.append(block(args[0][:, a:b], rope, **{**kwargs, "cache": cache, "attention_mask": mask})[0])
    result = {"out": torch.cat(outputs, 1)}
    if not linear:
        hook.remove()
        width = max(s.shape[1] for s in scored)
        scores = [torch.nn.functional.pad(s, (0, width - s.shape[1])) for s in scored]
        result |= {"picks": torch.cat(picked, 1), "scores": torch.cat(scores)}
    return result


def worst(into, key, entry):
    old = into.setdefault(key, dict.fromkeys(entry, 0.0))
    into[key] = {k: max(old[k], v) for k, v in entry.items()}


@torch.inference_mode()
def main(prompts, name, out):
    torch.manual_seed(0)
    torch.set_num_threads(4)
    ids = next(p["ids"] for p in json.loads(prompts.read_text()) if p["name"] == name)
    ids = ids[:len(ids) // 4 * 4 - 1]
    last = len(ids) - 1
    assert last > 2048 and last % 4 == 2
    engine = Layers()
    tokens = torch.tensor([ids], device=ref.DEV)
    cache, other = DynamicCache(config=engine.config), DynamicCache(config=engine.config)
    hidden = engine.model.model.embed_tokens(tokens).repeat(1, 1, engine.config.hc_count)
    pieces = {size: (out.with_name(f"{out.name}-{size}"), DynamicCache(config=engine.config)) for size in (256, 255)}
    steps = []
    for step, a, b in (("prefill", 0, last), ("decode", last, last + 1)):
        position = torch.arange(a, b, device=ref.DEV).view(1, 1, -1).expand(3, 1, -1)
        rope = engine.model.model.rotary_emb(hidden[:, a:b], position)
        mask = torch.arange(0, b + 1, device=ref.DEV)[None]
        for folder in (out, *(p[0] for p in pieces.values())):
            capture = ref.Capture(str(folder))
            for key, value in (("input_ids", tokens[:, a:b]), ("cos", rope[0]), ("sin", rope[1]), ("mask", mask)):
                capture.put(key, value)
            capture.flush(f"{name}/{step}/inputs")
        steps.append((step, a, b, rope, mask))

    scored = []
    select = modeling.select_compression_indices

    def watch(scores, *args, **kwargs):
        scored.append(scores[0].clone())
        return select(scores, *args, **kwargs)
    modeling.select_compression_indices = watch

    changes, dropped, swapped, queries, move = {}, 0, 0, 0, 0.0
    piece_swaps = dict.fromkeys(pieces, 0)
    for i in range(40):
        layer, outputs = engine.load(i), []
        linear = layer.layer_type == "linear_attention"
        kind = "linear_attn" if linear else "self_attn"
        block, at = getattr(layer, kind), f"layers.{i}.{kind}"
        for step, a, b, rope, mask in steps:
            seen = []
            hooks = [block.register_forward_hook(lambda _, x, kw, y: seen.append((x, kw, y)), with_kwargs=True)]
            if not linear:
                hooks.append(block.indexer.register_forward_hook(lambda _, x, y: seen.append(y)))
            scored.clear()
            outputs.append(layer(hidden[:, a:b], position_embeddings=rope, attention_mask=mask, conv_mask=None,
                                 cache=cache, ple_input_ids=tokens[:, a:b]))
            for h in hooks:
                h.remove()
            picks = None if linear else seen.pop(0)
            ((args, kwargs, result),) = seen
            result = result if linear else result[0]
            states = ref.cache_tensors(cache, i)
            capture = ref.Capture(str(out))
            capture.put(f"{at}.in.0", args[0])
            capture.put(f"{at}.out" if linear else f"{at}.out.0", result)
            for key, value in states.items():
                capture.put(f"cache.{key}", value)

            # The same block, input and history computed the other valid way.
            base_scores = scored[:]
            scored.clear()
            alt_picks = []
            hook = None if linear else block.indexer.register_forward_hook(lambda _, x, y: alt_picks.append(y))
            with ref.variant("alt", engine.model):
                again = block(*args, **{**kwargs, "cache": other})
            again = again if linear else again[0]
            worst(changes, f"{kind}.out", spread(again, result))
            for key, value in ref.cache_tensors(other, i).items():
                if key in states and not key.startswith("conv_states.") or key == "conv_states.0":
                    worst(changes, f"{kind}.{key}", spread(value, states[key]))
            if not linear:
                hook.remove()
                (scores,), (alt_scores,) = base_scores, scored
                capture.put(f"{at}.indexer.out", picks)
                capture.put(f"{at}.indexer.scores", scores)
                visible = torch.arange(scores.shape[1], device=ref.DEV) < (torch.arange(a + 1, b + 1, device=ref.DEV) // 4)[:, None]
                over = visible.sum(-1) > 512
                change = ((alt_scores - scores).abs() * visible).amax(-1) / (scores * visible).amax(-1).clamp_min(1e-30)
                move = max(move, change[over].max().item())
                queries += b - a
                dropped += int(over.sum())
                swapped += int((picks[0].sort(-1).values != alt_picks[0][0].sort(-1).values).any(-1).sum())
            capture.flush(f"{name}/{step}/layer_{i:02d}")

            for size, (folder, own) in pieces.items():
                read = in_pieces(block, linear, args, kwargs, own, size, scored)
                capture = ref.Capture(str(folder))
                capture.put(f"{at}.in.0", args[0])
                capture.put(f"{at}.out" if linear else f"{at}.out.0", read["out"])
                worst(changes, f"pieces of {size}: {kind}.out", spread(read["out"], result))
                for key, value in ref.cache_tensors(own, i).items():
                    capture.put(f"cache.{key}", value)
                if not linear:
                    capture.put(f"{at}.indexer.out", read["picks"])
                    capture.put(f"{at}.indexer.scores", read["scores"])
                    other_groups = (picks[0].sort(-1).values != read["picks"][0].sort(-1).values).any(-1)
                    piece_swaps[size] += int(other_groups.sum())
                capture.flush(f"{name}/{step}/layer_{i:02d}")
        hidden = torch.cat(outputs, 1)
        cache.layers[i] = other.layers[i] = None
        for _, own in pieces.values():
            own.layers[i] = None
        engine.loader.unload(f"model.layers.{i}.")
        torch.cuda.empty_cache()
        print(at, "peak", torch.cuda.max_memory_allocated() >> 20, "MiB", flush=True)

    assert dropped > 10_000
    tolerance = json.loads(Path("/gold/tolerance.json").read_text())
    tolerance["blocks"]["self_attn.selection"] = {"limit": {"rel_l2": 2 * swapped / dropped, "max_abs_over_max_ref": 2 * move}}
    for folder in (out, *(p[0] for p in pieces.values())):
        (folder / "tolerance.json").write_text(json.dumps(tolerance, indent=1))
        (folder / "run.json").write_text(json.dumps({"run": {"layers": 40, "prompts": [{"name": name, "ids": ids[:last]}]}}))
    report = {"queries": queries, "over_budget": dropped, "alt_selects_differently": swapped,
              "pieces_select_differently": piece_swaps,
              "largest_score_change": move, "alt_block_changes": changes}
    (out / "long_blocks.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("LONG_BLOCKS_RECORDED")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
