"""Prompts past the 2,048 token attention budget, on the 5070 Ti. Run twice, bit for bit.

  reference_long.py <long_prompts.json> <out dir> [names]

Whole prompts do not fit the card, so each layer reads the prompt in chunks through
Transformers' own cache. The shortest prompt is also read in one piece. That changes the best
token at about a sixth of the positions, as much as `alt` does, because small differences grow
through the layers on these texts. So `near` does not mark every position that a correct run can
change, and these files are no token by token answer key. See diagnose_long.py.

<name>.safetensors holds, for the base run
  id, gap, near          best token, its lead, near tie (margins.py) at every position
  logits                 BF16 logits of the last position
  rows                   positions whose attention selection is saved
  qsa.<layer>            the selected token positions of those rows, sorted, -1 for unused
  state.<layer>.*        convolution and recurrent state after the last token
"""
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import DynamicCache

import reference as ref
from reference64 import VARIANTS, Layers, measure, near

CHUNK = 2048


class LongRun:
    def __init__(self, engine, name, variant, ids, chunk):
        self.name, self.variant, self.ids = name, variant, torch.tensor([ids], device=ref.DEV)
        self.cache = DynamicCache(config=engine.config)
        self.spans = [(a, min(a + chunk, len(ids))) for a in range(0, len(ids), chunk)]
        embeds = engine.model.model.embed_tokens(self.ids)
        self.hidden = embeds.repeat(1, 1, engine.config.hc_count).cpu()
        self.selected, self.state = {}, {}
        self.rows = sorted({*range(0, len(ids), 997), *range(max(0, len(ids) - 64), len(ids))})


def through_layer(engine, layer, i, run):
    picked = []

    def keep(_, args, kwargs, out):
        picked.append(out[0])
    indexer = [m for m in layer.modules() if type(m).__name__ == "Qwen4MoeTextQSAIndexer"]
    # Transformers renames the checkpoint's "full_attention" on load.
    assert len(indexer) == (engine.config.layer_types[i] == "indexed_attention"), (i, len(indexer))
    hooks = [m.register_forward_hook(keep, with_kwargs=True) for m in indexer]
    outputs = []
    with ref.variant(run.variant, engine.model):
        for a, b in run.spans:
            hidden = run.hidden[:, a:b].to(ref.DEV)
            position = torch.arange(a, b, device=ref.DEV).view(1, 1, -1).expand(3, 1, -1)
            # What create_compression_mask returns without padding: counts 0..b.
            mask = torch.arange(0, b + 1, device=ref.DEV)[None]
            out = layer(hidden, position_embeddings=engine.model.model.rotary_emb(hidden, position), attention_mask=mask,
                        conv_mask=None, cache=run.cache, ple_input_ids=run.ids[:, a:b])
            outputs.append(out.cpu())
            if picked:
                rows = [r - a for r in run.rows if a <= r < b]
                part = picked.pop()[rows].to(torch.int32).sort(-1).values
                run.selected.setdefault(i, []).append(part.cpu())
    for h in hooks:
        h.remove()
    run.hidden = torch.cat(outputs, 1)
    if run.variant == "base":
        for key, value in ref.cache_tensors(run.cache, i).items():
            if key.startswith(("conv_states", "recurrent_states")):
                run.state[f"state.{i:02}.{key}"] = value.cpu().contiguous()
    # Nothing reads this layer again, so its history can leave the card.
    run.cache.layers[i] = None


def logits_of(engine, run, a, b):
    with ref.variant(run.variant, engine.model):
        hidden = engine.model.model.hyper_connection_mixer(run.hidden[:, a:b].to(ref.DEV))
        return engine.model.lm_head(hidden)[0]


@torch.inference_mode()
def main(prompts, out, only):
    torch.manual_seed(0)
    torch.set_num_threads(4)
    prompts = [p for p in json.loads(prompts.read_text()) if not only or p["name"] in only]
    shortest = min(prompts, key=lambda p: len(p["ids"]))
    engine, report = Layers(), {}
    for p in prompts:
        started, name, ids = time.time(), p["name"], p["ids"]
        torch.cuda.reset_peak_memory_stats()
        runs = [LongRun(engine, name, v, ids, CHUNK) for v in VARIANTS]
        if p is shortest:
            runs.append(LongRun(engine, name, "base", ids, len(ids)))
        for i in range(40):
            layer = engine.load(i)
            for run in runs:
                through_layer(engine, layer, i, run)
            engine.loader.unload(f"model.layers.{i}.")
            torch.cuda.empty_cache()
            print(name, "layer", i, round(time.time() - started), "s", torch.cuda.max_memory_allocated() >> 20, "MiB", flush=True)
        answers = []
        whole = {"different_tokens": 0, "clear_different": 0, "positions": len(ids)}
        for a in range(0, len(ids), 256):
            b = min(a + 256, len(ids))
            logits = [logits_of(engine, run, a, b) for run in runs]
            rows = measure(*logits[:3])
            answers += rows
            if len(logits) == 4:
                for row, other in zip(rows, logits[3].argmax(-1).tolist()):
                    whole["different_tokens"] += row["id"] != other
                    whole["clear_different"] += row["id"] != other and not near(row)
        base = runs[0]
        selected = {i: torch.cat(v) for i, v in base.selected.items()}
        tensors = {
            "input": torch.tensor(ids, dtype=torch.int32), "id": torch.tensor([r["id"] for r in answers], dtype=torch.int32),
            "gap": torch.tensor([r["gap"] for r in answers]), "near": torch.tensor([near(r) for r in answers]),
            "logits": logits[0][-1].cpu().clone(), "rows": torch.tensor(base.rows, dtype=torch.int32),
            **{f"qsa.{i:02}": v for i, v in selected.items()}, **base.state}
        assert len(selected) == engine.config.layer_types.count("indexed_attention") == 10
        save_file(tensors, out / f"{name}.safetensors")
        entry = {"tokens": len(ids), "clear": sum(not near(r) for r in answers), "last": answers[-1],
                 "peak_mib": torch.cuda.max_memory_allocated() >> 20}
        if len(runs) == 4:
            same = sum(int((torch.cat(runs[3].selected[i]) == v).all(-1).sum()) for i, v in selected.items())
            entry["whole"] = {**whole, "same_selection": same, "selections": sum(len(v) for v in selected.values())}
        report[name] = entry
        print(name, entry, flush=True)
        del runs, base
    (out / "long.json").write_text(json.dumps(report, indent=1))
    print("LONG_RECORDED")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
