"""How far valid ways of computing the same long prompt disagree, position by position.

  diagnose_long.py <long_prompts.json> <name> <out.json>

Reads one prompt with the reference in chunks of 2,048 and 256 and in one piece, and in chunks
of 2,048 under `alt` and `emulated`. Saves the best token, its lead and, against the first run,
the largest change of any logit at every position. compare_long.py sets rllm and vLLM beside it.
"""
import json
import sys
from pathlib import Path

import torch

import reference as ref
from reference64 import Layers
from reference_long import LongRun, logits_of, through_layer


@torch.inference_mode()
def main(prompts, name, out):
    torch.manual_seed(0)
    torch.set_num_threads(4)
    ids = next(p["ids"] for p in json.loads(prompts.read_text()) if p["name"] == name)
    engine = Layers()
    kinds = {"base": ("base", 2048), "again": ("base", 2048), "chunk256": ("base", 256), "whole": ("base", len(ids)),
             "alt": ("alt", 2048), "emulated": ("emulated", 2048)}
    runs = {k: LongRun(engine, name, v, ids, c) for k, (v, c) in kinds.items()}
    moved = {k: [] for k in kinds}
    for i in range(40):
        layer = engine.load(i)
        for run in runs.values():
            through_layer(engine, layer, i, run)
        engine.loader.unload(f"model.layers.{i}.")
        torch.cuda.empty_cache()
        base = runs["base"].hidden.float()
        for k, run in runs.items():
            error = (run.hidden.float() - base).norm(dim=-1) / base.norm(dim=-1)
            moved[k].append([round(x, 6) for x in error[0].quantile(torch.tensor([.5, .9, .99, 1.])).tolist()])
        print("layer", i, {k: v[-1] for k, v in moved.items()}, flush=True)
    result = {k: {"id": [], "gap": [], "change": []} for k in kinds}
    for a in range(0, len(ids), 128):
        logits = {k: logits_of(engine, run, a, min(a + 128, len(ids))).float() for k, run in runs.items()}
        for k, x in logits.items():
            top = x.topk(2, dim=-1)
            result[k]["id"] += x.argmax(-1).tolist()
            result[k]["gap"] += (top.values[:, 0] - top.values[:, 1]).tolist()
            result[k]["change"] += (x - logits["base"]).abs().amax(-1).tolist()
    out.write_text(json.dumps({"ids": ids, "runs": result, "hidden": moved}))
    print("DIAGNOSED")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
