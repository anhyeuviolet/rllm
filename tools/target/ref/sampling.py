"""Which tokens survive the sampling filters, by vLLM's kernels and by Transformers.

  sampling.py <dir with logits-*.safetensors> <out dir>

The two apply the filters in a different order:
  vLLM          temperature, min_p, top_k, top_p   (v1/worker/gpu/sample/sampler.py)
  Transformers  temperature, top_k, top_p, min_p   (generation/utils.py)
so top_p sees another total and may keep another set. Writes sampling.json; each entry has the
kept IDs in ascending order and their probabilities after the filters.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers.generation.logits_process import MinPLogitsWarper, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from vllm.v1.worker.gpu.sample.min_p import apply_min_p

DEV, VOCAB = "cuda:0", 248320
# temperature, top_k (0 is off), top_p, min_p. The first is what the service runs.
SETTINGS = [(1.0, 20, 0.95, 0.05), (1.0, 20, 0.95, 0.0), (0.7, 0, 0.9, 0.1), (0.3, 50, 1.0, 0.0),
            (1.0, 0, 1.0, 0.05), (2.0, 40, 0.5, 0.0), (1.5, 0, 0.6, 0.02), (1.0, 1, 1.0, 0.0), (2.0, 100, 0.8, 0.2)]


def transformers(x, temperature, top_k, top_p, min_p):
    steps = [TemperatureLogitsWarper(temperature)] if temperature != 1 else []
    steps += [TopKLogitsWarper(top_k)] if top_k else []
    steps += [TopPLogitsWarper(top_p)] if top_p < 1 else []
    steps += [MinPLogitsWarper(min_p)] if min_p else []
    for step in steps:
        x = step(None, x)
    return x


def vllm(x, temperature, top_k, top_p, min_p):
    x, row = x.clone(), torch.zeros(1, dtype=torch.int64, device=DEV)
    if temperature != 1:
        apply_temperature(x, row, torch.tensor([temperature], device=DEV))
    if min_p:
        apply_min_p(x, row, torch.tensor([min_p], device=DEV))
    k = torch.tensor([top_k], dtype=torch.int32, device=DEV) if top_k else None
    p = torch.tensor([top_p], device=DEV) if top_p < 1 else None
    return apply_top_k_top_p(x, k, p)


def kept(x):
    ids = torch.isfinite(x[0]).nonzero()[:, 0]
    return {"ids": ids.tolist(), "p": x[0].double().softmax(-1)[ids].tolist()}


@torch.inference_mode()
def main(source, out):
    entries, different = [], 0
    for path in sorted(source.glob("logits-*.safetensors")):
        for prompt, row in sorted(load_file(path, device=DEV).items()):
            for setting in SETTINGS:
                x = row.float()[None]
                assert x.shape == (1, VOCAB)
                entry = {"file": path.name, "prompt": prompt, "setting": setting,
                         "vllm": kept(vllm(x, *setting)), "transformers": kept(transformers(x, *setting))}
                different += entry["vllm"]["ids"] != entry["transformers"]["ids"]
                entries.append(entry)
    assert entries
    (out / "sampling.json").write_text(json.dumps(entries))
    print("SAMPLING", len(entries), "different sets", different, "largest", max(len(e["vllm"]["ids"]) for e in entries))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
