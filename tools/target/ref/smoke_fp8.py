"""Smoke test of the FP8 kernel on one real expert (layer 0, expert 0).

Runs the three entry points Transformers uses (2D, batched, grouped) on the same rows and
compares them with two computations written here in plain PyTorch:
  emulated    activations quantized per row and per 128 columns, like the kernel claims
  dequantized weights expanded, activations left alone
Needs one CUDA card with a few hundred MiB free. The kernel comes from HF_HOME.
"""
import json
import os
import sys

import torch
from safetensors import safe_open

CKPT = os.environ.get("CKPT", "/ckpt")
FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0


def read(names):
    index = json.load(open(f"{CKPT}/model.safetensors.index.json"))["weight_map"]
    out = {}
    for name in names:
        with safe_open(f"{CKPT}/{index[name]}", "pt", device="cuda") as f:
            out[name] = f.get_tensor(name)
    return out


def dequant(w, s):
    return w.float() * s.float().repeat_interleave(128, 0).repeat_interleave(128, 1)


def quant_act(x):
    """Per row, per block of 128 columns: scale so the largest magnitude becomes 448."""
    b = x.float().unflatten(-1, (-1, 128))
    scale = b.abs().amax(-1, keepdim=True).clamp_min(1e-12) / FP8_MAX
    q = (b / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8).float()
    return (q * scale).flatten(-2)


def diff(a, b):
    a, b = a.float(), b.float()
    return dict(max_abs=(a - b).abs().max().item(), rel_l2=((a - b).norm() / b.norm()).item())


def main():
    print("device", torch.cuda.get_device_name(0), "torch", torch.__version__, "free MiB",
          torch.cuda.mem_get_info()[0] >> 20)
    from transformers.integrations.deepgemm import is_deepgemm_loadable
    from transformers.integrations.finegrained_fp8 import load_finegrained_fp8_kernel

    print("deepgemm loadable:", is_deepgemm_loadable())
    k = load_finegrained_fp8_kernel()
    print("kernel", sys.modules[k.matmul.__module__].__file__)

    base = "model.language_model.layers.0.mlp.experts.0."
    t = read([base + p + s for p in ("gate_proj", "up_proj", "down_proj") for s in (".weight", ".weight_scale_inv")])
    gen = torch.Generator("cuda").manual_seed(0)
    n = 17
    ok = True
    for proj in ("gate_proj", "up_proj", "down_proj"):
        w, s = t[base + proj + ".weight"], t[base + proj + ".weight_scale_inv"]
        x = torch.randn(n, w.shape[1], generator=gen, device="cuda", dtype=torch.float32).to(torch.bfloat16)
        single = k.matmul(x, w, s, [128, 128], x.dtype, activation_scale=None)
        ids = torch.zeros(n, dtype=torch.long, device="cuda")
        batched = k.batched_matmul(x, w[None], s[None], block_size=[128, 128], expert_ids=ids)
        grouped = k.grouped_matmul(x, w[None], s[None], offsets=torch.tensor([n], dtype=torch.int32, device="cuda"),
                                   tokens_per_expert=torch.tensor([n], dtype=torch.int32, device="cuda"),
                                   block_size=[128, 128])
        dq = dequant(w, s)
        emulated = quant_act(x) @ dq.T
        plain = x.float() @ dq.T
        print(json.dumps({
            "proj": proj, "weight": list(w.shape), "scale": list(s.shape), "out_dtype": str(single.dtype),
            "batched_vs_single": diff(batched, single), "grouped_vs_single": diff(grouped, single),
            "single_vs_emulated_bf16": diff(single, emulated.to(single.dtype)),
            "single_vs_no_act_quant": diff(single, plain.to(single.dtype)),
        }))
        ok &= bool(torch.isfinite(single).all()) and diff(single, emulated)["rel_l2"] < 0.05
    print("peak MiB", torch.cuda.max_memory_allocated() >> 20)
    print("SMOKE_OK" if ok else "SMOKE_BAD")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
