"""How close is the router's cut between the 8th and the 9th expert? router_ties.py <run dir>.

For every saved position (prefill and cached step): the gap between the two logits, and the largest change of
any router logit when the same product is computed in float32. A position where the gap is
no larger than twice that change can pick another expert and still be a valid computation.
"""
import json
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference as ref  # noqa: E402


def main():
    run_dir = sys.argv[1]
    run = json.load(open(f"{run_dir}/run.json"))["run"]
    ckpt = ref.Checkpoint()
    gaps, noise, changed, swaps = [], [], [], []
    for i in range(run["layers"]):
        weight = ckpt.get(f"model.language_model.layers.{i}.mlp.gate.weight").float()
        for p, step in [(p, t) for p in run["prompts"] for t in ("prefill", "decode")]:
            with safe_open(f"{run_dir}/{p['name']}/{step}/layer_{i:02d}.safetensors", "pt", device=ref.DEV) as f:
                alias = json.loads(f.metadata()["alias"])

                def get(key):
                    return f.get_tensor(alias.get(key, key))
                x, logits = get(f"layers.{i}.mlp.gate.in.0"), get(f"layers.{i}.mlp.gate.out.0").float()
                picked = get(f"layers.{i}.mlp.gate.out.2")
            exact = x.float() @ weight.T
            top = logits.topk(9).values
            gaps.append(top[:, 7] - top[:, 8])
            noise.append((exact - logits).abs().amax(-1))
            other = exact.to(torch.bfloat16).topk(8).indices
            changed.append((other.sort(-1).values != picked.sort(-1).values).any(-1))
            # How far each newly chosen or dropped expert lies from the 8th one, in saved logits.
            ours = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, picked, True)
            theirs = torch.zeros_like(ours).scatter_(1, other, True)
            swaps.append((logits - top[:, 7:8]).abs()[ours ^ theirs])
    gaps, noise, changed = torch.cat(gaps), torch.cat(noise), torch.cat(changed)
    near = gaps <= 2 * noise
    print("positions", len(gaps), "| exact tie", int((gaps == 0).sum()), "| near tie", int(near.sum()),
          "| picks changed", int(changed.sum()), "| of those not near", int((changed & ~near).sum()))
    print("largest router logit change", noise.max().item(), "| largest gap among changed", gaps[changed].max().item())
    limit = json.load(open(f"{run_dir}/tolerance.json"))["router_logit_limit"]
    worst = torch.cat(swaps).max().item()
    print("a swapped expert lies at most", worst, "from the 8th | limit", limit)
    print("ROUTER_OK" if worst <= limit else "ROUTER_BAD")
    return 0 if worst <= limit else 1


if __name__ == "__main__":
    with torch.inference_mode():
        sys.exit(main())
