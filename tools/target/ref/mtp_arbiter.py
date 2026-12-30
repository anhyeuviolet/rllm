"""The arbiter between rllm and vLLM: three blocks of the MTP layer by Transformers, on the inputs
that vLLM recorded. For rllm-replay-mtp --arbiter. The recording and the tool that made it are not in this repository.

  mtp_arbiter.py <raw>/answers <out dir> [--case NAME] [--device cpu]

vLLM is no valid reference for the routed experts: MegaMoE cannot run the 128x128 blocks of the
checkpoint, so it requantizes them (nvidia/mega_moe.py). This computes, for every settled row,

  experts      Qwen4MoeTextSparseMoeBlock on mlp_in: routed, shared, gate, their sum
  final_mixer  Qwen4MoeTextGatedResidual(use_combine=False) on multi_out of the sampled row
  selection    Qwen4MoeTextQSAIndexer on attn_in, call by call as recorded, with a cache: the groups
               and the scores of the rows of step 1 that see more groups than the budget

with the modules of modeling_qwen4_moe.py, filled with the mtp.* tensors, in BF16. Transformers has
no module for the MTP layer itself, and none is needed: each block gets its recorded input.

The limits of 2026-12-15 are twice the distance between two ways of reference.py: `base`, with the
FP8 kernel and the BF16 products of the card, and `alt`, with both written out in f32. On a card the
answers are those of `emulated`, which is `base` but for the FP8 kernel, on the CPU those of `alt`.
The other of the two is written beside them: the reference against itself, by the rule for rllm.

The selection has to be judged on the RTX 5070 Ti of the reference. cuBLASLt splits a BF16 product by
its shape and by the SM count of the card, and rounds the partial sums to BF16. So the indexer of the
reference itself chooses other groups in about half of the rows when its rows arrive in other
pieces (second/long_blocks.json). rllm asks every card for the choice of the RTX 5070 Ti (gemm.rs).
By the exact products of the CPU it chose others in 55 % of the rows of a made-up recording.

Printed beside the answers, and judged by nobody: how far vLLM is from other ways to compute the
same block, which says why it differs.
  EXPERTS_WAY    MXFP8 as vLLM requantizes, weights and activations, on this processor
  OUTLIERS       rows far from that too, and whether another choice of experts at the cut explains it
  SELECTION_WAY  the indexer with the roundings of vLLM's kernels, see `STYLES`
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, DynamicCache
from transformers.integrations.finegrained_fp8 import FP8Experts
from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling

import reference as ref

BF16 = torch.bfloat16
H, GROUPS = 2048, 512
OUTLIER = 0.03  # rel_l2 of a routed row to the MXFP8 way
EXPLAINED = 64  # of these rows at most in a call
CUT = 0.25  # router_logit_limit of tolerance.json


# --- the blocks -----------------------------------------------------------------------------


class Blocks(torch.nn.Module):
    """The three modules under one roof, so that ref.variant finds them."""

    def __init__(self, config, layer):
        super().__init__()
        self.config = config
        self.mlp = modeling.Qwen4MoeTextSparseMoeBlock(config)
        self.mlp.experts = FP8Experts(config, block_size=(128, 128))
        self.indexer = modeling.Qwen4MoeTextQSAIndexer(config, layer)
        self.mixer = modeling.Qwen4MoeTextGatedResidual(config, use_combine=False)


def load(device):
    config = AutoConfig.from_pretrained(ref.CKPT).text_config
    config._attn_implementation = "sdpa"
    layer = next(i for i, kind in enumerate(config.layer_types) if kind != "linear_attention")
    with torch.device("meta"):
        blocks = Blocks(config, layer).to(BF16)
    ckpt = ref.Checkpoint()

    def experts(proj, kind):
        names = [f"mtp.layers.0.mlp.experts.{e}.{proj}_proj.{kind}" for e in range(config.num_experts)]
        return torch.stack([ckpt.get(n, device) for n in names])

    for name in blocks.state_dict():
        if name.startswith("mlp.experts."):
            proj, kind = name.removeprefix("mlp.experts.").split("_proj")
            # Gate above up, as in ref.Loader.
            value = torch.cat([experts(p, "weight" + kind) for p in proj.split("_")], 1)
        elif name.startswith("mixer."):
            value = ckpt.get("mtp.hyper_connection_mixer." + name.removeprefix("mixer."), device)
        else:
            value = ckpt.get("mtp.layers.0." + name.replace("indexer.", "self_attn.indexer."), device)
        old = blocks.state_dict()[name]
        fp8 = name.startswith("mlp.experts.") and name.endswith("_proj")
        want = ref.FP8 if fp8 else torch.float32 if name.endswith("_scale_inv") else BF16
        assert value.shape == old.shape and value.dtype == want, (name, value.shape, old.shape, value.dtype)
        ref.set_tensor(blocks, name, value)
    # What vLLM multiplies in one product with the projection of the indexer (nvidia/qsa.py).
    parts = [ckpt.get(f"mtp.layers.0.self_attn.{p}_proj.weight", device) for p in "qkv"]
    fused = torch.cat([*parts, blocks.indexer.index_qk_proj.weight])
    rotary = modeling.Qwen4MoeTextRotaryEmbedding(config).to(device)
    return blocks.eval(), rotary, fused


# --- the recording --------------------------------------------------------------------------


def calls(folder):
    """(line, settled rows) of every call. recording.rs checks the rest."""
    lines = [json.loads(line) for line in (folder / "calls.jsonl").read_text().splitlines() if line.strip()]
    if not lines[-1]["skip_topk"] and not lines[-1]["sampled"]:
        lines.pop()  # queued when the answer ended
    return [(line, line["sampled_row"] + 1 if line["sampled"] else line["rows"]) for line in lines]


def stamp(x):
    """A number per row that tells one recorded input from another."""
    words = x.contiguous().view(torch.uint8).view(len(x), -1, 2).long()
    words = words[..., 0] + 256 * words[..., 1]
    return (words * torch.arange(1, words.shape[1] + 1, device=x.device)).sum(-1)


def rel(a, b):
    a, b = a.double(), b.double()
    return (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-30)


# --- the experts ----------------------------------------------------------------------------


def quant_act(x):
    """ref.quant_act as it runs on the card, where torch divides by a number by multiplying with its
    reciprocal. BF16 values often lie halfway between two FP8 values, and there the last bit of the
    scale decides. On the CPU torch divides. rllm has the reciprocal too (kernels.rs)."""
    blocks = x.float().unflatten(-1, (-1, 128))
    scale = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-12) * torch.tensor(1 / 448, dtype=torch.float32)
    return ((blocks / scale).clamp(-448, 448).to(ref.FP8).float() * scale).flatten(-2)


def power_of_two_blocks(x):
    """per_token_cast_to_fp8(use_ue8m0=True, gran_k=32) of DeepGEMM, and back."""
    blocks = x.float().unflatten(-1, (-1, 32))
    scale = torch.exp2((blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448).log2().ceil())
    return ((blocks / scale).clamp(-448, 448).to(ref.FP8).float() * scale).flatten(-2)


class Experts:
    def __init__(self, blocks):
        self.whole, self.blocks, self.wide, self.requantized = blocks, blocks.mlp, {}, {}
        expand = ref.expand

        def remember(weight, scale):
            key = weight.data_ptr()
            if key not in self.wide:
                self.wide[key] = expand(weight, scale)
            return self.wide[key]
        ref.expand = remember
        self.io = []
        ref.quant_act = quant_act
        blocks.mlp.experts.register_forward_hook(lambda _, x, y: self.io.append((x, y)))
        blocks.mlp.shared_expert.register_forward_hook(lambda _, x, y: self.io.append(y))
        blocks.mlp.shared_expert_gate.register_forward_hook(lambda _, x, y: self.io.append(y))
        blocks.mlp.gate.register_forward_hook(lambda _, x, y: self.io.append(y))
        self.rows, self.outliers, self.beyond = [], [], 0

    def as_vllm(self, x, ids, weights):
        """The routed sum with MXFP8 weights and activations, in f32 and rounded once."""
        experts, out = self.blocks.experts, torch.zeros(len(x), H, device=x.device)
        for e in ids.unique().tolist():
            if e not in self.requantized:
                pair = [(experts.gate_up_proj, experts.gate_up_proj_scale_inv),
                        (experts.down_proj, experts.down_proj_scale_inv)]
                self.requantized[e] = [power_of_two_blocks(ref.expand(w[e], s[e])) for w, s in pair]
            up, down = self.requantized[e]
            row, place = (ids == e).nonzero(as_tuple=True)
            mid = experts._apply_gate(power_of_two_blocks(x[row]) @ up.T)
            out[row] += weights[row, place, None] * (power_of_two_blocks(mid) @ down.T)
        return out.to(BF16)

    def run(self, x, variant):
        """The block, and what its parts gave in the order they ran."""
        self.io = []
        with ref.variant(variant, self.whole):
            return self.blocks(x[None])[0], self.io

    def answer(self, x, routed_by_vllm, shared_by_vllm, variants, place):
        merged, (shared, (logits, _, _), ((_, ids, weights), routed), gate) = self.run(x, variants[0])
        merged_other, (_, _, (_, routed_other), _) = self.run(x, variants[1])
        other = self.as_vllm(x, ids, weights.float())
        far = rel(routed_by_vllm, other)
        self.rows += zip(far.tolist(), rel(routed_by_vllm, routed).tolist(), rel(other, routed).tolist(),
                         rel(routed_other, routed).tolist(), rel(shared_by_vllm, shared).tolist())
        beyond = (far > OUTLIER).nonzero()[:, 0].tolist()
        self.beyond += len(beyond)
        # Evenly over the call: one row costs as much here as ten above.
        for row in beyond[::max(-(-len(beyond) // EXPLAINED), 1)]:
            self.outliers.append(self.explain(x[row], logits[row], ids[row], routed_by_vllm[row], place(row)))
        return {"routed": routed, "shared": shared, "gate": gate, "mlp_out": merged, "mlp_out_other": merged_other}

    def explain(self, x, logits, ids, want, place):
        """The choice of eight experts within the router's limit that comes closest to `want`."""
        logits, mine = logits.float(), sorted(ids.tolist())
        order = logits.argsort(descending=True, stable=True).tolist()
        cut = (logits[order[7]] + logits[order[8]]) / 2
        near = [e for e in dict.fromkeys(order[:16] + mine) if abs(logits[e] - cut) <= CUT]
        sure = [e for e in order[:8] if e not in near]
        every = torch.tensor(sure + near, device=x.device)
        at = {e: i for i, e in enumerate(every.tolist())}
        ones = torch.ones(len(every), 1, device=x.device)
        alone = self.as_vllm(x.expand(len(every), -1), every[:, None], ones).float()

        def terms(experts):
            return logits[experts].softmax(-1)[:, None] * alone[[at[e] for e in experts]]

        def distance(experts):
            return rel(terms(experts).sum(0), want).item()
        choices = itertools.islice(itertools.combinations(near, 8 - len(sure)), 400)
        after, best = min((distance(c), c) for c in (sorted([*sure, *some]) for some in choices))
        return {"place": place, "gap": (logits[order[7]] - logits[order[8]]).item(), "before": distance(mine),
                "after": after, "out": sorted(set(mine) - set(best)), "in": sorted(set(best) - set(mine)),
                "cancelled": (want.float().norm() / terms(mine).norm(dim=-1).sum()).item()}

    def report(self):
        rows = torch.tensor(self.rows, dtype=torch.float64)
        for i, name in enumerate(("vLLM against MXFP8", "vLLM against the reference", "MXFP8 against the reference",
                                  "the reference with the other products",
                                  "shared expert, vLLM against the reference")):
            part = rows[:, i].sort().values
            at = [part[int(q * (len(part) - 1))].item() for q in (0.5, 0.99, 1)]
            print(f"EXPERTS_WAY {name}: rows={len(part)} median={at[0]:.6f} p99={at[1]:.6f} largest={at[2]:.6f}")
        swapped = [o for o in self.outliers if o["in"] and o["after"] <= OUTLIER]
        left = sorted((o for o in self.outliers if o not in swapped), key=lambda o: -o["after"])
        print(f"OUTLIERS beyond {OUTLIER} of MXFP8: rows={self.beyond}, looked into {len(self.outliers)}, explained "
              f"by other experts within {CUT} of the cut: {len(swapped)}, left: {len(left)}")
        for kind, some in (("swap", sorted(swapped, key=lambda o: -o["before"])[:5]), ("left", left[:10])):
            for o in some:
                print(f"OUTLIER {kind} {o['place']}: rel_l2={o['before']:.6f}, with experts {o['in']} for {o['out']} "
                      f"{o['after']:.6f}, router gap {o['gap']:.4f}, sum/terms {o['cancelled']:.3f}")


# --- the selection --------------------------------------------------------------------------

# How a head or key is normed and turned. vLLM writes the products of a rotary pair as one
# expression (`_norm_rope_preloaded` in nvidia/ops/qsa_prepare.py), and what the compiler makes of
# it is not in the source. Transformers rounds to BF16 after every operation.
STYLES = {
    "every operation rounded": lambda a, c, b, s: r(r(a * c) + r(b * s)),
    "first product fused": lambda a, c, b, s: r(a * c + r(b * s)),
    "second product fused": lambda a, c, b, s: r(r(a * c) + b * s),
    "pair in f32": lambda a, c, b, s: r(a * c + b * s),
    "norm and pair in f32": lambda a, c, b, s: r(a * c + b * s),
    "nothing rounded": lambda a, c, b, s: a * c + b * s,
}


def r(x):
    return x.to(BF16).float()


class Way:
    """The indexer written out, with one of the STYLES, on projections made elsewhere."""

    def __init__(self, blocks, style):
        indexer = blocks.indexer
        self.q_norm, self.k_norm = (m.weight.float() + 1 for m in (indexer.q_layernorm, indexer.k_layernorm))
        self.eps, self.style, self.heads = indexer.q_layernorm.eps, style, indexer.index_n_heads
        self.exact = style == "nothing rounded"
        self.tail, self.keys = None, None

    def turn(self, x, weight, cos, sin):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * weight
        if self.style not in ("norm and pair in f32", "nothing rounded"):
            y = r(y)
        a, b, rest = y[..., :32], y[..., 32:64], y[..., 64:]
        pair = STYLES[self.style]
        cos, sin = cos[..., :32], sin[..., :32]
        return torch.cat((pair(a, cos, -b, sin), pair(b, cos, a, sin), rest if self.exact else r(rest)), -1)

    def scores(self, qk, cos, sin):
        """[rows, groups] of rows that follow those before. A row must not look at later groups."""
        x = qk.float()
        q = self.turn(x[:, :128 * self.heads].unflatten(-1, (self.heads, 128)), self.q_norm, cos[:, None], sin[:, None])
        rows = torch.cat((x[:, 128 * self.heads:], cos, sin), -1)
        rows = rows if self.tail is None else torch.cat((self.tail, rows))
        whole = len(rows) // 4
        self.tail = rows[whole * 4:]
        groups = rows[:whole * 4].unflatten(0, (whole, 4))
        mean = groups[..., :128].mean(1)
        rope = groups[:, 0, 128:].chunk(2, -1)
        keys = self.turn(mean if self.exact else r(mean), self.k_norm, *rope)
        self.keys = keys if self.keys is None else torch.cat((self.keys, keys))
        return torch.einsum("nhd,gd->nhg", q, self.keys).relu().sum(1)


def picks_of(scores, seen):
    """Which groups each row takes, as a mask. `seen` counts the whole groups before a row."""
    scores = scores.masked_fill(torch.arange(scores.shape[1], device=scores.device) >= seen[:, None], -torch.inf)
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(1, scores.topk(GROUPS, -1).indices, True)


class Selection:
    def __init__(self, blocks, rotary, fused):
        self.blocks, self.rotary, self.fused, self.scored = blocks, rotary, fused, []
        select = modeling.select_compression_indices

        def watch(scores, *args, **kwargs):
            self.scored.append(scores[0].clone())
            return select(scores, *args, **kwargs)
        modeling.select_compression_indices = watch
        self.over, self.counts = 0, {}
        self.reset()

    def reset(self):
        """A new case."""
        config = self.blocks.config
        self.caches = {(variant, small): DynamicCache(config=config)
                       for variant in ("alt", "emulated") for small in (False, True)}
        self.ways = {(product, style): Way(self.blocks, style) for style in STYLES for product in ("f32", "library")
                     if not (product == "library" and style == "nothing rounded")}

    def module(self, x, past, variant, small):
        """Groups and scores of the module on the rows as one, or in `small` pieces. Those of 255 cut a
        group at almost every boundary, as in long_blocks.py. Of a window they are single rows."""
        n, picked, scores = len(x), [], []
        size = n if not small else 255 if n > 255 else 1 if n <= 4 else n // 2
        for a in range(0, len(x), size):
            part = x[a:a + size]
            end = past + a + len(part)
            cos, sin = self.rope(part, past + a)
            mask = torch.arange(end + 1, device=x.device)[None]
            self.scored.clear()
            with ref.variant(variant, self.blocks):
                out = self.blocks.indexer(part[None], (cos[None], sin[None]), mask, self.caches[variant, small])[0]
            budget = self.blocks.indexer.token_budget
            picked.append(out[:, :budget:4].div(4, rounding_mode="floor"))
            scores.append(self.scored[0])
        width = max(s.shape[1] for s in scores)
        return torch.cat(picked), torch.cat([torch.nn.functional.pad(s, (0, width - s.shape[1])) for s in scores])

    def rope(self, x, past):
        position = torch.arange(past, past + len(x), device=x.device).view(1, 1, -1).expand(3, 1, -1)
        cos, sin = self.rotary(x, position)
        return cos[0], sin[0]

    def answer(self, x, rows, past, groups_by_vllm, variants):
        """`x` has the settled rows, `rows` those with the rejected ones after them, as vLLM read them."""
        n = len(x)
        found = {name + ("in pieces" if small else "as recorded"): self.module(x, past, variant, small)
                 for name, variant in zip(("reference ", "other products "), variants) for small in (False, True)}
        answer, in_pieces = found["reference as recorded"], found["reference in pieces"]
        cos, sin = (t.float() for t in self.rope(x, past))
        width = self.blocks.indexer.index_qk_proj.weight.shape[0]
        exact = x.float() @ self.fused[-width:].float().T
        fused = torch.nn.functional.linear(rows, self.fused)
        projected = {"f32": exact.to(BF16), "library": fused[:n, -width:]}
        ways = {key: way.scores(exact if way.exact else projected[key[0]], cos, sin) for key, way in self.ways.items()}

        seen = (torch.arange(past, past + n, device=x.device) + 1) // 4
        over = seen > GROUPS
        if not over.any():
            return {}
        seen = seen[over]
        whole = int(seen.max())
        self.over += len(seen)

        def mask(groups):
            assert (groups >= 0).all() and (groups < seen[:, None]).all(), "a selection beyond the budget is not whole"
            return torch.zeros(len(seen), whole, dtype=torch.bool, device=x.device).scatter_(1, groups.long(), True)
        sets = {name: mask(picked[over]) for name, (picked, _) in found.items()}
        # The formula of this file has to be that of the module.
        sets |= {key: picks_of(scores[over][:, :whole], seen) for key, scores in ways.items()}
        theirs = mask(groups_by_vllm[over])
        for key, chosen in [*sets.items(), ("vLLM", theirs)]:
            total = self.counts.setdefault(key, [0, 0, 0])
            for i, other in enumerate((theirs, sets["reference as recorded"])):
                total[i] += int((chosen != other).any(-1).sum())
            total[2] += int((chosen & ~theirs).sum())
        return {"groups": answer[0][over].int(), "groups_in_pieces": in_pieces[0][over].int(),
                "scores": answer[1][over][:, :whole],
                "exact_scores": ways["f32", "nothing rounded"][over][:, :whole] / 128 ** 0.5}

    def report(self):
        def share(n):
            return f"{n}/{self.over} ({n / self.over:.4f})"
        for key, (vllm, reference, groups) in self.counts.items():
            name = key if isinstance(key, str) else f"{key[0]} product, {key[1]}"
            print(f"SELECTION_WAY {name}: rows with other groups than vLLM {share(vllm)}, {groups} groups, "
                  f"than the reference {share(reference)}")


# --- the run --------------------------------------------------------------------------------


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("answers", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--case")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    began = time.time()
    torch.manual_seed(0)
    # The one that answers, and the other one.
    variants = ("alt", "emulated") if args.device == "cpu" else ("emulated", "alt")
    name = "cpu" if args.device == "cpu" else torch.cuda.get_device_name(args.device)
    blocks, rotary, fused = load(args.device)
    experts, selection = Experts(blocks), Selection(blocks, rotary, fused)
    print(f"ARBITER device={name!r} variant={variants[0]} "
          f"threads={torch.get_num_threads()} torch={torch.__version__} "
          f"loaded in {time.time() - began:.1f} s", flush=True)
    names = [c["name"] for c in json.loads((args.answers.parent / "cases.json").read_text())]
    names = [n for n in names if args.case in (None, n)]
    assert names, "no such case"
    total, mixer = [0, 0], []
    for case in names:
        started, past, rows = time.time(), 0, 0
        selection.reset()
        (args.out / case).mkdir(parents=True, exist_ok=True)
        every = calls(args.answers / case)
        for line, n in every:
            file = f"call-{line['n']:05}.safetensors"
            with safe_open(args.answers / case / file, "pt", device=args.device) as f:
                read = {k: f.get_tensor(k) for k in (
                    "attn_in", "mlp_in", "multi_out", "mlp_routed", "mlp_shared", "single_out", "topk_indices")}
            settled = {k: v[:n] for k, v in read.items()}
            keep = {"stamps": torch.stack([stamp(settled[k]) for k in ("attn_in", "mlp_in", "multi_out")], 1)}
            keep |= experts.answer(settled["mlp_in"], settled["mlp_routed"], settled["mlp_shared"], variants,
                                   lambda row: f"{case} call {line['n']} row {row}")
            if line["sampled"]:
                both = []
                for variant in variants:
                    with ref.variant(variant, blocks):
                        both.append(blocks.mixer(settled["multi_out"][None, -1:])[0])
                keep["single_out"], keep["single_out_other"] = both
                mixer.append([rel(x, both[0]).item() for x in (settled["single_out"][-1:], both[1])])
            if not line["skip_topk"]:
                assert line["positions"][0] == past, (case, line["n"])
                keep |= selection.answer(settled["attn_in"], read["attn_in"], past, settled["topk_indices"], variants)
                past += n
            save_file({k: v.cpu().contiguous() for k, v in keep.items()}, args.out / case / file)
            rows += n
        total = [total[0] + len(every), total[1] + rows]
        print(f"ARBITER_CASE {case} calls={len(every)} rows={rows} positions={past} {time.time() - started:.1f} s",
              flush=True)
    experts.report()
    for i, what in enumerate(("vLLM against the reference", "the reference with the other products")):
        print(f"MIXER_WAY {what}: rows={len(mixer)} largest rel_l2={max(m[i] for m in mixer):.8f}")
    selection.report()
    run = {"device": name, "variant": variants[0], "torch": torch.__version__, "cases": names,
           "calls": total[0], "rows": total[1], "over_budget": selection.over, "seconds": time.time() - began}
    # Last, so that an interrupted run is not taken for a whole one.
    (args.out / "arbiter.json").write_text(json.dumps(run))
    peak = 0 if args.device == "cpu" else torch.cuda.max_memory_allocated(args.device) >> 20
    print(f"ARBITER_OK cases={len(names)} calls={total[0]} rows={total[1]} over_budget={selection.over} "
          f"card_mib={peak} {time.time() - began:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
