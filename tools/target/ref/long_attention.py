"""One attention layer of Hugging Face Transformers far into a context, on the CPU: a reference for the
kernels of rllm past 262,144 tokens that owes them nothing.

  long_attention.py <out.safetensors> [--spans 200000:24,262140:12,524284:12,1048552:24]

Runs Qwen4MoeTextAttention with its indexer as they are, in BF16 with the eager attention, over keys,
values and compressed keys that are made up, for the queries of each span `tokens read:queries`. The
weights, the rows, the keys and the values are the noise of `step::testing::noise` in rllm, with the
seeds of `testing::qsa(.., 0)` and those below, so the file holds only the compressed keys that are not
zero and what came out:

  <span>.at       I32 [1248], the groups that have a compressed key, all over the context
  <span>.index    BF16 [1248, 128], those keys
  <span>.out      BF16 [queries, 2048], what the layer gives
  <span>.wide     BF16, the same with every product in FP32: how far rounding alone moves the numbers
  <span>.picks    I32 [queries, 2051], the tokens that the indexer picked, ascending, -1 for none
  <span>.scores   F32 [queries, groups], what it picked them by

Of noise in every group the 512 best would be told from the next ones by less than BF16 rounds away, and
one group more or less moves an output of noise by 6 %. So 448 groups have keys of noise, and 800 share
one direction, or its opposite, each 2 % shorter than the one before: the cut falls among those.

`gpu_the_layer_matches_transformers_far_out` in crates/rllm-runtime reads it. The first span is a control: up to
262,144 tokens nothing depends on the support of longer contexts. Needs torch and Transformers with qwen4_moe (5.27), no card, half an hour,
and 40 GB of memory for a span at the end of 1M: the library copies keys and values for each head.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
import transformers
from safetensors.torch import save_file
from transformers.cache_utils import DynamicCompressedLayer
from transformers.models.qwen4_moe import modeling_qwen4_moe as m
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

CONFIG = Path(__file__).resolve().parents[3] / "crates/rllm-checkpoint/tests/qwen4-35b-a3b.config.json"
SPANS = "200000:24,262140:12,524284:12,1048552:24"
HIDDEN, PERIOD, MASK = 2048, (1 << 20) + 7, (1 << 64) - 1
KEYED, OF_NOISE, STEPS = 1248, 448, 400
# Seeds of the rows, the keys, the values and the compressed keys.
ROWS, KEYS, VALUES, INDEX = 50, 51, 52, 53


def noise(length, seed):
    """`step::testing::noise`: BF16 values in [-1, 1) that repeat after PERIOD of them."""
    x = (seed * 0x9E3779B9 & MASK) + 1
    top = np.empty(min(length, PERIOD), np.int64)
    for i in range(len(top)):
        x = (x * 6364136223846793005 + 1) & MASK
        top[i] = x >> 40
    values = torch.from_numpy(top.astype(np.float32) / np.float32(1 << 23) - np.float32(1))
    values = values.to(torch.bfloat16)
    return values.repeat(length // len(top) + 1)[:length]


def index(groups):
    """The groups with a compressed key and their keys, in ascending order of the groups."""
    rows = noise((OF_NOISE + 1) * 128, INDEX).view(-1, 128).float()
    steps = rows[-1] * (1.02 ** -torch.arange(STEPS, dtype=torch.float64)).float()[:, None]
    keys = torch.cat((rows[:-1], steps, -steps)).to(torch.bfloat16)
    at = torch.arange(KEYED) * groups // KEYED
    # 7 has no divisor in common with KEYED: every kind of key is everywhere.
    return at, keys[torch.arange(KEYED) * 7 % KEYED]


def config():
    given = json.loads(CONFIG.read_text(encoding="utf-8"))["text_config"]
    # What the config of the tests in rllm sets as well.
    given |= {"eos_token_id": 0, "indexer_budget": 2048, "output_gate_type": "sigmoid", "hidden_act": "silu", "rms_norm_eps": 1e-6}
    given["rope_parameters"] = given.get("rope_parameters", {}) | {"rope_type": "default", "rope_theta": 1e7}
    made = Qwen4MoeTextConfig(**{k: v for k, v in given.items() if k != "model_type"})
    made._attn_implementation = "eager"
    want = dict(hidden_size=2048, num_attention_heads=16, num_key_value_heads=2, head_dim=256, indexer_n_heads=4,
                indexer_kv_heads=1, indexer_head_dim=128, indexer_compress_ratio=4, indexer_budget=2048, attention_bias=False)
    for name, value in want.items():
        assert getattr(made, name) == value, (name, getattr(made, name))
    assert made.rope_parameters["partial_rotary_factor"] == 0.25
    return made


def layer(c, dtype):
    block = m.Qwen4MoeTextAttention(c, 0).to(dtype).eval()
    parts = [block.q_proj, block.k_proj, block.v_proj, block.o_proj, block.q_norm, block.k_norm, block.indexer.index_qk_proj,
             block.indexer.q_layernorm, block.indexer.k_layernorm]
    for seed, part in enumerate(parts, 1):
        (name, weight), = part.named_parameters()
        assert name == "weight"
        weight.data = noise(weight.numel(), seed).view_as(weight).to(dtype)
    return block


class Cache:
    """The cache of one layer that has read `past` tokens. The attention asks for no more than this."""
    def __init__(self, keys, values, index, past, dtype):
        assert past % 4 == 0, "a span starts with a group"
        self.layer = DynamicCompressedLayer()
        of = lambda x: x[:past * 512].view(past, 2, 256).transpose(0, 1)[None].to(dtype).contiguous()
        self.layer.update(of(keys), of(values))
        compressed = torch.zeros(1, past // 4, 128, dtype=dtype)
        compressed[0, index[0]] = index[1].to(dtype)
        self.layer.compressed_states["indexer"] = compressed
        self.layer.compression_tails["indexer"] = torch.zeros(1, 4, 256, dtype=dtype)

    def update(self, keys, values, _, **__):
        return self.layer.update(keys, values)

    def get_compression_tail(self, _):
        return self.layer.compression_tails["indexer"]

    def update_compressed_states(self, states, _, mask, length, **more):
        return self.layer.update_compressed_states(states, mask, length, **more)


def run(c, dtype, past, n, arrays):
    block, rope = layer(c, dtype), m.Qwen4MoeTextRotaryEmbedding(c)
    seen = {}
    select = m.select_compression_indices

    def watched(scores, *args, **kwargs):
        seen["scores"], seen["picks"] = scores, select(scores, *args, **kwargs)
        return seen["picks"]
    x = noise(n * HIDDEN, ROWS).view(1, n, HIDDEN)
    # The tables are those of a BF16 model in both.
    tables = [t.to(dtype) for t in rope(x, torch.arange(past, past + n).view(1, 1, -1).expand(3, 1, -1))]
    m.select_compression_indices = watched
    try:
        out, _ = block(x.to(dtype), tables, attention_mask=torch.arange(past + n + 1)[None],
                       cache=Cache(*arrays, past, dtype))
    finally:
        m.select_compression_indices = select
    return out[0], seen["picks"][0], seen["scores"][0]


def off(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm(dim=-1) / b.norm(dim=-1)).max().item()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--spans", default=SPANS)
    args = parser.parse_args()
    spans = [tuple(map(int, span.split(":"))) for span in args.spans.split(",")]
    longest = max(past for past, _ in spans)
    c = config()
    kv = [noise(longest * 512, KEYS), noise(longest * 512, VALUES)]
    saved = {}
    for past, n in spans:
        started = time.time()
        arrays = [*kv, index(past // 4)]
        out, picks, scores = run(c, torch.bfloat16, past, n, arrays)
        wide, wide_picks, _ = run(c, torch.float32, past, n, arrays)
        groups = [(past + i + 1) // 4 for i in range(n)]
        # The groups that a query does not see hold the scores of nobody.
        scores = scores.masked_fill(torch.arange(scores.shape[1]) >= torch.tensor(groups)[:, None], 0)
        picks, wide_picks = (p.to(torch.int32).sort(dim=-1)[0] for p in (picks, wide_picks))
        cut = scores.topk(513, dim=-1)[0]
        far = (picks >= 262_144).sum(dim=-1).float().mean().item()
        alike = (picks == wide_picks).all(dim=-1)
        print(f"SPAN {past}:{n} {time.time() - started:.0f} s; picks past token 262,144: {far:.0f} of 2048 a query; "
              f"the last group taken leads the first left out by {((cut[:, 511] - cut[:, 512]) / cut[:, 0]).min():.2e} "
              f"of the best at least; in FP32 {n - alike.sum()} of {n} pick otherwise, rel_l2 of the others {off(wide[alike], out[alike]):.5f}")
        name = str(past)
        saved |= {f"{name}.at": arrays[2][0].to(torch.int32), f"{name}.index": arrays[2][1].contiguous(),
                  f"{name}.out": out.to(torch.bfloat16).contiguous(), f"{name}.wide": wide.to(torch.bfloat16).contiguous(),
                  f"{name}.picks": picks.contiguous(), f"{name}.scores": scores.float().contiguous()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(saved, args.out, {"torch": torch.__version__, "transformers": transformers.__version__, "spans": args.spans})
    print(f"wrote {args.out}, torch {torch.__version__}, transformers {transformers.__version__}")


if __name__ == "__main__":
    sys.exit(main())
