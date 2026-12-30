"""CPU checks of the FP8 key and value measurement.

  python fp8_test.py [Codec]

Codec needs numpy and torch. Measurement also needs the files of Transformers 5.27.1 that the
hook depends on, cache_utils.py and models/qwen4_moe/, in the folder $RLLM_HF_COPY. Only those files are real there. The rest of
the library is replaced by stand-ins, and the model is tiny and random, so this tests the hook
and the bookkeeping and says nothing about the size of the errors.
"""
import contextlib
import importlib.abc
import importlib.machinery
import io
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import fp8_codec as codec


def u16(*values):
    return np.array(values, np.uint16)


def b(*values):
    return codec.bf16(np.array(values, np.float32))


class Codec(unittest.TestCase):
    def test_torch_gives_the_answer_key(self):
        self.assertGreater(codec.self_check("cpu"), 65536 * 1000)

    def test_rounding_against_torch(self):
        """Every upper half of an F32 with lower halves around the ties, for BF16 and E4M3."""
        low = np.array([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF], np.uint32)
        x = ((np.arange(0x10000, dtype=np.uint32)[:, None] << 16) | low).view(np.float32)
        with np.errstate(all="ignore"):
            mine, theirs = codec.bf16(x), torch.from_numpy(x).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
            number = ~np.isnan(x)
            self.assertTrue((mine[number] == theirs[number]).all())
            self.assertTrue((mine[~number] == codec.NAN).all())
            small = number & (np.abs(x) <= codec.E4M3_MAX)
            code = codec.nearest(x[small], codec.E4M3) | (np.signbit(x[small]) * 0x80).astype(np.uint8)
        theirs = torch.from_numpy(x[small]).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        self.assertTrue((code == theirs).all())

    def test_code_values(self):
        codes = torch.arange(256, dtype=torch.uint8)
        theirs = codes.view(torch.float8_e4m3fn).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        mine = codec.decode(codes.numpy(), np.full(1, codec.ONE, np.uint16))
        number = (codes.numpy() & 0x7F) != 0x7F
        self.assertTrue((mine[number] == theirs[number]).all())
        self.assertTrue((mine[~number] == codec.NAN).all())

    def check(self, x, block, codes, scale, back):
        got = codec.encode(x, block)
        self.assertEqual([hex(v) for v in got[0]], [hex(v) for v in codes])
        self.assertEqual([hex(v) for v in got[1]], [hex(v) for v in scale])
        self.assertEqual([hex(v) for v in codec.decode(*got)], [hex(v) for v in back])

    def test_edges(self):
        one, zero, minus = codec.ONE, 0, 0x8000
        # Zeros keep their sign under the scale 1.
        self.check(u16(zero, minus), 2, [0, 0x80], [one], [zero, minus])
        # Two blocks, two scales. 448 is stored as it is.
        self.check(b(448, -1.0, 224, 7), 2, [0x7E, 0xB8, 0x7E, 0x56], [one, 0x3F00], b(448, -1.0, 224, 7))
        # 449.47 after the scale was rounded down: cut to 448, so the top reads back smaller.
        top = codec.f32(u16(0x3F96))[0]
        scale = codec.f32(codec.encode(u16(0x3F96), 1)[1])[0]
        self.assertGreater(top / scale, 448.8)
        self.check(u16(0x3F96), 1, [0x7E], codec.bf16(np.array([scale])), b(448 * scale))
        # Far below the top: rounds to a zero with the sign of x.
        self.check(b(448, -(2.0**-10), 2.0**-10 * 1.25, -(2.0**-20)), 4, [0x7E, 0x80, 1, 0x80], [one],
                   [*b(448), minus, *b(2.0**-9), minus])
        # Scales stop at 2^-126: the smallest BF16 still comes back, the largest subnormal one step off.
        self.check(u16(0x0001, 0x8001), 2, [0x08 - 4, 0x84], [codec.SMALLEST], [1, 0x8001])
        self.check(u16(0x007F), 1, [0x38], [codec.SMALLEST], [0x0080])
        # The largest finite top overflows when read, the one below it does not.
        self.assertEqual([hex(v) for v in codec.read(u16(0x7F7F, 0xFF7F), "fp8-1")], ["0x7f80", "0xff80"])
        self.assertLess(codec.read(u16(0x7F7E), "fp8-1")[0], codec.INF)
        # One NaN or Inf spoils its block and no other.
        for bad in (0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x7F81):
            self.check(u16(one, bad, one, one), 2, [0x7F, 0x7F, 0x7E, 0x7E], [codec.NAN, codec.encode(u16(one), 1)[1][0]],
                       [codec.NAN, codec.NAN, *codec.read(u16(one, one), "fp8-2")])

    def test_top_is_always_448(self):
        tops = np.arange(0x0E00 + 0x80, codec.INF, dtype=np.uint16)  # above 448 * 2^-126
        tops = tops[codec.f32(tops) >= 448 * 2.0**-126]
        codes, scale = codec.encode(tops, 1)
        self.assertTrue((codes == 0x7E).all())
        self.assertGreater(len(tops), 27_000)
        ratio = codec.f32(tops) / codec.f32(scale)
        self.assertTrue((ratio.min() > 446) and (448 < ratio.max() < 449.75))

    def test_reciprocal_is_another_answer(self):
        """The inputs of self_check tell the division from a product with 1 / scale."""
        other = 0
        for x, names in codec.cases():
            for name in names:
                if name.startswith("fp8-") and name != "fp8-2":
                    codes, scale = codec.stored(x, name)
                    with np.errstate(all="ignore"):
                        q = codec.f32(x).reshape(*scale.shape, -1) * (np.float32(1) / codec.f32(scale)[..., None])
                    wrong = (codec.nearest(q, codec.E4M3).reshape(x.shape) != codes & 0x7F) & (codes & 0x7F != 0x7F)
                    other += int(wrong.sum())
        self.assertGreater(other, 100)

    def test_self_check_sees_one_wrong_code(self):
        real = codec.squeeze

        def wrong(x, name):
            codes, scale, back = real(x, name)
            return (codes ^ (codes == 0x35), scale, back)
        with patch.object(codec, "squeeze", wrong), self.assertRaises(AssertionError):
            codec.self_check("cpu")

    def test_four_bits(self):
        x = b(6, 3.4, -2.5, 5, 0.25, 0.26, -0.75, -0.1, *[0] * 8)
        codes, scale = codec.encode4(x)
        self.assertEqual(scale.tolist(), [0x38])
        self.assertEqual(codes.tolist()[:8], [7, 5, 8 + 4, 6, 0, 1, 8 + 2, 8])
        self.assertTrue((codec.decode4(codes, scale)[:8] == b(6, 3, -2, 4, 0, 0.5, -1, -0.0)).all())

    def test_sizes(self):
        self.assertEqual([codec.extra_bytes(n, 1024) for n in ("fp8-256", "fp8-128", "fp8-32", "nvfp4-16")],
                         [(1024, 8), (1024, 16), (1024, 64), (512, 64)])


# --- the parts of the library that are not copied --------------------------------------------


class Any(type):
    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return cls


class StandIn(metaclass=Any):
    """Works as a base class, in annotations, and as a decorator with or without arguments."""
    def __new__(cls, *args, **kwargs):
        if cls is not StandIn:
            return super().__new__(cls)
        return args[0] if len(args) == 1 and not kwargs and callable(args[0]) else (lambda f: f)

    def __class_getitem__(cls, _):
        return cls


def sdpa(module, query, key, value, mask, dropout=0.0, scaling=None, **_):
    key, value = (x.repeat_interleave(module.num_key_value_groups, 1) for x in (key, value))
    module.seen = key, value
    out = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def mask_from_topk(config, topk_indices, query_states, kv_length):
    mask = torch.zeros(*topk_indices.shape[:2], kv_length + 1, dtype=torch.bool)
    return mask.scatter_(-1, topk_indices.long() + 1, True)[:, None, :, 1:]


GIVEN = {
    "transformers.utils": {"is_hqq_available": lambda: False, "is_optimum_quanto_available": lambda: False,
                           "is_torch_greater_or_equal": lambda *_, **__: False},
    "transformers.integrations": {"use_kernelized_func": lambda _: lambda f: f},
    "transformers.modeling_layers": {"GradientCheckpointingLayer": torch.nn.Module},
    "transformers.modeling_utils": {"ALL_ATTENTION_FUNCTIONS": types.SimpleNamespace(get_interface=lambda *_: sdpa)},
    "transformers.masking_utils": {"build_attention_mask_from_topk": mask_from_topk},
    "transformers.activations": {"ACT2FN": {"silu": torch.nn.functional.silu, "sigmoid": torch.sigmoid}},
}
REAL = {"transformers.cache_utils": "cache_utils.py",
        "transformers.models.qwen4_moe.modeling_qwen4_moe": "models/qwen4_moe/modeling_qwen4_moe.py"}


class Library(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, copy):
        self.copy = copy

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] != "transformers":
            return None
        if name in REAL:
            return importlib.util.spec_from_file_location(name, self.copy / REAL[name])
        return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def exec_module(self, module):
        module.__dict__.update(GIVEN.get(module.__name__, {}))

        def missing(name, package=module.__name__):
            if f"{package}.{name}" in REAL:
                return importlib.import_module(f"{package}.{name}")
            if package == "transformers" and not name.startswith("__"):
                return getattr(importlib.import_module("transformers.cache_utils"), name)
            return StandIn
        module.__getattr__ = missing


def copied():
    return Path(os.environ["RLLM_HF_COPY"]) if "RLLM_HF_COPY" in os.environ else None


class TinyEngine:
    """Six layers, the 4th and 6th with attention, in BF16 on the CPU."""
    def __init__(self):
        from transformers.models.qwen4_moe import modeling_qwen4_moe as m

        types_ = ["linear_attention"] * 3 + ["indexed_attention", "linear_attention", "indexed_attention"]
        self.config = c = types.SimpleNamespace(
            hidden_size=64, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=256, hidden_act="silu",
            rms_norm_eps=1e-6, attention_bias=False, attention_dropout=0.0, linear_conv_kernel_dim=4, linear_key_head_dim=16,
            linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=32,
            shared_expert_intermediate_size=32, num_experts_per_tok=2, num_experts=4, norm_topk_prob=True, output_gate_type=None,
            hc_count=4, hc_lowrank=16, ple_layer_ids=[], indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
            indexer_budget=64, indexer_compress_ratio=4, layer_types=types_, max_position_embeddings=4096,
            number_of_conv_states=1, rope_parameters={"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.25},
            per_layer_config=[types.SimpleNamespace(number_of_conv_states=1)] * 6, _attn_implementation="sdpa",
            _experts_implementation="eager")
        c.get_text_config = lambda decoder: c
        nn = torch.nn
        self.model = nn.Module()
        self.model.config, self.model.model = c, nn.Module()
        text = self.model.model
        text.embed_tokens = nn.Embedding(500, c.hidden_size)
        text.layers = nn.ModuleList(m.Qwen4MoeTextDecoderLayer(c, i) for i in range(6))
        text.hyper_connection_mixer = m.Qwen4MoeTextGatedResidual(c, use_combine=False)
        self.model.lm_head = nn.Linear(c.hidden_size, 500, bias=False)
        torch.manual_seed(1)
        for name, p in self.model.named_parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.2)
        self.model.to(torch.bfloat16).eval()
        # After the conversion: the frequencies stay F32.
        text.rotary_emb = m.Qwen4MoeTextRotaryEmbedding(c)
        self.loads = []

    def load(self, i):
        self.loads.append(i)
        return self.model.model.layers[i]

    def unload(self, i):
        pass


@unittest.skipUnless(copied(), "no copy of Transformers 5.27.1: set RLLM_HF_COPY")
class Measurement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        finder = Library(copied())
        sys.meta_path.insert(0, finder)
        cls.addClassCleanup(sys.meta_path.remove, finder)
        import fp8_kv
        import reference

        cls.kv = fp8_kv
        dev = patch.object(reference, "DEV", "cpu")
        dev.start()
        cls.addClassCleanup(dev.stop)
        cls.enterClassContext(torch.inference_mode())
        torch.manual_seed(2)
        cls.engine = TinyEngine()
        cls.prompts = {"short": torch.randint(0, 500, (199,)).tolist(), "long": torch.randint(0, 500, (331,)).tolist()}

    def run_all(self, **change):
        problems = []
        limit = {"rel_l2": 0.02, "max_abs_over_max_ref": 0.026}
        with contextlib.redirect_stdout(io.StringIO()):
            records, logits = self.kv.measure_all(self.engine, self.prompts, limit, problems.append, chunk=64, **change)
        return records, logits, problems, limit

    def test_the_new_token_reads_its_own_squeezed_k_and_v(self):
        """What the attention function gets is the squeezed cache, also for the token just added."""
        kv, block = self.kv, self.engine.model.model.layers[3].self_attn
        hidden = torch.randn(1, 41, 64, dtype=torch.bfloat16)
        for name in kv.schemes(self.engine.config):
            plain = kv.cache_of(self.engine.config, lambda x: x)
            caches = plain, kv.cache_of(self.engine.config, kv.read(name)), kv.cache_of(self.engine.config, kv.read(name))
            cuts = [(0, 17), (17, 40), (40, 41)]
            for cache, spans in zip(caches, (cuts, cuts, [(0, 41)])):
                for start, end in spans:
                    rope = self.engine.model.model.rotary_emb(hidden, torch.arange(start, end).view(1, 1, -1).expand(3, 1, -1))
                    block(hidden[:, start:end], rope, attention_mask=torch.arange(end + 1)[None], cache=cache)
                    if cache is not plain:
                        for seen, held in zip(block.seen, (cache.layers[3].keys, cache.layers[3].values)):
                            self.assertTrue(torch.equal(seen, held.repeat_interleave(2, 1)))
            plain, pieces, whole = (c.layers[3] for c in caches)
            for kind in ("keys", "values"):
                self.assertTrue(torch.equal(getattr(pieces, kind), kv.read(name)(getattr(plain, kind))), name)
                self.assertFalse(torch.equal(getattr(pieces, kind), getattr(plain, kind)), name)
            # The index is not squeezed.
            self.assertTrue(torch.equal(pieces.compressed_states["indexer"], plain.compressed_states["indexer"]))
            self.assertEqual(whole.keys.shape, plain.keys.shape)

    def test_whole_measurement(self):
        import fp8_table
        from tolerance import measure

        records, logits, problems, limit = self.run_all()
        self.assertEqual(problems, [])
        names = ["alt", "fp8-256", "fp8-128", "fp8-32", "nvfp4-16"]
        # Two prompts, two layers, two steps, two measurements.
        self.assertEqual(len(records), 2 * 2 * 2 * 2 * len(names))
        self.assertEqual(len(logits), 2 * len(names))
        self.assertEqual({r["tokens"] for r in records}, {199, 331})
        self.assertTrue(all(r["groups"]["over_budget"] > 0 for r in records if r["step"] == "prefill"))

        def error(scheme, mode="block", layer=3):
            return next(r["out"][0] for r in records if (r["scheme"], r["mode"], r["layer"], r["tokens"], r["step"])
                        == (scheme, mode, layer, 331, "prefill"))
        self.assertGreater(error("nvfp4-16"), error("fp8-256"))
        self.assertEqual(error("fp8-256"), error("fp8-256", "chain"))
        self.assertNotEqual(error("fp8-256", layer=5), error("fp8-256", "chain", 5))
        x = torch.randn(1, 2, 9, 256, dtype=torch.bfloat16)
        self.assertLess(measure(self.kv.read("fp8-32")(x), x)[0], 0.04)
        report = {"limit": limit, "memory_tokens": 750_000, "memory": self.kv.memory(self.engine.config),
                  "attention": records, "logits": logits, "problems": ["nothing"]}
        text = fp8_table.render(report)
        for part in (*names, "BLOCK by layer, 199 tokens, decode", "CHAIN by layer, 331", "FAILED CHECKS"):
            self.assertIn(part, text)
        if os.environ.get("SHOW"):
            print(text)

    def test_a_hook_in_the_wrong_place_is_seen(self):
        """A cache that squeezes nothing, or after it was read, or touches the index, must not pass."""
        kv, real = self.kv, self.kv.cache_of

        def index(config, change):
            cache, probe = real(config, change), torch.ones(1, 256, dtype=torch.bfloat16)
            for layer in cache.layers:
                if hasattr(layer, "compressed_states") and change(probe) is not probe:
                    def update(states, *args, before=layer.update_compressed_states, **kwargs):
                        return before(states.flip(-1), *args, **kwargs)
                    layer.update_compressed_states = update
            return cache

        def none(config, change):
            return real(config, lambda x: x)

        def late(config, change):
            cache = real(config, lambda x: x)
            for layer in cache.layers:
                if hasattr(layer, "compressed_states"):
                    def update(*args, layer=layer, before=layer.update, **kwargs):
                        new, seen = args[0].shape[-2], before(*args, **kwargs)
                        for kind, x in zip(("keys", "values"), seen):
                            setattr(layer, kind, torch.cat([x[..., :-new, :], change(x[..., -new:, :])], -2))
                        return seen
                    layer.update = update
            return cache
        for wrong, messages in ((none, ("holds other keys", "were not squeezed")), (index, ("the index was touched",)),
                                (late, ("the attention read other",))):
            with patch.object(kv, "cache_of", wrong):
                problems = self.run_all()[2]
            for message in messages:
                self.assertTrue(any(message in p for p in problems), (wrong.__name__, message, problems[:3]))

    def test_memory(self):
        real = types.SimpleNamespace(layer_types=["indexed_attention"] * 10 + ["linear_attention"] * 30, head_dim=256,
                                     num_key_value_heads=2, indexer_kv_heads=1, indexer_head_dim=128, indexer_compress_ratio=4)
        got = self.kv.memory(real)
        self.assertEqual({k: round(v["scales_mib"]) for k, v in got.items()},
                         {"bf16": 0, "fp8-256": 57, "fp8-128": 114, "fp8-32": 458, "nvfp4-16": 458})
        self.assertEqual(round(got["fp8-256"]["total_mib"] - got["fp8-256"]["scales_mib"]), 7782)


if __name__ == "__main__":
    unittest.main()
