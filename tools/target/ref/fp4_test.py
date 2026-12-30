"""CPU checks of the 4-bit formats and of their measurement.

  python fp4_test.py [Codec]

Codec needs numpy and torch, Measurement what the one of fp8_test.py needs.
"""
import hashlib
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

import fp4_codec as codec
import fp8_codec as fp8
import fp8_test
from fp8_test import b, u16

ZERO, MINUS = 0, 0x8000
# Groups where the order of the sum decides the best scale, found among 15 million random ones: another
# scale comes from all sixteen in sequence (the first), from pairs of pairs (the next two), and from
# the eights backwards (the last two).
ORDER = [
    [0xBF29, 0x3F3D, 0xBF7B, 0x3E04, 0x3F82, 0x3F2F, 0xBD97, 0x3F12, 0x400A, 0x3E91, 0x3E30, 0x3EAA, 0x3F18, 0xBB57, 0x3F51, 0xBFC6],
    [0xBF8E, 0xBFAF, 0xB9BC, 0x3FB0, 0xBFDD, 0x3F96, 0x3FD6, 0xBEA8, 0x3F7F, 0xBF8C, 0xBF19, 0xBEBA, 0x3FC0, 0xBF8B, 0xBE99, 0xBE8E],
    [0x3F8F, 0x3E56, 0x3E06, 0xBFCC, 0x3FF0, 0x3FBA, 0x3BA3, 0x3F75, 0xBF77, 0x3ECA, 0x3FEA, 0xBFEC, 0xBF05, 0xBFA1, 0x3FD8, 0x3F5B],
    [0x3F0F, 0xBE80, 0x3EB7, 0x39D1, 0x3F2F, 0x3F01, 0xBF8C, 0xBE5C, 0x3EE4, 0xC00A, 0x4027, 0xBFF8, 0x3F2F, 0x3FAD, 0xBF17, 0xBF68],
]


def rust_blocks():
    """`whole_blocks` of `kv_format::tests`, the cases of FP8."""
    every = np.arange(0x10000, dtype=np.uint16)
    parts = np.append(every, np.zeros(-len(every) % 255, np.uint16)).reshape(-1, 255)
    out = []
    for exponent in [*range(0, 255, 8), 1, 2, 7, 9, 254]:
        for mantissa in (0x2A, 0x60):
            top = exponent << 7 | mantissa
            rows = np.minimum(parts & 0x7FFF, top) | (parts & 0x8000)
            # The zeros that fill the last block are not brought down to the top.
            out.append(np.append(rows, np.full((len(rows), 1), top), 1).astype(np.uint16))
    out.append(every.reshape(-1, 256))
    alone = np.array([*range(0, 0x8000, 3), *range(0x7F70, 0x7F84)], np.uint16)
    rows = np.where(alone & 1, 0x8000, 0).astype(np.uint16)[:, None].repeat(256, 1)
    at = np.arange(len(alone))
    rows[at, alone % 256] = alone
    turned = (alone << 5 | alone >> 11).astype(np.uint16)
    rows[at, turned % 256] = alone | 0x8000
    out.append(rows)
    good = (0x3F80 + np.arange(256)).astype(np.uint16)[None].repeat(256, 0)
    good[np.arange(256), np.arange(256)] = np.resize(np.array([0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x7F81], np.uint16), 256)
    out.append(good)
    return np.concatenate(out).reshape(-1)


def rust_groups():
    """`groups` of `kv_format::tests`, what a group of 16 decides."""
    # By sixteenths of a scale: the magnitudes, the middles between them, and values near zero.
    sizes = np.array([96, 80, 64, 56, 48, 40, 32, 28, 24, 20, 16, 12, 8, 4, 2, 1])
    out = []
    for step in (0, 1, -1):
        for shift in range(127):
            block = []
            for group in range(16):
                scale = np.float32(codec.E4M3[(shift + group) % 127])
                x = codec.bf16(sizes.astype(np.float32) / np.float32(16) * scale)
                x[1:] = np.maximum(x[1:].astype(int) + step, 0)
                block.append(np.roll(x, group) | (np.arange(16) + group) % 2 << 15)
            out.append(np.concatenate(block))
    # One bad number, at every place, among good groups of other sizes.
    bad = [0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x7F81]
    for at in range(256):
        i = np.arange(256)
        block = 0x3C00 + (i // 16) * 0x80 + i % 16 * 7
        block[at] = bad[at % 5]
        out.append(block)
    # Neighbours of sizes as they come: up to 2^4 apart, around 1.
    x, noise = 1, []
    for _ in range(1024 * 256):
        x = (x * 6364136223846793005 + 1) % 2**64
        noise.append((0x3E00 + (x >> 40) % 0x280) | (x >> 60 & 1) << 15)
    out.append(np.array(noise))
    out.append(np.tile(np.array(ORDER), (4, 1)).reshape(-1))
    return np.concatenate([np.asarray(o, np.uint16) for o in out])


def digest(x):
    return hashlib.sha256(x.astype(x.dtype.newbyteorder("<")).tobytes()).hexdigest()


class Codec(unittest.TestCase):
    def test_torch_gives_the_answer_key(self):
        self.assertGreater(codec.self_check("cpu"), 65536 * 1000 + 30_000_000)

    def test_the_cases_of_the_runtime(self):
        """The hashes of `kv_format::tests::fp4_is_the_one_of_the_reference`."""
        blocks, groups = rust_blocks(), rust_groups()
        # Of `fp8_is_the_one_of_the_reference`: these are its cases.
        self.assertEqual(digest(blocks), "c687cf5c156d22e92b654ff38e2d0d4a811794f8aa4c9e51d8487661e1442bb5")
        x = np.concatenate([blocks, groups])
        got = [digest(x)]
        for way in ("fp4", "fp4b"):
            data, scale = codec.encode(x, way)
            got += [digest(data), digest(scale), digest(codec.decode(data, scale))]
        self.assertEqual(got, HASHES)

    def check(self, x, codes, scale, back, way="fp4"):
        """The first values of a group, the rest zeros."""
        x = np.append(x, np.zeros(-len(x) % 16, np.uint16))
        data, scales = codec.encode(x, way)
        self.assertEqual(codec.unpack(data).tolist(), codes + [0] * (len(x) - len(codes)))
        self.assertEqual([hex(v) for v in scales], [hex(v) for v in scale])
        read = codec.decode(data, scales)
        self.assertEqual([hex(v) for v in read[:len(back)]], [hex(v) for v in back])

    def test_edges(self):
        # Every tie goes to the even code. The scale is 1 (0x38).
        self.check(b(6, 5, 3.5, 2.5, 1.75, 1.25, 0.75, 0.25, -0.25, -0.75), [7, 6, 6, 4, 4, 2, 2, 0, 8, 8 + 2], [0x38],
                   b(6, 4, 4, 2, 2, 1, 1, 0, -0.0, -1))
        # Two in a byte, the first one low.
        self.assertEqual(codec.encode(b(6, 1, *[0] * 14))[0][0], 0x27)
        # Zeros keep their sign and have the scale 0.
        self.check(u16(ZERO, MINUS), [0, 8], [0], [ZERO, MINUS])
        # A small top has the smallest scale and is kept: 6 * 2^-10 / 6 is a tie that goes to 0.
        self.check(b(6 * 2.0**-10, -(2.0**-10), 2.0**-11), [5, 9, 0], [1], b(6 * 2.0**-10, -(2.0**-10), 0))
        # Below a quarter of the smallest scale, also the subnormal numbers, only the sign is left.
        self.check(u16(0x0001, 0x8001, 0x007F), [0, 8, 0], [1], [ZERO, MINUS, ZERO])
        # Above 2,688 it is cut there, also the largest finite number.
        self.check([*b(2688, -2800), 0x7F7F], [7, 15, 7], [0x7E], b(2688, -2688, 2688))
        # The scale was rounded down: 6.4 of it, cut to 6.
        self.check(b(6.375), [7], [0x38], b(6))

    def test_a_bad_number_spoils_its_group_only(self):
        for bad in (0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x7F81):
            for way in codec.WAYS:
                x = np.tile(b(6, -3), 24)
                x[21] = bad
                data, scale = codec.encode(x, way)
                self.assertEqual((scale == codec.BAD).tolist(), [False, True, False])
                self.assertFalse(data[8:16].any())
                read = codec.decode(data, scale)
                self.assertTrue((read[16:32] == codec.NAN).all())
                self.assertTrue((np.delete(read, slice(16, 32)) == np.tile(b(6, -3), 16)).all())
                # Whatever the codes say.
                self.assertTrue((codec.decode(data ^ 0xA5, scale)[16:32] == codec.NAN).all())

    def test_vllms_rule_is_the_same_above_the_smallest_scale(self):
        for x, names in codec.cases():
            if "fp4-16" not in names:
                continue
            x = x.reshape(-1, 16)
            top = (x & 0x7FFF).max(-1)
            x = x[((codec.f32(top) > 6 * 2.0**-10) | (top == 0)) & (top < codec.INF)]
            if not len(x):
                continue
            codes, scale = fp8.encode4(x)
            data, scales = codec.encode(x)
            self.assertTrue((codec.pack(codes) == data).all() and (scale == scales).all())
            self.assertTrue((fp8.decode4(codes, scale) == codec.decode(data, scales)).all())

    def test_the_division_may_be_a_comparison(self):
        """|x| against middle * scale, which is exact, gives the codes. A reciprocal does not."""
        middle = (codec.E2M1[1:] + codec.E2M1[:-1]) / 2
        odd = np.arange(7) % 2 == 1
        other = 0
        for scale in range(1, 0x7F):
            s = codec.E4M3[scale]
            x = np.arange(0, codec.bf16(np.float32([8 * s]))[0], dtype=np.uint16)
            size = codec.f32(x).astype(np.float64)[:, None]
            past = np.where(odd, size >= middle * s, size > middle * s).sum(-1)
            self.assertTrue((past == codec.nearest(codec.f32(x) / np.float32(s), codec.E2M1)).all())
            other += int((past != codec.nearest(codec.f32(x) * (np.float32(1) / np.float32(s)), codec.E2M1)).sum())
        self.assertGreater(other, 10)

    def test_best_is_the_best_of_the_four(self):
        """Against sums that round nothing, up to what the rounding of F32 can change."""
        rng = np.random.default_rng(4)
        x = codec.bf16((rng.standard_normal((20_000, 16)) * 2.0 ** rng.integers(-6, 7, (20_000, 1))).astype(np.float32))
        size = np.abs(codec.f32(x)).astype(np.float64)
        first = codec.encode(x)[1][:, 0].astype(int)

        def error(scale):
            s = codec.E4M3[scale][:, None]
            return ((size - codec.E2M1[codec.nearest(size / s, codec.E2M1)] * s) ** 2).sum(-1)
        chosen = codec.encode(x, "fp4b")[1][:, 0].astype(int)
        steps = first - chosen
        self.assertTrue(((steps >= 0) & (steps <= 3)).all())
        self.assertEqual(sorted(set(steps.tolist())), [0, 1, 2, 3])
        least = np.min([error(np.maximum(first - i, 1)) for i in range(4)], 0)
        self.assertTrue((error(chosen) <= least * (1 + 1e-5)).all())

    def test_a_tie_keeps_the_larger_scale(self):
        # 6 and zeros: no error under the first scale, and none under one of three quarters of it.
        self.check(b(3), [7], [0x30], b(3), "fp4b")
        # Errors that overflow are all infinite.
        self.assertEqual(codec.encode(u16(*[0x7F7F] * 16), "fp4b")[1], [0x7E])
        # The smallest scale has none below it.
        self.assertEqual(codec.encode(u16(*[1] * 16), "fp4b")[1], [1])

    def test_the_order_of_the_sum_can_be_seen(self):
        """So the hashes above hold a kernel to it."""
        x, real = u16(*ORDER), codec.scales
        want = codec.encode(x, "fp4b")[1][:, 0]

        def sum_of_pairs(e):
            while e.shape[-1] > 1:
                e = e[..., ::2] + e[..., 1::2]
            return e

        def differs(name, value):
            with patch.object(codec, name, value):
                return (codec.encode(x, "fp4b")[1][:, 0] != want).tolist()

        def added(add):
            def error(size, scale):
                d = size - codec.E2M1_F32[codec.nearest(size / scale, codec.E2M1)] * scale
                return add(d * d)
            return error
        self.assertEqual(differs("error", added(lambda e: np.add.accumulate(e, -1)[..., -1:]))[0], True)
        self.assertEqual(differs("error", added(sum_of_pairs))[1:3], [True, True])
        self.assertEqual(differs("scales", lambda blocks, *rest: real(blocks[..., ::-1], *rest))[2:], [True, True])

    def test_self_check_sees_one_wrong_code(self):
        real = codec.squeeze

        def wrong(x, name):
            data, scale, back = real(x, name)
            return (data ^ (data == 0x35), scale, back)
        with patch.object(codec, "squeeze", wrong), self.assertRaises(AssertionError):
            codec.self_check("cpu")

    def test_sizes(self):
        self.assertEqual([codec.extra_bytes(n, 1024) for n in ("fp8-256", "fp4-16", "fp4b-16", "fp4-32", "nvfp4-16")],
                         [(1024, 8), (512, 64), (512, 64), (512, 32), (512, 64)])


class Measurement(fp8_test.Measurement):
    """The tests of the hook there with the formats here, and what else fp4_kv.py changes."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import fp4_kv

        assert cls.kv.schemes is fp4_kv.schemes and cls.kv.NAME == "fp4_kv"

    def test_whole_measurement(self):
        import fp8_table

        records, logits, problems, limit = self.run_all()
        self.assertEqual(problems, [])
        names = ["alt", "fp8-256", "fp4-16", "fp4b-16", "fp4w-16", "fp4-32", "fp4b-32"]
        # Two prompts, two layers, two steps, two measurements.
        self.assertEqual(len(records), 2 * 2 * 2 * 2 * len(names))
        self.assertEqual(len(logits), 2 * len(names))

        def error(scheme, what="out"):
            return next(r[what][0] for r in records if (r["scheme"], r["mode"], r["layer"], r["tokens"], r["step"])
                        == (scheme, "block", 3, 331, "prefill"))
        self.assertLess(error("fp8-256"), error("fp4b-16"))
        for what in ("keys", "values"):
            self.assertLess(error("fp4b-16", what), error("fp4-16", what))
            self.assertLess(error("fp4w-16", what), error("fp4b-16", what))
            self.assertLess(error("fp4-16", what), error("fp4-32", what))
        poor = {r["scheme"] for r in records if "poor_scales" in r}
        self.assertEqual(poor, set(names[2:]))
        report = {"limit": limit, "memory_tokens": 750_000, "memory": self.kv.memory(self.engine.config),
                  "attention": records, "logits": logits, "problems": []}
        text = fp8_table.render(report)
        for name in names:
            self.assertIn(name, text)

    def test_memory(self):
        real = types.SimpleNamespace(layer_types=["indexed_attention"] * 10 + ["linear_attention"] * 30, head_dim=256,
                                     num_key_value_heads=2, indexer_kv_heads=1, indexer_head_dim=128, indexer_compress_ratio=4)
        got = self.kv.memory(real)
        self.assertEqual({k: round(v["scales_mib"]) for k, v in got.items()},
                         {"bf16": 0, "fp8-256": 57, "fp4-16": 458, "fp4b-16": 458, "fp4w-16": 458, "fp4-32": 229, "fp4b-32": 229})
        # 640 bytes a token and layer.
        self.assertAlmostEqual(got["fp4-16"]["total_mib"], 640 * 10 * 750_000 / 2**20)


# The cases, then for `fp4` and for `fp4b` the bytes, the scales and what a read gives.
HASHES = [
    "25e2ec94a4cdff4713c29ebe60691b9806a0b6609678b2e84a65d5e18e6e6495",
    "30cf4584eea3eecf05d120293ced68d79a941805f9d80030537114763b86694f",
    "d53632c3bfb55f263fdad6e84295a1572b73f046434d8ad064109891bcc44399",
    "f20e3b57473daf9dd5514a9f4ad3b43f29393190015e3a595e40971107446bad",
    "3a415c27b06152a77c5f92cf1b9d5e7e77b5456998524269c9a8224e5138292f",
    "644d92b256b19d664e05f3e383976764d64de4434382c6d1f7f085a662a1c009",
    "0f9ea52b5e83ddfcc921f8ce83f815044232dbc3902b4b5f1a76116168350610",
]


if __name__ == "__main__":
    unittest.main()
