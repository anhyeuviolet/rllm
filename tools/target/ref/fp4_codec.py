"""Keys and values in 4 bits with one scale per group: the bytes a cache holds and what a read gives.

The functions on BF16 bit patterns (numpy, no torch) are the answer key of the formats `fp4` and
`fp4b` of kv_format.rs and of their kernels. `squeeze` is the same in torch, for the device;
`self_check` holds one to the other. The formats of fp8_codec.py are passed on to it, so that
fp4_kv.py measures them beside these.

A group is 16 neighbours of the last axis (32 only to measure), so it never spans two heads or two
tokens. A value is E2M1: a sign and one of the magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6, which are the
codes 0 to 7. A scale is one E4M3 byte.

  top    the largest BF16 magnitude of the group, as an integer: bits & 0x7FFF
  first  E4M3(top / 6), at most 448; at least 2^-9, the smallest E4M3, unless top is 0
  scale  first (way `max`), or the best of a few (way `best`, below); 0 if top is 0
  code   E2M1(|x| / scale), at most 6, and 8 more if the sign bit of x is set
  read   value(code) * scale

  bytes  value 2i in the low four bits of byte i, value 2i + 1 in the high four. The scales lie in an
         array of their own, one byte a group, in the order of the groups.

E4M3(.) and E2M1(.) round to nearest, ties to the even code, subnormals included. Both divisions are
single F32 operations, rounded to nearest, ties to even, with subnormals kept. `scale` is the rounded
one in both places.
- The code is the same as with a division that rounds nothing: |x| has 8 significant bits and a scale
  4, so a quotient that is not on the middle between two magnitudes is far from it. A kernel may
  compare |x| with middle * scale, which is exact. A product with 1 / scale is not the same: it
  leaves the middle, and a tie goes the wrong way.
- The read needs no rounding at all: 2 by 4 significant bits, from 2^-10 to 2688, are BF16.

  |x| / scale above 6   happens when the scale was rounded down or chosen smaller: read as 6 * scale
  top above 2688        the scale is 448 and larger values read as 2688. The largest key or value in
                        the caches of the reference of 2026-12-15 is 87.5
  top at most 6 * 2^-10 E4M3(top / 6) is 0 and would lose the whole group, hence the smallest scale.
                        `nvfp4-16` of fp8_codec.py, which stands for vLLM, has no such floor and is
                        the same everywhere else, but for the codes of a broken group
  -0, and x < 0 that rounds to 0   code 8, read as -0
  only zeros            scale 0. The signs are kept
  NaN or Inf in a group the scale is 0x7F, NaN, and every code 0. The group reads as NaN (0x7FC0),
                        whatever its codes. The other groups of the block do not notice: E2M1 has no
                        NaN, so the scale is the only place for it
  scale bytes above 0x7F are never written, and what they read as is not defined

The way `best`: the scales with the codes first, first - 1, ... first - 3, none below 1, are tried in
this order, and one takes the place of an earlier one only if its error is less. So the larger scale
wins a tie, also between errors that overflow to infinity. The error of a scale, all in F32:

  d      |x| - value(code) * scale, one subtraction
  error  the sum of d * d, each product rounded, then added: the eight neighbours 8i to 8i + 7 one
         after the other, then the sums of the eights in pairs of neighbours until one is left

No step may be fused into a multiply-add but `d`, whose product is exact. A kernel may use a product
with 1 / scale here: at a tie both magnitudes give the same d * d. Three steps down are enough: on
the 4,680 heads of keys and of values in the caches of the reference seven give the same rel_l2 to
four decimals.

The way `wide` also tries five scales above `first`, largest first, so that the top may be stored as
4 and not as 6. It is measured, and no format is built with it.
"""
import numpy as np

import fp8_codec as fp8
from fp8_codec import E2M1, E2M1_MAX, E4M3, E4M3_MAX, INF, NAN, bf16, f32, nearest, tops

BAD = 0x7F  # the scale of a group with NaN or infinity
WAYS = {"fp4": (0, 0), "fp4b": (0, 3), "fp4w": (5, 3)}  # scales tried above and below `first`
E4M3_F32 = np.append(E4M3, np.nan).astype(np.float32)
E2M1_F32 = np.concatenate([E2M1, -E2M1]).astype(np.float32)


# --- the answer key ------------------------------------------------------------------------


def pack(codes):
    """Codes of 4 bits, one a byte, two in a byte."""
    return (codes[..., ::2] | codes[..., 1::2] << 4).astype(np.uint8)


def unpack(data):
    return np.stack([data & 15, data >> 4], -1).reshape(*data.shape[:-1], -1)


@np.errstate(all="ignore")
def error(size, scale):
    """The error of the magnitudes [..., block] in F32 under F32 scales [..., 1]."""
    d = size - E2M1_F32[nearest(size / scale, E2M1)] * scale
    eights = (d * d).reshape(*d.shape[:-1], -1, 8)
    total = eights[..., 0]
    for i in range(1, 8):
        total = total + eights[..., i]
    while total.shape[-1] > 1:
        total = total[..., ::2] + total[..., 1::2]
    assert total.dtype == np.float32
    return total


@np.errstate(all="ignore")
def scales(blocks, top, above, below):
    """The scale byte of every group, with one axis kept."""
    first = np.maximum(nearest(f32(top) / np.float32(E2M1_MAX), E4M3), 1).astype(np.int64)
    best, least = first, None
    if above or below:
        for step in range(above, -below - 1, -1):
            code = np.clip(first + step, 1, 0x7E)
            now = error(f32(blocks & 0x7FFF), E4M3_F32[code])
            better = np.ones_like(now, bool) if least is None else now < least
            best = np.where(better, code, best)
            least = now if least is None else np.where(better, now, least)
    return np.where(top == 0, 0, np.where(top >= INF, BAD, best)).astype(np.uint8)


@np.errstate(all="ignore")
def encode(x, way="fp4", block=16):
    """BF16 bits [..., n] to bytes [..., n / 2] and scale bytes [..., n / block]."""
    blocks, top = tops(x, block)
    scale = scales(blocks, top, *WAYS[way])
    empty = (scale == 0) | (scale == BAD)
    size = nearest(f32(blocks) / np.where(empty, np.float32(1), E4M3_F32[scale & 0x7F]), E2M1)
    codes = np.where(empty, 0, size) | np.where(scale == BAD, 0, blocks >> 12 & 8)
    return pack(codes.astype(np.uint8).reshape(x.shape)), scale[..., 0]


@np.errstate(all="ignore")
def decode(data, scale):
    """Bytes [..., n / 2] and scale bytes [..., n / block] to the BF16 bits that a read gives."""
    codes = unpack(data)
    values = E2M1_F32[codes.reshape(*scale.shape, -1)] * E4M3_F32[scale][..., None]
    read = bf16(values)
    assert ((f32(read) == values) | np.isnan(values)).all()
    return read.reshape(codes.shape)


# --- by name: "fp4-<block>" for the way `max`, "fp4b-" for `best`, "fp4w-" for `wide` -------------


def parts(name):
    kind, block = name.split("-")
    return (kind, int(block)) if kind in WAYS else (None, None)


def stored(x, name):
    """What a cache of this kind holds for these BF16 bits: codes and scales."""
    way, block = parts(name)
    return encode(x, way, block) if way else fp8.stored(x, name)


def read(x, name):
    """What a read of it gives, as BF16 bits."""
    return decode(*stored(x, name)) if parts(name)[0] else fp8.read(x, name)


def extra_bytes(name, values):
    """Bytes for `values` numbers: the codes, and the scales beside them."""
    way, block = parts(name)
    return (values // 2, values // block) if way else fp8.extra_bytes(name, values)


# --- the same in torch ---------------------------------------------------------------------


def squeeze(x, name):
    """Bytes, scales and what a read gives, for a BF16 tensor. The scales keep their axis."""
    import torch

    way, block = parts(name)
    if not way:
        return fp8.squeeze(x, name)
    assert x.dtype == torch.bfloat16
    blocks = x.unflatten(-1, (-1, block))
    size = blocks.abs().float()
    top = size.amax(-1, keepdim=True)
    bad = ~torch.isfinite(top)
    table = torch.tensor(E2M1, dtype=torch.float32, device=x.device)
    middle = (table[1:] + table[:-1]) / 2
    values = torch.tensor(E4M3_F32, device=x.device)

    def codes_under(scale):
        q = size / scale
        codes = torch.bucketize(q, middle)
        return codes + ((codes % 2 == 1) & (q == torch.cat([middle, table[:1] - 1])[codes]))

    # On CUDA torch divides by a plain number as a product with its reciprocal.
    first = top / torch.tensor(E2M1_MAX, dtype=torch.float32, device=x.device)
    first = first.masked_fill(bad, 0).clamp_max(E4M3_MAX).to(torch.float8_e4m3fn)
    first = first.view(torch.uint8).long().clamp_min(1)
    best, (above, below) = first, WAYS[way]
    if above or below:
        least = None
        for step in range(above, -below - 1, -1):
            code = (first + step).clamp(1, 0x7E)
            scale = values[code]
            d = size - table[codes_under(scale)] * scale
            eights = (d * d).unflatten(-1, (-1, 8))
            now = eights[..., 0]
            for i in range(1, 8):
                now = now + eights[..., i]
            while now.shape[-1] > 1:
                now = now[..., ::2] + now[..., 1::2]
            better = torch.ones_like(now, dtype=torch.bool) if least is None else now < least
            best = torch.where(better, code, best)
            least = now if least is None else torch.where(better, now, least)
    scale = best.masked_fill(top == 0, 0).masked_fill(bad, BAD)
    minus = torch.signbit(blocks)
    codes = codes_under(values[best]).masked_fill(top == 0, 0)
    back = torch.where(minus, -table[codes], table[codes]) * values[scale]
    back = back.to(torch.bfloat16).masked_fill(bad, float("nan"))
    codes = (codes + 8 * minus).masked_fill(bad, 0).to(torch.uint8).flatten(-2)
    return codes[..., ::2] | codes[..., 1::2] << 4, scale.to(torch.uint8), back.flatten(-2)


NAMES = ["fp4-16", "fp4b-16", "fp4w-16", "fp4-32", "fp4b-32"]


def cases():
    """Inputs as (BF16 bits, names): every scale, every value under many scales, real shapes."""
    every = np.arange(0x10000, dtype=np.uint16)
    # Each magnitude as the top of its group: all scales there are.
    yield np.stack([every] + [every & 0x8000] * 31, -1), NAMES
    # All 65,536 values below tops of every scale, values above the top brought down to it. Tops
    # outside of 2^-14 to 2^14 all have the smallest or the largest scale, so a few of them do.
    exponents = [0, 1, 2, 60, 100, *range(113, 142), 200, 254]
    tops_ = np.array([e << 7 | m for e in exponents for m in (1, 0x2A, 0x40, 0x5B, 0x7F)], np.uint16)
    fifteens = np.append(every, np.zeros(-len(every) % 15, np.uint16)).reshape(-1, 15)
    for part in np.array_split(tops_, 20):
        rows = np.empty((len(part), *fifteens.shape[:1], 16), np.uint16)
        rows[..., 1:] = np.minimum(fifteens & 0x7FFF, part[:, None, None]) | (fifteens & 0x8000)
        rows[..., 0] = part[:, None]
        yield rows, ["fp4-16", "fp4b-16", "fp4w-16"]
    rng = np.random.default_rng(20261225)
    shape = (2, 300, 256)
    for spread in (0.0, 1.0, 6.0, 40.0):
        x = rng.standard_normal(shape) * 2.0 ** (spread * rng.standard_normal((2, 300, 1)))
        x = bf16(x.astype(np.float32))
        x[rng.random(shape) < 0.05] = 0x8000
        x[0, :4] = np.array([0, 0x8000, 1, 0x8001], np.uint16)[:, None]
        yield x, NAMES
    x = x.copy()
    x[0, ::3, 5], x[1, ::5, 200], x[1, 1::5, 77] = 0x7F80, 0xFF80, NAN
    yield x, NAMES


def self_check(device):
    """Compares `squeeze` on this device with the answer key, bit for bit, for these formats and those
    of fp8_codec.py. Returns the values seen."""
    import torch

    count = fp8.self_check(device)
    for x, names in cases():
        on = torch.from_numpy(x.view(np.int16).copy()).to(device).view(torch.bfloat16)
        for name in names:
            data, scale = stored(x, name)
            want = {"bytes": data, "scale": scale, "read": decode(data, scale)}
            data, scale, back = squeeze(on, name)
            got = {"bytes": data, "scale": scale[..., 0], "read": back.contiguous().view(torch.int16)}
            for what, value in got.items():
                value = value.cpu().numpy()
                value = value.view(want[what].dtype)
                wrong = value != want[what]
                if wrong.any():
                    at = tuple(int(i[0]) for i in wrong.nonzero())
                    raise AssertionError(f"{name} {what} on {device}: {int(wrong.sum())} differ, first at {at}: "
                                         f"{int(value[at]):#x}, not {int(want[what][at]):#x}")
            count += x.size
    return count
