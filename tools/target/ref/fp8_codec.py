"""Keys and values in FP8 with one scale per block: the bytes a cache holds and what a read gives.

The functions on BF16 bit patterns (numpy, no torch) are the answer key of the kernels of rllm.
`squeeze` is the same in torch, for the device; `self_check` holds one to the other.

A block is `block` neighbours of the last axis, so it never spans two heads or two tokens.

  top    the largest BF16 magnitude of the block, as an integer: bits & 0x7FFF
  scale  1 if top is 0, else BF16(top / 448), at least 2^-126, the smallest normal BF16
  code   E4M3(clamp(x / scale, -448, 448))
  read   BF16(value(code) * scale)

Both divisions and the product are single F32 operations, rounded to nearest, ties to even,
with subnormals kept. `scale` is the rounded one in both places. BF16(.) and E4M3(.) round to
nearest, ties to even, subnormals included.

  x / scale above 448   happens when the scale was rounded down, by less than one part in 256
  small scale           without the floor, top below 448 * 2^-134 would give the scale 0
  -0, and x < 0 that rounds to 0   code 0x80, read as -0
  NaN or Inf in a block  the scale is NaN (0x7FC0) and every code 0x7F: the block reads as NaN
  top = 0x7F7F          the one finite top whose read overflows, to Inf; 0x7F7E still fits

The product is exact before its one rounding to BF16 (4 by 8 significant bits), except where it
is below the F32 normals. A product with 1 / scale is not the same as the division.

`nvfp4` is for comparison with vLLM, not to be built: blocks of 16, values in E2M1, an E4M3
scale E4M3(top / 6), and no further scale. Its rules for zeros and NaN are only chosen here.
"""
import numpy as np

ONE, SMALLEST, INF, NAN = 0x3F80, 0x0080, 0x7F80, 0x7FC0
E4M3_MAX, E2M1_MAX = 448.0, 6.0
# Magnitudes by code. 0x7F is NaN and not in the list.
E4M3 = np.array([m / 8 * 2.0**-6 for m in range(8)]
                + [(1 + m / 8) * 2.0**(e - 7) for e in range(1, 16) for m in range(8)][:-1])
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])


# --- the answer key ------------------------------------------------------------------------


def f32(bits):
    """BF16 bits to F32."""
    return (bits.astype(np.uint32) << 16).view(np.float32)


def bf16(x):
    """F32 to BF16 bits. Every NaN becomes 0x7FC0."""
    bits = x.view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return np.where(np.isnan(x), NAN, rounded).astype(np.uint16)


def nearest(x, table):
    """Index of the magnitude nearest to |x|, ties to the even index, above the last the last."""
    middle = (table[1:] + table[:-1]) / 2
    x = np.abs(x).astype(np.float64)
    at = np.searchsorted(middle, x)
    tie = x == np.append(middle, np.nan)[at]
    return (at + (tie & (at % 2 == 1))).astype(np.uint8)


def tops(x, block):
    """The blocks, and the largest magnitude of each with one axis kept."""
    blocks = x.reshape(*x.shape[:-1], -1, block)
    return blocks, (blocks & 0x7FFF).max(-1, keepdims=True)


@np.errstate(all="ignore")
def encode(x, block):
    """BF16 bits [..., n] to codes uint8 [..., n] and BF16 scales [..., n / block]."""
    blocks, top = tops(x, block)
    scale = np.maximum(bf16(f32(top) / np.float32(E4M3_MAX)), SMALLEST)
    scale = np.where(top == 0, ONE, np.where(top >= INF, NAN, scale)).astype(np.uint16)
    codes = nearest(f32(blocks) / f32(scale), E4M3) | ((blocks >> 8) & 0x80).astype(np.uint8)
    codes = np.where(top >= INF, 0x7F, codes).astype(np.uint8)
    return codes.reshape(x.shape), scale[..., 0]


@np.errstate(all="ignore")
def decode(codes, scale):
    """Codes [..., n] and scales [..., n / block] to the BF16 bits that a read gives."""
    values = np.append(E4M3, np.nan).astype(np.float32)
    values = np.concatenate([values, -values])
    blocks = codes.reshape(*scale.shape, -1)
    return bf16(values[blocks] * f32(scale)[..., None]).reshape(codes.shape)


@np.errstate(all="ignore")
def encode4(x):
    """BF16 bits to codes of 4 bits, one a byte with the sign in bit 3, and E4M3 scale codes."""
    blocks, top = tops(x, 16)
    scale = np.where(top >= INF, 0x7F, nearest(f32(top) / np.float32(E2M1_MAX), E4M3)).astype(np.uint8)
    codes = nearest(f32(blocks) / np.append(E4M3, np.nan).astype(np.float32)[scale], E2M1)
    codes = np.where((scale == 0) | (scale == 0x7F), 0, codes) | ((blocks >> 12) & 8)
    return codes.astype(np.uint8).reshape(x.shape), scale[..., 0]


@np.errstate(all="ignore")
def decode4(codes, scale):
    values = np.concatenate([E2M1, -E2M1]).astype(np.float32)
    scale = np.append(E4M3, np.nan).astype(np.float32)[scale]
    return bf16(values[codes.reshape(*scale.shape, 16)] * scale[..., None]).reshape(codes.shape)


# --- by name, "fp8-<block>" or "nvfp4-16" --------------------------------------------------


def stored(x, name):
    """What a cache of this kind holds for these BF16 bits: codes and scales."""
    kind, block = name.split("-")
    assert kind == "fp8" or name == "nvfp4-16", name
    return encode(x, int(block)) if kind == "fp8" else encode4(x)


def read(x, name):
    """What a read of it gives, as BF16 bits."""
    return (decode if name.startswith("fp8-") else decode4)(*stored(x, name))


def extra_bytes(name, values):
    """Bytes for `values` numbers: the codes, and the scales beside them."""
    kind, block = name.split("-")
    return (values, 2 * values // int(block)) if kind == "fp8" else (values // 2, values // int(block))


# --- the same in torch ---------------------------------------------------------------------


def squeeze(x, name):
    """Codes, scales and what a read gives, for a BF16 tensor. The scales keep their axis."""
    import torch

    assert x.dtype == torch.bfloat16
    kind, block = name.split("-")
    blocks = x.unflatten(-1, (-1, int(block)))
    top = blocks.abs().amax(-1, keepdim=True).float()
    bad = ~torch.isfinite(top)

    def over(y, number):
        # On CUDA torch divides by a plain number as a product with its reciprocal.
        return y / torch.tensor(number, dtype=torch.float32, device=x.device)
    if kind == "fp8":
        scale = over(top, E4M3_MAX).to(torch.bfloat16).clamp_min(2.0**-126)
        scale = torch.where(top == 0, 1.0, scale).masked_fill(bad, float("nan"))
        codes = (blocks.float() / scale.float()).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        codes = codes.view(torch.uint8).masked_fill(bad, 0x7F)
        values = codes.view(torch.float8_e4m3fn).float()
    else:
        scale = over(top, E2M1_MAX).clamp_max(E4M3_MAX).to(torch.float8_e4m3fn)
        scale = scale.view(torch.uint8).masked_fill(bad, 0x7F).view(torch.float8_e4m3fn)
        table = torch.tensor(E2M1, dtype=torch.float32, device=x.device)
        middle = (table[1:] + table[:-1]) / 2
        q = (blocks.float() / scale.float()).abs().masked_fill((scale.float() == 0) | bad, 0)
        codes = torch.bucketize(q, middle)
        codes += (codes % 2 == 1) & (q == torch.cat([middle, table[:1] - 1])[codes])
        values = torch.where(torch.signbit(blocks), -table[codes], table[codes])
        codes = (codes + 8 * torch.signbit(blocks)).to(torch.uint8)
    back = (values * scale.float()).to(torch.bfloat16).masked_fill(bad, float("nan"))
    return codes.flatten(-2), scale, back.flatten(-2)


def cases():
    """Inputs as (BF16 bits, names): every scale, every value under many scales, real shapes."""
    every = np.arange(0x10000, dtype=np.uint16)
    # Each magnitude as the top of its block: all scales there are.
    yield np.stack([every, np.full_like(every, 0x8000)], -1), ["fp8-2"]
    yield np.stack([every] + [every & 0x8000] * 15, -1), ["nvfp4-16"]
    # All 65,536 values below tops of every exponent, values above the top brought down to it.
    tops_ = np.array([e << 7 | m for e in range(255) for m in (1, 0x2A, 0x5B, 0x60, 0x7F)], np.uint16)
    for part in np.array_split(tops_, 20):
        rows = np.minimum(every & 0x7FFF, part[:, None]) | (every & 0x8000)
        yield rows, ["fp8-65536"]
    rng = np.random.default_rng(20261217)
    shape = (2, 300, 256)
    for spread in (0.0, 1.0, 6.0, 40.0):
        x = rng.standard_normal(shape) * 2.0 ** (spread * rng.standard_normal((2, 300, 1)))
        x = bf16(x.astype(np.float32))
        x[rng.random(shape) < 0.05] = 0x8000
        x[0, :4] = np.array([0, 0x8000, 1, 0x8001], np.uint16)[:, None]
        yield x, ["fp8-256", "fp8-128", "fp8-32", "nvfp4-16"]
    x = x.copy()
    x[0, ::3, 5], x[1, ::5, 200], x[1, 1::5, 77] = 0x7F80, 0xFF80, 0x7FC0
    yield x, ["fp8-256", "fp8-128", "fp8-32", "nvfp4-16"]


def self_check(device):
    """Compares `squeeze` on this device with the answer key, bit for bit. Returns the values seen."""
    import torch

    count = 0
    for x, names in cases():
        for name in names:
            codes, scale = stored(x, name)
            want = {"codes": codes, "scale": scale, "read": read(x, name)}
            on = torch.from_numpy(x.view(np.int16).copy()).to(device).view(torch.bfloat16)
            codes, scale, back = squeeze(on, name)
            scale = scale[..., 0].contiguous().view(torch.int16 if name.startswith("fp8-") else torch.uint8)
            got = {"codes": codes, "scale": scale, "read": back.contiguous().view(torch.int16)}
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
