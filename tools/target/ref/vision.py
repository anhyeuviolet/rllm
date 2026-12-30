"""Reference answers of the image encoder, from the Transformers modules and the real weights.

  vision.py make <visual.safetensors> <config.json> <out dir> [--device cpu] [--only a,b] [--threads 8]
  vision.py replay <visual.safetensors> <config.json> <out dir of make> [--device cuda:0]
  vision.py cost <visual.safetensors> <config.json> <out.json> [--device cuda:0] [--patches 1024,8160,65536]
  vision.py limits <out dir of make>
  vision.py shapes <out.json>
  vision.py images <out dir>

make    draws a fixed set of images, and writes for each: the pixels as drawn, as RGB and resized,
        the patches, the position tables, input and output of the blocks, and the merger's output.
        Every block then gets the very same input again and is computed as `alt`; twice the largest
        difference is the limit, written to
        <out dir>/vision_tolerance.json. Wrong computations that are easy to write by mistake get
        the same inputs, to see whether the limits tell them apart.
        Each image leaves its measurements in its folder, so that several runs with --only may work
        on one <out dir> at once.
limits  joins the measurements of all images there. make ends with it.
replay  computes every saved block on another device from its saved input and compares.
cost    time and memory of the encoder by image size, whole and with the queries in slices.
shapes  what smart_resize gives for sizes around its limits, for tests that have no weights.
images  the drawn images as PNG files, with their token counts, for witness_vision.py.

`input` is what a decoder gives. The images are drawn, not read from files, so nothing here needs
Pillow. The resize is torch's own on uint8, as torchvision calls it on the CPU for the service;
`resize_uint8` below is the same in whole numbers, written out for another language to copy, and
make refuses to run on unless both agree in every byte.

Variants of a block, all from the input that `base` saw:
  base    Transformers as it is: BF16, scaled_dot_product_attention
  alt     linear layers, the patch convolution, attention and layer norm in float32 (the norm by
          hand in float64), rounded to BF16 at their output
  eager   the attention that Transformers writes out: weights by a float32 softmax, rounded to
          BF16, then multiplied. Shown, but no limit comes from it: it rounds where a kernel that
          never stores the weights cannot, and with it the limit of the attention would let height
          and width swapped in the rotation pass (0.0125 against 0.0148). Not for images above
          EAGER_MOST patches: it needs 6 B x patches^2 x 16 heads
"""
import argparse
import ast
import contextlib
import hashlib
import json
import math
import struct
import sys
import time
import types
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

FACTOR, MIN_PIXELS, MAX_PIXELS = 32, 65_536, 16_777_216
PATCH, MERGE, TEMPORAL = 16, 2, 2
EAGER_MOST = 2_000
# Above this many patches only a few blocks are saved and computed wrongly, and no image is encoded
# on the CPU above the second number.
SAVE_ALL_MOST, CPU_MOST = 500, 10_000
SOME_BLOCKS = (0, 13, 26)
IMAGE_PAD, VISION_START, VISION_END = 248056, 248053, 248054
PREFIX = "model.visual."
WEIGHTS = "8d3019f96aacb93b36edfb87efe040eeeb1f3f173de093819a4c128c77f86297"  # of visual.safetensors


# --- images ----------------------------------------------------------------------------------


def halves(h, w):
    a = np.zeros((h, w, 3), np.uint8)
    a[:, : w // 2, 0] = 255
    a[:, w // 2:, 2] = 255
    return a


def gradient(h, w):
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([x * 255 // max(w - 1, 1), y * 255 // max(h - 1, 1), (x + y) % 256], -1).astype(np.uint8)


def text(h, w):
    """Rows of made-up glyphs, 5 x 7 dots of 2 pixels, dark on light: sharp edges like a screenshot."""
    a = np.full((h, w, 3), (250, 248, 240), np.uint8)
    dots = np.random.default_rng(11).integers(0, 2, (64, 7, 5), np.uint8).repeat(2, 1).repeat(2, 2)
    n = 0
    for y in range(8, h - 16, 20):
        for x in range(8, w - 12, 12):
            glyph = dots[(n * 37 + y) % 64]
            if n % 7 != 6:
                a[y:y + 14, x:x + 10][glyph > 0] = (20 + n % 90, 30, 40)
            n += 1
    return a


def noise(h, w, c=3):
    return np.random.default_rng(h * 7919 + w).integers(0, 256, (h, w, c), np.uint8)


def with_alpha(h, w):
    a = np.concatenate([gradient(h, w), np.zeros((h, w, 1), np.uint8)], -1)
    a[..., 3] = np.mgrid[0:h, 0:w][1] * 255 // (w - 1)
    return a


IMAGES = {
    "halves": lambda: halves(64, 64),  # the picture of witness_api.py; enlarged to the least size
    "dot": lambda: np.full((1, 1, 3), (200, 30, 90), np.uint8),
    "gradient": lambda: gradient(256, 256),  # exactly the least size: nothing to resize
    "text": lambda: text(500, 700),
    "wide": lambda: noise(16, 3200),  # sides 200 : 1, the most that is allowed
    "gray": lambda: gradient(900, 40)[..., 1:2],
    "alpha": lambda: with_alpha(300, 200),
    "half_even": lambda: noise(80, 1040),  # 2.5 and 32.5 blocks: Python rounds both to even
    "large": lambda: text(1080, 1920),
    "over": lambda: gradient(4200, 4100),  # above the most pixels: shrunk
}


def to_rgb(a):
    """What Pillow and vLLM's convert_image_mode give: alpha over white, rounded as Pillow does."""
    if a.shape[-1] == 1:
        return a.repeat(3, -1)
    if a.shape[-1] == 3:
        return a
    color, alpha = a[..., :3].astype(np.int32), a[..., 3:].astype(np.int32)
    t = 255 * (255 - alpha) + color * alpha + 128
    return (((t >> 8) + t) >> 8).astype(np.uint8)


def smart_resize(height, width):
    """The size after the resize. Python's round takes halves to the even number."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
    h, w = round(height / FACTOR) * FACTOR, round(width / FACTOR) * FACTOR
    if h * w > MAX_PIXELS:
        beta = math.sqrt(height * width / MAX_PIXELS)
        h = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif h * w < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h = math.ceil(height * beta / FACTOR) * FACTOR
        w = math.ceil(width * beta / FACTOR) * FACTOR
    return h, w


def weights_of_axis(before, after):
    """Bicubic (a = -0.5), widened when shrinking. First pixel and whole-number weights of every
    output pixel, and the bits they are scaled by: the most that keep the largest in 16 bits."""
    scale = before / after
    wide = max(scale, 1.0)
    support, a = 2.0 * wide, -0.5
    rows, most = [], 0.0
    for i in range(after):
        center = scale * (i + 0.5)
        first = max(int(center - support + 0.5), 0)
        end = min(int(center + support + 0.5), before)
        x = np.abs((np.arange(first, end) - center + 0.5) * (1.0 / wide))
        near = ((a + 2) * x - (a + 3)) * x * x + 1
        far = (((x - 5) * x + 8) * x - 4) * a
        w = np.where(x < 1, near, np.where(x < 2, far, 0.0))
        w /= w.sum()
        rows.append((first, w))
        most = max(most, w.max())
    bits = 0
    while bits < 22 and int(0.5 + most * (1 << (bits + 1))) < 1 << 15:
        bits += 1
    return bits, [(first, np.trunc(w * (1 << bits) + np.where(w < 0, -0.5, 0.5)).astype(np.int64)) for first, w in rows]


def resize_axis(a, after, axis):
    bits, rows = weights_of_axis(a.shape[axis], after)
    a = np.moveaxis(a, axis, 0).astype(np.int64)
    out = np.empty((after, *a.shape[1:]), np.uint8)
    for i, (first, w) in enumerate(rows):
        total = np.tensordot(w, a[first:first + len(w)], 1) + (1 << (bits - 1))
        out[i] = np.clip(total >> bits, 0, 255)
    return np.moveaxis(out, 0, axis)


def resize_uint8(a, h, w):
    """Across first, then down, each rounded to uint8. An axis that keeps its size is not touched."""
    if a.shape[1] != w:
        a = resize_axis(a, w, 1)
    return resize_axis(a, h, 0) if a.shape[0] != h else a


def resize_torch(a, h, w):
    if a.shape[:2] == (h, w):
        return a
    x = torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous()[None]
    return F.interpolate(x, size=[h, w], mode="bicubic", align_corners=False, antialias=True)[0].permute(1, 2, 0).numpy()


def patches(a):
    """HWC uint8 -> [patches, 3 x 2 x 16 x 16]. The four patches of a merged token lie together,
    and the one frame stands twice, since a patch has two frames."""
    h, w, c = a.shape
    gh, gw = h // PATCH, w // PATCH
    x = a.transpose(2, 0, 1).reshape(c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(1, 4, 2, 5, 0, 3, 6)[:, :, :, :, :, None]
    x = np.broadcast_to(x, (*x.shape[:5], TEMPORAL, PATCH, PATCH))
    return x.reshape(gh * gw, c * TEMPORAL * PATCH * PATCH).copy(), (1, gh, gw)


def pixel_values(patches_u8):
    """rescale_and_normalize with mean = std = 0.5: both times 255 first, then in float32."""
    middle = torch.tensor(0.5) * (1.0 / (1 / 255))
    return torch.from_numpy(patches_u8).to(torch.float32).sub(middle).div(middle)


# --- the model -------------------------------------------------------------------------------


def load(weights, config, device):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

    settings = json.loads(Path(config).read_text(encoding="utf-8"))["vision_config"]
    assert settings["deepstack_visual_indexes"] == []
    settings = Qwen4MoeVisionConfig(**{k: v for k, v in settings.items() if k != "deepstack_visual_indexes"})
    settings._attn_implementation = "sdpa"
    model = Qwen4MoeVisionModel(settings)
    with safe_open(weights, "pt", device="cpu") as f:
        state = {n.removeprefix(PREFIX): f.get_tensor(n) for n in f.keys() if n.startswith(PREFIX)}
    assert all(v.dtype == torch.bfloat16 for v in state.values())
    # strict: every weight of the model is in the file, and none is left over. The frequencies are
    # no weight; they stay in float32.
    model.load_state_dict(state, strict=True, assign=True)
    assert model.rotary_emb.inv_freq.dtype == torch.float32
    return model.requires_grad_(False).eval().to(device)


SUBSTITUTED = dict.fromkeys(("linear", "conv3d", "scaled_dot_product_attention", "layer_norm"), 0)


def norm_by_hand(x, shape, weight=None, bias=None, eps=1e-5):
    d = x.double()
    d = d - d.mean(-1, keepdim=True)
    d = d / (d.square().mean(-1, keepdim=True) + eps).sqrt()
    return (d * weight.double() + bias.double()).to(x.dtype)


@contextlib.contextmanager
def variant(name, model):
    saved = {n: getattr(F, n) for n in SUBSTITUTED}
    try:
        if name == "eager":
            model.config._attn_implementation = "eager"
        if name == "alt":
            def in_float32(what, real):
                def call(first, *args, **kwargs):
                    def up(v):
                        return v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v
                    SUBSTITUTED[what] += 1
                    return real(up(first), *map(up, args), **{k: up(v) for k, v in kwargs.items()}).to(first.dtype)
                return call
            for n in ("linear", "conv3d", "scaled_dot_product_attention"):
                setattr(F, n, in_float32(n, saved[n]))

            def norm(*args, **kwargs):
                SUBSTITUTED["layer_norm"] += 1
                return norm_by_hand(*args, **kwargs)
            F.layer_norm = norm
        yield
    finally:
        for n, function in saved.items():
            setattr(F, n, function)
        model.config._attn_implementation = "sdpa"


def tables(model, grid, device):
    """What the grid alone decides: rows and weights of the position table, and the two angles."""
    from transformers import vision_utils as v

    grid = torch.tensor([grid], device=device)
    index, weight = v.get_vision_interpolation_indices_and_weights(
        grid, num_grid_per_side=model.num_grid_per_side, mode=model.interpolation_mode,
        align_corners=model.interpolation_align_corners, spatial_merge_size=MERGE)
    at = v.get_vision_position_ids(grid, MERGE)
    cos, sin = model.rotary_emb(weight, at)
    return {"interp_indices": index, "interp_weights": weight, "position_ids": at, "cos": cos, "sin": sin}


class Steps:
    """The forward of Qwen4MoeVisionModel, cut into parts that can be called one by one. `make`
    checks that together they give what the model's own forward gives, bit for bit."""

    def __init__(self, model, grid, device):
        self.model, self.t = model, tables(model, grid, device)
        self.lengths = torch.tensor([0, grid[1] * grid[2]], dtype=torch.int32, device=device)

    def patch_embed(self, x):
        return self.model.patch_embed(x)

    def pos_embed(self, _=None):
        rows = self.model.pos_embed(self.t["interp_indices"])
        return (rows * self.t["interp_weights"][:, :, None]).sum(1).to(torch.bfloat16)

    def norm1(self, i, x):
        return self.model.blocks[i].norm1(x)

    def attn(self, i, x, tables=None):
        t = tables or self.t
        return self.model.blocks[i].attn(x, cu_seqlens=self.lengths, position_embeddings=(t["cos"], t["sin"]))

    def norm2(self, i, x):
        return self.model.blocks[i].norm2(x)

    def mlp(self, i, x):
        return self.model.blocks[i].mlp(x)

    def block(self, i, x):
        x = x + self.attn(i, self.norm1(i, x))
        return x + self.mlp(i, self.norm2(i, x))

    def merger(self, x):
        return self.model.merger(x)

    def whole(self, pixels):
        x = self.patch_embed(pixels) + self.pos_embed()
        for i in range(len(self.model.blocks)):
            x = self.block(i, x)
        return self.merger(x)


def diff(a, b):
    """rel_l2 and the largest error over the largest value, of `a` against the reference `b`."""
    a, b = a.double(), b.double().to(a.device)
    assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    d = a - b
    return (d.norm() / b.norm().clamp_min(1e-30)).item(), (d.abs().max() / b.abs().max().clamp_min(1e-30)).item()


# --- wrong on purpose ------------------------------------------------------------------------


def mistakes(model, steps, seen, i):
    """Name -> (part, result) of computations that a port gets wrong easily, for block i."""
    t, block = steps.t, model.blocks[i]
    half = F.linear(seen["norm2"], block.mlp.linear_fc1.weight, block.mlp.linear_fc1.bias)
    swapped = model.rotary_emb(t["cos"], t["position_ids"].flip(-1))
    low = {k: t[k].to(torch.bfloat16) for k in ("cos", "sin")}
    qkv = block.attn.qkv(seen["norm1"])
    n = len(qkv)
    q, k, v = qkv.reshape(n, 3, 16, 72).permute(1, 2, 0, 3).unbind(0)
    bare = F.scaled_dot_product_attention(q[None], k[None], v[None])[0].transpose(0, 1).reshape(n, -1)
    return {
        "gelu without tanh in a block": ("mlp", block.mlp.linear_fc2(F.gelu(half))),
        "height and width swapped in the rotation": ("attn", steps.attn(i, seen["norm1"], dict(cos=swapped[0], sin=swapped[1]))),
        "no rotation": ("attn", block.attn.proj(bare)),
        "cos and sin rounded to BF16": ("attn", steps.attn(i, seen["norm1"], low)),
        "eps 1e-5 in a norm": ("norm", F.layer_norm(seen["in"], (1152,), block.norm1.weight, block.norm1.bias, 1e-5)),
    }


def position_mistakes(model, grid, device):
    from transformers import vision_utils as v

    g = torch.tensor([grid], device=device)
    index, weight = v.get_vision_interpolation_indices_and_weights(g, num_grid_per_side=48, spatial_merge_size=MERGE)
    half_pixel = (model.pos_embed(index) * weight[:, :, None]).sum(1).to(torch.bfloat16)
    index, weight = v.get_vision_interpolation_indices_and_weights(g, num_grid_per_side=48, align_corners=True, spatial_merge_size=MERGE)
    # pos_embed_interpolate_native of vLLM: the weights rounded to BF16 before they multiply.
    rounded = (model.pos_embed(index) * weight.to(torch.bfloat16)[:, :, None]).sum(1).to(torch.bfloat16)
    return {"half pixel centres in the position table": half_pixel, "as vLLM: weights of the position table in BF16": rounded}


# --- make ------------------------------------------------------------------------------------


def save(path, tensors):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().to("cpu").contiguous().clone() for k, v in tensors.items()}, str(path))


class Table:
    def __init__(self):
        self.rows = {}

    def add(self, part, name, where, pair):
        entry = self.rows.setdefault(part, {}).setdefault(name, {"cases": 0, "rel_l2": 0.0, "peak": 0.0, "least": math.inf})
        entry["cases"] += 1
        entry["least"] = min(entry["least"], pair[0])
        if pair[0] >= entry["rel_l2"]:
            entry["rel_l2"], entry["worst_at"] = pair[0], where
        entry["peak"] = max(entry["peak"], pair[1])

    def join(self, rows):
        for part, kinds in rows.items():
            for name, more in kinds.items():
                entry = self.rows.setdefault(part, {}).setdefault(name, dict(more, cases=0))
                entry["cases"] += more["cases"]
                entry["least"], entry["peak"] = min(entry["least"], more["least"]), max(entry["peak"], more["peak"])
                if more["rel_l2"] > entry["rel_l2"]:
                    entry["rel_l2"], entry["worst_at"] = more["rel_l2"], more["worst_at"]


def library():
    """smart_resize and patchify of the image processor the service uses. Read out of its file:
    the module itself imports only where Pillow and torchvision are installed."""
    import transformers

    path = Path(transformers.__file__).parent / "models/qwen2_vl/image_processing_qwen2_vl.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    own = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in ("smart_resize", "patchify")}
    scope = {"math": math, "torch": torch}
    exec(compile(ast.Module([own["smart_resize"], own["patchify"]], []), str(path), "exec"), scope)
    return scope


def prepare(name, folder):
    """Draws, resizes and cuts one image. Returns the patches, the grid and what to note."""
    drawn, code = IMAGES[name](), library()
    rgb = to_rgb(drawn)
    h, w = smart_resize(*rgb.shape[:2])
    assert (h, w) == code["smart_resize"](*rgb.shape[:2], FACTOR, MIN_PIXELS, MAX_PIXELS)
    resized = resize_torch(rgb, h, w)
    assert np.array_equal(resized, resize_uint8(rgb, h, w)), f"{name}: the written-out resize differs from torch"
    cut, grid = patches(resized)
    theirs, gh, gw = code["patchify"](None, torch.from_numpy(resized.transpose(2, 0, 1).copy())[None], PATCH, MERGE, TEMPORAL)
    assert (1, gh, gw) == grid and np.array_equal(theirs[0].numpy(), cut)
    kept = {"input": torch.from_numpy(drawn), "resized": torch.from_numpy(resized), "patches_u8": torch.from_numpy(cut),
            "grid_thw": torch.tensor(grid)}
    if len(cut) <= SAVE_ALL_MOST:
        kept["pixel_values"] = pixel_values(cut)
    save(folder / "pixels.safetensors", kept)
    note = {"input": list(drawn.shape), "resized": [h, w], "grid_thw": list(grid), "patches": len(cut), "tokens": len(cut) // 4,
            "resized_sha256": hashlib.sha256(resized.tobytes()).hexdigest(), "patches_sha256": hashlib.sha256(cut.tobytes()).hexdigest()}
    return cut, grid, note


@torch.inference_mode()
def make(args):
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    out, device = Path(args.out), args.device
    assert hashlib.sha256(Path(args.weights).read_bytes()).hexdigest() == WEIGHTS, "other weights"
    model = load(args.weights, args.config, device)
    names = args.only.split(",") if args.only else list(IMAGES)
    values = pixel_values(np.arange(256, dtype=np.uint8))
    save(out / "values.safetensors", {"float32": values, "bf16": values.to(torch.bfloat16)})

    for name in names:
        started = time.time()
        folder = out / name
        cut, grid, note = prepare(name, folder)
        limits, wrong = Table(), Table()
        measured = {"device": device if device == "cpu" else torch.cuda.get_device_name(device), "torch": torch.__version__,
                    "transformers": __import__("transformers").__version__, "note": note}
        if device == "cpu" and len(cut) > args.most_patches:
            note["encoder"] = f"not run on the CPU: more than {args.most_patches} patches"
            (folder / "measured.json").write_text(json.dumps(measured, indent=1), encoding="utf-8")
            print(name, note, flush=True)
            continue
        pixels = pixel_values(cut).to(device, torch.bfloat16)
        steps = Steps(model, grid, device)
        most = "alt" if len(cut) > EAGER_MOST else "eager"
        ways = ("alt",) if most == "alt" else ("alt", "eager")

        embedded, position = steps.patch_embed(pixels), steps.pos_embed()
        x = embedded + position
        save(folder / "embed.safetensors", {**steps.t, "patch_embed": embedded, "pos_embed": position, "out": x})
        with variant("alt", model):
            limits.add("patch_embed", "alt", [name], diff(steps.patch_embed(pixels), embedded))
        exact = (model.pos_embed.weight.double()[steps.t["interp_indices"]] * steps.t["interp_weights"].double()[:, :, None]).sum(1)
        limits.add("pos_embed", "alt", [name], diff(exact.to(torch.bfloat16), position))
        for what, value in position_mistakes(model, grid, device).items():
            wrong.add("pos_embed", what, [name], diff(value, position))

        for i in range(len(model.blocks)):
            seen = {"in": x, "norm1": steps.norm1(i, x)}
            seen["attn"] = steps.attn(i, seen["norm1"])
            middle = x + seen["attn"]
            seen["norm2"] = steps.norm2(i, middle)
            seen["mlp"] = steps.mlp(i, seen["norm2"])
            seen["out"] = middle + seen["mlp"]
            if len(cut) <= SAVE_ALL_MOST or i in SOME_BLOCKS:
                save(folder / f"block_{i:02d}.safetensors", seen)
            at = [name, i]
            for way in ways:
                with variant(way, model):
                    limits.add("attn", way, at, diff(steps.attn(i, seen["norm1"]), seen["attn"]))
                    limits.add("block", way, at, diff(steps.block(i, x), seen["out"]))
                    if way == "alt":
                        limits.add("mlp", way, at, diff(steps.mlp(i, seen["norm2"]), seen["mlp"]))
                        limits.add("norm", way, at, diff(steps.norm1(i, x), seen["norm1"]))
                        limits.add("norm", way, at, diff(steps.norm2(i, middle), seen["norm2"]))
            for what, (part, value) in (mistakes(model, steps, seen, i).items() if len(cut) <= SAVE_ALL_MOST or i in SOME_BLOCKS else ()):
                wrong.add(part, what, at, diff(value, seen[part if part != "norm" else "norm1"]))
            x = seen["out"]

        merged = steps.merger(x)
        save(folder / "merger.safetensors", {"in": x, "norm": model.merger.norm(x), "out": merged})
        with variant("alt", model):
            limits.add("merger", "alt", [name], diff(steps.merger(x), merged))
        m = model.merger
        tanh = m.linear_fc2(F.gelu(m.linear_fc1(m.norm(x).view(-1, 4608)), approximate="tanh"))
        wrong.add("merger", "gelu with tanh in the merger", [name], diff(tanh, merged))

        # The model's own forward, twice: our cut of it is right, and it repeats.
        for _ in range(2 if len(cut) <= EAGER_MOST else 1):
            own = model(pixels, grid_thw=torch.tensor([grid], device=device)).pooler_output
            assert torch.equal(own, merged), f"{name}: the parts do not add up to the model"
        ends = {}
        other = embedded + position_mistakes(model, grid, device)["as vLLM: weights of the position table in BF16"]
        for i in range(len(model.blocks)):
            other = steps.block(i, other)
        ends["position table as vLLM"] = diff(steps.merger(other), merged)
        for way in ways:
            with variant(way, model):
                ends[way] = diff(steps.whole(pixels), merged)
        note |= {"end_to_end": ends, "feature_norm": merged.float().norm(dim=-1).mean().item(), "seconds": round(time.time() - started, 1)}
        assert all(SUBSTITUTED.values()), SUBSTITUTED
        (folder / "measured.json").write_text(json.dumps(measured | {"limits": limits.rows, "wrong": wrong.rows}, indent=1), encoding="utf-8")
        print(name, json.dumps(note), flush=True)

    save_positions(args.config, out)
    join_limits(args)


def join_limits(args):
    out = Path(args.out)
    limits, wrong, notes, made_with = Table(), Table(), {}, set()
    for name in IMAGES:
        if (path := out / name / "measured.json").exists():
            measured = json.loads(path.read_text(encoding="utf-8"))
            notes[name] = measured["note"]
            made_with.add((measured["device"], measured["torch"], measured["transformers"]))
            limits.join(measured.get("limits", {}))
            wrong.join(measured.get("wrong", {}))
    assert len(made_with) == 1, f"measured in different ways: {made_with}"
    parts = {}
    for part, ways in limits.rows.items():
        parts[part] = {"measured": ways, "limit": {"rel_l2": 2 * ways["alt"]["rel_l2"], "max_abs_over_max_ref": 2 * ways["alt"]["peak"]}}
    # Whether every case of a wrong computation leaves the limit of its part.
    told = {what: {"part": part, **entry, "times_the_limit_at_least": entry["least"] / max(parts[part]["limit"]["rel_l2"], 1e-30)}
            for part, kinds in wrong.rows.items() for what, entry in kinds.items()}
    encoded = [n for n in notes if "end_to_end" in notes[n]]
    report = {**dict(zip(("device", "torch", "transformers"), made_with.pop())), "weights_sha256": WEIGHTS, "images": encoded,
              "images_without_encoder": [n for n in IMAGES if n not in encoded],
              "rule": "limit = 2 x the largest difference of alt from base, on base's own input",
              "blocks": parts, "wrong_on_purpose": told, "end_to_end": {n: notes[n]["end_to_end"] for n in encoded}}
    (out / "vision_tolerance.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    (out / "images.json").write_text(json.dumps(notes, indent=1), encoding="utf-8")
    for part, entry in parts.items():
        print(f"{part:12}", {k: (round(v["rel_l2"], 6), round(v["peak"], 6)) for k, v in entry["measured"].items()}, "limit", entry["limit"])
    for what, entry in told.items():
        print(f"wrong: {what:50} {entry['part']:10} {entry['least']:.6f} to {entry['rel_l2']:.6f}, at least {entry['times_the_limit_at_least']:.1f} x limit")
    print("VISION_REF_DONE", len(encoded), "of", len(IMAGES), "images encoded")


# --- positions of the text model -------------------------------------------------------------


def prompt_with(grids, starts, total):
    """Made-up token ids with images at `starts` (of their first pad)."""
    ids = (torch.arange(total) * 7919 + 13) % 200_000
    kinds = torch.zeros(total, dtype=torch.int32)
    for (_, h, w), at in zip(grids, starts):
        n = h * w // 4
        ids[at - 1], ids[at:at + n], ids[at + n] = VISION_START, IMAGE_PAD, VISION_END
        kinds[at:at + n] = 1
    return ids, kinds


CASES = {
    "no_image": ([], [], 40),
    "middle": ([(1, 16, 16)], [13], 100),  # starts in the middle of a group of four
    "first": ([(1, 16, 16)], [1], 80),
    "wide": ([(1, 2, 228)], [21], 160),
    "over_a_chunk": ([(1, 32, 44)], [1900], 2300),  # lies across the end of a chunk of 2,048
    "two": ([(1, 16, 16), (1, 68, 120)], [10, 90], 2200),
}


def save_positions(config, out):
    """Positions of the text model for prompts with images, and its cos and sin as BF16."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    settings = json.loads(Path(config).read_text(encoding="utf-8"))["text_config"]
    rotary = m.Qwen4MoeTextRotaryEmbedding(Qwen4MoeTextConfig(**settings))
    holder = types.SimpleNamespace(config=types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=MERGE)))
    holder.get_vision_position_ids = types.MethodType(m.Qwen4MoeModel.get_vision_position_ids, holder)
    kept = {}
    for name, (grids, starts, total) in CASES.items():
        ids, kinds = prompt_with(grids, starts, total)
        grid = torch.tensor(grids) if grids else None
        at, delta = m.Qwen4MoeModel.get_rope_index(holder, ids[None], kinds[None], image_grid_thw=grid)
        # Three tokens drawn after the prompt go on at index + delta, the same on all three axes.
        after = (torch.arange(total, total + 3) + delta[0]).view(1, 1, -1).expand(3, 1, -1)
        at = torch.cat([at, after], -1)
        cos, sin = rotary(torch.zeros(1, dtype=torch.bfloat16), at)
        kept |= {f"{name}.ids": ids, f"{name}.positions": at[:, 0], f"{name}.delta": delta[0], f"{name}.cos": cos[0], f"{name}.sin": sin[0]}
        if grids:
            kept[f"{name}.grids"], kept[f"{name}.starts"] = grid, torch.tensor(starts)
        assert int(at.max()) < total + 3
    save(out / "positions.safetensors", kept)


# --- the other commands ----------------------------------------------------------------------


@torch.inference_mode()
def replay(args):
    """The saved blocks on this device, from their saved inputs, against the saved outputs."""
    out, device = Path(args.out), args.device
    model = load(args.weights, args.config, device)
    limit = {k: v["limit"] for k, v in json.loads((out / "vision_tolerance.json").read_text())["blocks"].items()}
    table = Table()
    for folder in sorted(p.parent for p in out.glob("*/merger.safetensors")):
        def read(name, folder=folder):
            with safe_open(folder / f"{name}.safetensors", "pt", device=device) as f:
                return {k: f.get_tensor(k) for k in f.keys()}
        pixels = read("pixels")
        steps = Steps(model, pixels["grid_thw"].tolist(), device)
        embed = read("embed")
        values = pixel_values(pixels["patches_u8"].cpu().numpy()).to(device, torch.bfloat16)
        table.add("patch_embed", "here", [folder.name], diff(steps.patch_embed(values), embed["patch_embed"]))
        table.add("pos_embed", "here", [folder.name], diff(steps.pos_embed(), embed["pos_embed"]))
        for file in sorted(folder.glob("block_*.safetensors")):
            i, seen = int(file.stem[-2:]), read(file.stem)
            for part, value, want in (("norm", steps.norm1(i, seen["in"]), "norm1"), ("attn", steps.attn(i, seen["norm1"]), "attn"),
                                      ("mlp", steps.mlp(i, seen["norm2"]), "mlp"), ("block", steps.block(i, seen["in"]), "out")):
                table.add(part, "here", [folder.name, i], diff(value, seen[want]))
        merger = read("merger")
        table.add("merger", "here", [folder.name], diff(steps.merger(merger["in"]), merger["out"]))
        table.add("whole encoder (no limit)", "here", [folder.name], diff(steps.whole(values), merger["out"]))
    bad = 0
    for part, rows in table.rows.items():
        row, most = rows["here"], limit.get(part)
        over = most is not None and (row["rel_l2"] > most["rel_l2"] or row["peak"] > most["max_abs_over_max_ref"])
        bad += over
        print(f"{part:26} {json.dumps(row)} limit {most} {'OVER' if over else 'ok'}")
    print("VISION_REPLAY_OK" if not bad else "VISION_REPLAY_OVER")
    return int(bad > 0)


def nearly_square(n):
    """The grid (even sides) nearest to a square with about n patches."""
    h = max(2, round(math.sqrt(n) / 2) * 2)
    return 1, h, max(2, round(n / h / 2) * 2)


@torch.inference_mode()
def cost(args):
    device, on_card = args.device, args.device != "cpu"
    torch.set_num_threads(args.threads)
    model = load(args.weights, args.config, device)
    real, rows = F.scaled_dot_product_attention, []

    def sliced(size, longest):
        def call(q, k, v, **kwargs):
            parts = []
            for a in range(0, q.shape[2], size):
                begun = time.perf_counter()
                parts.append(real(q[:, :, a:a + size], k, v, **kwargs))
                if on_card:
                    torch.cuda.synchronize(device)
                longest[0] = max(longest[0], time.perf_counter() - begun)
            return torch.cat(parts, 2)
        return call

    for n in map(int, args.patches.split(",")):
        grid = nearly_square(n)
        count = grid[1] * grid[2]
        values = pixel_values(np.random.default_rng(n).integers(0, 256, (count, 1536), np.uint8)).to(device, torch.bfloat16)
        answers = {}
        for size in (0, args.slice):
            longest = [0.0]
            F.scaled_dot_product_attention = sliced(size, longest) if size else real
            try:
                for turn in range(2 if on_card else 1):  # the first one warms up
                    if on_card:
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                        before = torch.cuda.memory_allocated(device)
                        torch.cuda.synchronize(device)
                    begun = time.perf_counter()
                    answer = model(values, grid_thw=torch.tensor([grid], device=device)).pooler_output
                    if on_card:
                        torch.cuda.synchronize(device)
                    seconds = time.perf_counter() - begun
            except torch.cuda.OutOfMemoryError as e:
                rows.append({"patches": count, "queries_per_slice": size, "error": str(e)[:200]})
                print(rows[-1], flush=True)
                continue
            finally:
                F.scaled_dot_product_attention = real
            answers[size] = answer
            row = {"patches": count, "tokens": count // 4, "grid": grid, "queries_per_slice": size, "seconds": round(seconds, 4)}
            if size:
                row |= {"longest_slice_ms": round(1000 * longest[0], 2)}
                if 0 in answers:
                    row["against_whole"] = diff(answer, answers[0])
            if on_card:
                row["peak_mib_beside_the_weights"] = (torch.cuda.max_memory_allocated(device) - before) >> 20
            rows.append(row)
            print(json.dumps(row), flush=True)
    Path(args.out).write_text(json.dumps({"device": torch.cuda.get_device_name(device) if on_card else "cpu", "rows": rows}, indent=1))
    print("VISION_COST_DONE")


def shapes(args):
    """[height, width] -> [height, width, tokens] or the error."""
    sides = [1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49, 79, 80, 81, 112, 200, 201, 240, 255, 256, 257, 272, 500, 720, 1040, 1080, 1920, 2160,
             3200, 3201, 3840, 4080, 4095, 4096, 4097, 4112, 4200, 8192, 10000, 16384, 20000]
    rows = []
    for h in sides:
        for w in sides:
            try:
                a, b = smart_resize(h, w)
                rows.append([h, w, a, b, a * b // 1024])
            except ValueError:
                rows.append([h, w, None, None, None])
    assert all(r[4] is None or (64 <= r[4] <= 16_384) for r in rows)
    lines = ",\n".join(json.dumps(r) for r in rows)
    Path(args.out).write_text('{"columns": ["height", "width", "resized_height", "resized_width", "tokens"], "refused": "null: sides more than 200 : 1",\n"rows": [\n'
                              + lines + "\n]}\n", encoding="utf-8", newline="\n")
    print(len(rows), "sizes")


def png(a):
    """An 8 bit PNG of an HWC array with 1, 3 or 4 channels."""
    h, w, c = a.shape

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, w * c)], 1).tobytes()
    head = struct.pack(">IIBBBBB", w, h, 8, {1: 0, 3: 2, 4: 6}[c], 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def images(args):
    out, notes = Path(args.out), {}
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in IMAGES.items():
        a = draw()
        data = png(a)
        h, w = smart_resize(*a.shape[:2])
        notes[name] = {"input": list(a.shape), "resized": [h, w], "tokens": h * w // 1024, "sha256": hashlib.sha256(data).hexdigest()}
        (out / f"{name}.png").write_bytes(data)
        print(name, len(data), notes[name])
    (out / "images.json").write_text(json.dumps(notes, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("make", "replay", "cost"):
        command = commands.add_parser(name)
        for argument in ("weights", "config", "out"):
            command.add_argument(argument)
        command.add_argument("--device", default="cpu" if name == "make" else "cuda:0")
        command.add_argument("--threads", type=int, default=8)
    commands.choices["make"].add_argument("--only", default="", help="names of images, with commas")
    commands.choices["make"].add_argument("--most-patches", type=int, default=CPU_MOST, help="larger images are not encoded on the CPU")
    commands.choices["cost"].add_argument("--patches", default="1024,4096,8160,16384,32640,65536")
    commands.choices["cost"].add_argument("--slice", type=int, default=2048, help="queries per slice in the second pass")
    for name in ("shapes", "images", "limits"):
        commands.add_parser(name).add_argument("out")
    args = parser.parse_args()
    return {"make": make, "replay": replay, "cost": cost, "shapes": shapes, "images": images, "limits": join_limits}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
