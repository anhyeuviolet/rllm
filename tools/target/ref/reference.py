"""Reference run of the Qwen4 checkpoint with the Transformers model classes.

stream    One decoder layer on the card at a time, so the 16 GB card is enough and the
          service keeps running. Layer code, masks, cache and kernels are Transformers'
          own; only weight loading and the loop over the layers are written here. Every run
          (prompt x variant) goes through a layer before the next layer is loaded.
official  Transformers' own from_pretrained on the first layers, without the PLE table.
          Writes tensors `compare` checks against a stream run of the same layers.
compare   Compares the two, bit for bit.
check-positions
          Needs no card: the positions that the model's own functions give for the prompts of
          vision.py's CASES against the positions.safetensors that `vision.py make` saved.

Images: `stream --images <card>` takes prompts that have an `images`
list (image_prompts.py has the format and makes them). The vectors of the encoder, as `vision.py make`
saved them in <card>, go in the rows of the <|image_pad|> as Transformers' forward does, and the three
axis positions come from its own compute_3d_position_ids; neither is made in this file. Every file has
the layout of a text run, and these keys are new: inputs.safetensors has `positions` (3, tokens),
`rope_delta` and, of the prefill, `image_embeds`, `image_rows`, `grid_thw`, `image_starts`; `embeds`,
`cos` and `sin` are what entered the layers. run.json has `images` and `rope_delta` in the prompts,
`images` (hashes of the vectors) and `first_token` (with the near tie of margins.py) at the top.
Prompts without images are run as before, with no new key.

Variants, each with its own cache from start to end:
  base      default implementation choice; its activations are saved
  repeat    the same again
  batched / grouped  the two expert kernels of Transformers
  emulated  expert products in plain PyTorch float32, activations quantized as the kernel does
  noact     as emulated, but activations are not quantized
  alt       emulated, plus linear layers, convolutions and attention computed in float32
            and rounded to BF16 at their output
"""
import argparse
import collections
import contextlib
import copy
import hashlib
import json
import mmap
import os
import re
import struct
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_names  # noqa: E402
import image_prompts  # noqa: E402
import ngram_ids  # noqa: E402

CKPT = os.environ.get("CKPT", "/ckpt")
FP8 = torch.float8_e4m3fn
SUBSTITUTED = collections.Counter()  # calls that really went through a float32 stand-in
VARIANTS = ["base", "repeat", "batched", "grouped", "emulated", "noact", "alt"]
DEV = "cuda:0"


# --- weights -------------------------------------------------------------------------------


class Checkpoint:
    def __init__(self):
        self.names = check_names.headers()
        self.files = {}

    def get(self, name, device=DEV):
        shard = self.names[name][2]
        if (shard, device) not in self.files:
            self.files[shard, device] = safe_open(f"{CKPT}/{shard}", "pt", device=device)
        return self.files[shard, device].get_tensor(name)


class MappedTable(torch.nn.Module):
    """FP8Embedding.forward on rows read straight from the mapped shard files."""

    def __init__(self, ckpt, prefix):
        super().__init__()
        self.weight = torch.empty(0)  # only its device is read by the caller
        self.weight_scale = ckpt.get(prefix + "weight_scale", "cpu")
        self.shards = []
        for i in range(128):
            name = f"{prefix}shard_{i}.weight"
            shape, dtype, shard = ckpt.names[name]
            assert dtype == FP8 and shape[1] == 128
            with open(f"{CKPT}/{shard}", "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                begin = json.loads(f.read(size))[name]["data_offsets"][0]
                self.shards.append((mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ), 8 + size + begin, shape[0]))
        self.rows_per_shard = self.shards[0][2]
        assert all(s[2] == self.rows_per_shard for s in self.shards)
        self.last_raw = None

    def forward(self, ids):
        raw = bytearray()
        for row in ids.flatten().tolist():
            mapped, start, _ = self.shards[row // self.rows_per_shard]
            at = start + (row % self.rows_per_shard) * 128
            raw += mapped[at:at + 128]
        rows = torch.frombuffer(raw, dtype=torch.uint8).view(FP8).reshape(*ids.shape, 128)
        self.last_raw = rows.view(torch.uint8).clone()
        return rows.to(self.weight_scale.dtype) * self.weight_scale


def set_tensor(model, target, value):
    parent, _, leaf = target.rpartition(".")
    module = model.get_submodule(parent)
    if leaf in module._buffers:
        module._buffers[leaf] = value
    else:
        module._parameters[leaf] = None if value is None else torch.nn.Parameter(value, requires_grad=False)


class Loader:
    """Fills parts of the meta model. Target names come from the library's renaming rules."""

    def __init__(self, model, quantizer, ckpt):
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

        self.model, self.ckpt = model, ckpt
        self.meta = dict(model.state_dict())
        transforms = get_model_conversion_mapping(model, None, quantizer)
        renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
        converters = [t for t in transforms if isinstance(t, WeightConverter)]
        self.sources = {}
        for name in ckpt.names:
            target, _ = rename_source_key(name, renamings, converters, model.base_model_prefix, self.meta)
            if target in self.meta:
                self.sources.setdefault(target, []).append(name)

    def tensor(self, target):
        names, want = self.sources[target], self.meta[target]
        if len(names) == 1:
            value = self.ckpt.get(names[0])
        else:
            # Experts: stacked over the expert index, gate above up.
            value = torch.empty(want.shape, dtype=want.dtype, device=DEV)
            seen = set()
            for name in names:
                expert, proj = re.search(r"experts\.(\d+)\.(gate|up|down)_proj\.", name).groups()
                part = self.ckpt.get(name)
                at = part.shape[0] if proj == "up" else 0
                value[int(expert), at:at + part.shape[0]] = part
                seen.add((int(expert), proj))
            assert len(seen) == len(names) and want.numel() == sum(
                torch.Size(self.ckpt.names[n][0]).numel() for n in names), target
        assert value.shape == want.shape and value.dtype == want.dtype, (target, value.shape, value.dtype)
        return value

    def load(self, prefix, skip=()):
        for target in self.meta:
            if target.startswith(prefix) and not any(s in target for s in skip):
                set_tensor(self.model, target, self.tensor(target))

    def unload(self, prefix):
        for target, value in self.meta.items():
            if target.startswith(prefix) and "ngram_embedding." not in target:
                set_tensor(self.model, target, value)


# --- the variants --------------------------------------------------------------------------


def quant_act(x):
    blocks = x.float().unflatten(-1, (-1, 128))
    scale = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0
    return ((blocks / scale).clamp(-448.0, 448.0).to(FP8).float() * scale).flatten(-2)


def expand(weight, scale):
    return weight.float() * scale.float().repeat_interleave(128, -2).repeat_interleave(128, -1)


def plain_experts(experts, hidden, index, weights, quantize):
    """The MoE sum of Transformers' batched path with the products written out."""
    act = quant_act if quantize else (lambda x: x.float())
    tokens, top_k = index.shape
    rows = hidden.repeat_interleave(top_k, dim=0)
    ids = index.reshape(-1)
    out = torch.zeros_like(rows)
    for e in ids.unique().tolist():
        at = (ids == e).nonzero()[:, 0]
        up = (act(rows[at]) @ expand(experts.gate_up_proj[e], experts.gate_up_proj_scale_inv[e]).T).to(rows.dtype)
        mid = experts._apply_gate(up)
        out[at] = (act(mid) @ expand(experts.down_proj[e], experts.down_proj_scale_inv[e]).T).to(rows.dtype)
    out = out * weights.reshape(-1).to(out.dtype).unsqueeze(-1)
    return out.view(tokens, top_k, -1).sum(dim=1).to(hidden.dtype)


@contextlib.contextmanager
def variant(name, model):
    """Switches the model to one variant for the duration of a call."""
    config = model.config
    saved = config._experts_implementation, F.linear, F.conv1d, F.scaled_dot_product_attention
    patched = []
    try:
        if name in ("batched", "grouped"):
            config._experts_implementation = name + "_mm"
        if name in ("emulated", "noact", "alt"):
            for module in model.modules():
                if type(module).__name__ == "FP8Experts":
                    module.forward = (lambda h, i, w, m=module: plain_experts(m, h, i, w, name != "noact"))
                    patched.append(module)
        if name == "alt":
            assert config._attn_implementation == "sdpa"

            def in_float32(real):
                def call(first, *args, **kwargs):
                    def up(v):
                        return v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v
                    SUBSTITUTED[real.__name__] += 1
                    out = real(up(first), *map(up, args), **{k: up(v) for k, v in kwargs.items()})
                    return out.to(first.dtype)
                return call
            F.linear, F.conv1d, F.scaled_dot_product_attention = map(in_float32, saved[1:])
        yield
    finally:
        config._experts_implementation, F.linear, F.conv1d, F.scaled_dot_product_attention = saved
        for module in patched:
            del module.forward


# --- capture -------------------------------------------------------------------------------


BLOCK_KEYS = re.compile(r"layers\.\d+\.out|layers\.\d+\.ple\.ple_embedding\.(ngram_embedding\.in\.0|out)|cache\..*|ple\.raw_rows|"
                        r"input_ids|embeds|cos|sin|mask|last_hidden|logits|hyper_connection_mixer\.hc_norm\.out|"
                        r"positions|image_embeds|image_rows|grid_thw|image_starts|rope_delta")


class Capture:
    """Saves inputs and outputs of every submodule. Equal contents are stored once. `keep`, a function of the
    key, narrows what is saved (`--keep layers`: the output of each layer, the caches and the ends)."""

    def __init__(self, out, keep=None):
        self.out, self.handles, self.store, self.alias, self.seen, self.keep = out, [], {}, {}, {}, keep

    def put(self, key, value):
        if self.keep is not None and not self.keep(key):
            return
        if isinstance(value, torch.Tensor):
            value = value.detach().to("cpu", copy=True).contiguous()
            raw = value.reshape(-1).view(torch.uint8).numpy().tobytes() if value.numel() else b""
            digest = hashlib.sha256(f"{value.dtype}{tuple(value.shape)}".encode() + raw).hexdigest()
            if digest in self.seen:
                self.alias[key] = self.seen[digest]
            else:
                self.seen[digest] = key
                self.store[key] = value
        elif isinstance(value, (tuple, list)):
            for i, v in enumerate(value):
                self.put(f"{key}.{i}", v)

    def attach(self, root, prefix):
        for name, module in root.named_modules():
            path = f"{prefix}.{name}" if name else prefix

            def hook(_, args, kwargs, output, path=path):
                self.put(path + ".in", args)
                for k, v in kwargs.items():
                    if isinstance(v, (torch.Tensor, tuple)):
                        self.put(f"{path}.in.{k}", v)
                self.put(path + ".out", output)
            self.handles.append(module.register_forward_hook(hook, with_kwargs=True))

    @contextlib.contextmanager
    def convolutions(self, prefix):
        """Saves the convolution results, which no module hook sees (after the activation)."""
        from transformers.models.qwen4_moe import modeling_qwen4_moe as m

        names = ("causal_conv1d_fn", "causal_conv1d_update")
        real = [getattr(m, n) for n in names]
        calls = []

        def watch(function):
            def call(hidden, *args, **kwargs):
                out = function(hidden, *args, **kwargs)
                kind = "ple" if kwargs.get("dilation", 1) > 1 else "linear_attn"
                calls.append(kind)
                self.put(f"{prefix}.{kind}.conv1d.out", out)
                return out
            return call
        try:
            for n, function in zip(names, real):
                setattr(m, n, watch(function))
            yield calls
        finally:
            for n, function in zip(names, real):
                setattr(m, n, function)

    def detach(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def flush(self, name):
        """One file per prompt, step and layer."""
        path = os.path.join(self.out, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_file(self.store, path + ".safetensors", metadata={"alias": json.dumps(self.alias)})
        size = sum(v.numel() * v.element_size() for v in self.store.values())
        self.store, self.alias, self.seen = {}, {}, {}
        return size


def cache_tensors(cache, layer):
    out = {}
    entry = cache.layers[layer]
    for attr in ("keys", "values", "conv_states", "recurrent_states", "compressed_states", "compression_tails"):
        value = getattr(entry, attr, None)
        if isinstance(value, torch.Tensor):
            out[attr] = value.clone()
        elif isinstance(value, dict):
            out.update({f"{attr}.{k}": v.clone() for k, v in value.items() if isinstance(v, torch.Tensor)})
        elif isinstance(value, (list, tuple)):
            out.update({f"{attr}.{i}": v.clone() for i, v in enumerate(value) if isinstance(v, torch.Tensor)})
    return out


def diff(a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    return {"max_abs": d.max().item(), "max_ref": b.abs().max().item(),
            "rel_l2": (d.norm() / b.norm().clamp_min(1e-30)).item()}


# The logits of a prompt with more rows than this are 248,320 wide each: the float32 copies that diff makes of
# all of them, for each variant, do not fit the card (2,300 rows: 2.3 GB for each copy).
MANY_ROWS = 512


def diff_rows(a, b, rows=128):
    """diff() over blocks of rows. Same three numbers, summed in float64."""
    most = most_ref = squares = squares_ref = 0.0
    for i in range(0, a.shape[0], rows):
        x, y = a[i:i + rows].float(), b[i:i + rows].float()
        d = (x - y).abs()
        most, most_ref = max(most, d.max().item()), max(most_ref, y.abs().max().item())
        squares += d.double().square().sum().item()
        squares_ref += y.double().square().sum().item()
    return {"max_abs": most, "max_ref": most_ref, "rel_l2": squares ** 0.5 / max(squares_ref ** 0.5, 1e-30)}


# --- the sweep -----------------------------------------------------------------------------


class Run:
    def __init__(self, prompt, name, ids, cache, image=None):
        """`image`: an image_prompts.RunImages, for a prompt with images."""
        self.prompt, self.variant, self.ids, self.cache, self.image = prompt, name, ids, cache, image


def sweep(model, loader, table, runs, step, capture, report, layers):
    """Qwen4MoeTextModel.forward plus the LM head, for many runs at once, layer by layer."""
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

    text = model.model
    for run in runs:
        with variant(run.variant, model):
            embeds = text.embed_tokens(run.ids)
            past = run.cache.get_seq_length()
            if run.image is None:
                position = torch.arange(embeds.shape[1], device=DEV) + past
                position = position.view(1, 1, -1).expand(3, 1, -1)
            else:
                # The vectors of the images and the positions on three axes, from the model's own functions.
                embeds, position = run.image.begin(step, run.ids, embeds, run.cache)
            mask_args = dict(config=model.config, inputs_embeds=embeds, attention_mask=None, cache=run.cache)
            run.mask = create_compression_mask(**mask_args)
            run.conv_mask = create_recurrent_attention_mask(**mask_args)
            assert run.conv_mask is None
            run.position = text.rotary_emb(embeds, position)
            run.hidden = embeds.repeat(1, 1, model.config.hc_count)
            if run.variant == "base" and capture:
                more = () if run.image is None else run.image.saved(step, position).items()
                for key, value in (("input_ids", run.ids), ("embeds", embeds), ("cos", run.position[0]),
                                   ("sin", run.position[1]), ("mask", run.mask), *more):
                    capture.put(key, value)
                report["bytes"] += capture.flush(f"{run.prompt}/{step}/inputs")

    for i in range(layers):
        started = time.time()
        layer = text.layers[i]
        prefix = f"model.layers.{i}."
        loader.load(prefix, skip=("ngram_embedding.",))
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = table
        loaded = time.time()
        base = {}
        for run in runs:
            hooked = capture if run.variant == "base" else None
            experts_io = []
            grab = layer.mlp.experts.register_forward_hook(lambda _, a, o: experts_io.append((a, o)))
            if hooked:
                hooked.attach(layer, f"layers.{i}")
            watch = hooked.convolutions(f"layers.{i}") if hooked else contextlib.nullcontext([])
            with variant(run.variant, model), watch as calls:
                run.hidden = layer(run.hidden, position_embeddings=run.position, attention_mask=run.mask,
                                   conv_mask=run.conv_mask, cache=run.cache, ple_input_ids=run.ids)
            if hooked:
                assert calls == ["ple"] * (layer.ple is not None) + [
                    "linear_attn"] * (layer.layer_type == "linear_attention"), calls
            grab.remove()
            where = {"prompt": run.prompt, "step": step, "layer": i}
            states = cache_tensors(run.cache, i)
            need = {"conv_states.0", "recurrent_states.0"} if layer.layer_type == "linear_attention" else {
                "keys", "values", "compressed_states.indexer", "compression_tails.indexer"}
            if layer.ple is not None:
                need |= {"conv_states.1", "conv_states.2"}
            assert need <= set(states), (i, sorted(states))
            if hooked:
                hooked.detach()
                if layer.ple is not None:
                    hooked.put("ple.raw_rows", table.last_raw)
                for key, value in states.items():
                    hooked.put(f"cache.{key}", value)
                report["bytes"] += hooked.flush(f"{run.prompt}/{step}/layer_{i:02d}")
            if run.variant == "base":
                base[run.prompt] = run.hidden, states
                # The same block on the same input, computed two other ways.
                (hidden, index, weights), out = experts_io[0]
                for name, quantize in (("emulated", True), ("noact", False)):
                    other = plain_experts(layer.mlp.experts, hidden, index, weights, quantize)
                    report["experts_block"].append({**where, "variant": name, **diff(other, out)})
            elif run.prompt in base:
                ref, ref_states = base[run.prompt]
                entry = {**where, "variant": run.variant, **diff(run.hidden, ref)}
                assert {k: v.shape for k, v in states.items()} == {k: v.shape for k, v in ref_states.items()}
                entry["states"] = {k: diff(v, ref_states[k])["rel_l2"] for k, v in states.items()}
                report["layers"].append(entry)
        loader.unload(prefix)
        torch.cuda.empty_cache()
        print(f"{step} layer {i} load {loaded - started:.1f}s run {time.time() - loaded:.1f}s "
              f"peak {torch.cuda.max_memory_allocated() >> 20} MiB", flush=True)

    logits, base = {}, {}
    for run in runs:
        with variant(run.variant, model):
            if run.variant == "base" and capture:
                capture.attach(text.hyper_connection_mixer, "hyper_connection_mixer")
            last = text.hyper_connection_mixer(run.hidden)
            out = model.lm_head(last)[0]
        if run.variant == "base":
            base[run.prompt] = out
            if capture:
                capture.detach()
                capture.put("last_hidden", last)
                capture.put("logits", out)
                report["bytes"] += capture.flush(f"{run.prompt}/{step}/final")
        # Only a prompt with images: the text runs (reference64, long_blocks, ...) keep what they had.
        many = run.image is not None and out.shape[0] > MANY_ROWS
        # Only the last row is used from here on; a long prompt keeps just that, and its base logits for the diffs.
        logits[run.prompt, run.variant] = out[-1:].clone() if many else out
        top = out[-1].float().log_softmax(-1).topk(20)
        # argmax of the raw logits is the token everywhere; topk may order exact ties differently.
        entry = {"prompt": run.prompt, "step": step, "variant": run.variant, "token": out[-1].argmax().item(),
                 "gap": (top.values[0] - top.values[1]).item(),
                 "top": list(zip(top.indices.tolist(), top.values.tolist())),
                 "size": out.shape[-1], "finite": bool(torch.isfinite(out).all())}
        if run.variant != "base" and run.prompt in base and base[run.prompt].shape == out.shape:
            entry["logits_all"] = (diff_rows if many else diff)(out, base[run.prompt])
            entry["logits_last"] = diff(out[-1], base[run.prompt][-1])
            entry["same_token_at"] = [int((out.argmax(-1) == base[run.prompt].argmax(-1)).sum()), out.shape[0]]
        report["logits"].append(entry)
    return logits


def prepare(layers):
    model, quantizer, config = build(layers)
    ckpt = Checkpoint()
    loader = Loader(model, quantizer, ckpt)
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config).to(DEV)
    for prefix in ("model.embed_tokens.", "model.hyper_connection_mixer.", "lm_head."):
        loader.load(prefix)
    return model, loader, ckpt, config


def build(layers):
    """The meta model cut to the first layers. Fewer than 40 also drops the PLE table."""
    if layers >= 40:
        return check_names.build_meta_model()
    from transformers import AutoConfig
    real = AutoConfig.from_pretrained

    def cut(*args, **kwargs):
        config = real(*args, **kwargs)
        shorten(config.text_config, layers)
        return config
    AutoConfig.from_pretrained = cut
    try:
        return check_names.build_meta_model()
    finally:
        AutoConfig.from_pretrained = real


def shorten(text_config, layers):
    text_config.num_hidden_layers = layers
    text_config.layer_types = text_config.layer_types[:layers]
    text_config.ple_layer_ids = []


def stream(args):
    from transformers import DynamicCache

    torch.manual_seed(0)
    started = time.time()
    model, loader, ckpt, config = prepare(args.layers)
    table = None
    if args.layers >= 40:
        table = MappedTable(ckpt, ngram_ids.PREFIX + "ngram_embedding.")
    prompts = json.load(open(args.prompts))
    if args.only:
        prompts = [p for p in prompts if p["name"] in args.only.split(",")]
    report = {"layers": [], "experts_block": [], "logits": [], "bytes": 0}
    capture = Capture(args.out, BLOCK_KEYS.fullmatch if getattr(args, "keep", "all") == "layers" else None)

    def ids(values):
        return torch.tensor([values], device=DEV)

    # Prompts with images: the vectors come from the card, and every run gets its own model-side stand-in,
    # because the delta of the prefill is kept in it for the cached step.
    images = {}
    for p in prompts:
        if p.get("images"):
            if not getattr(args, "images", None):
                raise SystemExit(f"{p['name']} has images: give --images <the card of vision.py make>")
            images[p["name"]] = image_prompts.Images(p["ids"], p["images"], args.images)
    if getattr(args, "images", None) and not images:
        raise SystemExit("--images is given and no prompt has images")
    settings = json.load(open(f"{CKPT}/config.json")) if images else None

    def image_of(name):
        return image_prompts.torch_run(images[name], settings, DEV) if name in images else None

    if images:
        report["images"] = {
            "card": args.images,
            "vectors_from": "<card>/<image>/merger.safetensors, key out: what vision.py make saved of the encoder",
            "positions_from": "Qwen4MoeModel.compute_3d_position_ids of Transformers (get_rope_index, get_vision_position_ids)",
            "prompts": {name: img.entries for name, img in images.items()}}
    runs = [Run(p["name"], v, ids(p["ids"]), DynamicCache(config=config), image_of(p["name"]))
            for p in prompts for v in VARIANTS[:args.variants]]
    logits = sweep(model, loader, table, runs, "prefill", capture, report, args.layers)
    for p in prompts:
        deltas = {run.image.delta() for run in runs if run.prompt == p["name"] and run.image}
        if deltas:
            assert len(deltas) == 1, deltas
            p["rope_delta"] = deltas.pop()
    write_report(args, report, prompts, started)

    # One cached step. Every variant gets the token `base` chose, so the steps stay comparable.
    first = {p["name"]: logits[p["name"], "base"][-1].argmax().item() for p in prompts}
    for run in runs:
        run.ids = ids([first[run.prompt]])
    logits = sweep(model, loader, table, runs, "decode", capture, report, args.layers)

    # The same step without a cache, as a check of the cached one.
    full = [Run(p["name"], "base", ids(p["ids"] + [first[p["name"]]]), DynamicCache(config=config), image_of(p["name"]))
            for p in prompts]
    again = sweep(model, loader, table, full, "full", None, report, args.layers)
    report["cached_vs_full"] = {p["name"]: {
        **diff(logits[p["name"], "base"][-1], again[p["name"], "base"][-1]),
        "tokens": [logits[p["name"], "base"][-1].argmax().item(), again[p["name"], "base"][-1].argmax().item()]}
        for p in prompts}
    write_report(args, report, prompts, started)
    if images:
        # The near tie of margins.py reads run.json, which was just written.
        report["first_token"] = image_prompts.first_tokens(args.out, set(images))
        write_report(args, report, prompts, started)
        for name, steps in report["first_token"].items():
            for step, e in steps.items():
                tie = "NEAR_TIE" if e["near_tie"] else "unknown" if e["near_tie"] is None else "clear"
                print(f"FIRST_TOKEN {name} {step} token {e['token']} gap {e['gap']:.4f} {tie}")
    print("STREAM_DONE", round(time.time() - started), "s", report["bytes"] >> 20, "MiB saved")


def write_report(args, report, prompts, started):
    import kernels
    import transformers
    import triton

    from transformers.integrations.finegrained_fp8 import load_finegrained_fp8_kernel

    here = os.path.dirname(os.path.abspath(__file__))
    kernel = os.path.dirname(sys.modules[load_finegrained_fp8_kernel().matmul.__module__].__file__)
    report["run"] = {
        "command": sys.argv, "layers": args.layers, "seconds": time.time() - started,
        "transformers": transformers.__version__, "torch": torch.__version__, "triton": triton.__version__,
        "kernels": kernels.__version__, "gpu": torch.cuda.get_device_name(0),
        "peak_vram_mib": torch.cuda.max_memory_allocated() >> 20,
        "fp8_kernel": {n: hashlib.sha256(open(os.path.join(kernel, n), "rb").read()).hexdigest()
                       for n in sorted(os.listdir(kernel)) if n.endswith(".py")},
        "fp8_kernel_path": kernel,
        "scripts": {n: hashlib.sha256(open(f"{here}/{n}", "rb").read()).hexdigest()
                    for n in ("reference.py", "check_names.py", "ngram_ids.py",
                              *(("image_prompts.py", "margins.py") if getattr(args, "images", None) else ()))},
        "prompts": prompts,
    }
    with open(os.path.join(args.out, "run.json"), "w") as f:
        json.dump(report, f)


# --- the loader check ----------------------------------------------------------------------


def official(args):
    """from_pretrained on the first layers; saves weights and layer outputs."""
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    full = AutoConfig.from_pretrained(CKPT)
    config = full.text_config
    config.quantization_config = copy.deepcopy(full.quantization_config)
    shorten(config, args.layers)
    model = Qwen4MoeForCausalLM.from_pretrained(CKPT, config=config, dtype="auto", device_map={"": 0},
                                               use_kernels=False).eval()  # no optimized stand-ins for layer code
    digests = {k: [str(v.dtype), hashlib.sha256(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
                                                .numpy().tobytes()).hexdigest()]
               for k, v in model.state_dict().items()}
    out = {}
    for p in json.load(open(args.prompts)):
        seen = []
        hooks = [layer.register_forward_hook(lambda _, a, o: seen.append(o)) for layer in model.model.layers]
        step = model(input_ids=torch.tensor([p["ids"]], device=DEV), use_cache=True)
        nxt = step.logits[:, -1:].argmax(-1)
        out[f"{p['name']}.prefill.logits"] = step.logits[0].cpu().contiguous()
        step = model(input_ids=nxt, cache=step.cache, use_cache=True)
        out[f"{p['name']}.decode.logits"] = step.logits[0].cpu().contiguous()
        for h in hooks:
            h.remove()
        for i, value in enumerate(seen):
            name = "prefill" if i < args.layers else "decode"
            out[f"{p['name']}.{name}.layer_{i % args.layers:02d}"] = value.cpu().contiguous()
    os.makedirs(args.out, exist_ok=True)
    save_file(out, f"{args.out}/official.safetensors")
    json.dump(digests, open(f"{args.out}/official_weights.json", "w"))
    print("OFFICIAL_DONE", len(digests), "weights", len(out), "tensors")


def compare(args):
    """args.out holds a stream run and an official run of the same layers."""
    model, loader, _, _ = prepare(args.layers)
    want = json.load(open(f"{args.out}/official_weights.json"))
    bad = sorted(set(want) ^ set(loader.meta))
    for target in loader.meta:
        value = loader.tensor(target)
        got = hashlib.sha256(value.cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        if want.get(target) != [str(value.dtype), got]:
            bad.append(target)
    print("weights compared", len(want), "different", bad[:10], len(bad))
    worst = 0.0
    with safe_open(f"{args.out}/official.safetensors", "pt") as off:
        keys = list(off.keys())
        for key in keys:
            name, step, what = key.split(".")
            file, entry = ("final", "logits") if what == "logits" else (what, f"layers.{int(what[6:])}.out")
            with safe_open(f"{args.out}/{name}/{step}/{file}.safetensors", "pt") as mine:
                entry = json.loads(mine.metadata()["alias"]).get(entry, entry)
                a, b = mine.get_tensor(entry), off.get_tensor(key)
            if not torch.equal(a, b):
                worst = max(worst, diff(a, b)["max_abs"])
                bad.append(key)
                print("differs", key, diff(a, b))
    print("activations compared", len(keys), "worst", worst)
    print("COMPARE_OK" if not bad else "COMPARE_BAD")
    return 1 if bad else 0


class StandInCache:
    """What compute_3d_position_ids asks of a cache: how many tokens it holds."""

    def __init__(self, length):
        self.length = length

    def get_seq_length(self):
        return self.length


def check_positions(args, modeling=None):
    """The model's own functions, as image_prompts.OfficialModel calls them, against the positions that
    `vision.py make` saved: it made them with get_rope_index on the same prompts (vision.CASES) and the
    three tokens after each at index + delta. No card, no checkpoint weights; needs the checkpoint's config.json.
    `modeling` is for tests, as in OfficialModel."""
    import vision

    settings = json.load(open(f"{CKPT}/config.json"))
    with safe_open(f"{args.images}/positions.safetensors", "pt") as f:
        kept = {k: f.get_tensor(k) for k in f.keys()}
    rows, bad = {}, []
    for name, (grids, starts, total) in vision.CASES.items():
        ids, kinds = vision.prompt_with(grids, starts, total)
        assert torch.equal(ids, kept[f"{name}.ids"]), f"{name}: another prompt than the one vision.py saved"
        if not grids:
            print(name, "no image: the forward leaves the positions to the text model, one dimension")
            continue
        model = image_prompts.OfficialModel(settings, modeling)
        got = model.positions(ids[None], torch.zeros(1, total, 1), StandInCache(0), torch.tensor(grids), kinds[None])
        ok = torch.equal(got[:, 0], kept[f"{name}.positions"][:, :total]) and model.delta() == int(kept[f"{name}.delta"][0])
        # The cached steps: the positions the model gives for the three tokens that follow.
        for k in range(3):
            step = model.positions(ids[:1][None], torch.zeros(1, 1, 1), StandInCache(total + k))
            ok = ok and torch.equal(step[:, 0, 0], kept[f"{name}.positions"][:, total + k])
        rows[name] = {"tokens": total, "delta": model.delta(), "same": bool(ok)}
        print(name, rows[name])
        if not ok:
            bad.append(name)
    Path(args.out, "check_positions.json").write_text(json.dumps(rows, indent=1))
    print("POSITIONS_OK" if rows and not bad else "POSITIONS_BAD", len(rows), "cases", bad)
    return 1 if bad or not rows else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["stream", "official", "compare", "check-positions"])
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--prompts")
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", default="")
    parser.add_argument("--variants", type=int, default=len(VARIANTS))
    parser.add_argument("--images", help="the folder `vision.py make` left: vectors for the prompts that have images; "
                        "for check-positions the same folder")
    parser.add_argument("--keep", choices=["all", "layers"], default="all",
                        help="stream: layers saves only the output of each layer, the caches and the ends of the run")
    args = parser.parse_args()
    if args.mode != "check-positions" and not args.prompts:
        parser.error("--prompts is required")
    if args.mode == "check-positions" and not args.images:
        parser.error("check-positions needs --images <card>")
    os.makedirs(args.out, exist_ok=True)
    with torch.inference_mode():
        return {"stream": stream, "official": official, "compare": compare, "check-positions": check_positions}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
