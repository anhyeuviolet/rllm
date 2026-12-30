"""Compare what the Transformers model expects with what the checkpoint holds. Reads headers only.

The model is built on the meta device with the FP8 modules the quantizer installs, every
checkpoint name goes through the library's own renaming rules, and the result is compared
with the model's state dict by name, shape and dtype. A card must be visible: without one
the quantizer switches to BF16. Ends with the three stored N-gram tensors against the
values the library derives.
"""
import collections
import json
import os
import re
import struct
import sys

import torch

CKPT = os.environ.get("CKPT", "/ckpt")
DTYPE = {"F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}


def headers():
    out = {}
    for shard in sorted(set(json.load(open(f"{CKPT}/model.safetensors.index.json"))["weight_map"].values())):
        with open(f"{CKPT}/{shard}", "rb") as f:
            head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for name, t in head.items():
            if name != "__metadata__":
                out[name] = (tuple(t["shape"]), DTYPE[t["dtype"]], shard)
    return out


def build_meta_model():
    """The text-only model on the meta device, as from_pretrained prepares it before loading."""
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
    from transformers.quantizers.auto import get_hf_quantizer

    full = AutoConfig.from_pretrained(CKPT)
    config = full.text_config
    config.quantization_config = full.quantization_config
    quantizer, config, _ = get_hf_quantizer(config, None, {"": 0}, True, {})
    assert not quantizer.quantization_config.dequantize, "the quantizer fell back to BF16"
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM._from_config(config, dtype=torch.bfloat16)
    quantizer.preprocess_model(model=model, device_map={"": 0}, dtype=torch.bfloat16,
                               checkpoint_files=None)
    return model.eval(), quantizer, config


def main():
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

    ckpt = headers()
    model, quantizer, config = build_meta_model()
    expected = {k: (tuple(v.shape), v.dtype) for k, v in model.state_dict().items()}
    print("checkpoint tensors", len(ckpt), "| model tensors", len(expected))
    print("layer types", collections.Counter(config.layer_types), "| experts impl",
          config._experts_implementation, "| attention", config._attn_implementation)

    transforms = get_model_conversion_mapping(model, None, quantizer)
    renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
    converters = [t for t in transforms if isinstance(t, WeightConverter)]
    prefix = model.base_model_prefix
    groups = collections.defaultdict(list)
    for name in ckpt:
        target, _ = rename_source_key(name, renamings, converters, prefix, expected)
        groups[target].append(name)

    ignored = [re.compile(p) for p in model._keys_to_ignore_on_load_unexpected]
    missing = sorted(set(expected) - set(groups))
    extra = {t: n for t, n in groups.items() if t not in expected}
    unexplained = [n for t, names in extra.items() for n in names
                   if not any(p.search(t) or p.search(n) for p in ignored)]
    skipped = collections.Counter(re.sub(r"\d+", "#", ".".join(n.split(".")[:2])) for ns in extra.values() for n in ns)
    print("missing from the checkpoint:", missing)
    print("not used by the text model:", dict(skipped), "| unexplained:", unexplained[:10], len(unexplained))

    bad = []
    sources = 0
    for target, names in groups.items():
        if target not in expected:
            continue
        sources += len(names)
        shape, dtype = expected[target]
        have = sum(torch.Size(ckpt[n][0]).numel() for n in names)
        kinds = {ckpt[n][1] for n in names}
        if have != torch.Size(shape).numel() or (len(names) == 1 and ckpt[names[0]][0] != shape):
            bad.append((target, shape, have))
        if kinds != {dtype}:
            print("dtype differs:", target, "model", dtype, "checkpoint", kinds)
    print("checkpoint tensors consumed:", sources, "| size mismatches:", bad[:5], len(bad))
    print("merged:", collections.Counter(len(n) for t, n in groups.items() if t in expected))

    from safetensors import safe_open
    same = True
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m
    emb = model.model.layers[1].ple.ple_embedding
    derived = {
        "layer_multipliers": m._build_layer_multipliers(emb.unigram_vocab_size, emb.ngram_size, 0, emb.seed).tolist(),
        "ngram_heads_vocab_sizes": emb.head_vocab_sizes,
        "ngram_heads_offsets": emb.head_offsets,
    }
    for key, want in derived.items():
        name = next(n for n in ckpt if n.startswith("model.") and n.endswith("ple_embedding." + key))
        with safe_open(f"{CKPT}/{ckpt[name][2]}", "pt") as f:
            got = f.get_tensor(name).tolist()
        print(name, "equal" if got == want else f"DIFFERENT {got} {want}")
        same &= got == want
    ok = same and not missing and not unexplained and not bad
    print("NAMES_OK" if ok else "NAMES_BAD")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
