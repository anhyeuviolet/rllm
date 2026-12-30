"""What FP8 keys and values cost the attention blocks of the reference, without any kernel of rllm.

  fp8_kv.py <long_prompts.json> <out dir> [names]

The cache takes K and V through fp8_codec before it appends them, so every query reads the
squeezed ones, its own token included, as it will in rllm. The indexer keeps its own BF16 keys.
Each prompt is read in chunks of 2,048 tokens and then one cached token. Two measurements, with
the arithmetic of tolerance.py (`measure`: rel_l2 and max_abs / max_ref of the whole step):

  block  every attention block gets the input of the base run, as when the limits were made.
         Only here the limit of self_attn.out (0.020) applies. The groups must not change.
  chain  a whole run with squeezed K and V in all layers, so errors add up, and so may the
         selected groups change. There is no limit for it: on long prompts valid computations
         differ as much (diagnose_long.py). Compare it with the rows of `alt`.

`alt` is the other valid computation of reference.py with a BF16 cache, as a yardstick.

Checks, any of which makes the run BAD: fp8_codec on this device gives the answer key; a cache
of the same class that changes nothing repeats the base block bit for bit; the cache holds
exactly the squeezed K and V of the base, for all chunks; the attention function of the cached
step got the K and V of the cache, its own token included; the groups of the block measurement,
and those of the first attention layer of the chain, are the groups of the base; that layer
gives the same output in both measurements.

Writes fp8_kv.json and the tables of fp8_table.py. A scheme beyond the limit is a result, not a
failed check. fp4_kv.py is the same with the 4-bit formats of fp4_codec.py.
"""
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import fp8_codec as codec
import fp8_table
import reference as ref
from tolerance import measure

CHUNK = 2048
TOKENS = 750_000
NAME = "fp8_kv"


class Engine:
    """The checkpoint, one layer on the card at a time."""
    def __init__(self):
        self.model, self.loader, ckpt, self.config = ref.prepare(40)
        self.table = ref.MappedTable(ckpt, ref.ngram_ids.PREFIX + "ngram_embedding.")

    def load(self, i):
        self.loader.load(f"model.layers.{i}.", skip=("ngram_embedding.",))
        layer = self.model.model.layers[i]
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = self.table
        return layer

    def unload(self, i):
        self.loader.unload(f"model.layers.{i}.")


def cache_of(config, change):
    """A cache whose attention layers store and return `change` of every new K and V."""
    from transformers import DynamicCache
    from transformers.cache_utils import DynamicCompressedLayer

    class Squeezed(DynamicCompressedLayer):
        def update(self, keys, values, *args, **kwargs):
            return super().update(change(keys), change(values), *args, **kwargs)

    cache = DynamicCache(config=config)
    for i, layer in enumerate(cache.layers):
        if type(layer) is DynamicCompressedLayer:
            cache.layers[i] = Squeezed()
    assert sum(isinstance(x, Squeezed) for x in cache.layers) == config.layer_types.count("indexed_attention") > 0
    return cache


def read(name):
    return lambda x: codec.squeeze(x, name)[2]


def schemes(config):
    assert config.head_dim % 128 == 0 and config.head_dim > 128
    return [f"fp8-{block}" for block in (config.head_dim, 128, 32)] + ["nvfp4-16"]


def memory(config, tokens=TOKENS):
    """MiB for `tokens` tokens, all attention layers: the scales, and K, V, scales and index."""
    layers = config.layer_types.count("indexed_attention")
    values = 2 * config.num_key_value_heads * config.head_dim
    index = config.indexer_kv_heads * config.indexer_head_dim * 2 / config.indexer_compress_ratio

    def mib(a_token):
        return a_token * layers * tokens / 2**20
    out = {"bf16": {"scales_mib": 0.0, "total_mib": mib(2 * values + index)}}
    for name in schemes(config):
        payload, scales = codec.extra_bytes(name, values)
        out[name] = {"scales_mib": mib(scales), "total_mib": mib(payload + scales + index)}
    return out


class Chain:
    """One way to read a prompt from start to end."""
    def __init__(self, name, variant, cache, hidden):
        self.name, self.variant, self.cache, self.hidden = name, variant, cache, hidden
        self.calls, self.out, self.picks = [], [], []

    def through(self, engine, layer, spans, ids):
        """Every span through one layer. Keeps what its attention block got and gave."""
        self.calls, self.out, self.picks, outputs = [], [], [], []
        hooks = watch(layer.self_attn, self) if layer.layer_type == "indexed_attention" else []
        with ref.variant(self.variant, engine.model):
            for a, b in spans:
                hidden = self.hidden[:, a:b].to(ref.DEV)
                position = torch.arange(a, b, device=ref.DEV).view(1, 1, -1).expand(3, 1, -1)
                # What create_compression_mask returns without padding: counts 0..b.
                mask = torch.arange(0, b + 1, device=ref.DEV)[None]
                outputs.append(layer(hidden, position_embeddings=engine.model.model.rotary_emb(hidden, position),
                                     attention_mask=mask, conv_mask=None, cache=self.cache, ple_input_ids=ids[:, a:b]).cpu())
        for h in hooks:
            h.remove()
        self.hidden = torch.cat(outputs, 1)


def watch(block, into):
    def keep(_, args, kwargs, result):
        into.calls.append((args, kwargs))
        into.out.append(result[0])
    return [block.register_forward_hook(keep, with_kwargs=True),
            block.indexer.register_forward_hook(lambda _, args, result: into.picks.append(result[0]))]


class Replay:
    """The calls of the base run once more, on another cache."""
    def __init__(self, engine, block, calls, variant, cache):
        self.calls, self.out, self.picks, self.cache = [], [], [], cache
        hooks, self.seen = watch(block, self), None
        with ref.variant(variant, engine.model):
            real = F.scaled_dot_product_attention

            def attend(query, key, value, *args, **kwargs):
                self.seen = key, value
                return real(query, key, value, *args, **kwargs)
            F.scaled_dot_product_attention = attend  # ref.variant puts the original back
            for args, kwargs in calls:
                block(*args, **{**kwargs, "cache": cache})
        for h in hooks:
            h.remove()

    def reads(self, layer):
        """Whether the last call attended to exactly what the cache holds, its own token included.
        None when the attention function was not given one K and V a head and token."""
        held = layer.keys, layer.values
        if self.seen is None or any(s.shape[-2:] != h.shape[-2:] or s.shape[1] % h.shape[1]
                                    for s, h in zip(self.seen, held)):
            return None
        return all(torch.equal(bits(s), bits(h.repeat_interleave(s.shape[1] // h.shape[1], 1)))
                   for s, h in zip(self.seen, held))


def selection(picks, base, spans, config):
    """Queries with other groups than the base, groups they miss, and queries over the budget."""
    ratio, queries, groups, over = config.indexer_compress_ratio, 0, 0, 0
    for mine, other, (a, b) in zip(picks, base, spans, strict=True):
        def members(p):
            # Column 0 takes the -1 of unused places.
            return torch.zeros(len(p), b + 1, dtype=torch.bool, device=p.device).scatter_(1, p.long() + 1, True)[:, 1:]
        mine, other = members(mine), members(other)
        missing = (other & ~mine).sum(-1)
        assert torch.equal(mine.sum(-1), other.sum(-1)) and not (missing % ratio).any()
        queries += int((missing > 0).sum())
        groups += int(missing.sum()) // ratio
        over += int((torch.arange(a + 1, b + 1) // ratio > config.indexer_budget // ratio).sum())
    return {"queries": queries, "groups": groups, "over_budget": over}


def rows_of(a, b, limit):
    """rel_l2 of every position by itself, as a cached step would be measured. For information."""
    a, b = a[0].float(), b[0].float()
    each = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-30)
    return {"median": each.median().item(), "worst": each.max().item(), "beyond": int((each > limit).sum())}


def compare(run, base, layer, spans, config, limit):
    """One record a step: errors of the output, K and V at the new positions, and the groups."""
    records = []
    mine, other = run.cache.layers[layer], base.cache.layers[layer]
    last = spans[-1][0]
    for step, part, (a, b) in (("prefill", slice(0, -1), (0, last)), ("decode", slice(-1, None), (last, last + 1))):
        out, want = (torch.cat(x.out[part], 1) for x in (run, base))
        records.append({
            "step": step, "out": measure(out, want),
            "keys": measure(mine.keys[..., a:b, :], other.keys[..., a:b, :]),
            "values": measure(mine.values[..., a:b, :], other.values[..., a:b, :]),
            "groups": selection(run.picks[part], base.picks[part], spans[part], config),
            "rows": rows_of(out, want, limit)})
    return records


def bits(x):
    return x.contiguous().view(torch.int16)


def scales_of(x, name):
    """The E4M3 scales as numbers, whether `squeeze` gives them as those or as their bytes."""
    scale = codec.squeeze(x, name)[1]
    return (scale.view(torch.float8_e4m3fn) if scale.dtype == torch.uint8 else scale).float()


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def attention(engine, block, i, text, limit, problem):
    """Both measurements at attention layer `i`, after all chains have passed it."""
    config, spans, base = engine.config, text["spans"], text["chains"][0]
    first = i == config.layer_types.index("indexed_attention")
    records = []

    def add(name, mode, run):
        records.extend({"tokens": text["tokens"], "layer": i, "scheme": name, "mode": mode, **r}
                       for r in compare(run, base, i, spans, config, limit))

    held = base.cache.layers[i]
    again = Replay(engine, block, base.calls, "base", cache_of(config, lambda x: x))
    if not (same(again.out, base.out) and same(again.picks, base.picks)
            and torch.equal(bits(again.cache.layers[i].keys), bits(held.keys))):
        problem(f"layer {i}: the block does not repeat itself")
    add("alt", "block", Replay(engine, block, base.calls, "alt", cache_of(config, lambda x: x)))
    chains = {c.name: c for c in text["chains"][1:]}
    for name in schemes(config):
        run = Replay(engine, block, base.calls, "base", cache_of(config, read(name)))
        for kind in ("keys", "values"):
            mine, plain = getattr(run.cache.layers[i], kind), getattr(held, kind)
            if not torch.equal(bits(mine), bits(read(name)(plain))):
                problem(f"layer {i} {name}: the cache holds other {kind} than the squeezed ones")
            if torch.equal(bits(mine), bits(plain)):
                problem(f"layer {i} {name}: {kind} were not squeezed")
            if first:
                want = codec.read(bits(plain).cpu().numpy().view(np.uint16), name)
                if not np.array_equal(bits(mine).cpu().numpy().view(np.uint16), want):
                    problem(f"layer {i} {name}: {kind} differ from the answer key")
        reads = run.reads(run.cache.layers[i])
        if reads is None:
            print(f"NOTE layer {i} {name}: cannot see which K and V the attention read", flush=True)
        elif not reads:
            problem(f"layer {i} {name}: the attention read other K or V than the cache holds")
        add(name, "block", run)
        if codec.extra_bytes(name, 2)[0] == 1:
            # Values in 4 bits have an E4M3 scale. Without a scale for the whole tensor, very small or large blocks get a poor one.
            scale = torch.cat([scales_of(x, name) for x in (held.keys, held.values)])
            records[-2]["poor_scales"] = ((scale < 2.0**-6) | (scale >= codec.E4M3_MAX)).float().mean().item()
        if records[-1]["groups"]["queries"] or records[-2]["groups"]["queries"]:
            problem(f"layer {i} {name}: other groups with the same input, so the index was touched")
        if first and not (same(chains[name].out, run.out) and same(chains[name].picks, base.picks)):
            problem(f"layer {i} {name}: the first attention layer of the chain is not its block")
    for name, run in chains.items():
        add(name, "chain", run)
    return records


def final(engine, text):
    """How many best tokens each chain changes, and whether the one after the cached step does."""
    changed = {c.name: 0 for c in text["chains"][1:]}
    last = {}
    for a in range(0, text["tokens"], 256):
        best = {}
        for c in text["chains"]:
            with ref.variant(c.variant, engine.model):
                hidden = engine.model.model.hyper_connection_mixer(c.hidden[:, a:a + 256].to(ref.DEV))
                logits = engine.model.lm_head(hidden)[0]
            assert torch.isfinite(logits).all()
            best[c.name] = logits.argmax(-1)
        for name in changed:
            changed[name] += int((best[name] != best["base"]).sum())
            last[name] = bool(best[name][-1] == best["base"][-1])
    return [{"tokens": text["tokens"], "scheme": n, "best_changed": changed[n], "last_same": last[n]} for n in changed]


def measure_all(engine, prompts, limit, problem, chunk=CHUNK):
    """prompts: {name: ids}. Returns the records of the attention layers and of the logits."""
    config, model = engine.config, engine.model
    texts = []
    for name, ids in prompts.items():
        ids = torch.tensor([ids], device=ref.DEV)
        last = ids.shape[1] - 1
        spans = [(a, min(a + chunk, last)) for a in range(0, last, chunk)] + [(last, last + 1)]
        hidden = model.model.embed_tokens(ids).repeat(1, 1, config.hc_count).cpu()
        plain = partial(cache_of, config, lambda x: x)
        chains = [Chain("base", "base", plain(), hidden), Chain("alt", "alt", plain(), hidden)]
        chains += [Chain(n, "base", cache_of(config, read(n)), hidden) for n in schemes(config)]
        texts.append({"name": name, "ids": ids, "tokens": last + 1, "spans": spans, "chains": chains})
    records = []
    for i, kind in enumerate(config.layer_types):
        layer = engine.load(i)
        for text in texts:
            for chain in text["chains"]:
                chain.through(engine, layer, text["spans"], text["ids"])
            if kind == "indexed_attention":
                records += attention(engine, layer.self_attn, i, text, limit["rel_l2"], problem)
            for chain in text["chains"]:
                # Nothing reads this layer again.
                chain.cache.layers[i] = None
                chain.calls, chain.out, chain.picks = [], [], []
        engine.unload(i)
        torch.cuda.empty_cache()
        done = {r["scheme"]: round(r["out"][0], 5) for r in records
                if r["layer"] == i and r["mode"] == "block" and r["step"] == "prefill"}
        print("layer", i, "peak", torch.cuda.max_memory_allocated() >> 20, "MiB", done or "", flush=True)
    for length in {r["tokens"] for r in records}:
        over = sum(r["groups"]["over_budget"] for r in records if r["tokens"] == length)
        if not over:
            problem(f"{length} tokens never fill the budget, so the selection was not tested")
    return records, [r for text in texts for r in final(engine, text)]


@torch.inference_mode()
def main(prompts, out, names):
    import transformers

    torch.manual_seed(0)
    torch.set_num_threads(4)
    print("codec values checked on this device:", codec.self_check(ref.DEV), flush=True)
    # The lengths of long_blocks.py: one token less than a whole group.
    prompts = {p["name"]: p["ids"][:len(p["ids"]) // 4 * 4 - 1] for p in json.loads(prompts.read_text())
               if p["name"] in names}
    assert list(prompts) == names, (names, list(prompts))
    limit = json.loads(Path("/gold/tolerance.json").read_text())["blocks"]["self_attn.out"]["limit"]
    problems = []

    def problem(text):
        problems.append(text)
        print("PROBLEM", text, flush=True)

    engine = Engine()
    records, logits = measure_all(engine, prompts, limit, problem)
    report = {"limit": limit, "memory_tokens": TOKENS, "memory": memory(engine.config), "attention": records,
              "logits": logits, "problems": problems, "torch": torch.__version__, "transformers": transformers.__version__}
    (out / f"{NAME}.json").write_text(json.dumps(report, indent=1))
    text = fp8_table.render(report)
    (out / f"{NAME}.txt").write_text(text, encoding="utf-8")
    print(text)
    print(NAME.upper() + ("_BAD" if problems else "_RECORDED"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or ["long_4k", "long_16k"]))
