"""N-gram row IDs of the PLE table, computed without Transformers or torch.

ids(tokens, constants) is the answer key for the Rust lookup. Rules:
  - history resets after EOS (one id, 248044): positions before the segment read as EOS
  - products are 64-bit and wrap as SIGNED integers, the remainder is never negative
    (rem_euclid in Rust)
  - heads 0-7 mix two tokens, heads 8-15 three; each head adds its own offset
Usage: ngram_ids.py <ckpt> <prompts.json> <out.json>
"""
import json
import struct
import sys

EOS = 248044
PREFIX = "model.language_model.layers.1.ple.ple_embedding."


def read_i64(ckpt, name):
    shard = json.load(open(f"{ckpt}/model.safetensors.index.json"))["weight_map"][name]
    with open(f"{ckpt}/{shard}", "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        entry = json.loads(f.read(size))[name]
        assert entry["dtype"] == "I64", entry
        begin, end = entry["data_offsets"]
        f.seek(8 + size + begin)
        return list(struct.unpack(f"<{(end - begin) // 8}q", f.read(end - begin)))


def constants(ckpt):
    return [read_i64(ckpt, PREFIX + n) for n in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")]


def wrap(value):
    value &= (1 << 64) - 1
    return value - (1 << 64) if value >> 63 else value


def ids(tokens, consts, eos=EOS):
    multipliers, sizes, offsets = consts
    rows = []
    segment = 0  # first position of the current segment; an EOS belongs to the segment it ends
    for pos in range(len(tokens)):
        if pos and tokens[pos - 1] == eos:
            segment = pos
        window = [tokens[pos - back] if pos - back >= segment else eos for back in range(3)]
        mixed = wrap(window[0] * multipliers[0])
        row = []
        for order in (2, 3):
            mixed ^= wrap(window[order - 1] * multipliers[order - 1])
            first = (order - 2) * 8
            row += [mixed % sizes[h] + offsets[h] for h in range(first, first + 8)]
        rows.append(row)
    return rows


if __name__ == "__main__":
    ckpt, prompts, out = sys.argv[1:4]
    consts = constants(ckpt)
    result = {p["name"]: ids(p["ids"], consts) for p in json.load(open(prompts))}
    flat = [i for rows in result.values() for row in rows for i in row]
    assert 0 <= min(flat) and max(flat) < consts[2][-1] + consts[1][-1]
    json.dump(result, open(out, "w"))
    print({k: len(v) for k, v in result.items()}, "min", min(flat), "max", max(flat))
