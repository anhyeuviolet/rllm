"""Checks checkpoint-manifest's products against a second reader.

check_manifest.py <checkpoint> [<out dir>]; standard library only. Without an out directory it
prints the second reader's totals. Reads the headers itself, and knows nothing of the Rust code.
"""
import collections
import glob
import json
import os
import re
import struct
import sys

import ngram_ids

TABLE = re.compile(r"ngram_embedding\.shard_(\d+)\.weight$")


def unique(pairs):
    out = dict(pairs)
    assert len(out) == len(pairs), "a key appears twice"
    return out


def scan(ckpt):
    tensors, files = {}, {}
    for path in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
        name = os.path.basename(path)
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size), object_pairs_hook=unique)
        header.pop("__metadata__", None)
        files[name] = os.path.getsize(path), 8 + size
        for key, e in header.items():
            assert key not in tensors, key
            begin, end = e["data_offsets"]
            tensors[key] = name, e["dtype"], e["shape"], begin, 8 + size + begin, end - begin
    return tensors, files


def group(name):
    if name.startswith("model.visual."):
        return "vision"
    if name.startswith("mtp."):
        return "mtp"
    if TABLE.search(name):
        return "table"
    if ".mlp.experts." in name:
        return "expert scales" if name.endswith("_scale_inv") else "experts"
    return "other text"


def main():
    ckpt = sys.argv[1]
    tensors, files = scan(ckpt)
    totals = collections.Counter()
    for name, t in tensors.items():
        totals[group(name)] += t[5]
    print(len(tensors), "tensors,", sum(s for s, _ in files.values()), "file bytes,", dict(totals))
    print("on the card:", sum(totals[g] for g in ("experts", "expert scales", "other text")))
    if len(sys.argv) < 3:
        return
    out = sys.argv[2]
    manifest = json.load(open(f"{out}/manifest.json"))
    placement = json.load(open(f"{out}/placement.json"))

    # The manifest, tensor by tensor and file by file.
    got = {t["name"]: (t["file"], t["dtype"], t["shape"], t["offset"], t["file_offset"], t["bytes"]) for t in manifest["tensors"]}
    assert len(got) == len(manifest["tensors"]) and got == tensors
    shards = {f["file"]: (f["bytes"], f["payload_start"]) for f in manifest["files"] if f["file"].endswith(".safetensors")}
    assert shards == files
    for name, (size, start) in files.items():
        assert size == start + sum(t[5] for t in tensors.values() if t[0] == name), name
    roles = {t["name"]: t["role"] for t in manifest["tensors"]}
    assert {n for n, r in roles.items() if r in ("vision", "mtp")} == {n for n in tensors if group(n) in ("vision", "mtp")}
    for t in manifest["tensors"]:
        found = re.search(r"layers\.(\d+)\.", t["name"]) if t["role"] not in ("vision", "mtp") else None
        assert t["layer"] == (int(found.group(1)) if found else None), t
        found = re.search(r"\.mlp\.experts\.(\d+)\.", t["name"]) if found else None
        assert t["expert"] == (int(found.group(1)) if found else None), t
        # Every text tensor in FP8 has a stored scale, and nothing else does.
        assert (t["scale"] is not None) == (t["dtype"] == "F8_E4M3" and t["role"] != "mtp"), t
        assert t["scale"] is None or t["scale"] in tensors, t
    print("MANIFEST_OK")

    # The PLE map at its edges, from the constants as a third script reads them.
    multipliers, sizes, offsets = ngram_ids.constants(ckpt)
    table = manifest["ple_table"]
    assert (table["multipliers"], table["head_rows"], table["head_offsets"]) == (multipliers, sizes, offsets)
    parts = {int(TABLE.search(n).group(1)): t for n, t in tensors.items() if TABLE.search(n)}
    stored = sum(t[2][0] for t in parts.values())
    assert sorted(parts) == list(range(table["shards"]))
    assert all(t[2] == [table["rows_per_shard"], table["row_bytes"]] for t in parts.values())
    assert table["used_rows"] == offsets[-1] + sizes[-1]
    print("PLE_OK rows", stored, "padding", stored - table["used_rows"])

    # The copies: each text tensor once, from its own bytes, nothing overlapping on the card.
    # The host keeps the table and the integer hash constants, by this reader's own rules.
    kept = {n for n, t in tensors.items() if group(n) == "table" or (group(n) == "other text" and t[1] == "I64")}
    assert len(kept) == len(parts) + 3
    text = {n for n in tensors if group(n) not in ("vision", "mtp")}
    copies = placement["copies"]
    assert len(copies) == len({c["tensor"] for c in copies}) and {c["tensor"] for c in copies} == text - kept
    page = placement["chosen_page_bytes"]
    layout = next(l for l in placement["layouts"] if l["page_bytes"] == page)
    first = {r["region"]: r for r in layout["regions"]}
    spans = []
    for c in copies:
        t = tensors[c["tensor"]]
        assert (c["file"], c["file_offset"], c["bytes"]) == (t[0], t[4], t[5]), c
        at = c["page"] * page + c["page_offset"]
        region = first[c["region"]]
        assert at == region["first_page"] * page + c["region_offset"] and at % 256 == 0, c
        assert at + c["bytes"] <= (region["first_page"] + region["pages"]) * page, c
        spans.append((at, at + c["bytes"]))
    spans.sort()
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    for name in ("weights.dense", "weights.experts"):
        asked = sum(c["bytes"] for c in copies if c["region"] == name)
        last = max(c["region_offset"] + c["bytes"] for c in copies if c["region"] == name)
        assert first[name]["requested_bytes"] == asked and first[name]["pages"] == -(-last // page), name
    for tier in layout["tiers"]:
        regions = [r for r in layout["regions"] if r["tier"] == tier["tier"]]
        assert sum(r["pages"] for r in regions) == tier["used_pages"] <= tier["pages"]
        assert sum(r["requested_bytes"] + r["padding_bytes"] for r in regions) == tier["used_bytes"] == tier["used_pages"] * page
        assert tier["pages"] == (tier["total_bytes"] - tier["headroom_bytes"]) // page
    copied = sum(c["bytes"] for c in copies)
    assert copied + sum(tensors[n][5] for n in kept) == sum(tensors[n][5] for n in text)
    print("PLACEMENT_OK", copied, "bytes copied, page", page)


if __name__ == "__main__":
    main()
