"""Independent R3 check. Only token IDs are provided to the model process."""
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np


def bf16(raw):
    return (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")


def saved(path, key, last=False):
    with path.open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        aliases = json.loads(header.get("__metadata__", {}).get("alias", "{}"))
        meta = header[aliases.get(key, key)]
        if meta["dtype"] != "BF16":
            raise ValueError(key)
        start, end = meta["data_offsets"]
        if last:
            if meta["shape"][-1] != 248320:
                raise ValueError("wrong vocabulary")
            start = end - 2 * 248320
        f.seek(start, 1)
        return bf16(f.read(end - start))


def rel(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("invalid tensor")
    return float(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-30))


def main():
    ref, out, baseline = map(Path, sys.argv[1:])
    names = json.loads((out / "names.json").read_text())
    inputs = json.loads((out / "ids.json").read_text())
    hashes = {}
    errors = []
    for j, name in enumerate(names):
        for step in ["prefill", "decode", "refill"]:
            filename = f"{j}-{step}.bf16"
            raw = (out / "first" / "data" / filename).read_bytes()
            if raw != (out / "repeat" / "data" / filename).read_bytes():
                raise ValueError(f"restart mismatch {filename}")
            if j == 3 and raw != (out / "first" / "data" / f"0-{step}.bf16").read_bytes():
                raise ValueError(f"A B C A mismatch {step}")
            key = f"{name}/{step}"
            hashes[key] = hashlib.sha256(raw).hexdigest()
            if step == "refill":
                continue
            folder = ref / name / step
            with (folder / "inputs.safetensors").open("rb") as f:
                header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
                start, end = header["input_ids"]["data_offsets"]
                f.seek(start, 1)
                ids = np.frombuffer(f.read(end - start), dtype="<i8").tolist()
            if ids != (inputs[j] if step == "prefill" else [prefill_token]):
                raise ValueError(f"{key}: input IDs differ from reference")
            actual = bf16(raw)
            expected = saved(folder / "final.safetensors", "logits", last=True)
            drift = rel(actual, expected)
            token, want = int(actual.argmax()), int(expected.argmax())
            near = name in ("one_token", "chat") and step == "prefill"
            if step == "prefill":
                prefill_token = token
            if token != want and not near:
                errors.append(key)
            layers = []
            for i in range(40):
                x = bf16((out / "first" / "data" / f"{j}-{step}-{i:02}.bf16").read_bytes())
                y = saved(folder / f"layer_{i:02}.safetensors", f"layers.{i}.out")
                layers.append(rel(x, y))
            print(key, "near" if near else "clear", token, "expected", want,
                  "logits rel_l2", drift, "layers", json.dumps(layers))
    (out / "logits.json").write_text(json.dumps(hashes, sort_keys=True, indent=2) + "\n")
    if errors:
        raise ValueError(f"token mismatch {errors}")
    if hashes != json.loads(baseline.read_text()):
        raise ValueError("logits changed from first run")
    print("R3 OK: tokens, cache, A B C A, restart and baseline")


if __name__ == "__main__":
    main()
