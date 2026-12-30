"""Small fixture for the crate: torch resizes of formula images, kept as SHA-256 only.

The input is vision.py's gradient: R = x*255//(w-1), G = y*255//(h-1), B = (x+y) % 256, plus
a second picture with sharp steps: R = 255 if (x//3 + y//5) % 2 else 0, G = (x*7 + y*13) % 256,
B = 255 - R.
"""
import hashlib
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F


def resize_torch(a, h, w):
    if a.shape[:2] == (h, w):
        return a
    x = torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous()[None]
    return F.interpolate(x, size=[h, w], mode="bicubic", align_corners=False, antialias=True)[0].permute(1, 2, 0).numpy()


def gradient(h, w):
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([x * 255 // max(w - 1, 1), y * 255 // max(h - 1, 1), (x + y) % 256], -1).astype(np.uint8)


def steps(h, w):
    y, x = np.mgrid[0:h, 0:w]
    r = np.where((x // 3 + y // 5) % 2 == 1, 255, 0)
    return np.stack([r, (x * 7 + y * 13) % 256, 255 - r], -1).astype(np.uint8)


rng = np.random.default_rng(7)
rows = []
for i in range(400):
    k = i % 3
    if k == 0:
        ih, iw = (int(v) for v in rng.integers(2, 120, 2))
        oh, ow = (int(v) for v in rng.integers(2, 120, 2))
    elif k == 1:
        ih = int(rng.integers(2, 6))
        iw = int(rng.integers(50, 3000))
        oh, ow = ih, max(2, int(iw / rng.uniform(0.3, 30)))
    else:
        ih, iw = (int(v) for v in rng.integers(20, 300, 2))
        oh, ow = (max(32, int(round(v / 32)) * 32) for v in (ih * rng.uniform(0.4, 2.5), iw * rng.uniform(0.4, 2.5)))
    for name, draw in (("gradient", gradient), ("steps", steps)):
        out = np.ascontiguousarray(resize_torch(draw(ih, iw), oh, ow))
        rows.append([name, ih, iw, oh, ow, hashlib.sha256(out.tobytes()).hexdigest()])
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(
    json.dumps({"torch": torch.__version__, "cases": rows}, separators=(",", ":")) + "\n")
print(len(rows))
