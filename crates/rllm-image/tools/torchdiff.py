"""Random resizes by torch (antialiased bicubic on uint8, as vision.resize_torch), for the Rust test.

  ref-venv python -I torchdiff.py <out file> [cases]

Each case: u32 LE in_h, in_w, out_h, out_w, then the input HWC RGB, then torch's output.
"""
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F


def resize_torch(a, h, w):
    if a.shape[:2] == (h, w):
        return a
    x = torch.from_numpy(a.copy()).permute(2, 0, 1).contiguous()[None]
    return F.interpolate(x, size=[h, w], mode="bicubic", align_corners=False, antialias=True)[0].permute(1, 2, 0).numpy()


rng = np.random.default_rng(2026)
cases = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
skipped = 0
with open(sys.argv[1], "wb") as f:
    for i in range(cases):
        kind = i % 4
        if kind == 0:  # small, both ways
            ih, iw, oh, ow = (int(v) for v in rng.integers(1, 97, 4))
        elif kind == 1:  # one row, long: many weight sets, shrink up to 40x
            ih = oh = 1
            iw = int(rng.integers(1, 4001))
            ow = max(1, int(iw / rng.uniform(0.2, 40)))
        elif kind == 2:  # one column
            iw = ow = 1
            ih = int(rng.integers(1, 3001))
            oh = max(1, int(ih / rng.uniform(0.2, 25)))
        else:  # near sizes, multiples of 32 out, as smart_resize gives
            ih, iw = (int(v) for v in rng.integers(16, 200, 2))
            oh, ow = (max(32, int(round(v / 32)) * 32) for v in (ih * rng.uniform(0.5, 2), iw * rng.uniform(0.5, 2)))
        smooth = rng.integers(0, 2)
        if smooth:
            y, x = np.mgrid[0:ih, 0:iw]
            a = np.stack([x * 255 // max(iw - 1, 1), y * 255 // max(ih - 1, 1), (x + y) % 256], -1).astype(np.uint8)
        else:
            a = rng.integers(0, 256, (ih, iw, 3), dtype=np.uint8)
        try:
            out = resize_torch(a, oh, ow)
        except RuntimeError:
            skipped += 1  # torch's own assert on some one-pixel-wide shapes
            continue
        f.write(struct.pack("<4I", ih, iw, oh, ow) + a.tobytes() + np.ascontiguousarray(out).tobytes())
print("torch", torch.__version__, "cases", cases, "skipped", skipped)
