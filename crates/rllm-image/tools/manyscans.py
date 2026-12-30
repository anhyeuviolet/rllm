"""A small progressive JPEG that makes the decoder walk every block thousands of times: one tiny
scan (a chroma AC scan of a flat image, all end-of-band runs) repeated. libjpeg warns about the
repeated scans and decodes each one; Pillow keeps the warnings quiet.

  python -I manyscans.py <scratch dir> <out dir>
Writes manyscans_<n>.jpg and prints how long Pillow with vLLM's rules takes on each.
"""
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from vllm_path import vllm_rgb  # noqa: E402

from PIL import Image  # noqa: E402

out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
w = h = 4096
b = io.BytesIO()
Image.new("RGB", (w, h), (120, 130, 140)).save(b, "JPEG", quality=85, progressive=True, subsampling=0)
data = b.getvalue()
sos = []
i = 2
while (i := data.find(b"\xff\xda", i)) >= 0:
    sos.append(i)
    i += 2
sizes = [sos[k + 1] - sos[k] for k in range(len(sos) - 1)]
k = min(range(1, len(sizes)), key=lambda j: sizes[j])  # the smallest scan after the first
scan = data[sos[k]:sos[k + 1]]
print("scans", len(sos), "repeating scan", k, "of", len(scan), "bytes")
for copies in (0, 100, 1000, 5000):
    f = data[:sos[k + 1]] + scan * copies + data[sos[k + 1]:]
    (out / f"manyscans_{copies}.jpg").write_bytes(f)
    t = time.time()
    try:
        vllm_rgb(f)
        verdict = "accepted"
    except Exception as e:  # noqa: BLE001
        verdict = f"error {e}"
    print(f"copies {copies}: {len(f)} bytes, {len(sos) + copies} scans, Pillow {time.time() - t:.2f} s, {verdict}")
