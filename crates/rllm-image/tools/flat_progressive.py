"""The fixture for the scan limit: a flat progressive JPEG, and what Pillow does when its smallest
scan after the first is repeated (accepted, and how long it takes).

  python -I flat_progressive.py <tools dir> <fixture out>
"""
import io
import sys
import time

sys.path.insert(0, sys.argv[1])
from vllm_path import vllm_rgb  # noqa: E402

from PIL import Image  # noqa: E402

b = io.BytesIO()
Image.new("RGB", (512, 512), (120, 130, 140)).save(b, "JPEG", quality=85, progressive=True, subsampling=0)
data = b.getvalue()
open(sys.argv[2], "wb").write(data)
sos = []
i = 2
while (i := data.find(b"\xff\xda", i)) >= 0:
    sos.append(i)
    i += 2
k = min(range(1, len(sos) - 1), key=lambda j: sos[j + 1] - sos[j])
scan = data[sos[k]:sos[k + 1]]
for copies in (1, 10, 100 - len(sos), 5000):
    f = data[:sos[k + 1]] + scan * copies + data[sos[k + 1]:]
    t = time.time()
    try:
        vllm_rgb(f)
        v = "accepted"
    except Exception as e:  # noqa: BLE001
        v = f"error {e}"
    print(f"{len(sos)} scans + {copies}: Pillow {v} in {time.time() - t:.2f} s")
