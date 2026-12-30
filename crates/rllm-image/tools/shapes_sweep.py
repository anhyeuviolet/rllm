"""smart_resize of vision.py on random sizes, for a sweep in Rust. Rows: h w rh rw (or -1 -1)."""
import math
import random
import sys

FACTOR, MIN_PIXELS, MAX_PIXELS = 32, 65_536, 16_777_216


def smart_resize(height, width):
    if max(height, width) / min(height, width) > 200:
        raise ValueError
    h, w = round(height / FACTOR) * FACTOR, round(width / FACTOR) * FACTOR
    if h * w > MAX_PIXELS:
        beta = math.sqrt(height * width / MAX_PIXELS)
        h = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif h * w < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h = math.ceil(height * beta / FACTOR) * FACTOR
        w = math.ceil(width * beta / FACTOR) * FACTOR
    return h, w


rnd = random.Random(11)
rows = []
for i in range(200_000):
    if i % 3 == 0:
        h, w = rnd.randint(1, 600), rnd.randint(1, 600)
    elif i % 3 == 1:
        h, w = (int(math.exp(rnd.uniform(0, math.log(70_000)))) for _ in range(2))
    else:  # around the edges: 200 : 1 and the largest size
        s = rnd.randint(1, 1000)
        h, w = s, s * 200 + rnd.randint(-2, 2)
        if rnd.random() < 0.5:
            h, w = rnd.randint(4000, 4200), rnd.randint(4000, 4200)
    h, w = max(h, 1), max(w, 1)
    try:
        rh, rw = smart_resize(h, w)
    except ValueError:
        rh = rw = -1
    rows.append(f"{h} {w} {rh} {rw}")
open(sys.argv[1], "w", newline="\n").write("\n".join(rows) + "\n")
print(len(rows))
