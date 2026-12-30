"""Large files for timing: 1080p and the largest sizes, as photos are (noise over gradients)."""
import sys
from pathlib import Path

from PIL import Image, ImageChops

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def photo(w, h):
    g = Image.linear_gradient("L").resize((w, h))
    r = Image.radial_gradient("L").resize((w, h))
    n = Image.effect_noise((w, h), 30)
    return Image.merge("RGB", (ImageChops.add(g, n, 2), r, ImageChops.subtract(n, g)))


for (w, h) in [(1920, 1080), (4096, 4096), (8000, 6000), (13000, 13000)]:
    im = photo(w, h)
    im.save(out / f"photo_{w}x{h}.jpg", quality=90)
    if w * h <= 50_000_000:
        im.save(out / f"photo_{w}x{h}_p.jpg", quality=90, progressive=True)
        im.save(out / f"photo_{w}x{h}.png", compress_level=1)
        im.save(out / f"photo_{w}x{h}.webp", quality=80)
        print(w, h)
