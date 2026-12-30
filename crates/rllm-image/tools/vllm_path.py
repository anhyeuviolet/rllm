"""What vLLM's load_bytes (pil backend) does with a file: normalize_image suppresses errors."""
import contextlib
import io
import sys

from PIL import Image, ImageOps


def vllm_rgb(data):
    im = Image.open(io.BytesIO(data))
    with contextlib.suppress(Exception):
        im = ImageOps.exif_transpose(im)
    im.load()
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        if im.mode != "RGBA":
            im = im.convert("RGBA")
        flat = Image.new("RGB", im.size, (255, 255, 255))
        flat.paste(im, mask=im.split()[3])
        im = flat
    return im.convert("RGB")


def first_load_error(data):
    """The error of the first load, which vLLM swallows; None when it loads cleanly."""
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    for name in sys.argv[1:]:
        data = open(name, "rb").read()
        try:
            im = vllm_rgb(data)
            print(name, "ACCEPTED", im.size)
        except Exception as e:  # noqa: BLE001
            print(name, "error", type(e).__name__, e)
