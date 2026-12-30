"""How Pillow 11.3 and vLLM's rules treat odd endings of files."""
import io
import sys

sys.path.insert(0, sys.argv[1])
from vllm_path import vllm_rgb  # noqa: E402

from PIL import Image  # noqa: E402

pic = Image.frombytes("RGB", (160, 96), bytes(v for y in range(96) for x in range(160)
                                            for v in (x * 255 // 159, y * 255 // 95, (x // 16 + y // 16) % 2 * 255)))


def enc(kind, **kw):
    b = io.BytesIO()
    pic.save(b, kind, **kw)
    return b.getvalue()


def show(name, data, ref=None):
    try:
        im = vllm_rgb(data)
        same = "" if ref is None else (" same" if im.tobytes() == ref else " DIFFERENT")
        print(f"{name:40} ok {im.size}{same}")
    except Exception as e:  # noqa: BLE001
        print(f"{name:40} error {type(e).__name__}: {str(e)[:80]}")


for kind, kw in [("JPEG", {}), ("JPEG", {"progressive": True}), ("PNG", {}), ("WEBP", {}), ("WEBP", {"lossless": True}), ("GIF", {})]:
    data = enc(kind, **kw)
    ref = vllm_rgb(data).tobytes()
    tag = kind + ("-p" if kw.get("progressive") else "") + ("-ll" if kw.get("lossless") else "")
    show(tag + " whole", data, ref)
    show(tag + " + garbage", data + b"garbage after the end" * 10, ref)
    show(tag + " + zeros", data + b"\0" * 1000, ref)
    for cut in (1, 2, 4, 8, 12, 16):
        show(tag + f" minus {cut}", data[:-cut], ref)
