"""What the running vLLM says to requests with images: answers, token counts and error bodies.

  witness_vision.py files <files dir>                         needs Pillow and numpy; run once
  witness_vision.py ask <images dir> <files dir> <out.json> [--base http://127.0.0.1:8082] [--no-logprobs]
  witness_vision.py compare <vllm.json> <other.json>

files    writes small image files in the formats and with the oddities that a decoder has to get
         right (orientation, palette, alpha, 16 bit, CMYK, animation, broken files), and beside
         each the RGB pixels that Pillow and vLLM's rules make of it, for the tests of a decoder.
ask      standard library only. <images dir> comes from `vision.py images`. Every request is at
         temperature 0. Images in what is written are replaced by their length and SHA-256.
         --no-logprobs asks for none: rllm refuses `logprobs` and `top_logprobs` with a 400
         (policy.rs), so its record has no first token. Without the flag, as for vLLM, they are
         asked for. Said by name: a server that starts to refuse them must not go unseen.
compare  the same requests to another server (rllm): status, tokens of the prompt, first token,
         and how far the texts agree. Only status and prompt tokens make it fail: greedy texts may
         part where two tokens are near a tie.

The key of the service is RLLM_WITNESS_KEY, or else what witness.py reads. It is never written.
"""
import argparse
import base64
import hashlib
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = os.environ.get("RLLM_WITNESS_MODEL", "qwen4-35b-a3b")
CHAT, MESSAGES = "/v1/chat/completions", "/v1/messages"
QUESTION = "Mô tả ảnh này trong một câu."
SIDES = "Nửa trái của ảnh màu gì, nửa phải màu gì? Trả lời ngắn."


# --- files -----------------------------------------------------------------------------------


def files(out):
    import io

    import numpy as np
    from PIL import Image, ImageOps, __version__, features

    out.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:96, 0:160]
    picture = np.stack([x * 255 // 159, y * 255 // 95, (x // 16 + y // 16) % 2 * 255], -1).astype(np.uint8)
    rgb = Image.fromarray(picture)
    alpha = Image.fromarray(np.concatenate([picture, (x * 255 // 159).astype(np.uint8)[..., None]], -1), "RGBA")
    turned = Image.Exif()
    turned[0x0112] = 6  # stored lying on its side

    def write(name, image, kind, **options):
        image.save(out / name, kind, **options)
    write("plain.png", rgb, "PNG")
    write("gray.png", rgb.convert("L"), "PNG")
    write("one_bit.png", rgb.convert("1"), "PNG")
    write("alpha.png", alpha, "PNG")
    write("gray_alpha.png", alpha.convert("LA"), "PNG")
    write("palette.png", rgb.quantize(32), "PNG")
    write("palette_hole.png", rgb.quantize(32), "PNG", transparency=3)
    write("rgb_hole.png", rgb, "PNG", transparency=tuple(int(v) for v in picture[10, 20]))
    write("gray16.png", Image.fromarray((x * 65535 // 159).astype(np.uint16)), "PNG")
    write("turned.png", rgb, "PNG", exif=turned)
    write("plain.bmp", rgb, "BMP")
    write("q90.jpg", rgb, "JPEG", quality=90)
    write("q90_444.jpg", rgb, "JPEG", quality=90, subsampling=0)
    write("progressive.jpg", rgb, "JPEG", quality=75, progressive=True)
    write("gray.jpg", rgb.convert("L"), "JPEG", quality=90)
    write("cmyk.jpg", rgb.convert("CMYK"), "JPEG", quality=95)
    write("turned.jpg", rgb, "JPEG", quality=95, exif=turned)
    write("lossy.webp", rgb, "WEBP", quality=80)
    write("lossless.webp", rgb, "WEBP", lossless=True)
    write("alpha.webp", alpha, "WEBP", lossless=True)
    write("still.gif", rgb, "GIF")
    write("moving.gif", rgb, "GIF", save_all=True, append_images=[Image.new("RGB", rgb.size, (0, 0, 255))])
    write("moving.png", rgb, "PNG", save_all=True, append_images=[Image.new("RGB", rgb.size, (0, 0, 255))])
    write("plain.tiff", rgb, "TIFF")
    whole = (out / "plain.png").read_bytes()
    (out / "cut.png").write_bytes(whole[:len(whole) // 2])
    jpeg = (out / "q90.jpg").read_bytes()
    (out / "cut.jpg").write_bytes(jpeg[:len(jpeg) // 2])
    (out / "not_an_image.png").write_bytes(b"this is no image at all")
    (out / "empty.png").write_bytes(b"")
    # A header that promises 30,000 x 30,000 pixels and holds none.
    head = struct.pack(">IIBBBBB", 30_000, 30_000, 8, 2, 0, 0, 0)
    import zlib
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))  # noqa: E731
    (out / "promises_much.png").write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(b"\0" * 100)) + chunk(b"IEND", b""))

    # normalize_image and convert_image_mode of vLLM (multimodal/image.py:88-139), written again.
    report = {"pillow": __version__, "libjpeg_turbo": features.version("libjpeg_turbo"), "webp": features.version("webp"), "files": {}}
    for path in sorted(p for p in out.iterdir() if p.suffix not in (".rgb", ".json")):
        data = path.read_bytes()
        entry = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        try:
            image = Image.open(io.BytesIO(data))
            entry |= {"format": image.format, "mode": image.mode}
            if image.size[0] * image.size[1] > 10_000_000:
                raise ValueError("not decoded here: too many pixels")
            image = ImageOps.exif_transpose(image)
            image.load()
            if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
                image = image.convert("RGBA")
                flat = Image.new("RGB", image.size, (255, 255, 255))
                flat.paste(image, mask=image.split()[3])
                image = flat
            image = image.convert("RGB")
            pixels = image.tobytes()
            path.with_name(path.name + ".rgb").write_bytes(pixels)
            entry |= {"width": image.size[0], "height": image.size[1], "rgb_sha256": hashlib.sha256(pixels).hexdigest()}
        except Exception as e:  # noqa: BLE001 every way in which a file can be broken
            entry["error"] = f"{type(e).__name__}: {str(e).split(' <')[0]}"
        report["files"][path.name] = entry
        print(path.name, entry)
    (out / "files.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


# --- the requests ----------------------------------------------------------------------------


KINDS = {".png": "png", ".jpg": "jpeg", ".webp": "webp", ".gif": "gif", ".bmp": "bmp", ".tiff": "tiff"}


def data_uri(data, kind="png"):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


def picture(url, **more):
    return {"type": "image_url", "image_url": {"url": url, **more}}


def words(text):
    return {"type": "text", "text": text}


def user(*parts):
    return {"role": "user", "content": list(parts)}


def block(data, kind="png"):
    return {"type": "image", "source": {"type": "base64", "media_type": f"image/{kind}", "data": base64.b64encode(data).decode()}}


def requests(images, formats, logprobs=True):
    """[(name, path, body, tokens of its image or None)]. `images`: name -> (PNG, tokens)."""
    fixed = {"model": MODEL, "max_tokens": 48, "temperature": 0, "seed": 1, "reasoning_effort": "none"}
    first = {**fixed, "logprobs": True, "top_logprobs": 5} if logprobs else fixed
    out = []

    def chat(name, messages, tokens=None, **more):
        out.append((name, CHAT, {**first, "messages": messages, **more}, tokens))

    def anthropic(name, messages, tokens=None, **more):
        out.append((name, MESSAGES, {"model": MODEL, "max_tokens": 48, "temperature": 0, "messages": messages,
                                     "chat_template_kwargs": {"enable_thinking": False}, **more}, tokens))

    halves, tokens = images["halves"]
    uri = data_uri(halves)
    # The same words without an image: what the prompts above cost beside their image tokens.
    chat("text_only", [user(words(QUESTION))])
    for name, (data, count) in images.items():
        if len(data) < 24 << 20:
            chat(f"image.{name}", [user(picture(data_uri(data)), words(SIDES if name == "halves" else QUESTION))], count)
    chat("again", [user(picture(uri), words(SIDES))], tokens)
    chat("words_first", [user(words(SIDES), picture(uri))], tokens)
    chat("words_both_sides", [user(words("Đây là ảnh:"), picture(uri), words(SIDES))], tokens)
    for detail in ("low", "high", "auto", "other"):
        chat(f"detail.{detail}", [user(picture(uri, detail=detail), words(SIDES))], tokens)
    chat("thinking", [user(picture(uri), words(SIDES))], tokens, reasoning_effort="low", max_tokens=400)
    # Beyond one chunk of 2,048 tokens on either side of the image, and one group of four askew.
    chat("far_in", [user(words("một hai ba bốn năm " * 500), picture(uri), words(SIDES))], tokens)
    chat("far_in_other_image", [user(words("một hai ba bốn năm " * 500), picture(data_uri(images["gradient"][0])), words(SIDES))], images["gradient"][1])
    chat("far_after", [user(picture(uri), words("một hai ba bốn năm " * 500 + SIDES))], tokens)

    # Other roles, and a second image in the same request or in an earlier turn.
    chat("role.system", [{"role": "system", "content": [picture(uri), words("Trả lời ngắn.")]}, user(words(SIDES))], tokens)
    chat("role.assistant", [user(words("Vẽ đi.")), {"role": "assistant", "content": [words("Đây:"), picture(uri)]}, user(words(SIDES))], tokens)
    call = {"id": "a", "type": "function", "function": {"name": "chup", "arguments": "{}"}}
    tool = {"type": "function", "function": {"name": "chup", "description": "Chụp màn hình", "parameters": {"type": "object", "properties": {}}}}
    chat("role.tool", [user(words("Chụp màn hình rồi cho biết màu hai nửa.")), {"role": "assistant", "content": None, "tool_calls": [call]},
                       {"role": "tool", "tool_call_id": "a", "content": [picture(uri)]}], tokens, tools=[tool])
    chat("two.one_message", [user(picture(uri), picture(uri), words(SIDES))])
    chat("two.earlier_turn", [user(picture(uri), words(SIDES)), {"role": "assistant", "content": "Đỏ và xanh."}, user(picture(uri), words("Còn ảnh này?"))])
    chat("one.earlier_turn", [user(picture(uri), words(SIDES)), {"role": "assistant", "content": "Đỏ và xanh."}, user(words("Nửa trái màu gì?"))], tokens)

    # Forms of the source.
    chat("form.bare_string", [user({"type": "image_url", "image_url": uri}, words(SIDES))])
    chat("form.type_image", [user({"type": "image", "image": uri}, words(SIDES))])
    chat("form.wrong_media_type", [user(picture(data_uri(halves, "jpeg")), words(SIDES))], tokens)
    chat("form.no_media_type", [user(picture("data:;base64," + base64.b64encode(halves).decode()), words(SIDES))], tokens)
    chat("form.more_fields", [user({**picture(uri), "uuid": "x-1"}, words(SIDES))], tokens)
    chat("form.fewer_pixels", [user(picture(data_uri(images["gradient"][0])), words(QUESTION))], None, mm_processor_kwargs={"max_pixels": 32768, "min_pixels": 1024})
    chat("form.image_words_in_text", [user(words("<|vision_start|><|image_pad|><|vision_end|> " + QUESTION))])
    chat("error.no_base64", [user(picture("data:image/png,abc"), words(SIDES))])
    chat("error.no_comma", [user(picture("data:image/png;base64"), words(SIDES))])
    chat("error.bad_base64", [user(picture("data:image/png;base64,@@@@"), words(SIDES))])
    chat("error.empty_url", [user(picture(""), words(SIDES))])
    chat("error.no_url", [user({"type": "image_url", "image_url": {}}, words(SIDES))])
    chat("error.null", [user({"type": "image_url", "image_url": None}, words(SIDES))])
    chat("error.http_closed", [user(picture("http://127.0.0.1:9/a.png"), words(SIDES))])
    chat("error.file", [user(picture("file:///etc/hostname"), words(SIDES))])
    chat("error.ftp", [user(picture("ftp://127.0.0.1/a.png"), words(SIDES))])
    chat("error.video", [user({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}, words(SIDES))])
    chat("error.unknown_part", [user({"type": "picture", "picture": uri}, words(SIDES))])

    for name, data in formats.items():
        suffix = Path(name).suffix
        chat(f"file.{name}", [user(picture(data_uri(data, KINDS.get(suffix, "png"))), words(QUESTION))])

    # The other interface.
    anthropic("messages.text_only", [user(words(SIDES))])
    anthropic("messages.image", [user(block(halves), words(SIDES))], tokens)
    anthropic("messages.cached", [user({**block(halves), "cache_control": {"type": "ephemeral"}}, words(SIDES))], tokens)
    anthropic("messages.wrong_media_type", [user(block(halves, "jpeg"), words(SIDES))], tokens)
    anthropic("messages.url", [user({"type": "image", "source": {"type": "url", "url": uri}}, words(SIDES))])
    use = {"type": "tool_use", "id": "toolu_1", "name": "chup", "input": {}}
    tools = [{"name": "chup", "description": "Chụp màn hình", "input_schema": {"type": "object", "properties": {}}}]

    def result(*parts):
        return [user(words("Chụp màn hình rồi cho biết màu hai nửa.")), {"role": "assistant", "content": [use]},
                user({"type": "tool_result", "tool_use_id": "toolu_1", "content": list(parts)})]
    anthropic("messages.tool_result", result(words("Ảnh:"), block(halves)), tokens, tools=tools)
    anthropic("messages.tool_result_only", result(block(halves)), tokens, tools=tools)
    anthropic("messages.two", [user(block(halves), block(halves), words(SIDES))])
    anthropic("messages.system", [user(words(SIDES))], None, system=[block(halves)])
    anthropic("messages.assistant", [user(words("Vẽ đi.")), {"role": "assistant", "content": [block(halves)]}, user(words(SIDES))])
    anthropic("messages.bad_base64", [user({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "@@@@"}}, words(SIDES))])
    anthropic("messages.no_source", [user({"type": "image"}, words(SIDES))])
    out.append(("count_tokens.image", MESSAGES + "/count_tokens", {"model": MODEL, "messages": [user(block(halves), words(SIDES))]}, tokens))
    out.append(("count_tokens.text_only", MESSAGES + "/count_tokens", {"model": MODEL, "messages": [user(words(SIDES))]}, None))
    out.append(("tokenize.image", "/tokenize", {"model": MODEL, "messages": [user(picture(uri), words(SIDES))]}, None))
    return out


def shortened(value):
    """Long strings as their length and hash: the images would make the record huge."""
    if isinstance(value, dict):
        return {k: shortened(v) for k, v in value.items()}
    if isinstance(value, list):
        return [shortened(v) for v in value]
    if isinstance(value, str) and len(value) > 200:
        return f"{value[:60]}... {len(value)} characters, sha256 {hashlib.sha256(value.encode()).hexdigest()}"
    return value


def secret():
    if given := os.environ.get("RLLM_WITNESS_KEY"):
        return given
    from witness import key
    return key()


def send(base, path, body, key):
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key, "anthropic-version": "2023-06-01"}
    begun = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(base + path, json.dumps(body).encode(), headers), timeout=600) as r:
            status, text = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode()
    assert not key or key not in text, "the reply repeats the key"
    return status, text, round(time.time() - begun, 2)


def summary(status, text):
    """What a later run is compared by. Reads either interface."""
    try:
        reply = json.loads(text)
    except ValueError:
        return {"status": status, "prompt_tokens": None, "first": None, "text": None, "cached": None}
    usage = reply.get("usage") or {}
    out = {"status": status, "prompt_tokens": usage.get("prompt_tokens", reply.get("input_tokens", reply.get("count"))), "first": None, "text": None,
           "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", usage.get("cache_read_input_tokens"))}
    if "input_tokens" in usage:  # Anthropic counts what came from the cache apart
        out["prompt_tokens"] = usage["input_tokens"] + (usage.get("cache_read_input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0)
    if choices := reply.get("choices"):
        out["text"] = choices[0]["message"].get("content")
        if log := (choices[0].get("logprobs") or {}).get("content"):
            out["first"] = log[0]["token"]
            out["top"] = [[t["token"], round(t["logprob"], 4)] for t in log[0].get("top_logprobs", [])]
    elif isinstance(reply.get("content"), list):
        out["text"] = "".join(b.get("text", "") for b in reply["content"])
    elif status != 200:
        out["text"] = text[:600]
    return out


def ask(images_dir, files_dir, out, base, logprobs=True):
    sizes = json.loads((images_dir / "images.json").read_text(encoding="utf-8"))
    images = {name: ((images_dir / f"{name}.png").read_bytes(), entry["tokens"]) for name, entry in sizes.items()}
    listed = json.loads((files_dir / "files.json").read_text(encoding="utf-8"))["files"]
    formats = {name: (files_dir / name).read_bytes() for name in listed}
    for name, data in formats.items():
        assert hashlib.sha256(data).hexdigest() == listed[name]["sha256"], name
    key, rows, wrong = secret(), [], []
    for name, path, body, tokens in requests(images, formats, logprobs):
        status, text, seconds = send(base, path, body, key)
        row = {"name": name, "path": path, "request": shortened(body), "seconds": seconds, "image_tokens": tokens, **summary(status, text), "body": text}
        rows.append(row)
        print(f"{name:28} {status} {row['prompt_tokens']} {row['cached']} {seconds}s {str(row['text'])[:90]!r}", flush=True)
    by = {r["name"]: r for r in rows}
    # The words of these prompts are the same, so only the image and its two marks add tokens.
    plain = by["text_only"]["prompt_tokens"]
    if plain is None:  # nothing to count from: said, and what was answered is still written
        wrong.append(["text_only", by["text_only"]["status"], None, None])
    for row in rows if plain is not None else ():
        if row["name"].startswith("image.") and row["name"] != "image.halves" and (row["status"] != 200 or row["prompt_tokens"] != plain + 2 + row["image_tokens"]):
            wrong.append([row["name"], row["status"], row["prompt_tokens"], plain + 2 + row["image_tokens"]])
    report = {"base": base, "model": MODEL, "logprobs": logprobs, "not_as_expected": wrong, "rows": rows}
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("prompt tokens not as counted here:", wrong)
    print("WITNESS_VISION_DONE", len(rows), "requests")
    return int(bool(wrong))


def compare(ours, other):
    a, b = ({r["name"]: r for r in json.loads(p.read_text(encoding="utf-8"))["rows"]} for p in (ours, other))
    bad = sorted(a.keys() ^ b.keys())
    for name in (n for n in a if n in b):
        x, y = a[name], b[name]
        same = [x[k] == y[k] for k in ("status", "prompt_tokens")] if x["status"] == 200 else [x["status"] == y["status"]]
        if not all(same):
            bad.append(name)
        one, two = str(x["text"]), str(y["text"])
        alike = next((i for i, (p, q) in enumerate(zip(one, two)) if p != q), min(len(one), len(two)))
        print(f"{name:28} {'ok ' if all(same) else 'BAD'} status {x['status']}/{y['status']} tokens {x['prompt_tokens']}/{y['prompt_tokens']} "
              f"first {'same' if x['first'] == y['first'] else (x['first'], y['first'])} text alike for {alike} of {len(one)}")
    print("different in status, prompt tokens or presence:", bad)
    return int(bool(bad))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("files").add_argument("out", type=Path)
    command = commands.add_parser("ask")
    for name in ("images", "files", "out"):
        command.add_argument(name, type=Path)
    command.add_argument("--base", default="http://127.0.0.1:8082")
    command.add_argument("--no-logprobs", dest="logprobs", action="store_false")
    command = commands.add_parser("compare")
    for name in ("ours", "other"):
        command.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    if args.command == "files":
        return files(args.out)
    if args.command == "ask":
        return ask(args.images, args.files, args.out, args.base, args.logprobs)
    return compare(args.ours, args.other)


if __name__ == "__main__":
    sys.exit(main())
