"""Files of every kind and what Pillow 11.3 with vLLM's rules makes of them.

  python -I corpus.py <scratch dir with vllm_path.py> <out dir> [extra dir ...]

Writes <out dir>/<group>/<name> and beside each accepted file <name>.rgb, and
<out dir>/manifest.json: name -> {width, height} or {error}, plus "partial" when the first load
failed and vLLM's second load accepted what was decoded, and "expect" when this crate decides
otherwise on purpose (16-bit grey). Files in the extra dirs (written by the Rust tests, e.g.
JPEG kinds that Pillow cannot write) are judged the same way and listed under their dir name.
"""
import io
import json
import random
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from vllm_path import first_load_error, vllm_rgb  # noqa: E402

from PIL import Image, __version__, features  # noqa: E402

OUT = Path(sys.argv[2])
manifest = {}


def record(rel, data, expect=None):
    path = OUT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    entry = {}
    try:
        im = vllm_rgb(data)
        (OUT / (rel + ".rgb")).write_bytes(im.tobytes())
        entry = {"width": im.size[0], "height": im.size[1]}
        first = first_load_error(data)
        if first:
            entry["partial"] = first
    except Exception as e:  # noqa: BLE001
        entry = {"error": f"{type(e).__name__}: {str(e).split(' <')[0]}"}
    if expect is not None:
        (OUT / (rel + ".expect")).write_bytes(expect)
        entry["expect"] = True
    manifest[rel] = entry


def clamp(v):
    return 0 if v < 0 else 255 if v > 255 else v


def picture(w, h, seed):
    """Smooth gradients, a patch of noise and a sharp disc: the three things decoders differ on."""
    rnd = random.Random(seed)
    cx, cy, r2 = rnd.random() * w, rnd.random() * h, (min(w, h) / 3) ** 2
    buf = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * 3
            n = rnd.randrange(-40, 41) if (x // 8 + y // 8 + seed) % 3 == 0 else 0
            buf[i] = clamp(x * 255 // max(w - 1, 1) + n)
            buf[i + 1] = clamp(y * 255 // max(h - 1, 1) - n)
            buf[i + 2] = 230 if (x - cx) ** 2 + (y - cy) ** 2 < r2 else clamp((x + 2 * y) * 3 % 256)
    return Image.frombytes("RGB", (w, h), bytes(buf))


def alpha_picture(w, h, seed):
    im = picture(w, h, seed).convert("RGBA")
    a = bytes(clamp((x * 255 // max(w - 1, 1) + y * 7) % 300) for y in range(h) for x in range(w))
    im.putalpha(Image.frombytes("L", (w, h), a))
    return im


def save(im, kind, **kw):
    b = io.BytesIO()
    im.save(b, kind, **kw)
    return b.getvalue()


# --- PNG written by hand: every colour type, bit depth, filter, interlace, chunk order ----------


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def pack_row(samples, depth):
    if depth == 8:
        return bytes(samples)
    if depth == 16:
        return b"".join(struct.pack(">H", s) for s in samples)
    out, acc, n = bytearray(), 0, 0
    for s in samples:
        acc = (acc << depth) | s
        n += depth
        if n == 8:
            out.append(acc)
            acc, n = 0, 0
    if n:
        out.append(acc << (8 - n))
    return bytes(out)


def filt(kind, row, prev, bpp):
    out = bytearray(len(row))
    for i in range(len(row)):
        a = row[i - bpp] if i >= bpp else 0
        b = prev[i]
        c = prev[i - bpp] if i >= bpp else 0
        if kind == 0:
            p = 0
        elif kind == 1:
            p = a
        elif kind == 2:
            p = b
        elif kind == 3:
            p = (a + b) // 2
        else:
            pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
            p = a if pa <= pb and pa <= pc else b if pb <= pc else c
        out[i] = (row[i] - p) & 255
    return bytes([kind]) + bytes(out)


ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def raw_png(w, h, depth, ctype, pixels, *, plte=None, trns=None, interlace=0, before=(), after_idat=(),
            idat_parts=1, level=6, end=True, filter_seed=0, mangle=None):
    """pixels[y][x] is a tuple of samples."""
    ch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype]
    bpp = max(1, ch * depth // 8)
    rnd = random.Random(filter_seed)

    def rows_of(xs, ys):
        raw, prev = b"", None
        for y in ys:
            row = pack_row([s for x in xs for s in pixels[y][x]], depth)
            prev = prev or bytes(len(row))
            raw += filt(rnd.randrange(5), row, prev, bpp)
            prev = row
        return raw

    if interlace:
        raw = b""
        for x0, y0, dx, dy in ADAM7:
            xs, ys = list(range(x0, w, dx)), list(range(y0, h, dy))
            if xs and ys:
                raw += rows_of(xs, ys)
    else:
        raw = rows_of(list(range(w)), list(range(h)))
    if mangle:
        raw = mangle(raw)
    z = zlib.compress(raw, level)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, interlace))
    for c in before:
        out += c
    if plte is not None:
        out += chunk(b"PLTE", plte)
    if trns is not None:
        out += chunk(b"tRNS", trns)
    step = max(1, -(-len(z) // idat_parts))
    for i in range(0, len(z), step):
        out += chunk(b"IDAT", z[i:i + step])
    for c in after_idat:
        out += c
    if end:
        out += chunk(b"IEND", b"")
    return out


def samples(w, h, ch, depth, seed):
    rnd = random.Random(seed)
    top = (1 << depth) - 1
    return [[tuple(rnd.randrange(top + 1) if (x + y + c) % 3 else (x * top // max(w - 1, 1)) for c in range(ch))
             for x in range(w)] for y in range(h)]


def png_kinds():
    combos = [(0, 1), (0, 2), (0, 4), (0, 8), (0, 16), (2, 8), (2, 16), (3, 1), (3, 2), (3, 4), (3, 8), (4, 8), (4, 16), (6, 8), (6, 16)]
    sizes = [(1, 1), (3, 2), (9, 7), (33, 17)]
    for ctype, depth in combos:
        ch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype]
        for (w, h) in sizes:
            for interlace in (0, 1):
                seed = w * 1000 + h * 10 + ctype * 100 + depth + interlace
                px = samples(w, h, ch, depth, seed)
                plte = None
                if ctype == 3:
                    n = 1 << depth
                    plte = bytes(random.Random(seed).randrange(256) for _ in range(3 * n))
                name = f"png/c{ctype}_d{depth}_{w}x{h}_i{interlace}.png"
                data = raw_png(w, h, depth, ctype, px, plte=plte, interlace=interlace, filter_seed=seed)
                record(name, data, expect=gray16_expect(px, None) if (ctype, depth) == (0, 16) else None)
                # transparency
                if ctype in (0, 2):
                    pick = px[h // 2][w // 2]
                    trns = b"".join(struct.pack(">H", s) for s in pick)
                    record(name.replace(".png", "_trns.png"),
                           raw_png(w, h, depth, ctype, px, trns=trns, interlace=interlace, filter_seed=seed),
                           expect=gray16_expect(px, pick[0]) if (ctype, depth) == (0, 16) else None)
                if ctype == 0 and depth < 16:
                    # a grey tRNS value compared, as Pillow does, with the scaled-up level
                    for t in (0, (1 << depth) - 1, 255 if depth == 8 else 1):
                        record(name.replace(".png", f"_trnsv{t}.png"),
                               raw_png(w, h, depth, ctype, px, trns=struct.pack(">H", t), interlace=interlace, filter_seed=seed))
                if ctype == 3:
                    n = 1 << depth
                    record(name.replace(".png", "_trns1.png"),
                           raw_png(w, h, depth, ctype, px, plte=plte, trns=b"\xff" * (n // 2) + b"\x00", interlace=interlace, filter_seed=seed))
                    record(name.replace(".png", "_trnsbytes.png"),
                           raw_png(w, h, depth, ctype, px, plte=plte, trns=bytes(range(0, 256, 37))[:n], interlace=interlace, filter_seed=seed))
                    record(name.replace(".png", "_trnsall.png"),
                           raw_png(w, h, depth, ctype, px, plte=plte, trns=b"\xff" * n, interlace=interlace, filter_seed=seed))
                    record(name.replace(".png", "_trnsempty.png"),
                           raw_png(w, h, depth, ctype, px, plte=plte, trns=b"", interlace=interlace, filter_seed=seed))
                    # a palette shorter than the indices: Pillow's grey ramp shows through
                    record(name.replace(".png", "_shortplte.png"),
                           raw_png(w, h, depth, ctype, px, plte=plte[:3], interlace=interlace, filter_seed=seed))


def gray16_expect(px, trns):
    """This crate's rule for 16-bit grey: the high byte; the tRNS sample, if any, over white."""
    out = bytearray()
    for row in px:
        for (s,) in row:
            v = 255 if trns is not None and s == trns else s >> 8
            out += bytes((v, v, v))
    return bytes(out)


def png_oddities():
    w, h = 13, 11
    px = samples(w, h, 3, 8, 7)
    base = dict(filter_seed=3)
    record("png/odd_plain.png", raw_png(w, h, 8, 2, px, **base))
    record("png/odd_many_idat.png", raw_png(w, h, 8, 2, px, idat_parts=9, **base))
    z = zlib.compress(b"".join(b"\0" + bytes(s for x in range(w) for s in px[y][x]) for y in range(h)))
    ihdr = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    record("png/odd_empty_idat.png", ihdr + chunk(b"IDAT", b"") + chunk(b"IDAT", z) + chunk(b"IDAT", b"") + chunk(b"IEND", b""))
    record("png/odd_chunk_between_idat.png", ihdr + chunk(b"IDAT", z[:20]) + chunk(b"tEXt", b"a\0b") + chunk(b"IDAT", z[20:]) + chunk(b"IEND", b""))
    record("png/odd_no_iend.png", raw_png(w, h, 8, 2, px, end=False, **base))
    record("png/odd_garbage_after.png", raw_png(w, h, 8, 2, px, **base) + b"\x00garbage" * 50)
    bad_idat = bytearray(raw_png(w, h, 8, 2, px, **base))
    i = bad_idat.find(b"IDAT")
    n = struct.unpack(">I", bad_idat[i - 4:i])[0]
    bad_idat[i + 4 + n] ^= 0xFF  # CRC of IDAT
    record("png/odd_bad_idat_crc.png", bytes(bad_idat))
    record("png/odd_bad_text_crc.png", ihdr + chunk(b"tEXt", b"a\0b")[:-1] + b"\x00" + chunk(b"IDAT", z) + chunk(b"IEND", b""))
    record("png/odd_unknown_critical.png", ihdr + chunk(b"ABCD", b"xyz") + chunk(b"IDAT", z) + chunk(b"IEND", b""))
    record("png/odd_trns_after_idat.png", raw_png(w, h, 8, 2, px, after_idat=[chunk(b"tRNS", struct.pack(">HHH", *px[3][3]))], **base))
    zz = bytearray(z)
    zz[-1] ^= 0x55  # Adler-32
    record("png/odd_bad_adler.png", ihdr + chunk(b"IDAT", bytes(zz)) + chunk(b"IEND", b""))
    record("png/odd_data_after_zlib.png", ihdr + chunk(b"IDAT", z + b"more data") + chunk(b"IEND", b""))
    short = zlib.compress(b"".join(b"\0" + bytes(s for x in range(w) for s in px[y][x]) for y in range(h - 3)))
    record("png/odd_zlib_ends_early.png", ihdr + chunk(b"IDAT", short) + chunk(b"IEND", b""))
    record("png/odd_cut_in_idat.png", raw_png(w, h, 8, 2, px, **base)[:60])
    record("png/odd_bad_filter.png", raw_png(w, h, 8, 2, px, mangle=lambda r: r[:2 * (3 * w + 1)] + b"\x07" + r[2 * (3 * w + 1) + 1:], **base))
    record("png/odd_bad_deflate.png", ihdr + chunk(b"IDAT", z[:2] + b"\xff\xff\xff\xff" + z[6:]) + chunk(b"IEND", b""))
    record("png/odd_zero_width.png", b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 0, 5, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"\0" * 5)) + chunk(b"IEND", b""))
    record("png/odd_bad_depth.png", b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 3, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"\0" * 20)) + chunk(b"IEND", b""))
    pidx = [[(random.Random(y).randrange(256),) for x in range(w)] for y in range(h)]
    record("png/odd_p_no_plte.png", raw_png(w, h, 8, 3, pidx, **base))
    record("png/odd_p_no_plte_trns.png", raw_png(w, h, 8, 3, pidx, trns=b"\x00\x80", **base))
    # Pillow-written ones
    rgb = picture(40, 30, 1)
    for mode in ("RGB", "L", "1", "P", "RGBA", "LA", "I;16"):
        im = alpha_picture(40, 30, 2).convert(mode) if mode in ("RGBA", "LA") else rgb.convert(mode)
        extra = {}
        name = f"png/pil_{mode.replace(';', '')}.png"
        data = save(im, "PNG", **extra)
        exp = None
        if mode == "I;16":
            vals = list(struct.unpack(f"<{40 * 30}H", im.tobytes("raw", "I;16")))
            exp = b"".join(bytes((v >> 8,) * 3) for v in vals)
        record(name, data, expect=exp)
    record("png/pil_apng.png", save(rgb, "PNG", save_all=True, append_images=[picture(40, 30, 9)]))
    record("png/pil_apng_default_hidden.png", save(rgb, "PNG", save_all=True, append_images=[picture(40, 30, 9)], default_image=True))


# --- EXIF orientation in every place Pillow looks ---------------------------------------------


def tiff(entries, big=False, extra=b"", ifd_at=8):
    """A TIFF header and IFD0: entries are (tag, type, count, value bytes of 4)."""
    e = ">" if big else "<"
    head = (b"MM\x00\x2a" if big else b"II\x2a\x00") + struct.pack(e + "I", ifd_at)
    body = head + b"\0" * (ifd_at - 8)
    body += struct.pack(e + "H", len(entries))
    for tag, typ, count, value in entries:
        body += struct.pack(e + "HHI", tag, typ, count) + value
    return body + struct.pack(e + "I", 0) + extra


def short(v, big=False):
    return struct.pack((">" if big else "<") + "HH", v, 0)


def exif_cases():
    """name -> EXIF bytes (TIFF, without the Exif\0\0 prefix)."""
    cases = {f"o{k}": tiff([(0x0112, 3, 1, short(k))]) for k in range(1, 9)}
    cases["o6_big"] = tiff([(0x0112, 3, 1, short(6, True))], big=True)
    cases["o6_long"] = tiff([(0x0112, 4, 1, struct.pack("<I", 6))])
    cases["o6_byte"] = tiff([(0x0112, 1, 1, b"\x06\0\0\0")])
    cases["o6_sshort"] = tiff([(0x0112, 8, 1, short(6))])
    cases["o6_count2"] = tiff([(0x0112, 3, 2, struct.pack("<HH", 6, 3))])
    cases["o6_count0"] = tiff([(0x0112, 3, 0, b"\0\0\0\0")])
    cases["o6_rational"] = tiff([(0x0112, 5, 1, struct.pack("<I", 26))], extra=struct.pack("<II", 12, 2))
    cases["o6_double"] = tiff([(0x0112, 12, 1, struct.pack("<I", 26))], extra=struct.pack("<d", 6.0))
    cases["o9"] = tiff([(0x0112, 3, 1, short(9))])
    cases["o0"] = tiff([(0x0112, 3, 1, short(0))])
    cases["dup_6_then_3"] = tiff([(0x0112, 3, 1, short(6)), (0x0112, 3, 1, short(3))])
    cases["bad_offset_first"] = tiff([(0x010E, 2, 40, struct.pack("<I", 5000)), (0x0112, 3, 1, short(6))])
    cases["bad_type_first"] = tiff([(0x010E, 99, 1, b"\0\0\0\0"), (0x0112, 3, 1, short(6))])
    cases["ifd_far"] = tiff([(0x0112, 3, 1, short(6))])[:8].replace(b"\x08\0\0\0", b"\0\x10\0\0")
    cases["bad_prefix"] = b"XX\x2a\x00\x08\0\0\0" + tiff([(0x0112, 3, 1, short(6))])[8:]
    cases["short"] = b"II\x2a\x00\x08"
    cases["truncated_ifd"] = tiff([(0x0112, 3, 1, short(6)), (0x0110, 3, 1, short(1))])[:20]
    cases["odd_prefix"] = b"II\x00\x2a" + tiff([(0x0112, 3, 1, short(6))])[4:]
    return cases


def xmp(k, form):
    if form == "attr":
        return f'<x:xmpmeta><rdf:Description tiff:Orientation="{k}"/></x:xmpmeta>'.encode()
    return f"<x:xmpmeta><tiff:Orientation>{k}</tiff:Orientation></x:xmpmeta>".encode()


def jpeg_with_app1(jpeg, *segments):
    out = jpeg[:2]
    for s in segments:
        out += b"\xff\xe1" + struct.pack(">H", len(s) + 2) + s
    return out + jpeg[2:]


def orientation_files():
    im = picture(24, 16, 5)
    jpeg = save(im, "JPEG", quality=95)
    png = save(im, "PNG")
    webp = save(im, "WEBP", lossless=True)
    for name, t in exif_cases().items():
        record(f"exif/jpeg_{name}.jpg", jpeg_with_app1(jpeg, b"Exif\0\0" + t))
        record(f"exif/png_{name}.png", png[:33] + chunk(b"eXIf", t) + png[33:])
        record(f"exif/webp_{name}.webp", save(im, "WEBP", lossless=True, exif=b"Exif\0\0" + t))
    six = exif_cases()["o6"]
    # PNG: after the image data, as raw profile text, as XMP
    iend = png.rfind(b"IEND") - 4
    record("exif/png_exif_after_idat.png", png[:iend] + chunk(b"eXIf", six) + png[iend:])
    hexed = "\nexif\n" + str(len(six)) + "\n" + six.hex() + "\n"
    record("exif/png_raw_profile_text.png", png[:33] + chunk(b"tEXt", b"Raw profile type exif\0" + hexed.encode()) + png[33:])
    record("exif/png_raw_profile_ztxt.png", png[:33] + chunk(b"zTXt", b"Raw profile type exif\0\0" + zlib.compress(hexed.encode())) + png[33:])
    record("exif/png_raw_profile_bad_hex.png", png[:33] + chunk(b"tEXt", b"Raw profile type exif\0\nexif\n4\nzz11\n") + png[33:])
    record("exif/png_text_exif_key.png", png[:33] + chunk(b"tEXt", b"exif\0" + b"Exif\0\0" + six) + png[33:])
    for k in (3, 6, 8):
        for form in ("attr", "elem"):
            itxt = b"XML:com.adobe.xmp\0\0\0\0\0" + xmp(k, form)
            record(f"exif/png_xmp_{form}_{k}.png", png[:33] + chunk(b"iTXt", itxt) + png[33:])
            record(f"exif/jpeg_xmp_{form}_{k}.jpg", jpeg_with_app1(jpeg, b"http://ns.adobe.com/xap/1.0/\0" + xmp(k, form)))
            record(f"exif/webp_xmp_{form}_{k}.webp", save(im, "WEBP", lossless=True, xmp=xmp(k, form)))
    itxt_z = b"XML:com.adobe.xmp\0\1\0\0\0" + zlib.compress(xmp(6, "attr"))
    record("exif/png_xmp_compressed.png", png[:33] + chunk(b"iTXt", itxt_z) + png[33:])
    # EXIF without the tag, XMP with it; EXIF with a BYTE tag, XMP with it
    record("exif/jpeg_exif_none_xmp6.jpg", jpeg_with_app1(jpeg, b"Exif\0\0" + tiff([(0x0110, 3, 1, short(1))]),
                                                         b"http://ns.adobe.com/xap/1.0/\0" + xmp(6, "attr")))
    record("exif/jpeg_exif_byte_xmp6.jpg", jpeg_with_app1(jpeg, b"Exif\0\0" + exif_cases()["o6_byte"],
                                                         b"http://ns.adobe.com/xap/1.0/\0" + xmp(6, "attr")))
    # two Exif segments: Pillow appends the second to the first
    record("exif/jpeg_two_exif.jpg", jpeg_with_app1(jpeg, b"Exif\0\0" + exif_cases()["o3"], b"Exif\0\0" + exif_cases()["o6"]))
    record("exif/jpeg_two_xmp.jpg", jpeg_with_app1(jpeg, b"http://ns.adobe.com/xap/1.0/\0" + xmp(3, "attr"),
                                                   b"http://ns.adobe.com/xap/1.0/\0" + xmp(6, "attr")))
    # Pillow's own writer, all eight, on alpha and palette images too
    for k in range(1, 9):
        e = Image.Exif()
        e[0x0112] = k
        record(f"exif/pil_jpeg_{k}.jpg", save(im, "JPEG", quality=90, exif=e))
        record(f"exif/pil_png_rgba_{k}.png", save(alpha_picture(24, 16, 3), "PNG", exif=e))
        record(f"exif/pil_webp_lossy_{k}.webp", save(im, "WEBP", quality=70, exif=e))
        record(f"exif/pil_png_p_{k}.png", save(im.quantize(16), "PNG", exif=e))


# --- JPEG as Pillow writes it ------------------------------------------------------------------


def jpeg_files():
    sizes = [(1, 1), (1, 7), (7, 1), (2, 2), (3, 5), (8, 8), (9, 9), (15, 17), (16, 16), (17, 15), (23, 25), (31, 33),
             (33, 31), (47, 49), (64, 48), (100, 75), (127, 129), (161, 97)]
    qualities = [1, 10, 25, 50, 75, 90, 95, 100]
    n = 0
    for (w, h) in sizes:
        im = picture(w, h, w * 31 + h)
        for sub in (0, 1, 2, "L"):
            for prog in (False, True):
                q = qualities[n % len(qualities)]
                n += 1
                src = im.convert("L") if sub == "L" else im
                kw = {"quality": q, "progressive": prog}
                if sub != "L":
                    kw["subsampling"] = sub
                record(f"jpeg/s{sub}_q{q}_p{int(prog)}_{w}x{h}.jpg", save(src, "JPEG", **kw))
    im = picture(161, 97, 77)
    for sub in (0, 1, 2):
        for q in qualities:
            for prog in (False, True):
                record(f"jpeg/sweep_s{sub}_q{q}_p{int(prog)}.jpg", save(im, "JPEG", quality=q, subsampling=sub, progressive=prog))
        record(f"jpeg/opt_s{sub}.jpg", save(im, "JPEG", quality=85, subsampling=sub, optimize=True))
        for blocks in (1, 3, 7):
            try:
                record(f"jpeg/rst_blocks{blocks}_s{sub}.jpg", save(im, "JPEG", quality=85, subsampling=sub, restart_marker_blocks=blocks))
            except Exception as e:  # noqa: BLE001
                print("restart_marker_blocks", e)
        for rows in (1, 2):
            try:
                record(f"jpeg/rst_rows{rows}_s{sub}.jpg", save(im, "JPEG", quality=85, subsampling=sub, restart_marker_rows=rows))
            except Exception as e:  # noqa: BLE001
                print("restart_marker_rows", e)
    for q in (30, 75, 95, 100):
        record(f"jpeg/cmyk_q{q}.jpg", save(im.convert("CMYK"), "JPEG", quality=q))
        record(f"jpeg/cmyk_q{q}_p.jpg", save(im.convert("CMYK"), "JPEG", quality=q, progressive=True))
    for (w, h) in [(1024, 768), (1023, 767), (1920, 1080)]:
        big = picture(w, h, w)
        for sub in (0, 2):
            record(f"jpeg/big_{w}x{h}_s{sub}.jpg", save(big, "JPEG", quality=85, subsampling=sub))
        record(f"jpeg/big_{w}x{h}_p.jpg", save(big, "JPEG", quality=80, progressive=True))
    q90 = save(picture(64, 48, 3), "JPEG", quality=90)
    record("jpeg/odd_garbage_after.jpg", q90 + b"garbage" * 30)
    record("jpeg/odd_no_eoi.jpg", q90[:-2])
    record("jpeg/odd_junk_before_marker.jpg", q90[:2] + b"\x00\x01\x02" + q90[2:])
    record("jpeg/odd_fill_ff.jpg", q90[:2] + b"\xff\xff\xff" + q90[2:])
    sos = q90.find(b"\xff\xda")
    record("jpeg/odd_short_scan_then_eoi.jpg", q90[:sos + 200] + b"\xff\xd9")
    record("jpeg/odd_scan_garbled.jpg", q90[:sos + 60] + bytes(range(1, 200)) + q90[sos + 259:])
    record("jpeg/odd_12bit.jpg", q90.replace(b"\xff\xc0\x00\x11\x08", b"\xff\xc0\x00\x11\x0c", 1))
    record("jpeg/odd_zero_height.jpg", q90.replace(b"\xff\xc0\x00\x11\x08\x00\x30", b"\xff\xc0\x00\x11\x08\x00\x00", 1))


# --- WebP --------------------------------------------------------------------------------------


def scans(data):
    """Offsets of the SOS markers of a JPEG (markers are never escaped inside scan data)."""
    out, i = [], 2
    while True:
        i = data.find(b"\xff\xda", i)
        if i < 0:
            return out
        out.append(i)
        i += 2


def fewer_scans():
    """Progressive files with their last scans dropped but EOI kept: complete files whose
    coefficients are not all known, where libjpeg smooths blocks (and where libjpeg-turbo
    versions have changed)."""
    for (w, h), sub, mode in [((161, 97), 2, "RGB"), ((161, 97), 0, "RGB"), ((100, 75), 1, "RGB"), ((161, 97), None, "L"),
                              ((640, 480), 2, "RGB")]:
        im = picture(w, h, w * 3 + h)
        im = im.convert(mode)
        kw = {"quality": 85, "progressive": True}
        if sub is not None:
            kw["subsampling"] = sub
        data = save(im, "JPEG", **kw)
        at = scans(data)
        for keep in range(1, len(at)):
            record(f"jpeg/fewer_scans_{mode}{sub}_{w}x{h}_{keep}of{len(at)}.jpg", data[:at[keep]] + b"\xff\xd9")


def webp_files():
    for (w, h) in [(1, 1), (3, 3), (17, 9), (160, 96), (333, 201)]:
        im = picture(w, h, w + h)
        for q in (5, 50, 80, 100):
            record(f"webp/lossy_q{q}_{w}x{h}.webp", save(im, "WEBP", quality=q))
        for m in (0, 6):
            record(f"webp/lossy_m{m}_{w}x{h}.webp", save(im, "WEBP", quality=75, method=m))
        record(f"webp/lossless_{w}x{h}.webp", save(im, "WEBP", lossless=True))
        a = alpha_picture(w, h, w * h)
        record(f"webp/alpha_lossy_{w}x{h}.webp", save(a, "WEBP", quality=70, alpha_quality=50))
        record(f"webp/alpha_lossy_aq100_{w}x{h}.webp", save(a, "WEBP", quality=90, alpha_quality=100))
        record(f"webp/alpha_lossless_{w}x{h}.webp", save(a, "WEBP", lossless=True))
        record(f"webp/alpha_exact_{w}x{h}.webp", save(a, "WEBP", lossless=True, exact=True))
    im = picture(64, 48, 1)
    second = picture(64, 48, 2)
    record("webp/anim_lossy.webp", save(im, "WEBP", save_all=True, append_images=[second], quality=70))
    record("webp/anim_lossless.webp", save(im, "WEBP", save_all=True, append_images=[second], lossless=True))
    record("webp/anim_alpha.webp", save(alpha_picture(64, 48, 4), "WEBP", save_all=True, append_images=[second.convert("RGBA")], lossless=True))
    whole = save(im, "WEBP", quality=80)
    record("webp/odd_garbage_after.webp", whole + b"junk" * 20)
    record("webp/odd_cut.webp", whole[:len(whole) - 7])
    record("webp/odd_cut_header.webp", whole[:20])
    bad = bytearray(whole)
    bad[40] ^= 0xFF
    record("webp/odd_flipped.webp", bytes(bad))


# --- GIF, by Pillow and by hand ----------------------------------------------------------------


def lzw(indices, bits, clear_every=None):
    """A plain GIF LZW encoder (giflib's order: write a code, widen, then add the entry)."""
    clear, end = 1 << bits, (1 << bits) + 1

    def reset():
        return {(i,): i for i in range(clear)}, end + 1, bits + 1
    table, nxt, width = reset()
    codes = [(clear, width)]

    def emit(code):
        nonlocal width
        codes.append((code, width))
        if nxt >= (1 << width) and width < 12:
            width += 1
    w = ()
    for n, k in enumerate(indices):
        if clear_every and n and n % clear_every == 0 and w:
            emit(table[w])
            codes.append((clear, width))
            table, nxt, width = reset()
            w = ()
        wk = w + (k,)
        if wk in table:
            w = wk
            continue
        emit(table[w])
        if nxt < 4096:
            table[wk] = nxt
            nxt += 1
        else:
            codes.append((clear, width))
            table, nxt, width = reset()
        w = (k,)
    if w:
        emit(table[w])
    codes.append((end, width))
    out, acc, n = bytearray(), 0, 0
    for c, wd in codes:
        acc |= c << n
        n += wd
        while n >= 8:
            out.append(acc & 255)
            acc >>= 8
            n -= 8
    if n:
        out.append(acc)
    blocks = b"".join(bytes([len(out[i:i + 255])]) + bytes(out[i:i + 255]) for i in range(0, len(out), 255))
    return blocks + b"\0"


def gif(sw, sh, frames, gpal=None, bg=0, tail=b";"):
    """frames: dicts with x, y, w, h, indices, bits, lpal, trns, interlace, data (raw override)."""
    out = b"GIF89a" + struct.pack("<HHBBB", sw, sh, (0x80 | (len(gpal) // 3).bit_length() - 2) if gpal else 0, bg, 0)
    if gpal:
        out += gpal
    for f in frames:
        if f.get("trns") is not None:
            out += b"!\xf9\x04" + bytes([1]) + b"\x00\x00" + bytes([f["trns"]]) + b"\x00"
        flags = 0
        if f.get("lpal"):
            flags |= 0x80 | ((len(f["lpal"]) // 3).bit_length() - 2)
        if f.get("interlace"):
            flags |= 0x40
        out += b"," + struct.pack("<HHHHB", f["x"], f["y"], f["w"], f["h"], flags)
        if f.get("lpal"):
            out += f["lpal"]
        idx = f["indices"]
        if f.get("interlace"):
            rows = [idx[y * f["w"]:(y + 1) * f["w"]] for y in range(f["h"])]
            order = list(range(0, f["h"], 8)) + list(range(4, f["h"], 8)) + list(range(2, f["h"], 4)) + list(range(1, f["h"], 2))
            idx = [v for y in order for v in rows[y]]
        out += bytes([f["bits"]]) + f.get("data", lzw(idx, f["bits"], f.get("clear_every")))
    return out + tail


def pal(n, seed):
    rnd = random.Random(seed)
    return bytes(rnd.randrange(256) for _ in range(3 * n))


def gif_files():
    rgb = picture(40, 30, 11)
    record("gif/pil_still.gif", save(rgb, "GIF"))
    record("gif/pil_moving.gif", save(rgb, "GIF", save_all=True, append_images=[picture(40, 30, 12)]))
    record("gif/pil_gray.gif", save(rgb.convert("L"), "GIF"))
    record("gif/pil_trns.gif", save(rgb.quantize(16), "GIF", transparency=3))
    record("gif/pil_interlace.gif", save(rgb, "GIF", interlace=True))
    rnd = random.Random(5)
    w, h = 21, 13
    idx16 = [rnd.randrange(16) for _ in range(w * h)]
    g16 = pal(16, 1)
    record("gif/raw_plain.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4)], gpal=g16))
    record("gif/raw_interlace.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4, interlace=True)], gpal=g16))
    record("gif/raw_local_palette.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4, lpal=pal(16, 2))], gpal=g16))
    record("gif/raw_no_palette.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4)]))
    ramp = bytes(v for i in range(16) for v in (i, i, i))
    record("gif/raw_ramp_palette.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4)], gpal=ramp))
    record("gif/raw_trns.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4, trns=5)], gpal=g16))
    record("gif/raw_trns_no_palette.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4, trns=5)]))
    small = [rnd.randrange(16) for _ in range(9 * 5)]
    record("gif/raw_small_frame.gif", gif(w, h, [dict(x=3, y=4, w=9, h=5, indices=small, bits=4)], gpal=g16))
    record("gif/raw_small_frame_trns.gif", gif(w, h, [dict(x=3, y=4, w=9, h=5, indices=small, bits=4, trns=2)], gpal=g16))
    record("gif/raw_frame_grows.gif", gif(10, 6, [dict(x=5, y=3, w=w, h=h, indices=idx16, bits=4)], gpal=g16))
    idx256 = [rnd.randrange(256) for _ in range(w * h)]
    record("gif/raw_short_palette.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx256, bits=8)], gpal=pal(4, 3)))
    idx2 = [rnd.randrange(2) for _ in range(w * h)]
    record("gif/raw_bits1.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx2, bits=1)], gpal=pal(2, 4)))
    record("gif/raw_bits2.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx2, bits=2)], gpal=pal(2, 4)))
    record("gif/raw_bits8_4colors.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=8)], gpal=pal(4, 5)))
    big = picture(200, 150, 3).quantize(256)
    idxb = list(big.tobytes())
    bpal = bytes(big.getpalette()[:768]).ljust(768, b"\0")
    record("gif/raw_table_full.gif", gif(200, 150, [dict(x=0, y=0, w=200, h=150, indices=idxb, bits=8)], gpal=bpal))
    noisy = [rnd.randrange(256) for _ in range(300 * 200)]
    record("gif/raw_table_full_noise.gif", gif(300, 200, [dict(x=0, y=0, w=300, h=200, indices=noisy, bits=8)], gpal=pal(256, 9)))
    record("gif/raw_clears.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4, clear_every=7)], gpal=g16))
    full = lzw(idx16, 4)
    record("gif/raw_short_data_terminated.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4, data=bytes([20]) + full[1:21] + b"\0")], gpal=g16))
    record("gif/raw_no_trailer.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4)], gpal=g16, tail=b""))
    record("gif/raw_garbage_after.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4)], gpal=g16, tail=b";junk" * 9))
    record("gif/raw_more_data_than_pixels.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16 + idx16, bits=4)], gpal=g16))
    record("gif/raw_bad_code.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4, data=b"\x04\x10\xff\xff\xff\x00")], gpal=g16))
    record("gif/raw_bits13.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4, data=b"\x01\x00\x00")], gpal=g16).replace(b"\x04\x01\x00\x00", b"\x0d\x01\x00\x00"))
    record("gif/raw_no_image.gif", gif(w, h, [], gpal=g16))
    record("gif/raw_zero_frame.gif", gif(w, h, [dict(x=0, y=0, w=0, h=0, indices=[], bits=4)], gpal=g16))
    record("gif/raw_two_frames.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4), dict(x=1, y=1, w=5, h=5, indices=idx16[:25], bits=4)], gpal=g16))
    record("gif/raw_cut.gif", gif(w, h, [dict(x=0, y=0, w=w, h=h, indices=idx16, bits=4)], gpal=g16)[:-30])


# --- other formats and plain broken files ------------------------------------------------------


def other_files():
    rgb = picture(20, 10, 1)
    for kind, ext in (("BMP", "bmp"), ("TIFF", "tiff"), ("PPM", "ppm"), ("ICO", "ico"), ("TGA", "tga"), ("QOI", "qoi")):
        try:
            record(f"other/plain.{ext}", save(rgb, kind))
        except Exception as e:  # noqa: BLE001
            print(kind, e)
    record("other/empty.png", b"")
    record("other/text.png", b"this is no image at all")
    record("other/png_magic_only.png", b"\x89PNG\r\n\x1a\n")
    record("other/jpeg_soi_only.jpg", b"\xff\xd8\xff")
    record("other/gif_head_only.gif", b"GIF89a")
    record("other/riff_only.webp", b"RIFF\x10\0\0\0WEBP")
    head = struct.pack(">IIBBBBB", 30_000, 30_000, 8, 2, 0, 0, 0)
    record("other/promises_much.png", b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(b"\0" * 100)) + chunk(b"IEND", b""))
    head = struct.pack(">IIBBBBB", 13_000, 13_000, 8, 2, 0, 0, 0)
    record("other/promises_allowed.png", b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(b"\0" * 100)) + chunk(b"IEND", b""))
    head = struct.pack(">IIBBBBB", 16, 3300, 8, 2, 0, 0, 0)
    record("other/ratio_206.png", b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(b"\0" * (49 * 3300))) + chunk(b"IEND", b""))


def truncations():
    files = {
        "png": save(picture(30, 20, 1), "PNG"),
        "jpg": save(picture(30, 20, 1), "JPEG", quality=80),
        "pjpg": save(picture(30, 20, 1), "JPEG", quality=80, progressive=True),
        "webp": save(picture(30, 20, 1), "WEBP", quality=80),
        "gif": save(picture(30, 20, 1), "GIF"),
    }
    for kind, data in files.items():
        for cut in sorted({1, 2, 4, 8, 16, 33, 64, len(data) // 2, len(data) - 1}):
            if cut < len(data):
                record(f"cut/{kind}_{cut}.{'jpg' if kind == 'pjpg' else kind}", data[:cut])


def extras():
    for d in sys.argv[3:]:
        d = Path(d)
        for p in sorted(d.iterdir()):
            if p.suffix in (".rgb", ".json", ".expect"):
                continue
            record(f"{d.name}/{p.name}", p.read_bytes())


if __name__ == "__main__":
    groups = [png_kinds, png_oddities, orientation_files, jpeg_files, fewer_scans, webp_files, gif_files, other_files, truncations, extras]
    for g in groups:
        g()
        print(g.__name__, len(manifest), flush=True)
    meta = {"pillow": __version__, "libjpeg_turbo": features.version("libjpeg_turbo"), "webp": features.version("webp"),
            "python": sys.version.split()[0], "files": manifest}
    (OUT / "manifest.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("CORPUS_DONE", len(manifest))
