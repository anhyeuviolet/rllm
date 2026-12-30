"""Where the time goes when the same picture is asked about again.
Standard library only.

    python again.py split OUT.json [--kind long_page]
        an answer file of quality.py: the greedy times of the first question on each picture apart from the later ones.
        quality.py sends four requests at once, so a later question may still wait for the encoder of the first
    python again.py ask PICTURE --url URL [--times 5]
        one request at a time to a server that has not seen PICTURE: the first question, the same one again, and
        another one, each `--times` times, one token of answer each. With the counters of /metrics around them

The name of the model comes from RLLM_MODEL (default qwen4-35b-a3b), the key from NINFER_KEY; the key is never written.
"""
import argparse
import base64
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path

COUNTERS = ("rllm:images_decoded_total", "rllm:images_encoded_total", "rllm:image_cache_hits_total", "rllm:image_encode_seconds_total")
ASKS = ("What is the title of this page?", "How many paragraphs does this page have?")


def split(rows, kind):
    """{way of asking: {the place of the question on its picture: [seconds]}}, the places as quality.py sends them."""
    pictures = {}
    for r in rows:
        if r["picture"].rsplit("-", 1)[0] == kind and r["way"] == "greedy" and r["status"] == 200:
            pictures.setdefault(r["picture"], []).append(r)
    out = {}
    for of in pictures.values():
        for place, r in enumerate(sorted(of, key=lambda r: r["id"])):
            out.setdefault(place, []).append(r["seconds"])
    return out


def counters(url):
    """The counters of images, summed over their labels; those of another server are missing."""
    with urllib.request.urlopen(url + "/metrics", timeout=10) as r:
        text = r.read().decode()
    out = dict.fromkeys(COUNTERS)
    for row in text.splitlines():
        name = row.split("{")[0].split(" ")[0]
        if name in out:
            out[name] = (out[name] or 0) + float(row.rsplit(" ", 1)[1])
    return out


def send(url, picture, question):
    body = dict(model=os.environ.get("RLLM_MODEL", "qwen4-35b-a3b"), temperature=0, max_tokens=1, reasoning_effort="none", messages=[dict(role="user", content=[
        dict(type="image_url", image_url=dict(url=picture)), dict(type="text", text=question)])])
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('NINFER_KEY', '')}"}
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), headers)
    began = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as r:
        usage = json.loads(r.read())["usage"]
    return time.perf_counter() - began, usage["prompt_tokens"], (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0


def ask(path, url, times):
    kind = "png" if path.suffix == ".png" else "jpeg"
    picture = f"data:image/{kind};base64," + base64.b64encode(path.read_bytes()).decode()
    print("| Request | s, one after the other | Prompt | Cached | " + " | ".join(name.split(":")[1] for name in COUNTERS) + " |\n"
          "| --- | --- | ---: | ---: |" + " ---: |" * len(COUNTERS))
    for label, question, n in (("first", ASKS[0], 1), ("the same again", ASKS[0], times), ("another question", ASKS[1], times)):
        before, got = counters(url), [send(url, picture, question) for _ in range(n)]
        after = counters(url)
        more = ["-" if after[name] is None else f"{after[name] - (before[name] or 0):g}" for name in COUNTERS]
        print(f"| {label} | {' '.join(f'{s:.3f}' for s, _, _ in got)} | {got[-1][1]} | {got[-1][2]} | " + " | ".join(more) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="again.py")
    modes = parser.add_subparsers(dest="mode", required=True)
    s = modes.add_parser("split")
    s.add_argument("out", type=Path)
    s.add_argument("--kind", default="long_page")
    a = modes.add_parser("ask")
    a.add_argument("picture", type=Path)
    a.add_argument("--url", required=True)
    a.add_argument("--times", type=int, default=5)
    args = parser.parse_args()
    if args.mode == "ask":
        ask(args.picture, args.url.rstrip("/"), args.times)
    else:
        for place, seconds in sorted(split(json.loads(args.out.read_text(encoding="utf-8"))["rows"], args.kind).items()):
            print(f"question {place + 1} of a picture: median {statistics.median(seconds):.2f} s of {len(seconds)}, "
                  f"{min(seconds):.2f} to {max(seconds):.2f}")
