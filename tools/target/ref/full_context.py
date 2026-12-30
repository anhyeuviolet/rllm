"""Sessions as long as the context at once: what the KV pages and the workspace of a server have to hold. Standard library only.

    python full_context.py CASES.json --url URL [--model M] [--sessions 3] [--context 262144] [--tokens 1500] [--image FILE]

CASES.json is of tools/kv_quality/make.py, at least as many contexts as sessions and longer than wanted; each text is cut until the
server takes it. The key comes from NINFER_KEY. First every prompt is read alone, so that all come back from the prefix cache and
then generate together; the last carries the image, if there is one. Then all ask at once for the value of a planted constant and a
long description, each with all the tokens that the context leaves, so that each holds a full session of KV pages. It ends with

    OK / MISSED FULL: every session answers at once, with the right value, and --tokens pieces of text come from each while all run

and exit code 0 or 1. The most of the workspace is in the last lines of the server (PEAK workspace), not here.
"""
import argparse
import base64
import http.client
import json
import os
import sys
import threading
import time
import urllib.parse
from pathlib import Path

# Room for the answer beside --tokens pieces: a piece of a server with drafts is up to 4 tokens, 2.2 to 2.9 as measured.
PER_PIECE, SPARE = 4, 500
# A prompt may be this much shorter than the context allows: more is not the load that was asked for.
SHORT = .02


def ask(url, key, body, watch=None, stop=None):
    """One streamed request: (status, text, pieces, usage, finish). `watch(n, text)` hears of every piece; `stop()` ends it. A piece
    is one token or, with drafts, the few of a round: pieces are never more than the tokens."""
    at = urllib.parse.urlsplit(url)
    link = http.client.HTTPConnection(at.hostname, at.port, timeout=900)
    try:
        link.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        got = link.getresponse()
        if got.status != 200:
            return got.status, got.read(400).decode(errors="replace"), 0, {}, None
        text, drawn, usage, finish = "", 0, {}, None
        for line in got:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            piece = json.loads(line[6:])
            usage = piece.get("usage") or usage
            for choice in piece["choices"]:
                delta = choice["delta"].get("content") or choice["delta"].get("reasoning_content") or ""
                text += delta
                drawn += bool(delta)
                finish = choice["finish_reason"] or finish
            if watch:
                watch(drawn, text)
            if stop and stop():
                break
        return 200, text, drawn, usage, finish
    finally:
        link.close()


def metrics(url):
    at = urllib.parse.urlsplit(url)
    link = http.client.HTTPConnection(at.hostname, at.port, timeout=20)
    try:
        link.request("GET", "/metrics")
        lines = link.getresponse().read().decode().splitlines()
    finally:
        link.close()
    out = {}
    for line in lines:
        if line and line[0] != "#":
            name, value = line.rsplit(" ", 1)
            out[name.split("{")[0]] = float(value)
    return out


def body(args, text, question, most, image):
    content = [{"type": "text", "text": f"Here is a part of a code base.\n\n{text}\n\n{question}"}]
    if image:
        content.insert(0, {"type": "image_url", "image_url": {"url": image}})
    return dict(model=args.model, messages=[dict(role="user", content=content)], reasoning_effort="none", temperature=0, max_tokens=most, stream=True,
                stream_options=dict(include_usage=True))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="full_context.py")
    parser.add_argument("cases", type=Path)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--tokens", type=int, default=1500)
    parser.add_argument("--image", type=Path)
    args = parser.parse_args(argv)
    key = os.environ.get("NINFER_KEY", "")
    contexts = [c for c in json.loads(args.cases.read_text(encoding="utf-8"))["contexts"] if c["variant"] == "a"][:args.sessions]
    if len(contexts) < args.sessions:
        parser.error("not enough contexts")
    ready, headroom = [], PER_PIECE * args.tokens + SPARE
    longest = args.context - headroom
    for n, c in enumerate(contexts):
        image = None
        if args.image and n == args.sessions - 1:
            image = "data:image/png;base64," + base64.b64encode(args.image.read_bytes()).decode()
        # A constant to copy at half of the depth: it stays when the end is cut.
        item = next(q for q in c["questions"] if q["kind"] == "copy" and q["depth"] == .5)
        name = item["ask"].split("`")[1]
        question = f"First write the value of `{name}` alone on the first line. Then describe every file above, one after another, in full detail, at least 200 words for each file."
        text = c["text"]
        for _ in range(40):
            began = time.monotonic()
            status, said, _, usage, _ = ask(args.url, key, body(args, text, question, 1, image))
            if status == 200 and usage["prompt_tokens"] <= longest:
                break
            if status not in (200, 400):
                print(f"MISSED FULL: session {n + 1} got {status}: {said[:200]}")
                return 1
            # What was read says how much to cut; a refusal says nothing.
            keep = longest / usage["prompt_tokens"] * .998 if status == 200 else .985
            text = text[:int(len(text) * keep)]
        else:
            print(f"MISSED FULL: session {n + 1} never fitted")
            return 1
        if usage["prompt_tokens"] < longest - SHORT * args.context:
            print(f"MISSED FULL: session {n + 1} has a prompt of {usage['prompt_tokens']} tokens only, {longest} were wanted: the contexts of the file are too short")
            return 1
        print(f"FULL session {n + 1}: a prompt of {usage['prompt_tokens']} tokens{', with the image' if image else ''}, read in {time.monotonic() - began:.1f} s", flush=True)
        ready.append((body(args, text, question, args.context - usage["prompt_tokens"], image), item["answer"]))
    drawn, texts, results = [0] * len(ready), [""] * len(ready), [None] * len(ready)
    together, most, lock = [0] * len(ready), {}, threading.Lock()
    done = threading.Event()

    def one(n):
        def watch(count, text):
            with lock:
                before, drawn[n], texts[n] = drawn[n], count, text
                # Pieces count only while every session is drawing.
                if all(drawn) and not any(r is not None for r in results):
                    together[n] += count - before
                if min(together) >= args.tokens:
                    done.set()
        try:
            results[n] = ask(args.url, key, ready[n][0], watch, done.is_set)
        except Exception as e:  # noqa: BLE001 - said below
            results[n] = (None, f"{type(e).__name__}: {e}", 0, {}, None)

    threads = [threading.Thread(target=one, args=(n,)) for n in range(len(ready))]
    began = time.monotonic()
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        try:
            for name, value in metrics(args.url).items():
                if name in ("rllm:kv_pages_used", "rllm:kv_pages_reserved", "vllm:num_requests_running", "vllm:num_requests_waiting"):
                    most[name] = max(most.get(name, 0), value)
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(.5)
    wrong = []
    for n, (got, (_, answer)) in enumerate(zip(results, ready), 1):
        first = got[1].strip().splitlines()[0].strip("`\"' ") if got[0] == 200 and got[1].strip() else got[1][:120]
        print(f"FULL session {n}: status {got[0]}, {together[n - 1]} pieces while all ran, first line {first!r}, wanted {answer!r}")
        if got[0] != 200 or first != answer:
            wrong.append(n)
    print(f"FULL most seen in /metrics: {most}, {time.monotonic() - began:.0f} s")
    held, running = most.get("rllm:kv_pages_reserved", 0), most.get("vllm:num_requests_running", 0)
    if running < args.sessions or held <= 0:
        print(f"MISSED FULL: /metrics saw {running:.0f} requests at once and {held:.0f} KV pages reserved")
        return 1
    if wrong or min(together) < args.tokens:
        print(f"MISSED FULL: sessions {wrong} wrong, fewest pieces together {min(together)}, wanted {args.tokens}")
        return 1
    print(f"OK FULL: {len(ready)} sessions of up to {args.context} tokens at once, at least {args.tokens} pieces of each while all ran, each value right")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
