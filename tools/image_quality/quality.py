"""How well a server reads the pictures of make.py, and rllm against vLLM on them. Standard library only.

    python quality.py ask PICTURES OUT.json --url URL --engine NAME [--parallel 4] [--only KIND,...]
    python quality.py report RLLM.json VLLM.json

The key comes from NINFER_KEY and is never written. `ask` sends every question four ways:
    greedy   temperature 0, no thinking
    high-1, high-2   the defaults of the service with thinking (effort high), seeds 1 and 2, as people use it
    blind    as greedy but without the picture: a question that is right this way says nothing about pictures

THE RULES, written on 2026-12-25 before the first run:
    Q1  every request answered with 200 on both sides, and the same number of prompt tokens for the same question
    Q2  a question counts when neither side has it right blind. Its score is how many of the three ways are right.
        MISSED when the share of right answers of rllm is more than 2 points under that of vLLM, or when a one-sided sign
        test over the questions whose scores differ says that rllm is worse (p < 0.05)
    Q3  the edits of the copied passages (characters, over the length) of rllm at most 0.01 over those of vLLM, on average
    Q4  NOT JUDGED when more than a quarter of the questions were right blind
A request without an answer counts as wrong. Not judged, printed beside it: how many questions change between the two seeds
of one server, which is the noise that Q2 has to be read against.
A trial of 27 questions on both servers went before the run (2026-12-25). It changed the words of the questions, not the rules:
"only the value" made both servers answer "which branch" with its number. It also showed that there is time for 8 pictures of a
kind instead of 3.
The report ends with 0 OK, 1 MISSED, 3 NOT JUDGED. How good the answers are at all is printed for each kind of
picture and not judged: there is no number to hold it to.
"""
import argparse
import base64
import concurrent.futures
import http.client
import json
import math
import os
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

WAYS = ("greedy", "high-1", "high-2")
SHORT = " Chỉ ghi câu trả lời, không giải thích."
# Only after a plain number: the codes end in letters too, and one read without its last letter is read wrong.
UNITS = re.compile(r"([\d.,]*\d)(?:đồng|vnđ|vnd|đ|phút|giây|vôn|%|v|s)")
MOST_LOWER, MOST_P, MOST_EDITS, MOST_BLIND = 0.02, 0.05, 0.01, 0.25


def canon(text):
    text = unicodedata.normalize("NFC", text).casefold().replace("≤", "<=").replace("≥", ">=")
    text = re.sub(r"[\s*`\"'“”]", "", text).rstrip(".")
    number = UNITS.fullmatch(text)
    return number[1] if number else text


def right(answer, reply):
    return bool(reply) and canon(answer) == canon(reply)


def edits(a, b):
    """The least number of characters to add, drop or change, over the length of `a`."""
    a, b = (" ".join(unicodedata.normalize("NFC", x).split()) for x in (a, b))
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        before, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            before, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, before + (x != y))
    return row[-1] / max(1, len(a))


def body(model, ask, way, picture):
    content = [{"type": "text", "text": ask}]
    if way != "blind":
        content.insert(0, {"type": "image_url", "image_url": {"url": picture}})
    out = dict(model=model, messages=[{"role": "user", "content": content}])
    if way.startswith("high"):
        out.update(reasoning_effort="high", seed=int(way[-1]), max_tokens=8000)
    else:
        out.update(reasoning_effort="none", temperature=0, max_tokens=1500)
    return out


def send(url, key, data):
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(data).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    began = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            status, got = response.status, json.loads(response.read())
    except urllib.error.HTTPError as e:
        return dict(status=e.code, error=e.read(500).decode(errors="replace").replace(key or "\0", "KEY"), seconds=time.monotonic() - began)
    except (OSError, ValueError, http.client.HTTPException) as e:
        return dict(status=None, error=f"{type(e).__name__}: {e}", seconds=time.monotonic() - began)
    try:
        choice = got["choices"][0]
        return dict(status=status, reply=choice["message"].get("content") or "", finish=choice["finish_reason"], prompt_tokens=got["usage"]["prompt_tokens"],
                    tokens=got["usage"]["completion_tokens"], seconds=round(time.monotonic() - began, 3))
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        return dict(status=None, error=f"a 200 without an answer: {type(e).__name__}: {e}", seconds=time.monotonic() - began)


def ask(args):
    key = os.environ.get("NINFER_KEY", "")
    cases = json.loads((args.pictures / "cases.json").read_text(encoding="utf-8"))
    if args.only:
        cases = [c for c in cases if c["name"].rsplit("-", 1)[0] in args.only.split(",")]
    jobs = []
    for case in cases:
        kind = "png" if case["file"].endswith(".png") else "jpeg"
        picture = f"data:image/{kind};base64," + base64.b64encode((args.pictures / case["file"]).read_bytes()).decode()
        for q in case["questions"]:
            text = q["ask"] + (SHORT if q["kind"] == "exact" else "")
            jobs += [(case["name"], q, way, body(args.model, text, way, picture)) for way in (*WAYS, "blind")]
    rows, lock, began = [], threading.Lock(), time.monotonic()

    def save():
        """What is answered so far: a run that is cut keeps it."""
        rows.sort(key=lambda r: (r["id"], r["way"]))
        new = args.out.with_suffix(".new")
        new.write_text(json.dumps(dict(engine=args.engine, seconds=round(time.monotonic() - began, 1), rows=rows), ensure_ascii=False, indent=0), encoding="utf-8")
        new.replace(args.out)

    def one(job):
        name, q, way, data = job
        got = send(args.url.rstrip("/"), key, data)
        row = dict(picture=name, id=q["id"], kind=q["kind"], way=way, answer=q["answer"], **got)
        with lock:
            rows.append(row)
            if len(rows) % 50 == 0:
                save()
                print(f"{len(rows)} of {len(jobs)}, {time.monotonic() - began:.0f} s", flush=True)

    with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(one, jobs))
    save()
    bad = [r for r in rows if r["status"] != 200]
    print(f"QUALITY ASK {args.engine}: {len(rows)} requests in {time.monotonic() - began:.0f} s, {len(bad)} not 200")
    for r in bad[:3]:
        print("  ", r["id"], r["way"], r["status"], r.get("error"))
    return 1 if bad else 0


def worse(fewer, more):
    """The chance of at least `more` of `fewer + more` questions going one way if both were alike."""
    n = fewer + more
    return sum(math.comb(n, k) for k in range(more, n + 1)) / 2 ** n if n else 1.0


def report(args):
    ours, theirs = (json.loads(p.read_text(encoding="utf-8")) for p in (args.rllm, args.vllm))
    one, two = ({(r["id"], r["way"]): r for r in x["rows"]} for x in (ours, theirs))
    missed, unjudged = [], []
    if set(one) != set(two) or not one:
        print("MISSED Q1: the two files do not hold the same questions")
        return 1
    failed = [(e, k) for e, rows in (("rllm", one), ("vllm", two)) for k, r in rows.items() if r["status"] != 200]
    if failed:
        missed.append(f"Q1: {len(failed)} requests without a 200: {failed[:4]}")
    # A request without an answer counts as a wrong one below, so that the table is still there to look at.
    for row in (*one.values(), *two.values()):
        row.setdefault("reply", "")
    parted = [k for k in one if one[k]["status"] == two[k]["status"] == 200 and one[k]["prompt_tokens"] != two[k]["prompt_tokens"]]
    if parted:
        missed.append(f"Q1: {len(parted)} questions with another number of prompt tokens: {parted[:4]}")
    ids = sorted({i for i, _ in one if one[i, "greedy"]["kind"] == "exact"})
    blind = [i for i in ids if any(right(rows[i, "blind"]["answer"], rows[i, "blind"]["reply"]) for rows in (one, two))]
    seen = [i for i in ids if i not in blind]
    if len(blind) > MOST_BLIND * len(ids):
        unjudged.append(f"Q4: {len(blind)} of {len(ids)} questions were right without the picture")
    good = [{i: [right(rows[i, w]["answer"], rows[i, w]["reply"]) for w in WAYS] for i in seen} for rows in (one, two)]
    print(f"questions {len(ids)}, right without the picture and left out: {len(blind)}, counted {len(seen)}, each asked {len(WAYS)} ways")
    print("| Pictures | Questions | rllm greedy | vllm greedy | rllm high | vllm high |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    kinds = sorted({one[i, "greedy"]["picture"].rsplit("-", 1)[0] for i in seen})
    for kind in [*kinds, "all"]:
        of = [i for i in seen if kind == "all" or one[i, "greedy"]["picture"].rsplit("-", 1)[0] == kind]
        cells = [f"{sum(g[i][0] for i in of) / len(of):.1%}" for g in good], [f"{sum(sum(g[i][1:]) for i in of) / (2 * len(of)):.1%}" for g in good]
        print(f"| {kind} | {len(of)} | {cells[0][0]} | {cells[0][1]} | {cells[1][0]} | {cells[1][1]} |")
    if seen:
        share = [sum(map(sum, g.values())) / (len(WAYS) * len(seen)) for g in good]
        up = sum(sum(good[0][i]) > sum(good[1][i]) for i in seen)
        down = sum(sum(good[0][i]) < sum(good[1][i]) for i in seen)
        p = worse(up, down)
        line = f"Q2: right rllm {share[0]:.1%}, vllm {share[1]:.1%}; rllm better in {up} questions, worse in {down}, p {p:.3f}"
        if share[0] < share[1] - MOST_LOWER or p < MOST_P:
            missed.append(line)
        else:
            print("OK " + line)
    texts = sorted({i for i, _ in one if one[i, "greedy"]["kind"] == "text"})
    if texts:
        mean = [sum(edits(rows[i, w]["answer"], rows[i, w]["reply"]) for i in texts for w in WAYS) / (len(texts) * len(WAYS)) for rows in (one, two)]
        line = f"Q3: edits of {len(texts)} copied passages, 3 ways: rllm {mean[0]:.4f}, vllm {mean[1]:.4f}"
        if mean[0] > mean[1] + MOST_EDITS:
            missed.append(line)
        else:
            print("OK " + line)
    if seen:
        flips = [sum(g[i][1] != g[i][2] for i in seen) for g in good]
        greedy = [sum(good[a][i][0] and not good[1 - a][i][0] for i in seen) for a in (0, 1)]
        print(f"NOTE noise: right with one seed and wrong with the other: rllm {flips[0]}, vllm {flips[1]} questions; greedy right only in rllm {greedy[0]}, only in vllm {greedy[1]}")
    cut = [sum(r.get("finish") == "length" for r in rows.values()) for rows in (one, two)]
    print(f"NOTE answers cut by max_tokens: rllm {cut[0]}, vllm {cut[1]}; seconds for all: rllm {ours['seconds']}, vllm {theirs['seconds']}")
    for i in seen:
        a, b = good[0][i], good[1][i]
        if sum(a) != sum(b) or not any(a):
            wrong = [[rows[i, w]["reply"][:50] for w, ok in zip(WAYS, g) if not ok] for rows, g in ((one, a), (two, b))]
            print(f"NOTE {i}: {one[i, 'greedy']['answer']!r}; rllm {sum(a)} of 3 {wrong[0]}, vllm {sum(b)} of 3 {wrong[1]}")
    for line in missed:
        print("MISSED " + line)
    for line in unjudged:
        print("NOT JUDGED " + line)
    if not missed and not unjudged:
        print("QUALITY OK: rllm reads these pictures as well as vLLM, by the rules of quality.py")
    return 1 if missed else 3 if unjudged else 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="quality.py")
    modes = parser.add_subparsers(dest="mode", required=True)
    a = modes.add_parser("ask")
    a.add_argument("pictures", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--url", required=True)
    a.add_argument("--engine", required=True)
    a.add_argument("--model", default="qwen4-35b-a3b")
    a.add_argument("--parallel", type=int, default=4)
    a.add_argument("--only")
    b = modes.add_parser("report")
    b.add_argument("rllm", type=Path)
    b.add_argument("vllm", type=Path)
    args = parser.parse_args(argv)
    return ask(args) if args.mode == "ask" else report(args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
