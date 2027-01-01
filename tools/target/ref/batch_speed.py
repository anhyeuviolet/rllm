"""Several sessions side by side, with the same token IDs for rllm and vLLM.

python batch_speed.py prompts CASES.json       # in the reference image
python batch_speed.py http CASES.json [--url URL] [--engine NAME] [--answers DIR] [--rounds N]   # against a server
python batch_speed.py report RLLM_LOG [VLLM_LOG]

The speed of a session counts only the time in which all sessions generate: from the first token
of the last one to the last token of the first one to end. End tokens are ignored by both.

With --rounds the case with the most sessions and the longest prompts runs N times: there the two
engines lay closest in the first runs. Every round is printed, and the medians are judged.

What a second card is worth with several sessions:

python batch_speed.py pairs CASES.json [--url URL] [--engine NAME] [--rounds N] [--sent FILE]
python batch_speed.py pair-report LOG --alone RLLM_LOG

`pairs` runs only the case with the most sessions and the longest prompts, 2N times in one server
process: the pipe on and off in the order A B B A (the header X-Rllm-Front: off turns it off for a
request). `pair-report` holds the runs with the pipe on to those with it off: the time to the first
token at every read position (the session read k-th in its run, median over the runs; every round
is printed too) and the time of the whole run no more than 2% longer, the slowest session
draws no more than 1% slower, and the 95th percentile of the gaps between tokens while others read
at most 200 ms and at most 5 ms more. When the runs without the pipe are more than 1% slower than a
separate run of the same case (--alone, the batch log of a server on one card, the same day), the
base has drifted: it is said, and every figure is held to the better of the two. The time to the
first token of every session by its number is still printed, as information only: the engine
reads prompts of about one length one after another, in an order that changes between runs,
so a session number is no place in the queue. `--sent FILE`
adds a line for every request to FILE, as speed.py does, for front_metrics.py.

Every row of `http` and `pairs` carries `session`, `t` and,
in a dry run, `dry`. `report` with a log of vLLM holds the rows of both to the session file
(`--session-file`, default RLLM_SESSION_FILE), as speed.py does. RLLM_SIZE=dry makes `prompts`
write the cases of the dry run; a report of dry rows only prints its speeds, as lines DRY.
"""
import argparse
import json
import math
import os
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

import speed

GAP_LIMIT_MS = 200
# The limits of `pair-report`.
FIRST_TOKEN_WORSE = .02
DRAW_WORSE = .01
GAP_MORE_MS = 5
# Lines of the document of `long` in a dry run: 4 chunks a session.
DRY_LONG_LINES = 208


def document(s, n):
    """Another text for every session, so no prefix is shared."""
    return "\n".join(f"Tài liệu {s}, dòng {i}: kho số {(i + s * 13) % 97} nhận {(i * 7 + s * 31) % 1000} "
                     f"thùng sơn loại {(i + s) % 11}, người kiểm NV{(i * 3 + s) % 53}." for i in range(n))


def prompts(path, tok=None):
    """With RLLM_SIZE=dry the cases of the dry run: `long` of 4 chunks a session (7,135 to
    7,165 tokens), `short` as it is, 256 tokens generated, `dry` in every case."""
    dry = speed.dry_size()
    tok = tok or speed.tokenizer()
    ask = ("\n\nViết một bài dài khoảng 1500 chữ tiếng Việt, nhiều mục, về cách bảo quản sơn "
           "chống thấm trong kho.")
    cases = []
    for name, lines in (("short", 8), ("long", DRY_LONG_LINES if dry else 2450)):
        ids = [list(tok.apply_chat_template([{"role": "user", "content": document(s, lines) + ask}],
                                            add_generation_prompt=True, enable_thinking=False,
                                            tokenize=True, return_dict=False)) for s in range(4)]
        case = {"name": name, "max_tokens": speed.DRY_TOKENS if dry else 1000, "prompts": ids}
        if dry:
            case["dry"] = True
        cases.append(case)
        print(name, [len(p) for p in ids])
    path.write_text(json.dumps(cases))


def request(url, prompt, seed, max_tokens, start, out, front=None, sent=None):
    body = dict(model=speed.model_name(), prompt=prompt, max_tokens=max_tokens, seed=seed, stream=True,
                stream_options={"include_usage": True}, ignore_eos=True,
                temperature=1., top_k=20, top_p=.95, min_p=.05)
    headers = {"Content-Type": "application/json", **speed.key_headers()}
    if front == "off":
        headers[speed.FRONT_HEADER] = "off"
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(), headers=headers)
    stamps = []
    text = ""
    usage = None
    with urllib.request.urlopen(req, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            if event["choices"]:
                stamps.append(time.perf_counter() - start)
                text += event["choices"][0]["text"]
    speed.note(sent, "batch", front, usage)
    if (usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != max_tokens
            or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)):
        raise ValueError(f"unexpected usage {usage}")
    out[seed] = stamps, text


def together(url, case, k, front=None, sent=None):
    """The first k sessions of a case at once: {session: (stamps, text)}."""
    out = {}
    start = time.perf_counter()
    threads = [threading.Thread(target=request, args=(url, p, s, case["max_tokens"], start, out, front, sent))
               for s, p in enumerate(case["prompts"][:k])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if len(out) != k:
        raise ValueError("a request failed")
    return out


def http(path, url, engine, answers, rounds=1, sent=None):
    cases = json.loads(path.read_text())
    request(url, cases[0]["prompts"][0], 0, 8, time.perf_counter(), {}, sent=sent)
    runs = [(case, k, 0) for case in cases for k in range(1, len(case["prompts"]) + 1)]
    runs += [(*runs[-1][:2], r) for r in range(1, rounds)]
    for case, k, r in runs:
        out = together(url, case, k, sent=sent)
        if answers:
            for s in range(k):
                again = f"-{r}" if r else ""
                (answers / f"{case['name']}-{k}x-{s}{again}.txt").write_text(out[s][1], encoding="utf-8")
        print("BATCH", json.dumps(speed.stamp({"engine": engine, "name": case["name"], "sessions": k, "round": r,
                                               "max_tokens": case["max_tokens"],
                                               "prompts": [len(p) for p in case["prompts"][:k]],
                                               "stamps": [out[s][0] for s in range(k)]}, case)), flush=True)


def pairs(path, url, engine, answers, rounds=3, sent=None):
    """The last case with all its sessions, 2 * rounds times, the pipe on and off A B B A."""
    cases = json.loads(path.read_text())
    request(url, cases[0]["prompts"][0], 0, 8, time.perf_counter(), {}, sent=sent)
    case = cases[-1]
    k = len(case["prompts"])
    for i in range(2 * rounds):
        front = speed.ORDER[i % len(speed.ORDER)]
        out = together(url, case, k, front, sent)
        if answers:
            for s in range(k):
                (answers / f"{case['name']}-{k}x-{s}-{i}-{front}.txt").write_text(out[s][1], encoding="utf-8")
        print("BATCH", json.dumps(speed.stamp({"engine": engine, "name": case["name"], "sessions": k, "round": i // 2,
                                               "front": front, "max_tokens": case["max_tokens"],
                                               "prompts": [len(p) for p in case["prompts"][:k]],
                                               "stamps": [out[s][0] for s in range(k)]}, case)), flush=True)


def missing_times(row):
    return row.get("engine") == "rllm" and any(len(s) != row.get("max_tokens") for s in row["stamps"])


def speeds(row):
    """Tokens per second of every session while all generate, and the gaps while others read."""
    stamps = row["stamps"]
    if missing_times(row):
        raise ValueError(f"{row['name']} x{row['sessions']}: expected one timestamp per rllm token")
    lo, hi = max(s[0] for s in stamps), min(s[-1] for s in stamps)
    if hi - lo < 1:
        raise ValueError(f"{row['name']} x{row['sessions']}: the sessions hardly overlap")
    rates = []
    for s in stamps:
        inside = [t for t in s if lo <= t <= hi]
        if len(inside) < 2 or inside[-1] <= inside[0]:
            raise ValueError(f"{row['name']} x{row['sessions']}: no speed in the common interval")
        per_event = row.get("max_tokens", len(s)) / len(s)
        rates.append((len(inside) - 1) * per_event / (inside[-1] - inside[0]))
    # The gap in which the last prompt ends counts too: it holds the last chunk.
    gaps = sorted(b - a for s in stamps for a, b in zip(s, s[1:]) if a < lo)
    p95 = gaps[int(.95 * (len(gaps) - 1))] * 1000 if gaps else None
    return rates, p95


def load(path):
    rows = [json.loads(x[6:]) for x in Path(path).read_text().splitlines() if x.startswith("BATCH ")]
    if not rows:
        raise ValueError(f"no results in {path}")
    groups = {}
    for r in rows:
        groups.setdefault((r["name"], r["sessions"]), []).append(r)
    return groups


def judge(rows):
    """The slowest session and the gap of every round, and the medians."""
    rounds = [(min(rates), gap) for rates, gap in map(speeds, rows)]
    gaps = [gap for _, gap in rounds if gap is not None]
    return rounds, statistics.median(r for r, _ in rounds), statistics.median(gaps) if gaps else None


def rows_of(path):
    return [json.loads(x[6:]) for x in Path(path).read_text().splitlines() if x.startswith("BATCH ")]


def check_cases(groups, engine, dry=False):
    """One round at each size, three at long x4 except in a dry run."""
    wrong = []
    want = {(name, k) for name in ("short", "long") for k in range(1, 5)}
    if groups.keys() != want:
        wrong.append(f"{engine}: missing cases {sorted(want - groups.keys())}, extra {sorted(groups.keys() - want)}")
    if engine not in ("rllm", "vllm"):
        wrong.append(f"unknown engine {engine!r}")
    for (name, k), rows in groups.items():
        label = f"{engine} {name} x{k}"
        if (name, k) not in want:
            continue
        rounds = 3 if (name, k) == ("long", 4) and not dry else 1
        if len(rows) != rounds or {r.get("round") for r in rows} != set(range(rounds)):
            wrong.append(f"{label}: expected rounds 0 to {rounds - 1} once each")
        for row in rows:
            if row.get("engine") != engine:
                wrong.append(f"{label}: wrong engine {row.get('engine')!r}")
            if row.get("max_tokens") != (speed.DRY_TOKENS if dry else 1000):
                wrong.append(f"{label}: wrong max_tokens")
            prompts, stamps = row.get("prompts") or [], row.get("stamps") or []
            if len(prompts) != k or not all(type(n) is int and n > 0 for n in prompts):
                wrong.append(f"{label}: expected {k} prompts")
            elif (name, 4) in groups and prompts != (groups[name, 4][0].get("prompts") or [])[:k]:
                wrong.append(f"{label}: different prompts from {name} x4")
            if len(stamps) != k or any(len(s) < 2 or not all(math.isfinite(t) for t in s)
                                       or s != sorted(s) for s in stamps):
                wrong.append(f"{label}: expected {k} streams of token times")
            elif missing_times(row):
                wrong.append(f"{label}: expected one timestamp per rllm token")
            elif not dry and k > 1 and len({tuple(s) for s in stamps}) != k:
                wrong.append(f"{label}: duplicate streams")
    return wrong


def report(path, other=None, session_file=None):
    """The slowest session of every case, against vLLM when its log is given. With a log of
    vLLM both logs must carry the session of the session file (speed.same_session); dry rows judge
    no speed (dry_report)."""
    kinds = {bool(r.get("dry")) for p in (path, other) if p for r in rows_of(p)}
    if len(kinds) > 1:
        sys.exit(f"{speed.MIXED} ({path}, {other})")
    if kinds == {True}:
        return dry_report(path, other, session_file)
    for line in Path(path).read_text().splitlines():
        if line.startswith("STEP "):
            r = json.loads(line[5:])
            first = f" (recording {r['record_ms']:.1f})" if r["record_ms"] else ""
            print(f"past={r['past']} {r['sessions']}x{r['tokens']}: {r['ms']:.2f} ms{first}")
    ours, theirs = load(path), load(other) if other else {}
    missed = []
    if other:
        missed += speed.same_session([("rllm", path), ("vLLM", other)], session_file, rows_of=rows_of)
        missed += check_cases(ours, "rllm") + check_cases(theirs, "vllm")
    elif any("session" in r or "round" in r for rows in ours.values() for r in rows):
        # Step b prints vLLM alone, step c prints rllm alone. A standalone Rust run has no session.
        engine = next(iter(ours.values()))[0].get("engine")
        missed += check_cases(ours, engine)
    if missed:
        sys.exit("batch not judged: " + ", ".join(missed))
    for key, rows in ours.items():
        name = f"{key[0]} x{key[1]}"
        if len({json.dumps(r["prompts"]) for r in rows + (theirs[key] if other else [])}) > 1:
            sys.exit(f"batch not judged: {name} different prompts")
        try:
            rounds, rate, gap = judge(rows)
            if other:
                their_rounds, base, _ = judge(theirs[key])
        except ValueError as e:
            sys.exit(f"batch not judged: {e}")
        if other:
            engine = "vllm"
            if key[1] > 1 and any(g is None for _, g in rounds):
                sys.exit(f"batch not judged: {name} no gaps while others read")
        if len(rounds) > 1:
            for i, (r, g) in enumerate(rounds, 1):
                print(f"{name} round {i}: slowest session {r:.1f} tok/s" + ("" if g is None else f", p95 gap {g:.0f} ms"))
            if other:
                print(f"{name} rounds of {engine}: " + ", ".join(f"{r:.1f}" for r, _ in their_rounds) + " tok/s")
        median = f"median of {len(rounds)}, " if len(rounds) > 1 else ""
        text = f"{name}: {median}slowest session {rate:.1f} tok/s"
        if gap is not None:
            text += f", p95 gap while others read {gap:.0f} ms"
            if other and gap > GAP_LIMIT_MS:
                missed.append(f"{key} gap")
        if other:
            text += f", {engine} {base:.1f} tok/s"
            if key[1] > 1 and rate < base:
                missed.append(f"{key} speed")
        print(text)
    if missed:
        sys.exit(f"targets missed: {', '.join(missed)}")


def dry_report(path, other=None, session_file=None):
    """A dry run: every speed is a line DRY and nothing is judged by it,
    the sessions may even hardly overlap. The data is: the same cases and prompts in both logs, as
    many rounds, rows of the session. The last line is DRY RUN: not evidence; exit 1 for wrong data."""
    wrong = []
    ours, theirs = load(path), load(other) if other else {}
    if other and ours.keys() != theirs.keys():
        wrong.append(f"the logs hold different cases: {sorted(ours)} here, {sorted(theirs)} in {other}")
    logs = [("rllm", path)] + ([("vLLM", other)] if other else [])
    wrong += speed.same_session(logs, session_file, rows_of=rows_of) if session_file else speed.stamped(logs, rows_of)
    engine = "rllm" if other else next(iter(ours.values()))[0].get("engine")
    wrong += check_cases(ours, engine, dry=True)
    if other:
        wrong += check_cases(theirs, "vllm", dry=True)
    for key, rows in ours.items():
        name = f"{key[0]}-x{key[1]}"
        both = rows + theirs.get(key, [])
        if len({json.dumps(r.get("prompts")) for r in both}) > 1:
            wrong.append(f"{name}: different prompts")
        if key in theirs and len(rows) != len(theirs[key]):
            wrong.append(f"{name}: {len(rows)} rounds here, {len(theirs[key])} in the log of vLLM")
        for label, group in (("", rows), (", vLLM", theirs.get(key, []))):
            for i, row in enumerate(group):
                if not row.get("stamps") or len(row["stamps"]) != row["sessions"] or not all(row["stamps"]):
                    continue
                try:
                    rates, gap = speeds(row)
                except ValueError as e:
                    print(f"DRY {name} round {i}{label}: {e} (not judged: a dry run)")
                    continue
                print(f"DRY {name} slowest {min(rates):.1f} tok/s{label}, round {i}"
                      + ("" if gap is None else f", p95 gap while others read {gap:.0f} ms"))
    for w in wrong:
        print(f"DRY RUN DATA WRONG: {w}")
    print(speed.DRY_END)
    if wrong:
        sys.exit(1)


def figures(rows):
    """Medians over the runs: time to the first token of every session (`first`, by its number)
    and of the session read k-th in its run (`ranked`, k from 0: the first tokens of a run sorted),
    of the whole run, the slowest session's draws, and the 95th percentile of the gaps while others
    read."""
    firsts = [[s[0] for s in r["stamps"]] for r in rows]
    measured = [speeds(r) for r in rows]
    gaps = [gap for _, gap in measured if gap is not None]
    n = len(firsts[0])
    return dict(first=[statistics.median(f[s] for f in firsts) * 1e3 for s in range(n)],
                ranked=[statistics.median(sorted(f)[k] for f in firsts) * 1e3 for k in range(n)],
                total=statistics.median(max(s[-1] for s in r["stamps"]) for r in rows) * 1e3,
                draw=statistics.median(min(rates) for rates, _ in measured),
                gap=statistics.median(gaps) if gaps else None)


def read_order(row):
    """The sessions of a run in the order of their first tokens, and those times in ms."""
    firsts = [s[0] for s in row["stamps"]]
    order = sorted(range(len(firsts)), key=firsts.__getitem__)
    return order, [firsts[s] * 1e3 for s in order]


def pair_report(path, alone):
    """The judge of `pairs`. Returns what was missed."""
    rows = [json.loads(x[6:]) for x in Path(path).read_text().splitlines() if x.startswith("BATCH ")]
    by = {f: [r for r in rows if r.get("front") == f] for f in ("on", "off")}
    if not by["on"] or len(by["on"]) != len(by["off"]):
        return [f"{len(by['on'])} runs with the pipe and {len(by['off'])} without"]
    key = (by["on"][0]["name"], by["on"][0]["sessions"])
    if any((r["name"], r["sessions"]) != key or r["prompts"] != by["on"][0]["prompts"] for r in rows):
        return ["the runs are not all of the same case"]
    separate = load(alone).get(key)
    if not separate or separate[0]["prompts"] != by["on"][0]["prompts"]:
        return [f"{alone} has no run of {key[0]} x{key[1]} with these prompts"]
    try:
        on, off, one = figures(by["on"]), figures(by["off"]), figures(separate)
    except ValueError as e:
        return [str(e)]
    if not all(x > 0 for f in (on, off, one) for x in (*f["first"], f["total"], f["draw"])):
        return ["a run with no time to its first token, or no draws"]
    drift = off["total"] > (1 + speed.DRIFT) * one["total"]
    if drift:
        print(f"BATCH PAIR DRIFT: the runs without the pipe took {off['total']:.0f} ms, the separate run "
              f"{one['total']:.0f} ms; every figure is held to the better of the two")
        gaps = [g for g in (off["gap"], one["gap"]) if g is not None]
        base = dict(first=[min(a, b) for a, b in zip(off["first"], one["first"])],
                    ranked=[min(a, b) for a, b in zip(off["ranked"], one["ranked"])], total=min(off["total"], one["total"]),
                    draw=max(off["draw"], one["draw"]), gap=min(gaps) if gaps else None)
    else:
        base = off
    missed = []
    # The engine reads prompts of about one length one after another, in an order that changes from run
    # to run: the time to the first token is that of a place in the queue, compared place by place. Every
    # round first, as information; the medians are judged.
    rounds = sorted({r["round"] for r in rows})
    for n in rounds:
        pair = {f: [r for r in by[f] if r["round"] == n] for f in ("on", "off")}
        if len(pair["on"]) != 1 or len(pair["off"]) != 1:
            print(f"BATCH PAIR round {n}: {len(pair['on'])} runs with the pipe and {len(pair['off'])} without")
            continue
        (order_on, at_on), (order_off, at_off) = read_order(pair["on"][0]), read_order(pair["off"][0])
        print(f"BATCH PAIR round {n} by read position (information): "
              + ", ".join(f"{k + 1}: {a:.1f}/{b:.1f} ms {(a / b - 1) * 100:+.1f}%"
                          for k, (a, b) in enumerate(zip(at_on, at_off)))
              + f"; order with the pipe {order_on}, without {order_off}")
    for k, (a, b) in enumerate(zip(on["ranked"], base["ranked"])):
        print(f"BATCH PAIR first token at read position {k + 1}: {a:.1f} ms with the pipe, {b:.1f} without, "
              f"{(a / b - 1) * 100:+.1f}% (median of the runs)")
        if a > (1 + FIRST_TOKEN_WORSE) * b:
            missed.append(f"first token at read position {k + 1} {(a / b - 1) * 100:+.1f}%")
    # By session number, whose place in the queue changes.
    for s, (a, b) in enumerate(zip(on["first"], base["first"])):
        print(f"BATCH PAIR first token of session {s}: {a:.1f} ms with the pipe, {b:.1f} without, {(a / b - 1) * 100:+.1f}% "
              "(by session number: information, not judged)")
    a, b = on["total"], base["total"]
    print(f"BATCH PAIR whole run: {a:.1f} ms with the pipe, {b:.1f} without, {(a / b - 1) * 100:+.1f}%")
    if a > (1 + FIRST_TOKEN_WORSE) * b:
        missed.append(f"whole run {(a / b - 1) * 100:+.1f}%")
    a, b = on["draw"], base["draw"]
    print(f"BATCH PAIR slowest session draws: {a:.1f} tok/s with the pipe, {b:.1f} without, {(a / b - 1) * 100:+.1f}%")
    if a < (1 - DRAW_WORSE) * b:
        missed.append(f"draws {(a / b - 1) * 100:+.1f}%")
    a, b = on["gap"], base["gap"]
    if a is None or b is None:
        missed.append("no gap while others read")
    else:
        print(f"BATCH PAIR p95 gap while others read: {a:.1f} ms with the pipe, {b:.1f} without")
        if a > GAP_LIMIT_MS or a > b + GAP_MORE_MS:
            missed.append(f"p95 gap {a:.1f} ms, at most {GAP_LIMIT_MS} and {b + GAP_MORE_MS:.1f}")
    print(f"BATCH PAIR {key[0]} x{key[1]}: {len(by['on'])} runs each way, drift={int(drift)}, "
          + ("OK" if not missed else "MISSED " + "; ".join(missed)))
    return missed


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("prompts").add_argument("cases", type=Path)
    for mode in ("http", "pairs"):
        server = modes.add_parser(mode)
        server.add_argument("cases", type=Path)
        server.add_argument("--url", default="http://127.0.0.1:8082")
        server.add_argument("--engine", default="vllm")
        server.add_argument("--answers", type=Path)
        server.add_argument("--rounds", type=int, default=1 if mode == "http" else 3)
        server.add_argument("--sent", type=Path)
    logs = modes.add_parser("report")
    logs.add_argument("log", type=Path)
    logs.add_argument("other", type=Path, nargs="?")
    logs.add_argument("--session-file", type=Path,
                      default=Path(os.environ["RLLM_SESSION_FILE"]) if os.environ.get("RLLM_SESSION_FILE") else None)
    paired = modes.add_parser("pair-report")
    paired.add_argument("log", type=Path)
    paired.add_argument("--alone", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prompts":
        prompts(args.cases)
    elif args.mode == "http":
        http(args.cases, args.url.rstrip("/"), args.engine, args.answers, args.rounds, args.sent)
    elif args.mode == "pairs":
        pairs(args.cases, args.url.rstrip("/"), args.engine, args.answers, args.rounds, args.sent)
    elif args.mode == "pair-report":
        missed = pair_report(args.log, args.alone)
        if missed:
            sys.exit(f"PAIRS missed: {'; '.join(missed)}")
    else:
        report(args.log, args.other, args.session_file)


if __name__ == "__main__":
    main()
