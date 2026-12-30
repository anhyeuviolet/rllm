"""K long sessions at once, each with its own prompt length.

  NINFER_KEY=... python measure_sessions.py --url http://127.0.0.1:8082 --tokens 255000 255000 220000 [--gen 4000] [--json out.json]
  NINFER_KEY=... python measure_sessions.py --url ... --lines 5800 5800 5000 --count usage     (a server without /tokenize)

255K + 255K + 220K is for rllm. vLLM's KV holds 703,475 tokens, less than that sum: against vLLM use 3 x 220K
(--tokens 220000 220000 220000), or the third session queues and the numbers are not comparable.
Generation: --gen 4000 and a question that asks for a text of at least 5000 words, so that the model does not stop
by itself before the others have finished prefill (the sessions must generate at the same time to be measured
together). ignore_eos is NOT used: not every server takes the field, and the secret code is read in the first lines.

Every session reads a different document with its own secret code, then answers in a stream. A random number
(seeded, printed, --seed) opens each document so that no session finds its prompt in the prefix cache, which
would flatter TTFT; cached tokens above 2 % of the prompt fail the run unless --allow-cache. The prompt of
each session is built to the requested length with the server's /tokenize (chat form), or with usage.prompt_tokens
of a one-token probe (--count usage): never above it, at most --slack tokens below, and no probe above
--max-model-len. After the run, each session must give back its code, the server's prompt_tokens must equal what
was counted, the answer must arrive in many chunks, and with 2 sessions or more they must have generated at the
same time. Measured per session: time to first token (TTFT), read speed (prompt tokens / TTFT), generation
speed; and totals, with the peak of vllm:num_requests_running sampled every second. Exit code 1 when anything
failed (a peak below the number of sessions means they queued: failed), 3 when nothing failed but the sessions did
not overlap (raise --gen: the generation speed together cannot be told).
With --count usage every probe is a real prefill of up to --tokens tokens (the three sessions probe at once), and the
probe opens with another random number than the run, so that the run is not a cache hit: the two counts agree only
if the tokenizer reads each digit as one token (Qwen does; not yet verified for Qwen4: a mismatch is reported as
"prompt_tokens N but the count was M").
Standard library only; the key comes from NINFER_KEY (without it, no credentials are sent).
"""
import argparse
import http.client
import json
import random
import sys
import threading
import time

import client

MODEL = "qwen4-35b-a3b"
NO_THINKING = {"enable_thinking": False}
SALT_DIGITS = 24        # Qwen reads a digit as one token, so every salt costs the same
MIN_CHUNKS = 5          # an answer of MIN_TOKENS or more must arrive in at least this many pieces
MIN_TOKENS = 40
MIN_SPAN = 10           # seconds a run must last, and MIN_READS good reads of /metrics it must have, before the gauge
MIN_READS = 5           # (never above 0, or lower than the number of sessions) is called a fault
GAUGE_EVERY = 1.0       # seconds between two reads of /metrics during the run
RETRY_PAUSE = 1.0       # seconds before a failed call is tried again (twice that before the third try)


def code_of(s):
    return f"{4700 + s * 17}-XANH"


def salt_of(seed, s, kind="run"):
    rng = random.Random(f"{seed}/{s}/{kind}")
    return "".join(rng.choice("0123456789") for _ in range(SALT_DIGITS))


def doc(s, n, salt=""):
    """n lines, all different between sessions; the secret sits at a fixed fraction of the document."""
    lines = [f"Tài liệu {s}, dòng {i}: kho số {(i + s * 13) % 97} nhận {(i * 7 + s * 31) % 1000} thùng sơn "
             f"loại {(i + s) % 11}, người kiểm NV{(i * 3 + s) % 53}." for i in range(n)]
    lines[n * (s + 1) // (s + 3)] = f"Tài liệu {s}: MẬT MÃ KÉT SẮT LÀ {code_of(s)}."
    return (f"Số phiên {salt}.\n" if salt else "") + "\n".join(lines)


def prompt(s, n, salt=""):
    return (doc(s, n, salt) + "\n\nCâu 1: mật mã két sắt trong tài liệu trên là gì? Câu 2: sau đó viết một bài dài "
            "ít nhất 5000 chữ tiếng Việt, nhiều mục, về cách bảo quản sơn chống thấm trong kho. Không được dừng trước 5000 chữ.")


def retry(call, tries=3):
    """A connection that fails once must not lose a long run: try again a few times."""
    for i in range(tries):
        try:
            return call()
        except (OSError, http.client.HTTPException):
            if i == tries - 1:
                raise
            time.sleep(RETRY_PAUSE * (1 + i))


class Run:
    def __init__(self, url, model, token, timeout, mode="tokenize", limit=262143):
        self.url, self.model, self.token, self.timeout, self.mode, self.limit = url, model, token, timeout, mode, limit

    def count(self, text):
        """Tokens of one user message: /tokenize, or the prompt_tokens the server reports for a one-token answer."""
        messages = [{"role": "user", "content": text}]
        if self.mode == "usage":
            reply = retry(lambda: client.request(self.url, "/v1/chat/completions", {
                "model": self.model, "messages": messages, "max_tokens": 1, "temperature": 0,
                "chat_template_kwargs": NO_THINKING}, token=self.token, timeout=self.timeout))
            where = "probe"
        else:
            reply = retry(lambda: client.request(self.url, "/tokenize", {
                "model": self.model, "messages": messages, "add_generation_prompt": True,
                "chat_template_kwargs": NO_THINKING}, token=self.token, timeout=self.timeout))
            where = "/tokenize"
        if reply.status != 200:
            raise RuntimeError(f"{where} HTTP {reply.status} {client.snip(reply.text, 120)}")
        data = reply.json()
        return data["usage"]["prompt_tokens"] if self.mode == "usage" else len(data["tokens"])


def fit(run, s, target, slack, salt):
    """Number of lines n so that the prompt has `target - slack .. target` tokens. Two probes give the slope; the
    first guess stays 10 % under, then the count is corrected from the two latest points. Never a probe above
    run.limit (the model length), as far as the slope can tell."""
    seen = {}

    def at(n):
        if n not in seen:
            seen[n] = run.count(prompt(s, n, salt))
        return seen[n]
    a = 20
    per_line = at(a) / a        # too big (the question and the template count too): so b stays small enough
    b = min(1000, max(2 * a, int(0.4 * run.limit / per_line)))
    slope = (at(b) - at(a)) / (b - a)
    if slope <= 0:
        raise RuntimeError("the token count does not grow with the document")
    n = max(1, int(0.9 * (target - (at(a) - slope * a)) / slope))
    for _ in range(14):
        c = at(n)
        if c <= target and target - c <= slack:
            return n, c
        near = sorted((m for m in seen if m != n), key=lambda m: abs(m - n))[0]
        local = (c - seen[near]) / (n - near)
        local = local if local > 0 else slope
        step = int((target - c) / local)
        room = int((run.limit - c) / local) - 1          # lines that still fit below the model length
        n = max(1, n + min(step or (1 if c < target else -1), room))
    best = max((c for c in seen.values() if c <= target), default=None)
    raise RuntimeError(f"cannot fit {target} tokens within {slack} (best {best if best else 'none'})")


def stream(run, s, n, gen, out, go, salt):
    """One session. Fills out[s] with times, text and usage; any error is kept in out[s]['error']."""
    rec = out[s] = {"stamps": [], "text": "", "usage": None, "finish": None, "error": None}
    body = {"model": run.model, "messages": [{"role": "user", "content": prompt(s, n, salt)}], "max_tokens": gen, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": NO_THINKING}
    go.wait()
    rec["t0"] = time.perf_counter()
    conn = None
    try:
        conn, resp = client.open_stream(run.url, "/v1/chat/completions", body, run.token, timeout=run.timeout)
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} {client.snip(resp.read(1 << 20).decode('utf-8', 'replace'), 200)}")     # all of it, then scrub, then cut
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[5:])
            if "error" in chunk:
                raise RuntimeError("the server sent an error in the stream: " + client.snip(str(chunk["error"]), 200))
            rec["usage"] = chunk.get("usage") or rec["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning") or "")
                if piece:
                    rec["stamps"].append((time.perf_counter(), len(piece)))
                    rec["text"] += piece
                rec["finish"] = choice.get("finish_reason") or rec["finish"]
    except Exception as e:      # a session that dies must not stop the others
        rec["error"] = f"{type(e).__name__}: {client.snip(str(e), 160)}"
    finally:
        if conn:
            conn.close()


class Gauge(threading.Thread):
    """Reads /metrics once a second while the sessions run: the peak of requests running and waiting."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url, self.stop, self.peak, self.waiting, self.read, self.lost = url, threading.Event(), 0.0, 0.0, 0, 0

    def run(self):
        while True:
            m = client.metrics(self.url, timeout=5)
            if m and "vllm:num_requests_running" in m:
                self.read += 1
                self.peak = max(self.peak, m["vllm:num_requests_running"])
                self.waiting = max(self.waiting, m.get("vllm:num_requests_waiting", 0.0))
            else:
                self.lost += 1
            if self.stop.wait(GAUGE_EVERY):
                return


def analyse(out, targets, counted, ceilings=None, allow_cache=False):
    """Per-session numbers, the totals and the list of failures. targets[s] may be None (--lines)."""
    rows, failures = [], []
    ceilings = ceilings or targets
    for s in range(len(targets)):
        r, row = out.get(s) or {"error": "did not run", "stamps": [], "text": ""}, {"session": s, "target": targets[s]}
        row["counted"] = counted[s]
        problems = []
        usage = r.get("usage")
        u = usage if isinstance(usage, dict) else {}
        if usage and not u:
            problems.append(f"usage is not an object: {client.snip(repr(usage), 40)}")
        details = u.get("prompt_tokens_details")
        for key, raw in (("prompt_tokens", u.get("prompt_tokens")), ("completion_tokens", u.get("completion_tokens")),
                         ("cached_tokens", details.get("cached_tokens") if isinstance(details, dict) else None)):
            row[key] = raw if type(raw) is int else None        # a value of the wrong type must not break the table
            if raw is not None and type(raw) is not int:
                problems.append(f"usage {key} {client.snip(repr(raw), 30)} is not a count")
        row["finish"] = r.get("finish")
        row["code_ok"] = code_of(s) in r["text"]
        row["head"], row["tail"] = client.snip(r["text"], 50), client.scrub(r["text"])[-60:]
        row["chunks"] = len(r["stamps"])
        if r.get("error"):
            problems.append(r["error"])
        if not r["stamps"]:
            problems.append("no text came back")
        if row["prompt_tokens"] is None or row["completion_tokens"] is None:
            problems.append("no usage")
        else:
            if counted[s] is not None and row["prompt_tokens"] != counted[s]:
                problems.append(f"prompt_tokens {row['prompt_tokens']} but the count was {counted[s]}")
            if row["prompt_tokens"] > ceilings[s]:
                problems.append(f"prompt_tokens {row['prompt_tokens']} above the ceiling {ceilings[s]}")
            if row["completion_tokens"] < 2:
                problems.append("fewer than 2 tokens generated")
            if row["completion_tokens"] >= MIN_TOKENS and 0 < len(r["stamps"]) < MIN_CHUNKS:
                problems.append(f"{row['completion_tokens']} tokens arrived in {len(r['stamps'])} chunk(s): the answer is not streamed")
            if row["cached_tokens"] is not None and row["cached_tokens"] > max(64, row["prompt_tokens"] // 50) and not allow_cache:
                problems.append(f"{row['cached_tokens']} of {row['prompt_tokens']} prompt tokens came from the prefix cache "
                                "(TTFT is not a cold read; --allow-cache to accept)")
        if r["stamps"] and not row["code_ok"]:
            problems.append(f"secret code {code_of(s)} not in the answer")
        if r["stamps"] and row["finish"] not in ("stop", "length"):
            problems.append(f"finish_reason {row['finish']!r}")
        if r["stamps"]:
            first, last = r["stamps"][0][0], r["stamps"][-1][0]
            row["ttft"] = first - r["t0"]       # all sessions start together, so a queued one also counts the wait
            row["_first"], row["_last"] = first, last
            if row["prompt_tokens"]:
                row["read_tps"] = row["prompt_tokens"] / row["ttft"]
            if row["completion_tokens"] and last > first:
                row["gen_tps"] = (row["completion_tokens"] - 1) / (last - first)
        row["problems"] = problems
        failures += [f"session {s}: {p}" for p in problems]
        rows.append(row)
    ok = [(r, out[r["session"]]) for r in rows if "_first" in r and r["completion_tokens"]]
    totals = {"sessions": len(rows)}
    if ok:
        totals["read_tps"] = sum(r["prompt_tokens"] or 0 for r, _ in ok) / max(r["ttft"] for r, _ in ok)
        begin, end = min(r["_first"] for r, _ in ok), max(r["_last"] for r, _ in ok)
        totals["gen_tps_all"] = sum(r["completion_tokens"] for r, _ in ok) / (end - begin) if end > begin else None
        lo, hi = max(r["_first"] for r, _ in ok), min(r["_last"] for r, _ in ok)
        if hi > lo:         # the span in which every session was generating
            for r, rec in ok:
                chars = sum(m for _, m in rec["stamps"])
                inside = sum(m for t, m in rec["stamps"] if lo <= t <= hi)
                r["gen_tps_together"] = r["completion_tokens"] * (inside / max(1, chars)) / (hi - lo)
            totals["gen_tps_together"] = sum(r["gen_tps_together"] for r, _ in ok)
            totals["together_seconds"] = hi - lo
    if len(rows) >= 2 and "together_seconds" not in totals and not any(r["problems"] for r in rows):
        totals["inconclusive"] = ("the sessions never generated at the same time (the common window is empty): the speed "
                                  "with all of them generating cannot be told; raise --gen")
    return rows, totals, failures


def fmt(x, spec):
    return "-" if x is None else format(x, spec)


def table(rows, totals):
    head = (f"{'ses':>3} {'target':>8} {'prompt':>8} {'cached':>7} {'TTFT s':>8} {'read tok/s':>11} {'gen':>6} {'gen tok/s':>10} "
            f"{'together':>9}  code  finish")
    lines = [head]
    for r in rows:
        lines.append(f"{r['session']:>3} {fmt(r['target'], 'd'):>8} {fmt(r['prompt_tokens'], 'd'):>8} {fmt(r['cached_tokens'], 'd'):>7} "
                     f"{fmt(r.get('ttft'), '.1f'):>8} {fmt(r.get('read_tps'), '.0f'):>11} {fmt(r['completion_tokens'], 'd'):>6} "
                     f"{fmt(r.get('gen_tps'), '.1f'):>10} {fmt(r.get('gen_tps_together'), '.1f'):>9}  "
                     f"{'OK' if r['code_ok'] else 'WRONG':<5} {r['finish']}")
    lines.append(f"total: read {fmt(totals.get('read_tps'), '.0f')} tok/s | generation {fmt(totals.get('gen_tps_together'), '.1f')} tok/s "
                 f"while all {totals['sessions']} generate ({fmt(totals.get('together_seconds'), '.1f')} s), "
                 f"{fmt(totals.get('gen_tps_all'), '.1f')} tok/s over the whole run")
    return "\n".join(lines)


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True, help="base address of the server, e.g. http://127.0.0.1:8082")
    ap.add_argument("--tokens", type=int, nargs="+", help="prompt length of each session, e.g. 255000 255000 220000")
    ap.add_argument("--lines", type=int, nargs="+", help="instead of --tokens: the number of document lines of each session")
    ap.add_argument("--count", choices=("tokenize", "usage"), default="tokenize",
                    help="how --tokens are measured: the server's /tokenize, or usage.prompt_tokens of a one-token answer")
    ap.add_argument("--gen", type=int, default=4000, help="tokens to generate per session (the question asks for more than this)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-model-len", type=int, default=262144, help="the ceiling: prompt + generated tokens of one session")
    ap.add_argument("--slack", type=int, default=100, help="the prompt may be this many tokens below the requested length")
    ap.add_argument("--seed", type=int, help="seed of the random number that opens each document (default: from the clock)")
    ap.add_argument("--allow-cache", action="store_true", help="a prefix-cache hit is not a failure")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--json", help="write the JSON result to this file (default: print it after the table)")
    a = ap.parse_args(argv)
    if bool(a.tokens) == bool(a.lines):
        raise SystemExit("give exactly one of --tokens and --lines")
    sessions = len(a.tokens or a.lines)
    for t in a.tokens or []:
        if t < 300 or t + a.gen > a.max_model_len:
            raise SystemExit(f"{t} tokens + {a.gen} generated is outside 300..{a.max_model_len}")
    if any(n < 1 for n in a.lines or []):
        raise SystemExit("--lines must be 1 or more")
    seed = a.seed if a.seed is not None else int(time.time()) % 1000000
    run = Run(a.url.rstrip("/"), a.model, client.key(), a.timeout, a.count, a.max_model_len - 1)
    fitted, errors = {}, []
    salts = [salt_of(seed, s) for s in range(sessions)]

    def prepare(s):
        try:
            if a.tokens:      # probes use their own number: a probe must not warm the cache for the run
                fitted[s] = fit(run, s, a.tokens[s], a.slack, salt_of(seed, s, "probe") if a.count == "usage" else salts[s])
            else:
                fitted[s] = (a.lines[s], None)
        except Exception as e:
            errors.append(f"session {s}: {type(e).__name__}: {client.snip(str(e), 200)}")
    threads = [threading.Thread(target=prepare, args=(s,)) for s in range(sessions)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if errors:
        client.say("cannot build the prompts:\n  " + "\n  ".join(errors))
        return 1
    targets = list(a.tokens) if a.tokens else [None] * sessions
    ceilings = [t if t else a.max_model_len - a.gen for t in targets]
    client.say(f"seed {seed}; prompts: " + ", ".join(
        f"{s}: {fitted[s][0]} lines" + (f" = {fitted[s][1]} tokens" if fitted[s][1] else "") for s in sorted(fitted)), flush=True)
    preempt0 = client.metric(run.url, "vllm:num_preemptions_total")
    gauge, out, go = Gauge(run.url), {}, threading.Event()
    threads = [threading.Thread(target=stream, args=(run, s, fitted[s][0], a.gen, out, go, salts[s])) for s in range(sessions)]
    [t.start() for t in threads]
    began = time.perf_counter()
    gauge.start()
    go.set()
    [t.join() for t in threads]
    span = time.perf_counter() - began
    gauge.stop.set()
    gauge.join(timeout=10)
    preempt1 = client.metric(run.url, "vllm:num_preemptions_total")
    rows, totals, failures = analyse(out, targets, [fitted[s][1] for s in range(sessions)], ceilings, a.allow_cache)
    totals["seed"] = seed
    if gauge.read:
        totals["peak_running"], totals["peak_waiting"] = gauge.peak, gauge.waiting
        if span >= MIN_SPAN and gauge.read >= MIN_READS:        # fewer or shorter reads say nothing about the peak
            if gauge.peak == 0:
                failures.append(f"vllm:num_requests_running stayed 0 for {span:.0f} s while {sessions} stream(s) were open")
            elif gauge.peak < sessions:
                failures.append(f"the sessions queued (xep hang): peak vllm:num_requests_running {gauge.peak:g} for {sessions} sessions "
                                f"in {gauge.read} reads over {span:.0f} s, so they did not run at once")
    client.say(table(rows, totals))
    if gauge.read:
        client.say(f"peak vllm:num_requests_running {gauge.peak:g}, waiting {gauge.waiting:g} ({gauge.read} reads, {gauge.lost} lost)")
    else:
        client.say(f"vllm:num_requests_running: no number ({gauge.lost} reads lost)")
    if None not in (preempt0, preempt1):
        totals["preemptions"] = preempt1 - preempt0
        client.say(f"preemptions during the run: {totals['preemptions']:.0f}")
    shown = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]       # _first, _last: raw clock values
    result = {"url": run.url, "model": a.model, "gen": a.gen, "tokens": a.tokens, "lines": a.lines, "count": a.count,
              "sessions": shown, "totals": totals, "failures": failures}
    text = client.scrub(json.dumps(result, ensure_ascii=False, indent=1))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(text)
        client.say("JSON written to", a.json)
    else:
        client.say(text)
    if failures:
        client.say("FAILED:\n  " + "\n  ".join(failures))
        return 1
    if totals.get("inconclusive"):
        client.say("INCONCLUSIVE (exit code 3): " + totals["inconclusive"])
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(client.guarded(main))
