"""Faults of the second card, on purpose: the faults of the header x-rllm-poke, sent over
HTTP to rllm-server built with the feature `testing`, and what the
server says of them in its answers, /metrics, /health and its log.

    python3 poke.py prompts OUT.json [--synthetic]      # in rllm-ref: the tokenizer of /ckpt
    python3 poke.py plan --cases LIST                    # the revive tries and the time it takes
    python3 poke.py run URL PROMPTS.json --cases LIST --log SERVER.LOG [--out DIR] [--revive-s S]
                        [--hang-ms MS] [--deadline-ms MS] [--hang-detect-ms MS] [--warm-up-s S]

LIST: items CASE/RUN joined by commas. CASE is kill (`kill:<n>` at chunk 21 of the prompt of 88K,
chunk 2 of the small one of a dry run), hang (`hang:<ms>`), cancel:1, cancel:2, cancel:3,
cancel:seed, revive-load-fails, revive-warm-up-fails. RUN:
  busy   another session draws all along: only the first token of the poked prompt is compared
         (a row that shares a step of the decoder with another matches the one alone only within a
         tolerance; the first token comes from the last row of its own prompt),
         and the longest gap between two tokens of that session is measured
  alone  nothing else runs: the whole answer, its text and every piece, is compared
The reference of a prompt is its answer alone with `X-Rllm-Front: off` and `X-Rllm-Prefix: off`.
Every prompt is sent with `X-Rllm-Prefix: off` but those of cancel:seed, which needs the store: a
prompt of a server that keeps prefixes would be restored the second time and pass the pipe by.
revive-load-fails and revive-warm-up-fails run alone: their fault is in the revival, and the prompt
they kill is the one compared.

After every case, once quiet (nothing runs or waits, rllm:kv_pages_used 0, the counters of the
front still for 300 ms): requests_failed_total 0; no counter rllm:front_*_total fell; the prompts
through the pipe and past it by every reason grew by the requests that opened in the case (judged
only when quiet). After a cancel rllm:front_kv_pages_used comes back to 0,
the front stays live and the next long prompt goes through the pipe, bit for bit. After a kill
front_state goes from live through dead and reviving to live within --revive-s of the death (the
first try 30 s after it, REVIVE_FIRST, plus the load of the band), /health says what /metrics says,
front_up is 0 outside live, and the next long prompt goes through the pipe (its counters
grow, front_prompts_total by 1 and front_tokens_total by its tokens, nothing past the pipe) and is
the same bit for bit. A hang goes live, dead, hung, reviving, live. No try while dead or hung
before the reader stops. A kill must never say hung. In a busy run the gap of the
other session is held to the deadline of the server (--deadline-ms) plus two steps that read a
chunk (measured first, while a long prompt reads through the pipe beside that session) while the
poked prompt is on its way, and to W (--warm-up-s) plus two such steps while the front comes back.

W is the deadline of one call of the warm-up, at least the deadline of the server. The log says
how long the whole warm-up took ("front: the band that came back warmed up in X s"). Neither the
log nor /metrics gives the time of its slowest call.

One server process tries a revival at most REVIVES_PER_HOUR = 3 times an hour, and a revival that
worked does not start the hour again (Backoff in crates/rllm-runtime/src/model/front.rs): LIST may
not spend more (kill and hang 1 try, revive-load-fails and revive-warm-up-fails 2). Five kills
in a row are therefore not reachable over HTTP; a test of rllm-runtime on the card has them.

Lines: POKE (numbers), MISSED revival|fault <item>: <what>, DRY <item>: <what> (RLLM_SIZE=dry: the gaps are
not judged, and nothing of a dry run is evidence), W MEASURED / W NOT MEASURED. Exit code 0 when
every check holds, 1 when one missed, 2 when the input or LIST is wrong.
"""
import argparse
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import front_metrics as fm  # noqa: E402
import speed  # noqa: E402

MODEL = "qwen4-35b-a3b"
POKE = "x-rllm-poke"
PREFIX_HEADER = "X-Rllm-Prefix"
BLOCK = speed.BLOCK
# Constants of the code the cases are made for.
REVIVE_FIRST_S = 30          # rllm_runtime::model::REVIVE_FIRST; then 60, 120 s
REVIVES_PER_HOUR = 3         # rllm_runtime::model::REVIVES_PER_HOUR
HANG_DETECT_MS = 10000       # --front-hang-ms: max(HANG, --front-timeout-ms)
DEADLINE_MS = 1000           # --front-timeout-ms, crates/rllm-server/src/front.rs TIMEOUT
WARM_UP_S = 1.290            # rllm_runtime::model::WARM_UP_TIMEOUT, W
SEED_MIN_CHUNKS = 3          # rllm_runtime::model::SEED_MIN_CHUNKS
LOAD_ALLOWANCE_S = 60        # a guess: the load of the band and the warm-up
REVIVE_S = REVIVE_FIRST_S + LOAD_ALLOWANCE_S
HANG_MS = 50000              # covers the deadline, hang detection and 30 s hung
CANCELLED = f"cancelled by the header {POKE}"
SEED_LEFT = re.compile(r"^(?:\S+ )?front poke: the seed was left after ([0-9]+) ms$")
WARMED = re.compile(r"^front: the band that came back warmed up in ([0-9.]+) s")
NOT_WARMED = "front: the band that came back did not warm up"
KILL_AT, KILL_AT_DRY = 21, 2
COUNT, COUNT_DRY = 256, 32
BUSY_TOKENS = 30000  # 167 s at 180 tokens/s, longer than the default kill and hang windows.
QUIET_FOR_S = .3
CASES = ("kill", "hang", "cancel:1", "cancel:2", "cancel:3", "cancel:seed", "revive-load-fails",
         "revive-warm-up-fails")
RUNS = ("busy", "alone")
TRIES = {"kill": 1, "hang": 1, "revive-load-fails": 2, "revive-warm-up-fails": 2}
# The front dies at the prompt's deadline. FrontLife::went starts the stop clock then or later.
# poll_stopping says hung only after more than --front-hang-ms (10 s by default), so Watch
# at 100 ms must see dead. The injected load failure ends before the try says reviving.
THROUGH = {"kill": ("live", "dead", "reviving", "live"),
           "hang": ("live", "dead", "hung", "reviving", "live"),
           "revive-load-fails": ("live", "dead", "reviving", "live"),
           "revive-warm-up-fails": ("live", "dead", "reviving", "dead", "reviving", "live")}
# What each check is of: the revival of the front, or the fault itself.
REVIVAL_CHECKS = ("states", "up", "health", "in-time", "hung-no-try", "revive-counts", "gap-revive", "gap-prompt",
             "next-revived")
FRONT_UP = "rllm:front_up"
KV_PAGES = "rllm:kv_pages_used"
BAND_PAGES = "rllm:front_kv_pages_used"
QUIET_GAUGES = (*fm.QUIET, KV_PAGES)


# --------------------------------------------------------------------------- the cases
def parse_cases(text):
    """[(case, run)] of LIST; ValueError when an item or the revive budget is wrong."""
    items = []
    for item in filter(None, (s.strip() for s in text.split(","))):
        case, _, run = item.partition("/")
        if case not in CASES:
            raise ValueError(f"unknown case {case!r}: one of {', '.join(CASES)}")
        run = run or "alone"
        if run not in RUNS:
            raise ValueError(f"{item}: the run is busy or alone")
        if case.startswith("revive-") and run != "alone":
            raise ValueError(f"{item}: {case} runs alone")
        if (case, run) in items:
            raise ValueError(f"{item} twice")
        items.append((case, run))
    if not items:
        raise ValueError("no case")
    tries = sum(TRIES.get(c, 0) for c, _ in items)
    if tries > REVIVES_PER_HOUR:
        raise ValueError(f"{tries} revive tries, one server process has {REVIVES_PER_HOUR} an hour")
    return items


def plan_time(items, revive_s=REVIVE_S, hang_ms=HANG_MS):
    """Seconds allowed for the waits of each case: [(item, s)]."""
    out = []
    for case, run in items:
        s = {"kill": revive_s, "hang": hang_ms / 1000 + revive_s - REVIVE_FIRST_S,
             "revive-load-fails": revive_s + REVIVE_FIRST_S,
             "revive-warm-up-fails": revive_s + REVIVE_FIRST_S}.get(case, 10)
        out.append((f"{case}/{run}", s))
    return out


# --------------------------------------------------------------------------- the prompts
def tail(tok, seed, n):
    """n tokens of a document of its own."""
    return speed.long_ids(tok, seed, n)


def build_prompts(out, synthetic=False, tok=None):
    """The long prompt of R6 (88K, or 7,163 tokens in a dry run), the short "story" of R6 for the
    other session, and the prompts of cancel:seed: the first two blocks of the long one and a
    rest of their own of at least SEED_MIN_CHUNKS chunks."""
    dry = speed.dry_size()
    table, _ = speed.lengths(dry)
    want = table["long"][1]
    if synthetic:
        # Without a tokenizer, for a fake server: ids of bytes, the same lengths.
        long = [97 + (i * 7 + i // 26) % 26 for i in range(want)]
        busy = [65 + i % 26 for i in range(40)]

        def rest(seed, n):
            return [48 + (i * seed + seed) % 10 for i in range(n)]
    else:
        tok = tok or speed.tokenizer()
        cases = Path(out).with_suffix(".r6.json")
        speed.prompts(cases, tok)
        found = {c["name"]: c["prompt"] for c in json.loads(cases.read_text())}
        cases.unlink()
        long, busy = found["long"], found["story"]

        def rest(seed, n):
            return tail(tok, seed, n)
    if len(long) != want:
        raise ValueError(f"the long prompt has {len(long)} tokens, not {want}")
    n_rest = max(len(long) - 2 * BLOCK, SEED_MIN_CHUNKS * BLOCK + 3)
    seed = {run: dict(later=long[:2 * BLOCK] + rest(900 + 2 * i, n_rest),
                      next=long[:2 * BLOCK] + rest(901 + 2 * i, n_rest)) for i, run in enumerate(RUNS)}
    data = dict(dry=dry, synthetic=synthetic, long=long, busy=busy, seed=seed,
                kill_at=KILL_AT_DRY if dry else KILL_AT, count=COUNT_DRY if dry else COUNT,
                chunks=math.ceil(len(long) / BLOCK))
    Path(out).write_text(json.dumps(data))
    print(f"POKE PROMPTS long {len(long)} tokens ({data['chunks']} chunks, kill at chunk {data['kill_at']}), "
          f"busy {len(busy)}, cancel:seed {2 * BLOCK} + {n_rest}, {data['count']} tokens drawn"
          + (", synthetic" if synthetic else "") + (", dry" if dry else ""))
    return data


# --------------------------------------------------------------------------- HTTP
def get(url, path, timeout=10):
    with urllib.request.urlopen(url + path, timeout=timeout) as r:
        return r.read().decode()


def post(url, prompt, count, headers):
    body = dict(model=MODEL, prompt=prompt, max_tokens=count, ignore_eos=True, temperature=0, stream=True,
                stream_options={"include_usage": True})
    return urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json", **headers})


def stream(url, prompt, count, headers, timeout=900, busy=None):
    """One streamed answer at temperature 0: its status, text, pieces, the times of the pieces, an
    error the stream carried, and when it was sent and ended. speed.send has neither temperature 0
    nor other headers."""
    out = dict(status=None, text="", pieces=[], times=[], error=None, tokens=None, done=False,
               t0=time.perf_counter(), t1=None)
    if busy:
        busy.streams.append(out["times"])
    try:
        with urllib.request.urlopen(post(url, prompt, count, headers), timeout=timeout) as r:
            out["status"] = r.status
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    out["done"] = True
                    break
                event = json.loads(line[6:])
                if event.get("usage"):
                    out["tokens"] = event["usage"].get("completion_tokens")
                if event.get("error") is not None:
                    error = event["error"]
                    out["error"] = str(error.get("message", error) if isinstance(error, dict) else error)
                for choice in event.get("choices") or ():
                    out["pieces"].append(choice["text"])
                    out["times"].append(time.perf_counter())
                    if busy:
                        busy.first.set()
                if busy and busy.halt.is_set() and len(out["pieces"]) < count and out["error"] is None:
                    out["closed"] = True
                    break
    except urllib.error.HTTPError as e:
        out["status"] = e.code
        out["error"] = e.read().decode(errors="replace")[:300]
    except (OSError, ValueError, KeyError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    out["text"] = "".join(out["pieces"])
    out["t1"] = time.perf_counter()
    return out


def opened(answer):
    """Whether the request opened a session (and so counts once in the counters of the front)."""
    return answer["status"] == 200


class Busy(threading.Thread):
    """Another session that draws until stopped: one streamed request after the other; the gaps
    between its tokens are measured inside each request only."""

    def __init__(self, url, prompt, tokens):
        super().__init__(daemon=True)
        self.url, self.prompt, self.tokens = url, prompt, tokens
        self.streams, self.errors = [], []
        self.opened = self.closed = 0
        self.halt = threading.Event()
        self.first = threading.Event()

    def run(self):
        while not self.halt.is_set():
            answer = stream(self.url, self.prompt, self.tokens, {}, busy=self)
            self.opened += opened(answer)
            if answer.get("closed") and opened(answer) and answer["error"] is None:
                self.closed += 1
            elif not complete(answer, self.tokens):
                self.errors.append(f"status {answer['status']}, error {answer['error']}, "
                                   f"tokens {answer['tokens']}/{self.tokens}, done {answer['done']}")
                return

    def stop(self):
        self.halt.set()
        self.join(60)
        if self.is_alive():
            self.errors.append("the other session did not stop")
        return dict(streams=self.streams, opened=self.opened, closed=self.closed, errors=self.errors)


class Watch(threading.Thread):
    """/metrics and /health every 100 ms: (t, state, front_up, revive tries, /health) on every
    change, the /health of a moment only when the two reads of /metrics around it agree."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url, self.seen, self.halt = url, [], threading.Event()
        self.ready = threading.Event()
        self.missing = None

    def sample(self):
        def m():
            p = fm.parse(get(self.url, "/metrics"))
            return state_of(p), value(p, FRONT_UP), value(p, "rllm:front_revive_tries_total")
        before = m()
        health = json.loads(get(self.url, "/health")).get("front")
        now = m()
        return now, (health if now == before else None)

    def run(self):
        while not self.halt.is_set():
            try:
                (state, up, tries), health = self.sample()
                row = [time.perf_counter(), state, up, tries, health]
                if not self.seen or self.seen[-1][1:4] != row[1:4] or (health and self.seen[-1][4] != health):
                    self.seen.append(row)
                self.ready.set()
            except MissingMetric as e:
                self.missing = str(e)
            except (OSError, ValueError):
                pass
            self.halt.wait(.1)

    def last(self):
        return self.seen[-1][1] if self.seen else None

    def stop(self):
        self.halt.set()
        self.join(10)
        return self.seen


# --------------------------------------------------------------------------- /metrics
class MissingMetric(ValueError):
    pass


def value(parsed, name, why=None):
    if name == fm.PASSED and why is None:
        return sum(value(parsed, name, w) for w in fm.REASONS)
    labels = () if why is None else (("why", why),)
    if (name, labels) not in parsed:
        if why in fm.ADDED:
            return 0
        suffix = "" if why is None else f'{{why="{why}"}}'
        raise MissingMetric(f"{name}{suffix} not in /metrics")
    return parsed[name, labels]


def state_of(parsed):
    if not any(n == fm.STATE for n, _ in parsed):
        raise MissingMetric(f"{fm.STATE} not in /metrics")
    on = [dict(labels).get("state") for (n, labels), v in parsed.items() if n == fm.STATE and v == 1]
    return on[0] if len(on) == 1 else f"?{on}"


def counted(parsed):
    """Prompts that the counters counted: through the pipe, and past it by every reason."""
    return value(parsed, fm.PROMPTS) + value(parsed, fm.PASSED)


def front_counters(parsed):
    return {k: v for k, v in parsed.items() if k[0].startswith("rllm:front_") and k[0].endswith("_total")}


def fell(*texts):
    """Counters of the front that fell from one exposition to the next."""
    out = []
    for a, b in zip(texts, texts[1:]):
        if a is None or b is None:
            continue
        before, after = front_counters(fm.parse(a)), front_counters(fm.parse(b))
        for n, labels in before.keys() ^ after.keys():
            raise MissingMetric(f"{n}{dict(labels) or ''} not in /metrics")
        out += [f"{n}{dict(l) or ''} {v:g} -> {after[n, l]:g}" for (n, l), v in before.items()
                if after[n, l] < v]
    return out


def grew(a, b, name, why=None):
    return value(fm.parse(b), name, why) - value(fm.parse(a), name, why)


def quiet(url, limit=300):
    """/metrics once quiet, and whether it got quiet within `limit` seconds."""
    end = time.monotonic() + limit
    while True:
        text = get(url, "/metrics")
        p = fm.parse(text)
        if not any([value(p, g) for g in QUIET_GAUGES]):
            time.sleep(QUIET_FOR_S)
            again = get(url, "/metrics")
            q = fm.parse(again)
            if not any([value(q, g) for g in QUIET_GAUGES]) and front_counters(q) == front_counters(p):
                return again, True
        if time.monotonic() > end:
            return text, False
        time.sleep(.1)


def wait_for(cond, limit, every=.1):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(every)
    return cond()


# --------------------------------------------------------------------------- the judge
def complete(answer, count):
    # The server sends one slice per draw, including tokens with no text.
    return bool(answer and answer["status"] == 200 and answer["error"] is None and len(answer["pieces"]) == count
                and answer.get("tokens") == count and answer.get("done"))


def seed_problem(kept, count, metrics, still):
    if not complete(kept, count):
        return "the prompt that fills the store did not finish"
    if not still:
        return "not quiet after the prime"
    # This server starts empty. Only the prime has used the store so far.
    parsed = fm.parse(metrics)
    try:
        blocks = value(parsed, speed.AFTER_SEND["blocks"])
        snapshots = value(parsed, speed.AFTER_SEND["snapshots"])
    except MissingMetric as e:
        return str(e)
    if (blocks, snapshots) != (2, 1):
        return f"blocks={blocks:g}, snapshots={snapshots:g}, expected 2 blocks and 1 snapshot"


def same(answer, ref, run, count):
    """Whether an answer is the reference: in a busy run its first piece, alone all of it."""
    if not complete(answer, count) or not complete(ref, count):
        return False
    if run == "busy":
        return answer["pieces"][0] == ref["pieces"][0]
    return answer["text"] == ref["text"] and answer["pieces"] == ref["pieces"]


def through(seen, labels):
    """Watch may keep another sample of the same state when tries or /health changes."""
    states = []
    for row in seen:
        if not states or row[1] != states[-1]:
            states.append(row[1])
    return tuple(states) == labels


def longest_gap(busy, t0, t1, limit=DEADLINE_MS / 1000, revival=False):
    """Measure gaps within requests. Between requests check only the uncovered part of the
    window. During revival the server holds new requests, so one must span the return."""
    if not busy:
        return None, False
    gap, spans = 0., []
    for times in busy["streams"]:
        if not times:
            continue
        spans.append((times[0], times[-1]))
        for a, b in zip(times, times[1:]):
            if b > t0 and a < t1:
                gap = max(gap, b - a)
    if revival:
        return gap, any(a <= max(t0, t1 - 5) and b >= t1 for a, b in spans)
    # Busy sends one request at a time. Keep a token on each side of the window.
    covered = gap > 0 and spans[0][0] <= t0 and spans[-1][1] >= t1
    for (_, end), (start, _) in zip(spans, spans[1:]):
        if min(start, t1) - max(end, t0) > limit:
            covered = False
    return gap, covered


def unmeasured(busy, t0, t1):
    spans = [(s[0], s[-1]) if s else None for s in busy["streams"]]
    return f"not measured: streams {spans}, window [{t0}, {t1}]"


def died_at(seen, after):
    """The time of the first sample past `after` that is not live, or None."""
    for row in seen:
        if row[0] >= after and row[1] != "live":
            return row[0]
    return None


def live_again(seen, after):
    """The first sample at or past `after` that is live again after one that was not."""
    gone = False
    for row in seen:
        if row[0] < after:
            continue
        gone |= row[1] != "live"
        if gone and row[1] == "live":
            return row[0]
    return None


def judge(rec, p):
    """[(criterion, check, text)] of a case that missed, and the lines DRY of a dry run as
    ("DRY", check, text). `rec` is what run_case observed; `p` the parameters."""
    out = []
    if rec.get("missing"):
        out.append(("revival", "metrics", rec["missing"]))
    try:
        judge_case(rec, p, out)
    except MissingMetric as e:
        out.append(("fault", "metrics", str(e)))
    return out


def judge_case(rec, p, out):
    case, run = rec["case"], rec["run"]
    revives = case in TRIES

    def miss(check, text, dry_only=False):
        if dry_only and p.get("dry"):
            out.append(("DRY", check, text))
        else:
            out.append(("revival" if check in REVIVAL_CHECKS else "fault", check, text))

    answer, ref, count = rec["answer"], rec["ref"], rec["count"]
    cancel = case.startswith("cancel")
    if rec.get("arm_error"):
        miss("arm", f"the request that sets {case} answered: {rec['arm_error']!r}")
    # The answer of the poked prompt.
    if cancel:
        if answer["status"] != 200 or not answer["error"] or CANCELLED not in answer["error"]:
            miss("cancel-said", f"status {answer['status']}, error {answer['error']!r}: not '{CANCELLED}'")
        if not complete(ref, count) or not ref["text"].startswith(answer["text"]):
            miss("answer", f"what came before the cancel ({len(answer['pieces'])} pieces) is not the start "
                           f"of the answer with the pipe off")
    elif not same(answer, ref, run, count):
        what = "the first token" if run == "busy" else "the answer (text and pieces)"
        miss("answer", f"incomplete stream or {what} differs from the one with the pipe off: {answer['text'][:60]!r} "
                       f"against {(ref or {}).get('text', '')[:60]!r}, status {answer['status']}, "
                       f"error {answer['error']!r}, tokens {answer.get('tokens')}/{count}, done {answer.get('done')}")
    snaps = [rec["before"], rec["after"], rec["after_next"]]
    if not all(rec["quiet"]):
        miss("quiet", f"not quiet at {[n for n, q in zip(('before', 'after', 'after the next'), rec['quiet']) if not q]}:"
                      " the equality is not judged")
    else:
        got = counted(fm.parse(rec["after_next"])) - counted(fm.parse(rec["before"]))
        if got != rec["opened"]:
            miss("equality", f"{got:g} prompts through the pipe and past it, {rec['opened']} requests opened")
    failed = value(fm.parse(rec["after_next"]), "rllm:requests_failed_total")
    if failed:
        miss("failed", f"requests_failed_total {failed:g}")
    down = fell(*snaps)
    tries_seen = [row[3] for row in rec["seen"]]
    if any(b < a for a, b in zip(tries_seen, tries_seen[1:])):
        down.append(f"front_revive_tries_total in the samples {tries_seen}")
    if down:
        miss("fell", f"counters that fell: {down}")
    closed = (rec["busy"] or {}).get("closed", 0)
    cancels = grew(rec["before"], rec["after"], "rllm:requests_cancelled_total")
    if cancels != int(cancel) + closed:
        miss("cancelled", f"requests_cancelled_total grew by {cancels:g}, expected {int(cancel) + closed} "
                          f"({int(cancel)} by the header, {closed} the other session left)")
    # The other session.
    if run == "busy":
        b = rec["busy"] or dict(streams=[], errors=[])
        step = rec["step"] or 0.
        limit = p["deadline_ms"] / 1000 + 2 * step
        gap, covered = longest_gap(b, answer["t0"], answer["t1"], limit)
        if not covered or b["errors"]:
            miss("busy", unmeasured(b, answer["t0"], answer["t1"]) + f", errors {b['errors']}")
        elif gap > limit:
            miss("gap", f"the longest gap of the other session {gap:.3f} s while the poked prompt was on its way, "
                        f"over the deadline {p['deadline_ms'] / 1000:g} s + 2 x {step:.3f} s = {limit:.3f} s",
                 dry_only=True)
        if revives and rec["t_died"] is not None and rec["t_live"] is not None:
            gap, covered = longest_gap(b, rec["t_died"], rec["t_live"], revival=True)
            limit = p["warm_up_s"] + 2 * step
            if not covered:
                miss("gap-revive", unmeasured(b, max(rec["t_died"], rec["t_live"] - 5), rec["t_live"]))
            elif gap > limit:
                miss("gap-revive", f"the longest gap of the other session {gap:.3f} s while the front came back, "
                                   f"over W {p['warm_up_s']:g} s + 2 x {step:.3f} s = {limit:.3f} s", dry_only=True)
    # The front.
    seen = rec["seen"]
    for row in seen:
        if row[2] != (1 if row[1] == "live" else 0):
            miss("up", f"front_up {row[2]:g} while {row[1]}")
            break
    for row in seen:
        if row[4] is not None and row[4] != row[1]:
            miss("health", f"/health says {row[4]} while /metrics says {row[1]}")
            break
    a, n = rec["after"], rec["after_next"]
    if case not in ("hang", "cancel:seed"):
        # The short requests pass by. Stop before the gap prompt, which may use the new front.
        until = (rec.get("gap_prompt") or {}).get("before", a)
        chunks = int(case.split(":")[1]) if cancel else rec["kill_at"]
        tokens = grew(rec["before"], until, "rllm:front_tokens_total")
        if tokens != chunks * BLOCK:
            miss("tokens", f"front_tokens_total grew by {tokens:g}, expected {chunks} x {BLOCK}")
        if cancel:
            waits = grew(rec["before"], a, "rllm:front_waits_total")
            if waits != chunks:
                miss("waits", f"{waits:g} chunks waited for through the pipe before the cancel, asked {chunks}")
    if cancel:
        if any(row[1] != "live" for row in seen):
            miss("live", f"the front left live: {[row[1] for row in seen]}")
        if rec.get("kv_missing"):
            miss("metrics", rec["kv_missing"])
        elif rec["kv_zero_s"] is None:
            miss("kv", f"{BAND_PAGES} did not come back to 0 after the cancel")
        if grew(rec["before"], a, "rllm:front_deaths_total"):
            miss("live", "a front died of a cancel")
        if case == "cancel:seed":
            if not grew(rec["before"], a, "rllm:prefix_cache_hits_total"):
                miss("hit", "the prompt of cancel:seed found nothing kept: no seed, nothing tried")
            left = rec.get("seeds_left", [])
            if left == []:
                miss("seed", "the seed had not begun: not measured")
            elif left is not None and len(left) != 1:
                miss("seed", f"expected one seed left, saw {len(left)}")
    if revives:
        want = THROUGH[case]
        if not through(seen, want):
            miss("states", f"not {' > '.join(want)}: {' > '.join(row[1] for row in seen)}")
        if rec["t_live"] is None:
            miss("in-time", f"not live again within {rec['limit_s']:g} s")
        elif rec["t_live"] - rec["t_from"] > rec["limit_s"]:
            miss("in-time", f"live again {rec['t_live'] - rec['t_from']:.1f} s after {rec['from']}, "
                            f"over {rec['limit_s']:g} s")
        tries = 2 if case.startswith("revive-") else 1
        want_counts = {"rllm:front_deaths_total": 1, "rllm:front_revive_tries_total": tries,
                       "rllm:front_revives_total": 1, "rllm:front_hangs_total": int(case == "hang")}
        got = {k: grew(rec["before"], a, k) for k in want_counts}
        if got != want_counts:
            miss("revive-counts", f"grew {({k.split(':')[1]: v for k, v in got.items()})}, expected "
                                  f"{({k.split(':')[1]: v for k, v in want_counts.items()})}")
        if case == "hang":
            hung = [row for row in seen if row[1] == "hung"]
            if not hung:
                miss("hung-no-try", "never hung")
            else:
                # Also catch a try already counted in the first hung sample.
                at = [seen[0][3]] + [row[3] for row in hung]
                # A sample is kept on a change only: the hang lasts to the first sample after it.
                ends = [row[0] for row in seen if row[0] > hung[-1][0] and row[1] != "hung"]
                span = (ends[0] if ends else hung[-1][0]) - hung[0][0]
                if len(set(at)) > 1:
                    miss("hung-no-try", f"revive tries while hung: {at}")
                elif span < REVIVE_FIRST_S - 1:
                    miss("hung-no-try", f"hung for {span:.1f} s only, less than the {REVIVE_FIRST_S} s to the first "
                                        "try: 'no try while hung' tried nothing")
        g = rec.get("gap_prompt")
        if case == "kill" and run == "alone" and not (g and g.get("answer")):
            miss("gap-prompt", "the front was never seen reviving: no prompt was sent while it came back")
        elif g:
            before, after = g["before"], g["after"]
            start, end = state_of(fm.parse(before)), state_of(fm.parse(after))
            # pipe_or_why counts reviving while trying. A successful kill has no return to dead.
            # The new front can take the prompt if it became live before the engine opened it.
            passed = {w: grew(before, after, fm.PASSED, w) for w in fm.REASONS}
            passed = {w: v for w, v in passed.items() if v}
            piped = grew(before, after, fm.PROMPTS)
            tokens = grew(before, after, "rllm:front_tokens_total")
            right = (end in ("reviving", "live") and passed == {"reviving": 1} and (piped, tokens) == (0, 0)
                     or end == "live" and not passed and (piped, tokens) == (1, rec["next_tokens"]))
            if start != "reviving":
                miss("gap-prompt", f"not measured: state before the send was {start}, expected reviving")
            if not right or not same(g["answer"], ref, "alone", count):
                miss("gap-prompt", f"{start} to {end}: passed {passed}, piped {piped:g}, tokens {tokens:g}, "
                                   f"same answer {same(g['answer'], ref, 'alone', count)}")
    # The next long prompt, alone: through the pipe, bit for bit.
    nx = rec["next"]
    check = "next-revived" if revives else "next"
    piped = grew(a, n, fm.PROMPTS)
    tokens = grew(a, n, "rllm:front_tokens_total")
    past = grew(a, n, fm.PASSED)
    want_tokens = rec["next_tokens"]
    if case == "cancel:seed":
        seeded = grew(a, n, "rllm:front_seeded_tokens_total")
        if seeded != 2 * BLOCK:
            miss(check, f"the next prompt seeded {seeded:g} tokens, not {2 * BLOCK}")
        want_tokens -= 2 * BLOCK
    if (piped, tokens, past) != (1, want_tokens, 0):
        miss(check, f"the next long prompt: front_prompts +{piped:g}, front_tokens +{tokens:g} (its {want_tokens}), "
                    f"past the pipe +{past:g}: not through the pipe")
    if not same(nx["answer"], nx["ref"], "alone", count):
        miss(check, "the next answer is incomplete or differs from the one with the pipe off")


def describe(rec, p):
    """One line POKE of the numbers of a case."""
    a, b = rec["before"], rec["after"]
    parts = [f"POKE {rec['case']}/{rec['run']} ({rec['value']}): status {rec['answer']['status']}, "
             f"{len(rec['answer']['pieces'])} pieces in {rec['answer']['t1'] - rec['answer']['t0']:.2f} s"]
    if rec["answer"]["error"]:
        parts.append(f"said {rec['answer']['error'][:60]!r}")
    parts.append("states " + " > ".join(row[1] for row in rec["seen"]))
    if rec.get("t_died") is not None:
        parts.append(f"left live {rec['t_died'] - rec['answer']['t0']:.1f} s after it was sent")
    if rec.get("t_live") is not None:
        parts.append(f"live again {rec['t_live'] - rec['t_from']:.1f} s after {rec['from']} (limit {rec['limit_s']:g} s)")
    names = ("front_deaths_total", "front_hangs_total", "front_revive_tries_total", "front_revives_total",
             "front_fell_back_total", "front_waits_total", "requests_cancelled_total")
    if rec["case"] == "cancel:seed":
        names += ("prefix_cache_hits_total",)
    parts.append("grew " + " ".join(f"{n.replace('_total', '')}={grew(a, b, 'rllm:' + n):g}" for n in names))
    if rec["kv_zero_s"] is not None:
        parts.append(f"band KV pages 0 after {rec['kv_zero_s']:.2f} s")
    if rec["run"] == "busy":
        gap, _ = longest_gap(rec["busy"], rec["answer"]["t0"], rec["answer"]["t1"])
        parts.append(f"gap of the other session {gap:.3f} s (limit {p['deadline_ms'] / 1000 + 2 * (rec['step'] or 0):.3f})")
        if rec.get("t_died") and rec.get("t_live"):
            gap, _ = longest_gap(rec["busy"], rec["t_died"], rec["t_live"])
            parts.append(f"in the revival {gap:.3f} s (limit {p['warm_up_s'] + 2 * (rec['step'] or 0):.3f})")
    parts.append(f"opened {rec['opened']}")
    return " | ".join(parts)


# --------------------------------------------------------------------------- the run
def headers(poke=None, front=None, prefix="off"):
    h = {}
    if poke:
        h[POKE] = poke
    if front:
        h[speed.FRONT_HEADER] = front
    if prefix:
        h[PREFIX_HEADER] = prefix
    return h


def run_case(url, data, case, run, refs, step, p):
    long, count = data["long"], data["count"]
    seed = case == "cancel:seed"
    prompt = data["seed"][run]["later"] if seed else long
    value_ = {"kill": f"kill:{data['kill_at']}", "hang": f"hang:{p['hang_ms']}"}.get(case, case)
    if case.startswith("revive-"):
        value_ = f"{case}, then kill:{data['kill_at']}"
    rec = dict(case=case, run=run, value=value_, kill_at=data["kill_at"], ref=None if seed else refs["long"],
               step=step, busy=None, count=count,
               kv_zero_s=None, t_died=None, t_live=None, t_from=None, limit_s=None, opened=0)
    rec["from"] = ""
    rec["before"], q0 = quiet(url)
    watch = Watch(url)
    watch.start()
    # The state before the fault: the first sample has to be taken before it is sent.
    watch.ready.wait(30)
    busy = None
    if run == "busy":
        busy = Busy(url, data["busy"], BUSY_TOKENS)
        busy.start()
        busy.first.wait(120)
    if case.startswith("revive-"):
        arm = stream(url, data["busy"], 4, headers(poke=case))
        rec["opened"] += opened(arm)
        if not complete(arm, 4):
            rec["arm_error"] = f"status {arm['status']}, error {arm['error']}, tokens {arm['tokens']}/4, done {arm['done']}"
        poke_value = f"kill:{data['kill_at']}"
    else:
        poke_value = value_
    gap_prompt = None
    if case == "kill" and run == "alone":
        # Keep the samples around this request, before waiting for the front to be live again.
        def in_gap():
            if wait_for(lambda: watch.last() == "reviving", p["revive_s"] + 30):
                g = dict(before=get(url, "/metrics"))
                g["answer"] = stream(url, long, count, headers())
                g["after"] = get(url, "/metrics")
                gap_prompt.update(g)
        gap_prompt = {}
        gap_thread = threading.Thread(target=in_gap, daemon=True)
        gap_thread.start()
    answer = stream(url, prompt, count, headers(poke=poke_value, prefix=None if seed else "off"))
    rec["answer"] = answer
    rec["opened"] += opened(answer)
    if case.startswith("cancel"):
        start = time.perf_counter()
        try:
            if wait_for(lambda: value(fm.parse(get(url, "/metrics")), BAND_PAGES) == 0, 30):
                rec["kv_zero_s"] = time.perf_counter() - start
        except MissingMetric as e:
            rec["kv_missing"] = str(e)
    if case in TRIES:
        hang_end = answer["t0"] + p["hang_ms"] / 1000
        if case == "hang":
            rec["from"], rec["t_from"] = f"the end of the hang ({p['hang_ms']} ms)", hang_end
            rec["limit_s"] = p["revive_s"] - REVIVE_FIRST_S
            wait_for(lambda: watch.last() == "hung", p["hang_detect_ms"] / 1000 + 30)
        else:
            wait_for(lambda: died_at(watch.seen, answer["t0"]) is not None, 60)
            rec["from"] = "the death"
            rec["t_from"] = died_at(watch.seen, answer["t0"]) or answer["t0"]
            rec["limit_s"] = p["revive_s"] + (REVIVE_FIRST_S if case.startswith("revive-") else 0)
        end = rec["t_from"] + rec["limit_s"] + 30 - time.perf_counter()
        wait_for(lambda: live_again(watch.seen, answer["t0"]) is not None
                 and (case != "revive-warm-up-fails" or through(watch.seen, THROUGH[case])), max(end, 1))
        rec["t_died"] = died_at(watch.seen, answer["t0"])
        rec["t_live"] = live_again(watch.seen, answer["t0"])
        if gap_prompt is not None:
            gap_thread.join(max(end, 1) + 600)
    if busy:
        rec["busy"] = busy.stop()
        rec["opened"] += rec["busy"]["opened"]
    seen = watch.stop()
    rec["seen"] = seen
    rec["missing"] = watch.missing
    rec["after"], q1 = quiet(url)
    if gap_prompt is not None:
        if "answer" in gap_prompt:
            rec["opened"] += opened(gap_prompt["answer"])
            rec["gap_prompt"] = gap_prompt
        else:
            rec["gap_prompt"] = dict(answer=None)
    # The next long prompt, alone, once live.
    wait_for(lambda: state_of(fm.parse(get(url, "/metrics"))) == "live", 5)
    nxt = data["seed"][run]["next"] if seed else long
    nref = refs[f"next/{run}"] if seed else refs["long"]
    rec["next"] = dict(answer=stream(url, nxt, count, headers(prefix=None if seed else "off")), ref=nref)
    rec["next_tokens"] = len(nxt)
    rec["opened"] += opened(rec["next"]["answer"])
    rec["after_next"], q2 = quiet(url)
    rec["quiet"] = [q0, q1, q2]
    if seed:
        rec["ref"] = refs[f"later/{run}"]
    return rec


def seeds_left(log):
    try:
        lines = Path(log).read_text(errors="replace").splitlines()
    except OSError:
        return []
    return [int(m[1]) for line in lines if (m := SEED_LEFT.match(line))]


def warmed_up(log):
    """The seconds of every warm-up of a front that came back, in the log, and the failed ones."""
    try:
        lines = Path(log).read_text(errors="replace").splitlines()
    except OSError:
        return None, 0
    # `docker logs -t` puts a time first.
    times = [float(m.group(1)) for line in lines if (m := WARMED.match(line.split(" ", 1)[-1]) or WARMED.match(line))]
    return times, sum(NOT_WARMED in line for line in lines)


def run(args):
    data = json.loads(Path(args.prompts).read_text())
    dry = speed.dry_size()
    if bool(data.get("dry")) != dry:
        raise ValueError(f"the prompts are {'dry' if data.get('dry') else 'of full size'}, RLLM_SIZE says "
                         f"{'dry' if dry else 'full size'}")
    items = parse_cases(args.cases)
    if args.hang_ms < args.deadline_ms + args.hang_detect_ms + REVIVE_FIRST_S * 1000 + 5000:
        raise ValueError(f"--hang-ms {args.hang_ms}: need the deadline {args.deadline_ms} ms, "
                         f"{args.hang_detect_ms} ms dead, {REVIVE_FIRST_S} s hung and 5 s to spare")
    warm_up_s = max(args.warm_up_s, args.deadline_ms / 1000)
    p = dict(dry=dry, deadline_ms=args.deadline_ms, warm_up_s=warm_up_s, revive_s=args.revive_s,
             hang_ms=args.hang_ms, hang_detect_ms=args.hang_detect_ms)
    url = args.url.rstrip("/")
    print(f"POKE PARAMETERS revive within {args.revive_s:g} s of the death ({REVIVE_FIRST_S} s to the first try + "
          f"{args.revive_s - REVIVE_FIRST_S:g} s for the load of the band and the warm-up; a second try "
          f"{REVIVE_FIRST_S} s later), hang {args.hang_ms} ms (dead for at least {args.hang_detect_ms} ms "
          f"before hung), the deadline of the server {args.deadline_ms} ms, W {warm_up_s:g} s; cases "
          + ", ".join(f"{c}/{r}" for c, r in items)
          + f"; {sum(TRIES.get(c, 0) for c, _ in items)} revive tries of {REVIVES_PER_HOUR}")
    if data.get("synthetic"):
        print("POKE SYNTHETIC prompts of bytes, for a fake server: not evidence")
    missed = []

    def say(crit, item, text):
        line = f"{'DRY' if crit == 'DRY' else 'MISSED ' + crit} {item}: {text}"
        print(line)
        if crit != "DRY":
            missed.append(line)

    start = get(url, "/metrics")
    state = state_of(fm.parse(start))
    if state != "live":
        say("fault", "start", f"the front is {state}, not live: no case is run")
        return 1
    total = 0
    # A wrong value is refused, and opens nothing.
    wrong = stream(url, data["busy"], 4, headers(poke="nonsense"))
    print(f"POKE a wrong value: status {wrong['status']}")
    if wrong["status"] != 400:
        say("fault", "nonsense", f"x-rllm-poke: nonsense answered {wrong['status']}, not 400")
    total += opened(wrong)
    # The references, alone, the pipe and the store off.
    refs = dict(long=stream(url, data["long"], data["count"], headers(front="off")))
    total += opened(refs["long"])
    kept = None
    if any(c == "cancel:seed" for c, _ in items):
        for run_ in RUNS:
            for what in ("later", "next"):
                refs[f"{what}/{run_}"] = stream(url, data["seed"][run_][what], data["count"], headers(front="off"))
                total += opened(refs[f"{what}/{run_}"])
        # Leave one token after the second block so snapshot_marks saves that boundary.
        kept = stream(url, data["long"][:2 * BLOCK + 1], data["count"], headers(prefix=None))
        total += opened(kept)
    for name, r in refs.items():
        if not complete(r, data["count"]):
            say("fault", "reference", f"{name}: status {r['status']}, error {r['error']!r}, "
                                    f"tokens {r['tokens']}/{data['count']}, done {r['done']}")
    # A step that reads a chunk: the longest gap of the other session while a long prompt reads
    # through the pipe beside it.
    before, still = quiet(url)
    if kept is not None:
        problem = seed_problem(kept, data["count"], before, still)
        if problem:
            say("fault", "seed not primed", problem)
            items = [(c, r) for c, r in items if c != "cancel:seed"]
    busy = Busy(url, data["busy"], BUSY_TOKENS)
    busy.start()
    busy.first.wait(120)
    piped = stream(url, data["long"], data["count"], headers())
    b = busy.stop()
    total += opened(piped) + b["opened"]
    step, covered = longest_gap(b, piped["t0"], piped["t1"], p["deadline_ms"] / 1000)
    after, _ = quiet(url)
    through_pipe = grew(before, after, fm.PROMPTS)
    print(f"POKE STEP the longest gap of the other session while a long prompt read through the pipe: "
          f"{step or 0:.3f} s, a step that reads a chunk (the prompt through the pipe: +{through_pipe:g})")
    matches = same(piped, refs["long"], "busy", data["count"])
    if not covered or b["errors"] or not through_pipe or not matches:
        say("fault", "step", f"the step was not measured: the other session drew all along {covered}, the prompt "
                           f"through the pipe +{through_pipe:g}, complete with the same first token {matches}, "
                           f"errors {b['errors']}, " + unmeasured(b, piped["t0"], piped["t1"]))
    texts = [start]
    for case, run_ in items:
        check_seed = case == "cancel:seed" and args.log != "none"
        if check_seed:
            previous = len(seeds_left(args.log))
        rec = run_case(url, data, case, run_, refs, step, p)
        if check_seed:
            # docker logs -f can lag. Wait before counting the lines for the next case.
            wait_for(lambda: len(seeds_left(args.log)) > previous, 5)
            rec["seeds_left"] = seeds_left(args.log)[previous:]
        elif case == "cancel:seed":
            rec["seeds_left"] = None
            print(f"POKE NOT JUDGED {case}/{run_}: --log none, whether the seed began was not judged")
        total += rec["opened"]
        texts += [rec["before"], rec["after"], rec["after_next"]]
        print(describe(rec, p))
        for crit, check, text in judge(rec, p):
            say(crit, f"{case}/{run_}", f"[{check}] {text}")
        if args.out:
            keep = {k: v for k, v in rec.items() if k not in ("before", "after", "after_next")}
            with open(Path(args.out) / "poke-cases.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(keep, default=str) + "\n")
    end, still = quiet(url)
    texts.append(end)
    got = counted(fm.parse(end)) - counted(fm.parse(start))
    failed = value(fm.parse(end), "rllm:requests_failed_total")
    print(f"POKE TOTAL {total} requests opened, {got:g} counted through the pipe and past it, "
          f"requests_failed_total {failed:g}")
    if not still:
        say("fault", "end", "not quiet at the end: the equality is not judged")
    elif got != total:
        say("fault", "end", f"{got:g} prompts counted, {total} requests opened")
    if failed:
        say("fault", "end", f"requests_failed_total {failed:g}")
    down = fell(*texts)
    if down:
        say("fault", "end", f"counters that fell: {down}")
    times, failed_warm = warmed_up(args.log)
    revived = sum(TRIES.get(c, 0) for c, _ in items)
    if times:
        print(f"W MEASURED the warm-up of a front that came back took {', '.join(f'{t:.2f}' for t in times)} s "
              f"(longest total {max(times):.2f} s, W = {warm_up_s:g} s per call); "
              f"{failed_warm} warm-ups that failed. The log does not give the slowest call")
    elif revived:
        print(f"W NOT MEASURED: no line 'front: the band that came back warmed up in' in {args.log}"
              + ("" if times is not None else " (the log cannot be read)"))
    print("POKE NOT TRIED: five kills and revivals in a row in one process: one process tries "
          f"{REVIVES_PER_HOUR} times an hour (the runtime test on the card has them)")
    if dry:
        print("DRY POKE: a dry run, the gaps are not judged; not evidence")
    print(f"POKE {'OK' if not missed else 'MISSED ' + str(len(missed))}")
    return 1 if missed else 0


def main(argv):
    parser = argparse.ArgumentParser(prog="poke.py")
    sub = parser.add_subparsers(dest="what", required=True)
    a = sub.add_parser("prompts")
    a.add_argument("out")
    a.add_argument("--synthetic", action="store_true")
    a = sub.add_parser("plan")
    a.add_argument("--cases", required=True)
    a.add_argument("--revive-s", type=float, default=REVIVE_S)
    a.add_argument("--hang-ms", type=int, default=HANG_MS)
    a = sub.add_parser("run", description="A hang goes live > dead > hung > reviving > live. "
                       "A kill goes live > dead > reviving > live.")
    a.add_argument("url")
    a.add_argument("prompts")
    a.add_argument("--cases", required=True)
    a.add_argument("--log", required=True)
    a.add_argument("--out")
    a.add_argument("--revive-s", type=float, default=REVIVE_S)
    a.add_argument("--hang-ms", type=int, default=HANG_MS)
    a.add_argument("--deadline-ms", type=int, default=DEADLINE_MS)
    a.add_argument("--hang-detect-ms", type=int, default=HANG_DETECT_MS,
                   help="time after the stop request before hung (default %(default)s ms)")
    a.add_argument("--warm-up-s", type=float, default=WARM_UP_S,
                   help="W per call of the warm-up (default %(default)s s, at least --deadline-ms)")
    args = parser.parse_args(argv)
    try:
        if args.what == "prompts":
            build_prompts(args.out, args.synthetic)
            return 0
        if args.what == "plan":
            items = parse_cases(args.cases)
            times = plan_time(items, args.revive_s, args.hang_ms)
            print(f"POKE PLAN {sum(TRIES.get(c, 0) for c, _ in items)} revive tries of {REVIVES_PER_HOUR}; "
                  f"W {WARM_UP_S:g} s per call, allow "
                  f"{sum(s for _, s in times):.0f} s of waits: " + ", ".join(f"{i} {s:.0f} s" for i, s in times))
            return 0
        return run(args)
    except MissingMetric as e:
        print(f"MISSED fault metrics: {e}")
        return 1
    except ValueError as e:
        print(f"poke.py: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
