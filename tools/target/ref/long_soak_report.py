"""The verdict of a long soak (long_soak.py, long-soak.sh), from the files of
its directory alone: one table and report.json. It can be run at any time, also while the load runs.

python long_soak_report.py DIR [--json FILE]

Every rule ends as OK, MISSED, NOT JUDGED (what it needs is not there, or the run is too short to
tell: never taken for OK) or NOT ENOUGH LOAD. The rules, written before the run:

1  Load       the load ran at least LEAST_LOAD of the time from its start to its end, and was never
              away for more than MOST_GAP_S. A load process that died and was replaced is allowed
              within that, and is said.
2  Requests   no request failed that the client did not cut, no stream stopped, and
              rllm:requests_failed_total is 0.
3  Bits       the five answers of every window of the probe are those of the first window. At least
              LEAST_WINDOWS of the windows measured.
4  Speed      the fixed probe: drawing and reading in the last hour at least KEEPS of the first hour
              (medians; at least 3 windows in each hour, and a run of 2 hours).
5  Front      rllm:front_state live in every sample; no death, no hang; fell_back + refused at most
              FRONT_SHARE of the prompts through the second card. Printed: kept prefixes, tokens a
              round when the server has drafting counters.
6  Server     one process from start to end (container, pid, start time), no restart by Docker, not
              killed for memory, /health 200 in every sample, no counter that falls.
7  Kernel     the kernel log could be read all the time, no new Xid, no OOM line. A log that cannot be
              read is MISSED, not "unchecked".
8  Card VRAM  both cards under the limits of soak.py; and no growth: the most of the last hour at most
              VRAM_RISE_MIB above the most of the first quarter, unless nothing grew in the last half.
9  RAM        below. 10 the page-locked memory (RssShmem) in the last hour at most PINNED_RISE_MIB
              above that of the second hour.
11 Heat       below.

Rule 9, a leak or fragments that settle. What the server holds beyond its kept prefixes is
outside = RssAnon - RssAnon once loaded - rllm:prefix_cache_bytes, as in store_memory.py. Its
median over every BUCKET_S is one point. A line is fitted to the points of the last half of the run,
with the 95% interval of its slope (Student's t; widened for points that follow each other, by
the correlation of neighbours). The limit is what the machine can bear: LEAK_MIB (8 GiB, a quarter
of the 32 GiB that were free above the stop in a soak of 6 hours) in 30 days without a restart, 11.4 MiB an hour.
    OK          the whole interval is under the limit, on at least 12 points (6 hours of last half)
    MISSED      the whole interval is over the limit, on at least 6 points, and the slope is still
                more than half of the slope of the first half (its first hour left out): it does not settle
    NOT JUDGED  anything else: "still settling" when it slows down, "not decided" when the interval
                holds the limit. Run longer.
Checked against the raw samples of that soak: +21 MiB an hour in its last half, 95% -5..+47 (6
points), so that run is NOT JUDGED, not decided. If it settles as
the logarithm of time, 77 MiB for every e-fold (a fit to the same samples, not proven by them), a
day ends at 4 MiB an hour, under the limit. A leak of 1 MiB a minute is 60 MiB an hour, for ever.
Also: RssAnon above loaded at most the cap of the store + 1,536 MiB, MemAvailable never under 8 GiB.

Rule 11. The limit of a card is the maximum operating temperature that
nvidia-smi reports for it, or its slowdown temperature less 3 C, or 90 C when it reports none. MISSED: above
the limit for HOT_S in a row, or a thermal slowdown reason (hardware slowdown, software or hardware
thermal) in HOT_SAMPLES samples. The power cap is no thermal reason: that soak had it in 64% of its samples
at up to 89 C, without one thermal reason. What to do when it is passed is in ADVICE.
Nothing here controls a card.

Exit code: 0 every rule OK over the whole length; 1 a rule MISSED; 2 the directory cannot be read;
3 not enough load; 4 a rule not judged; 5 no evidence (dry, or planned shorter than 24 hours); 6 PARTIAL: ended
early or still running, nothing missed in the hours that ran.
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import soak  # noqa: E402
import spec_counts  # noqa: E402

HOUR, MIB = 3600, 2 ** 20
LEAST_HOURS = 24
LEAST_LOAD, MOST_GAP_S = .95, 600
LEAST_WINDOWS = .9
KEEPS, HOUR_WINDOWS = .95, 3
FRONT_SHARE = .01
VRAM_LIMIT = {"main": soak.MAIN_LIMIT_MIB, "peer": soak.PEER_LIMIT_MIB}
VRAM_RISE_MIB = 32                    # measured in 6 hours: 8 MiB on the main card, 0 on the peer card
PINNED_RISE_MIB = 64
OVER_STORE_MIB = 1536
AVAILABLE_MIB = soak.MEM_AVAILABLE_STOP_MIB
BUCKET_S = 1800
LEAK_MIB, LEAK_DAYS = 8192, 30
LEAK_LIMIT = LEAK_MIB / (LEAK_DAYS * 24)      # MiB an hour
SETTLES = .5
OK_POINTS, MISS_POINTS = 12, 6
HOT_C, HOT_UNDER_SLOWDOWN, HOT_S, HOT_SAMPLES = 90, 3, 60, 10
THERMAL = 0x8 | 0x20 | 0x40           # hardware slowdown, software thermal, hardware thermal
POWER_CAP = 0x4
ADVICE = ("what to do: look at the fans, the dust and the room first; then lower the power limit of the card by "
          "10% (nvidia-smi -pl, needs root) and measure the speed again; until then fewer "
          "sessions at once. Above the slowdown temperature stop the service")
# The longest time without a sample, s.
GAPS = dict(host=120, metrics=300, machine=300, gpu=60)

T95 = (12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.20, 2.18, 2.16, 2.14, 2.13, 2.12, 2.11, 2.10, 2.09, 2.09)


def t95(df):
    """The two-sided 95% point of Student's t."""
    df = max(1, int(df))
    return T95[df - 1] if df <= len(T95) else 1.96 + 2.5 / df


def fit(points):
    """(slope, half width of its 95% interval) of (x, y) points, widened for neighbours that go together."""
    n = len(points)
    mx, my = statistics.fmean(x for x, _ in points), statistics.fmean(y for _, y in points)
    sxx = sum((x - mx) ** 2 for x, _ in points)
    slope = sum((x - mx) * (y - my) for x, y in points) / sxx
    rest = [y - my - slope * (x - mx) for x, y in points]
    square = sum(r * r for r in rest)
    if square <= 1e-9 * n:
        return slope, 0.0
    follow = min(.9, max(0.0, sum(a * b for a, b in zip(rest, rest[1:])) / square))
    wider = (1 + follow) / (1 - follow)
    return slope, t95(n / wider - 2) * math.sqrt(square / (n - 2) / sxx * wider)


def buckets(points, t0, size=BUCKET_S):
    """[(hours after t0, median)] of (t, value): the middle of every bucket, without thin ones."""
    out = {}
    for t, v in points:
        out.setdefault(int((t - t0) // size), []).append(v)
    most = max((len(v) for v in out.values()), default=0)
    return [((k + .5) * size / HOUR, statistics.median(v)) for k, v in sorted(out.items()) if len(v) >= most / 3]


def leak(points, hours):
    """Rule 9 for the points of `buckets` of a run of `hours`: (state, text, numbers)."""
    late = [p for p in points if p[0] >= hours / 2]
    early = [p for p in points if 1 <= p[0] < hours / 2]
    if len(late) < 3:
        return "NOT JUDGED", f"{len(late)} points in the last half: too short for a slope", {}
    slope, half = fit(late)
    before = fit(early)[0] if len(early) >= 3 else None
    settles = before is not None and before > 0 and slope <= SETTLES * before
    numbers = dict(slope=round(slope, 2), low=round(slope - half, 2), high=round(slope + half, 2), points=len(late),
                   slope_first_half=None if before is None else round(before, 2), limit=round(LEAK_LIMIT, 2))
    said = (f"{slope:+.1f} MiB/h in the last {hours / 2:.1f} h, 95% {slope - half:+.1f}..{slope + half:+.1f} "
            f"({len(late)} points)" + ("" if before is None else f", {before:+.1f} before"))
    if slope + half <= LEAK_LIMIT:
        if len(late) >= OK_POINTS:
            return "OK", said, numbers
        return "NOT JUDGED", said + f": under the limit, but on fewer than {OK_POINTS} points; run longer", numbers
    if slope - half > LEAK_LIMIT and len(late) >= MISS_POINTS and not settles:
        return "MISSED", said + ": it grows and does not settle, a leak", numbers
    return "NOT JUDGED", said + (": still settling, run longer" if settles else ": not decided, run longer"), numbers


class Rule(soak.Rule):
    def __init__(self, n, title, limit=""):
        super().__init__(n, title)
        self.measured, self.limit, self.numbers = "", limit, {}

    def row(self):
        return f"| {self.n} | {self.title} | {self.measured or '-'} | {self.limit or '-'} | {self.state} |"


class Run:
    def __init__(self, path):
        self.path = Path(path)
        self.state = json.loads((self.path / "state.json").read_text(encoding="utf-8"))
        rows = {n: self.rows(n) for n in ("requests", "probes", "events", "host", "metrics", "machine", "smaps")}
        self.__dict__.update(rows)
        cards = self.path / "cards.json"
        self.cards = json.loads(cards.read_text(encoding="utf-8")) if cards.exists() else {}
        self.segments = self.state["segments"]
        if not self.segments:
            raise ValueError("the load never started")
        self.t0 = self.state["t_load_start"]
        self.ended = self.state.get("ended")
        self.t1 = self.state.get("t_load_end") or max(s.get("t_end") or s["beat"] for s in self.segments)
        self.hours = max(1e-9, (self.t1 - self.t0) / HOUR)
        self.planned = self.state["planned_s"] / HOUR
        self.within = lambda rows: [r for r in rows if self.t0 <= r["t"] <= self.t1]
        self.host = self.within(self.host)
        self.metrics = self.within(self.metrics)

    def rows(self, name):
        """The rows of a log. A process that is killed may leave half a line at its end, and the next one
        writes on: such a line is left out."""
        path, out = self.path / f"{name}.jsonl", []
        if path.exists():
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        found = line.rfind('{"')
                        try:
                            out.append(json.loads(line[found:]))
                        except ValueError:
                            continue
        return [r for r in out if isinstance(r, dict) and isinstance(r.get("t"), (int, float))]

    def covered(self, r, what, times, limit):
        """No longer time without a sample than `limit`, both ends counted. Dry runs are short: they only
        need one sample."""
        edges = [self.t0, *sorted(t for t in times if self.t0 <= t <= self.t1), self.t1]
        a, b = max(zip(edges, edges[1:]), key=lambda e: e[1] - e[0])
        if len(edges) == 2:
            r.unjudged(f"no samples: {what}")
        elif b - a > limit:
            r.unjudged(f"{what}: no sample for {b - a:.0f} s from hour {(a - self.t0) / HOUR:.2f} (at most {limit} s)")
        else:
            return True
        return False

    def series(self, name):
        return [(s["t"], s["m"][name]) for s in self.metrics if s.get("m") and name in s["m"]]

    def last(self, name):
        found = self.series(name)
        return found[-1][1] if found else None

    def gpu(self):
        """{role: [(t, MiB, C, MHz, W, reasons)]} of gpu.csv."""
        out, offset = {}, self.cards.get("utc_offset")
        roles = {self.cards[k]: k for k in ("main", "peer") if self.cards.get(k)}
        path = self.path / "gpu.csv"
        if not path.exists() or not roles:
            return out
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                x = [v.strip() for v in line.split(",")]
                role = roles.get(x[1]) if len(x) >= 7 else None
                t = soak.smi_time(x[0], offset) if role else None
                if t is None or not self.t0 <= t <= self.t1:
                    continue
                try:
                    reasons = int(x[6], 16)
                except ValueError:
                    reasons = None
                out.setdefault(role, []).append((t, *(soak.number(v) for v in x[2:6]), reasons))
        return out


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


# ======================================================================= the rules


def load_rule(run, r):
    gaps = [(s["n"], s["gap"], s.get("same_server")) for s in run.segments if s.get("gap") is not None]
    # Time that no segment covers, the end of a load that died without another one included.
    ran = sum((s.get("t_end") or s["beat"]) - s["t0"] for s in run.segments)
    share = ran / max(1e-9, run.t1 - run.t0)
    r.measured = f"{run.hours:.2f} h of {run.planned:g} h, {share:.1%} under load, {len(gaps)} resumed"
    r.limit = f"at least {LEAST_LOAD:.0%}, gap at most {MOST_GAP_S} s"
    for n, gap, same in gaps:
        r.say(f"segment {n}: the load process had died; it went on after {gap:.0f} s with "
              + ("the same server process" if same else "a server process that is not known" if same is None
                 else "ANOTHER server process"))
    if share < LEAST_LOAD:
        r.short(f"the load ran only {share:.1%} of the time")
    worst = max((g for _, g, _ in gaps), default=0)
    if worst > MOST_GAP_S:
        r.short(f"the load was away for {worst:.0f} s")
    count = {}
    for q in run.requests:
        count[q["stream"]] = count.get(q["stream"], 0) + 1
    r.say("requests: " + (", ".join(f"{k} {v}" for k, v in sorted(count.items())) or "none"))
    missing = [s for s in ("agent0", "agent1", "agent2", "long", "batch", "cancel", "short", "viet") if not count.get(s)]
    if run.state.get("images") and not count.get("image"):
        missing.append("image")
    if missing:
        r.short(f"no request of {', '.join(missing)}")
    agents = [q for q in run.requests if q["stream"].startswith("agent") and q["done"]]
    if agents:
        r.say(f"agents: {len({(q['stream'], q.get('talk')) for q in agents})} conversations, longest prompt "
              f"{max(q['prompt'] or 0 for q in agents)} tokens, {sum(q.get('calls') or 0 for q in agents)} tool calls, "
              f"{sum(q['cached'] or 0 for q in agents) / max(1, sum(q['prompt'] or 0 for q in agents)):.0%} of the "
              "prompt tokens came from kept prefixes")


def request_rule(run, r):
    r.limit = "0"
    bad = [q for q in run.requests if not q["cancelled"] and (
        q["status"] != 200 or q["error"] or not q["done"]
        or q.get("reported") is not None and q["prompt"] is not None and q["reported"] != q["prompt"]
        or q["stream"] in ("long", "batch", "short") and q["tokens"] != q["max_tokens"]
        or q["stream"] == "image" and q.get("right") is False)]
    failed = [v for _, v in run.series("rllm:requests_failed_total")]
    cut = sum(q["cancelled"] for q in run.requests)
    r.measured = f"{len(bad)} of {len(run.requests)} failed ({cut} cut on purpose); server says {failed[-1] if failed else '?'}"
    if not run.requests:
        r.unjudged("no requests")
    for q in bad[:3]:
        r.miss(f"request {q['id']} ({q['stream']} {q['kind']}) at hour {(q['t'] - run.t0) / HOUR:.2f}: HTTP {q['status']}, "
               f"{q['tokens']} of {q['max_tokens']} tokens, {q['error'] or 'a wrong answer or count'}")
    if len(bad) > 3:
        r.miss(f"and {len(bad) - 3} more")
    if failed and max(failed) > 0:
        r.miss(f"rllm:requests_failed_total {max(failed):g}")
    if not failed:
        r.unjudged("no rllm:requests_failed_total in /metrics")
    errors = [e for e in run.events if e.get("kind") == "error"]
    for e in errors[:3]:
        r.miss(f"the stream {e['stream']}: {e['error']}")
    viet = [q for q in run.requests if q["stream"] == "viet" and q["done"]]
    if viet:
        r.say(f"Vietnamese: {len(viet)} answers, {sum(q['cjk'] > 0 for q in viet)} with CJK letters, "
              f"{sum(q['other'] > 0 for q in viet)} with letters of another script, {sum(q['broken'] > 0 for q in viet)} "
              f"with broken characters, {sum(q['chars'] == 0 for q in viet)} empty (printed, not judged)")
        if any(q["broken"] for q in viet):
            r.miss("broken characters (U+FFFD) in an answer")


def bits_rule(run, r):
    windows = [w for w in run.probes if w["outcome"] != "stopped"]
    done = [w for w in windows if w["outcome"] == "ok"]
    wrong = [w for w in done if w["bits"] != "same"]
    piped = sum(1 for w in done if w.get("piped"))
    r.measured = f"{len(done) - len(wrong)} of {len(windows)} windows the same; {piped} through the second card"
    r.limit = "all the same"
    r.numbers = dict(windows=len(windows), measured=len(done), differ=len(wrong), piped=piped)
    for w in wrong[:3]:
        r.miss(f"window {w['slot']} at hour {(w['t'] - run.t0) / HOUR:.2f}: {', '.join(w['wrong'])} differ from the first window")
    for w in windows:
        if w["outcome"] == "failed":
            r.miss(f"window {w['slot']}: {w.get('why')}")
    if not done:
        r.unjudged("no window measured")
    elif len(done) < LEAST_WINDOWS * len(windows):
        r.unjudged(f"only {len(done)} of {len(windows)} windows measured: "
                   + "; ".join(sorted({w.get("why", w["outcome"]) for w in windows if w["outcome"] != "ok"})))
    if done and piped < LEAST_WINDOWS * len(done) and run.last("rllm:front_prompts_total") is not None:
        r.unjudged(f"only {piped} of {len(done)} windows read their prompt through the second card")


def speed_rule(run, r):
    done = [w for w in run.probes if w["outcome"] == "ok"]
    r.limit = f"at least {KEEPS:.0%} of the first hour"
    if run.hours < 2 and not run.state["dry"]:
        r.unjudged(f"{run.hours:.2f} h: the first and the last hour need 2 hours")
        r.measured = f"{len(done)} windows"
        return
    span = min(HOUR, (run.t1 - run.t0) / 3)
    first = [w for w in done if w["t"] < run.t0 + span]
    last = [w for w in done if w["t"] >= run.t1 - span]
    if min(len(first), len(last)) < (1 if run.state["dry"] else HOUR_WINDOWS):
        r.unjudged(f"{len(first)} windows in the first hour, {len(last)} in the last, at least {HOUR_WINDOWS}")
        r.measured = f"{len(done)} windows"
        return
    said = []
    for what, unit, of in (("draw", "tok/s drawn", lambda w: w["draw"]), ("read", "tok/s read", lambda w: [w["read"]])):
        a, b = (statistics.median(v for w in ws for v in of(w)) for ws in (first, last))
        said.append(f"{a:.1f} -> {b:.1f} {unit} ({b / a - 1:+.1%})")
        r.numbers[what] = dict(first=a, last=b, ratio=round(b / a, 4))
        if run.state["dry"]:
            r.unjudged(f"DRY: {unit} is printed, not judged")
        elif b < KEEPS * a:
            r.miss(f"{unit}: {b:.1f} in the last hour, {a:.1f} in the first ({b / a - 1:+.1%})")
    r.measured = ", ".join(said)


def front_rule(run, r):
    r.limit = f"live; 0; at most {FRONT_SHARE:.0%}"
    run.covered(r, "/metrics", [s["t"] for s in run.metrics if s.get("m")], GAPS["metrics"])
    states = [(s["t"], s.get("front")) for s in run.metrics if s.get("m")]
    other = [(t, st) for t, st in states if st != "live"]
    deaths, hangs = run.last("rllm:front_deaths_total"), run.last("rllm:front_hangs_total")
    n, fell = run.last("rllm:front_prompts_total"), run.last("rllm:front_fell_back_total")
    refused = run.last("rllm:front_passed_by_total{why=refused}")
    r.measured = (f"live in {len(states) - len(other)} of {len(states)} samples; deaths {deaths}, hangs {hangs}; "
                  f"fell back {fell}, refused {refused} of {n}")
    if other and all(st is None for _, st in other) and len(other) == len(states):
        r.unjudged("no rllm:front_state in /metrics")
    else:
        for t, st in other[:3]:
            r.miss(f"front_state {st} at hour {(t - run.t0) / HOUR:.2f}")
    if None in (deaths, hangs, n, fell, refused):
        r.unjudged("counters of the front are missing in /metrics")
    else:
        if deaths or hangs:
            r.miss(f"the front died {deaths:g} times, hung {hangs:g} times")
        if fell + refused > FRONT_SHARE * n:
            r.miss(f"{fell + refused:g} of {n:g} prompts fell back or were refused")
    store, cap = run.series("rllm:prefix_cache_bytes"), run.last("rllm:prefix_cache_cap_bytes")
    if store and cap:
        hits, asked = run.last("rllm:prefix_cache_hits_total"), run.last("rllm:prefix_cache_prompts_total")
        r.say(f"kept prefixes: most {max(v for _, v in store) / MIB:.0f} MiB of {cap / MIB:.0f}, {hits} hits of {asked} prompts, "
              f"failed {run.last('rllm:prefix_cache_failed')}")
        if run.last("rllm:prefix_cache_failed"):
            r.miss("rllm:prefix_cache_failed: the store gave up")
    rows = [s["m"] for s in run.metrics if s.get("m")]
    if rows:
        ends = [spec_counts.counts((k.split("{")[0], v) for k, v in m.items()) for m in (rows[0], rows[-1])]
        try:
            each = spec_counts.tokens_per_round(*ends)
        except ValueError:
            each = None                      # another server: rule 6 says so
        r.numbers["tokens_per_round"] = each
        r.say(f"drafting: {each:.2f} tokens a round" if each else "drafting: no counters in /metrics, or no round")


def server_rule(run, r):
    r.limit = "one process, 0 restarts, /health 200"
    run.covered(r, "host.jsonl", [h["t"] for h in run.host if h.get("container")], GAPS["host"])
    known = [h for h in run.host if h.get("container")]
    who = []
    for h in known:
        one = (h["container"], h.get("pid"), h.get("start"))
        if one[1] is not None and one not in who:
            who.append(one)
    gone = [h for h in known if h.get("pid") is None]
    bad = [s for s in run.metrics if s.get("health") != 200]
    docker = [m["docker"] for m in run.machine if m.get("kind") == "machine" and m["docker"].get("readable")]
    restarts = max((d["restarts"] or 0 for d in docker), default=None)
    r.measured = (f"{len(who)} process(es), {restarts} restarts by Docker, /health 200 in {len(run.metrics) - len(bad)} of "
                  f"{len(run.metrics)}")
    if not who:
        r.unjudged("the server process was never seen")
    if len(who) > 1:
        r.miss(f"the server is another process: {', '.join(f'pid {p} started {s}' for _, p, s in who)}")
    want = run.state.get("server")
    if want and who and (want["container"], want["pid"], want["start"]) not in who:
        r.miss("the server process of the samples is not the one of the start of the load")
    if gone:
        r.miss(f"no server process in {len(gone)} samples, the first at hour {(gone[0]['t'] - run.t0) / HOUR:.2f}")
    for s in bad[:1]:
        r.miss(f"/health {s.get('health')} in {len(bad)} samples, the first at hour {(s['t'] - run.t0) / HOUR:.2f}")
    if run.ended == "server-gone":
        r.miss("the load ended because the server was gone")
    if not docker:
        r.unjudged("docker inspect was never readable")
    elif restarts:
        r.miss(f"Docker restarted the container {restarts} times")
    if any(d.get("oom_killed") for d in docker):
        r.miss("Docker says OOMKilled")
    fell, before = set(), {}
    for s in run.metrics:
        for k, v in (s.get("m") or {}).items():
            if k.split("{")[0].endswith("_total"):
                if v < before.get(k, v):
                    fell.add(k)
                before[k] = v
    if fell:
        r.miss(f"counters fell, as after a restart: {sorted(fell)[:3]}")


def kernel_rule(run, r):
    r.limit = "readable all the time, 0 Xid, 0 OOM"
    rows = [m for m in run.machine if m.get("kind") == "machine"]
    good = [m for m in rows if m["kernel"].get("readable")]
    xid = sorted({x for m in good for x in m["kernel"]["xid"]})
    oom = sorted({x for m in good for x in m["kernel"]["oom"]})
    r.measured = f"read {len(good)} of {len(rows)} times; {len(xid)} Xid, {len(oom)} OOM lines"
    r.numbers = dict(xid=xid[:20], oom=oom[:20])
    if not rows or not good:
        why = rows[-1]["kernel"].get("why") if rows else "no sample"
        r.miss(f"the kernel log could not be read ({why})")
    else:
        edges = [run.t0, *(m["t"] for m in good if run.t0 <= m["t"] <= run.t1), run.t1]
        worst = max(b - a for a, b in zip(edges, edges[1:]))
        if worst > 2 * GAPS["machine"]:
            r.miss(f"the kernel log could not be read for {worst:.0f} s")
        if not rows[-1]["kernel"].get("readable"):
            r.miss("the kernel log could not be read at the end")
    if xid:
        r.miss(f"{len(xid)} Xid lines: {xid[0]}")
    if oom:
        r.miss(f"{len(oom)} OOM lines: {oom[0]}")


def vram_rule(run, r, gpu):
    r.limit = f"main {VRAM_LIMIT['main']}, peer {VRAM_LIMIT['peer']}, rise {VRAM_RISE_MIB} MiB"
    said = []
    for role in ("main", "peer"):
        rows = [(t, m) for t, m, *_ in gpu.get(role, []) if m is not None]
        if not rows:
            r.unjudged(f"no memory of the {role} card")
            continue
        run.covered(r, f"gpu.csv, {role} card", [t for t, _ in rows], GAPS["gpu"])
        top = max(m for _, m in rows)
        said.append(f"{role} {top:.0f}")
        if top > VRAM_LIMIT[role]:
            r.miss(f"the {role} card held {top:.0f} MiB, the limit is {VRAM_LIMIT[role]}")
        if run.hours < 4:
            r.unjudged(f"{role}: growth needs 4 hours")
            continue
        most = lambda a, b: max((m for t, m in rows if a <= (t - run.t0) / HOUR <= b), default=None)  # noqa: E731
        first, last = most(0, max(1, run.hours / 4)), most(run.hours - 1, run.hours)
        third, fourth = most(run.hours / 2, run.hours * 3 / 4), most(run.hours * 3 / 4, run.hours)
        if None in (first, last, third, fourth):
            continue                         # the gap is said above
        said[-1] += f" ({last - first:+.0f})"
        r.numbers[role] = dict(top=top, first=first, last=last)
        if last - first > VRAM_RISE_MIB:
            text = f"the {role} card rose {last - first:+.0f} MiB from the first quarter to the last hour"
            if fourth > third:
                r.miss(text + " and still grows in the last quarter")
            else:
                r.say(text + ", none of it in the last quarter")
    r.measured = "most " + ", ".join(said) + " MiB" if said else ""


def outside_of(run):
    """[(t, MiB outside the store)] of the first server process, and the RssAnon once loaded."""
    path = run.path / "anon-loaded.txt"
    loaded = float(path.read_text().split()[0]) if path.exists() else None
    want = run.state.get("server") or {}
    host = [h for h in run.host if h.get("RssAnon") is not None and (not want or h.get("pid") == want.get("pid"))]
    if loaded is None or not host:
        return [], loaded, host
    out, j = [], 0
    for t, store in run.series("rllm:prefix_cache_bytes"):
        while j + 1 < len(host) and abs(host[j + 1]["t"] - t) <= abs(host[j]["t"] - t):
            j += 1
        if abs(host[j]["t"] - t) <= 15:
            out.append((t, host[j]["RssAnon"] - loaded - store / MIB))
    return out, loaded, host


def ram_rule(run, r, pinned):
    r.limit = f"slope under {LEAK_LIMIT:.1f} MiB/h; store cap + {OVER_STORE_MIB}; {AVAILABLE_MIB} MiB left"
    outside, loaded, host = outside_of(run)
    stop = run.path / "memavailable-stop.txt"
    if stop.exists():
        r.miss(stop.read_text().strip())
    left = [h["available"] for h in run.host if h.get("available") is not None]
    if not host or loaded is None:
        r.unjudged("no RssAnon of the server, or no anon-loaded.txt")
    elif not outside:
        r.unjudged("no rllm:prefix_cache_bytes: what the store holds is not known")
    else:
        state, said, r.numbers = leak(buckets(outside, run.t0), run.hours)
        r.measured = said.split(":")[0]
        {"OK": r.say, "MISSED": r.miss, "NOT JUDGED": r.unjudged}[state]("outside the store " + said)
        top = max(h["RssAnon"] for h in host) - loaded
        cap = (run.last("rllm:prefix_cache_cap_bytes") or 0) / MIB
        points = buckets(outside, run.t0, HOUR)
        r.say("outside the store by hour, MiB: " + " ".join(f"{v:.0f}" for _, v in points))
        r.say(f"RssAnon above loaded ({loaded:.0f} MiB): most {top:.0f} MiB, at most {cap + OVER_STORE_MIB:.0f}")
        r.numbers.update(by_hour=[round(v) for _, v in points], top=round(top))
        if top > cap + OVER_STORE_MIB:
            r.miss(f"RssAnon {top:.0f} MiB above loaded, the limit is {cap + OVER_STORE_MIB:.0f}")
    if left:
        r.say(f"MemAvailable at least {min(left)} MiB")
        if min(left) < AVAILABLE_MIB:
            r.miss(f"MemAvailable fell to {min(left)} MiB")
    kinds = [s["kinds"] for s in run.smaps if s.get("kinds")]
    if kinds:
        r.say(f"smaps, MiB, first -> last of {len(kinds)}: " + ", ".join(
            f"{k} {kinds[0].get(k, 0):.0f} -> {kinds[-1].get(k, 0):.0f}" for k in sorted({*kinds[0], *kinds[-1]})))
    pinned.limit = f"rise at most {PINNED_RISE_MIB} MiB"
    shared = [(h["t"], h["RssShmem"]) for h in host if h.get("RssShmem") is not None]
    if not shared or run.hours < 3:
        pinned.unjudged("needs RssShmem of the server and 3 hours")
        return
    first = median(v for t, v in shared if HOUR <= t - run.t0 < 2 * HOUR)
    last = median(v for t, v in shared if t >= run.t1 - HOUR)
    if first is None or last is None:
        pinned.unjudged("no sample in the second or the last hour")
        return
    pinned.measured = f"{first:.0f} -> {last:.0f} MiB"
    if last - first > PINNED_RISE_MIB:
        pinned.miss(f"the page-locked memory rose {last - first:+.0f} MiB")


def heat_limit(limits):
    if limits.get("max_operating"):
        return limits["max_operating"], "its maximum operating temperature"
    if limits.get("slowdown"):
        return limits["slowdown"] - HOT_UNDER_SLOWDOWN, f"{HOT_UNDER_SLOWDOWN} C under its slowdown at {limits['slowdown']} C"
    return HOT_C, "proposed; nvidia-smi reports no limit"


def heat_rule(run, r, gpu):
    said, limits = [], []
    for role in ("main", "peer"):
        rows = gpu.get(role, [])
        limit, why = heat_limit(run.cards.get("limits", {}).get(role) or {})
        limits.append(f"{role} {limit} C")
        temps = [(t, c) for t, _, c, *_ in rows if c is not None]
        if not temps:
            r.unjudged(f"no temperature of the {role} card")
            continue
        run.covered(r, f"gpu.csv, {role} card", [t for t, _ in temps], GAPS["gpu"])
        top = max(c for _, c in temps)
        worst, began, hot = 0, None, 0
        for (t, c), (after, _) in zip(temps, temps[1:] + [(temps[-1][0], 0)]):
            if c > limit and after - t <= GAPS["gpu"]:
                began = t if began is None else began
                worst = max(worst, after - began)
                hot += after - t
            else:
                began = None
        reasons = [x[5] for x in rows if x[5] is not None]
        thermal = sum(1 for x in reasons if x & THERMAL)
        cap = sum(1 for x in reasons if x & POWER_CAP) / max(1, len(reasons))
        hour = lambda at, i: median(x[i] for x in rows if at <= x[0] < at + HOUR)  # noqa: E731
        end = max(run.t0, run.t1 - HOUR)
        said.append(f"{role} {min(c for _, c in temps):.0f}..{top:.0f} C")
        r.say(f"{role}: limit {limit} C ({why}); median {median(c for _, c in temps):.0f} C, over the limit {hot:.0f} s in all, {worst:.0f} s "
              f"in a row; first -> last hour {hour(run.t0, 3)} -> {hour(end, 3)} MHz, {hour(run.t0, 4)} -> {hour(end, 4)} W; "
              f"power cap in {cap:.0%} of the samples, thermal slowdown in {thermal}; reported limits "
              f"{ {k: v for k, v in (run.cards.get('limits', {}).get(role) or {}).items() if k != 'text'} or 'none'}")
        r.numbers[role] = dict(top=top, limit=limit, over_s=round(hot), longest_s=round(worst), thermal_samples=thermal,
                               power_cap_share=round(cap, 3))
        if worst >= HOT_S:
            r.miss(f"the {role} card was above {limit} C for {worst:.0f} s in a row (most {top:.0f} C); {ADVICE}")
        if thermal >= HOT_SAMPLES:
            r.miss(f"the {role} card slowed down for its temperature in {thermal} samples; {ADVICE}")
    r.measured, r.limit = ", ".join(said), f"{', '.join(limits)} for {HOT_S} s; no thermal slowdown"


TITLES = ("Load", "Failed requests", "Same bits", "Speed, last hour", "Second card, prefixes", "Server process",
          "Kernel log", "VRAM", "RAM outside the store", "Page-locked RAM", "Temperature")
WORDS = {0: "OK", 1: "MISSED", 3: "NOT ENOUGH LOAD: run again", 4: "NOT JUDGED: no conclusion"}


def judge(path):
    """(rules, exit code, words, run)"""
    run = Run(path)
    rules = [Rule(n, t) for n, t in enumerate(TITLES, 1)]
    gpu = run.gpu()
    load_rule(run, rules[0])
    request_rule(run, rules[1])
    bits_rule(run, rules[2])
    speed_rule(run, rules[3])
    front_rule(run, rules[4])
    server_rule(run, rules[5])
    kernel_rule(run, rules[6])
    vram_rule(run, rules[7], gpu)
    ram_rule(run, rules[8], rules[9])
    heat_rule(run, rules[10], gpu)
    states = [rule.end().state for rule in rules]
    code = 1 if "MISSED" in states else 3 if "NOT ENOUGH LOAD" in states else 4 if "NOT JUDGED" in states else 0
    words = WORDS[code]
    if code != 1:
        if run.state["dry"]:
            code, words = 5, "NOT EVIDENCE: a dry run"
        elif run.ended != "done":
            open_ = [rule.title for rule in rules if rule.state != "OK"]
            code = 6
            words = (f"PARTIAL: {run.hours:.2f} h of {run.planned:g} h ({run.ended or 'still running, or its process is dead'}), "
                     "nothing missed" + (f"; not judged: {', '.join(open_)}" if open_ else ""))
        elif run.planned < LEAST_HOURS:
            code, words = 5, f"NOT EVIDENCE: planned {run.planned:g} h, at least {LEAST_HOURS} are needed" + ("" if code == 0 else f" ({words})")
    elif run.ended != "done":
        words = f"MISSED, after {run.hours:.2f} h of {run.planned:g} h ({run.ended or 'no end written'})"
    return rules, code, words, run


def report(path, out=None):
    rules, code, words, run = judge(path)
    print(f"LONG SOAK {path}: session {run.state['session']}, {run.hours:.2f} h of {run.planned:g} h, "
          f"pictures {'on' if run.state.get('images') else 'off: not part of this run'}")
    print("| # | What | Measured | Limit | Verdict |\n| ---: | --- | --- | --- | --- |")
    for rule in rules:
        print(rule.row())
    for rule in rules:
        for line in rule.lines:
            print(f"INFO {rule.n} {line}")
        for line in rule.why:
            print(f"{rule.state} {rule.n} {rule.title}: {line}")
    print(f"LONG SOAK VERDICT {words}")
    ran = run.path / "ran.json"
    result = dict(session=run.state["session"], verdict=words, code=code, hours=round(run.hours, 3), planned_hours=run.planned,
                  ended=run.ended, judged_at=time.time(), segments=run.segments, server=run.state.get("server"),
                  ran=json.loads(ran.read_text(encoding="utf-8")) if ran.exists() else None,
                  rules=[dict(n=rule.n, title=rule.title, state=rule.state, measured=rule.measured, limit=rule.limit,
                              why=rule.why, info=rule.lines, numbers=rule.numbers) for rule in rules])
    (Path(out) if out else run.path / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(prog="long_soak_report.py")
    parser.add_argument("dir", type=Path)
    parser.add_argument("--json", type=Path)
    a = parser.parse_args(argv)
    try:
        return report(a.dir, a.json)
    except (OSError, ValueError, KeyError) as e:
        print(f"LONG SOAK NO DATA: {type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
