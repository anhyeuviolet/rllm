"""rllm against vLLM as it serves: MTP on,
prefixes reused, both over HTTP, in one session, with the same token IDs, seeds, sampling and
streaming. versus.sh starts the servers in turn (rllm vllm vllm rllm) and calls this file.

python versus.py prompts DIR [--src DIR] [--sample FILE]     # in the reference image: DIR/cases.json
python versus.py http CASES.json --engine NAME --pass N --ran RAN.json [--url URL] [--answers DIR]
                 [--only NAME,...] [--wait S]
python versus.py report LOG... [--json FILE]

The cases of one pass of one engine, each row a line VS:

  code explain story            the three short prompts of R6, 5 seeds, until they end
  long long_220k long_255k      reading 88K, 220K, 255K and 500 tokens drawn, 5 seeds
  short x1..x4, 86K x1..x4      sessions at once (batch_speed.py), 1,000 tokens each, 2 rounds
  edit/tool/review 16K, 64K     one coding-agent request with thinking and tools, 3 seeds
  agent16K, agent64K x1 x2 x4   coding agents at once, 1,000 tokens each, 2 rounds. Every round has seeds of its own and
                                begins with the next of the four requests (logs of before 2026-12-29: the second
                                round had the requests and seeds of the first)
  talk                          3 conversations of 8 turns that add tool results of 1K to 12K tokens:
                                the time to the first token and the speed of every turn, with what
                                the server says it had cached. Both engines get the same turns: the
                                history holds written calls, not the answers of the engine
  waiting                       a prompt of 220K is read; one of 86K comes 1 s after it and one of 3K 0.3 s
                                later, 200 tokens each, 2 rounds: when each has its first token

A long prompt must be read, not found: every send of one swaps another pair of tokens in its first block
(speed.cold), the same pair for both engines. vLLM keeps blocks of 16 tokens and finds the few before the
pair; at most COLD_SHARE of the prompt may be cached, and reading counts the others only.

Tokens are those of the usage of the server, never the events of a stream: with MTP an event holds
several. So the speed of a request is (completion_tokens - 1) / (last event - first event); the first
event is taken for one token in both engines alike, which is at most 3 tokens of 500 or more. The speed
of sessions at once is that of the slowest session over its own whole answer, stalls while others
read included: rllm gives no token IDs, so tokens inside a common interval cannot be counted. Tokens
a round come from the drafting counters of /metrics around each row, where the server has them.

`report` judges each measure of each case. The ratio printed is that of the medians over all passes, above 1
when rllm is better (for times too).
    drift     for each engine, the median of one pass against the other, as a share of its median
    seeds     2 x the standard error of both medians together (1.25 sd / sqrt n), as a share
    spread    the largest of both drifts, of seeds, and of LEAST_SPREAD
    win       the worst pass of rllm beats the best pass of vLLM by more than the spread
    loss      the best pass of rllm is behind the worst pass of vLLM by more than the spread
    not decided   anything between, a win smaller than the spread included, or one pass only
ALL-CASES (every case of R6, the single requests of speed.py, and 1 to 4 sessions) and MAIN-CASES (code, explain, long, 1 to 4
sessions) are OK
when all their measures are wins, MISSED with one loss, NOT DECIDED otherwise. The agents and the talk are
in neither; they get a line of their own, AGENTS, which does not change the exit code. A third engine is printed against rllm, not judged.
Below the judged tables comes what is INFORMATION and judged by nothing: for sessions at once the seconds from the
send of each to the end of its 1,000 tokens (the earliest, the mean, the latest), which unlike the slowest session does not
punish an early first token; and the case `waiting`.
Rows drawn at temperature 0 (RLLM_GREEDY) get no verdict, NOT JUDGED, and a set of both kinds is wrong data.
Exit code: 0 both OK, 1 a loss or wrong data, 2 unreadable, 4 not decided or not judged, 5 a dry run.
"""
import argparse
import hashlib
import http.client
import json
import math
import os
import random
import statistics
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import soak  # noqa: E402
import spec_counts  # noqa: E402
import speed  # noqa: E402

COLD_SHARE = .02
LEAST_SPREAD = .01
SEEDS, ROUNDS, TALKS = 5, 2, 3
# Answers of each request of a coding agent. rllm gives the same answers in both of its passes (one session, the same seeds
# and prompts), so 3 are three texts and no more: too few for a difference of 10%.
AGENT_SEEDS = int(os.environ.get("RLLM_AGENT_SEEDS") or 3)
# Of coding agents at once: the rounds of a pass, and how many sessions, of at most as many as there are requests.
AGENT_ROUNDS = int(os.environ.get("RLLM_AGENT_ROUNDS") or ROUNDS)
AGENT_SESSIONS = [int(k) for k in (os.environ.get("RLLM_AGENT_SESSIONS") or "1,2,4").split(",")]
# With fewer rounds than these an interval over the rounds says nothing.
LEAST_ROUNDS = 8
SESSION_TOKENS, AGENT_TOKENS, TURN_TOKENS = 1000, 1500, 256
# Of the case `waiting`: tokens of the short prompt and of each answer, seconds from one send to the next.
SHORT_PROMPT, WAITING_TOKENS, WAITING_AFTER = 3000, 200, (0, 1., .3)
TURN_RESULTS = (3000, 1000, 6000, 2000, 12_000, 1500, 4000, 8000)
# The defaults of the service. RLLM_GREEDY=1: temperature 0, where the rule of rllm for a draft (the token that it draws itself)
# and that of vLLM (rejection sampling) take the same drafts.
GREEDY = bool(os.environ.get("RLLM_GREEDY"))
SAMPLING = dict(temperature=0) if GREEDY else dict(temperature=1.0, top_k=20, top_p=.95, min_p=.05)

# ======================================================================= the cases

EDIT = "Change evaluate_decision so that duplicate TARGET_ROWS results return Incomplete. Show the edited function in full."
TOOL = "Call run_command now to find where compile_for is used. Then use edit_file to add context to its errors."
REVIEW = "List bugs in the files you read, with file names, line references and a failing example for each."
ASKS = {"edit": EDIT, "tool": TOOL, "review": REVIEW,
        "compile": "Change compile_for to reject negative compute capabilities before compiling. Show the edited function in full."}


def tool(name, description, *args):
    return dict(type="function", function=dict(name=name, description=description, parameters=dict(
        type="object", properties={a: dict(type="string") for a in args}, required=list(args))))


TOOLS = [tool("read_file", "Read a source file.", "path"),
         tool("edit_file", "Replace an exact match in a file.", "path", "old", "new"),
         tool("run_command", "Run a shell command in the repository.", "command")]


def agent_prompts(tok, src, size):
    """{ask: token IDs} of coding sessions with whole source files read before, `size` tokens within 5%. The
    first line differs, so no two share a first block."""
    files = [p for p in sorted((src / "crates").rglob("*.rs"), key=lambda p: p.as_posix()) if p.is_file() and not p.is_symlink()]

    def render(name, history):
        messages = [dict(role="system", content=f"{name}_{size}: You are a Rust coding agent working in the rllm repository."),
                    dict(role="user", content="Read the Rust sources for this task before making changes."), *history,
                    dict(role="user", content=ASKS[name])]
        return list(tok.apply_chat_template(messages, tools=TOOLS, enable_thinking=True, add_generation_prompt=True,
                                            tokenize=True, return_dict=False))
    history = []
    for path in files:
        call = dict(id=f"read_{len(history) // 2}", type="function",
                    function=dict(name="read_file", arguments=dict(path=path.relative_to(src).as_posix())))
        trial = history + [dict(role="assistant", content=None, tool_calls=[call]),
                           dict(role="tool", tool_call_id=call["id"], content=path.read_text(encoding="utf-8"))]
        n = len(render("edit", trial))
        if n <= size * 1.05:
            history = trial
            if n >= size * .95:
                break
    out = {name: render(name, history) for name in ASKS}
    if any(not size * .94 <= len(p) <= size * 1.06 for p in out.values()):
        raise ValueError(f"no whole files fill {size} tokens: {[len(p) for p in out.values()]}")
    return out


def build(speed_cases, batch_cases, agent, agents, dry):
    """The list of cases from those of speed.py and batch_speed.py, the head of soak.py (`agent`) and the agent
    prompts {label: {ask: IDs}}."""
    if any(not 1 <= k <= len(ASKS) for k in AGENT_SESSIONS) or AGENT_ROUNDS < 1:
        raise ValueError(f"RLLM_AGENT_SESSIONS takes 1 to {len(ASKS)}, RLLM_AGENT_ROUNDS at least 1")
    cases = [dict({k: v for k, v in c.items() if k != "dry"}, kind="one", set="r6", seeds=2 if dry else SEEDS,
                  cold=len(c["prompt"]) > speed.BLOCK) for c in speed_cases]
    rounds = 1 if dry else ROUNDS
    for c in batch_cases:
        long = len(c["prompts"][0]) > speed.BLOCK
        cases.append(dict(name="86K" if long else "short", kind="many", set="sessions", prompts=c["prompts"], sessions=[1, 2, 3, 4],
                          rounds=rounds, max_tokens=speed.DRY_TOKENS if dry else SESSION_TOKENS, cold=long))
    for label, prompts in agents.items():
        for ask in (("edit", "tool") if label == "16K" else ("edit", "tool", "review")):
            cases.append(dict(name=f"{ask}_{label}", kind="one", set="agent", prompt=prompts[ask], seeds=2 if dry else AGENT_SEEDS,
                              max_tokens=speed.DRY_TOKENS if dry else AGENT_TOKENS, cold=True))
        cases.append(dict(name=f"agent{label}", kind="many", set="agent", prompts=list(prompts.values()), sessions=AGENT_SESSIONS,
                          rounds=1 if dry else AGENT_ROUNDS, max_tokens=speed.DRY_TOKENS if dry else SESSION_TOKENS, cold=True))
    first = next((c["prompt"] for c in speed_cases if c["name"] == "long_220k"), None)
    long = next((c["prompts"] for c in batch_cases if len(c["prompts"][0]) > speed.BLOCK), None)
    if first and long:
        # The short one is the end of a document with its question: it starts like none of the others.
        cases.append(dict(name="waiting", kind="queue", set="queue", prompts=[first, long[0], long[1][-SHORT_PROMPT:]], after=WAITING_AFTER,
                          rounds=rounds, max_tokens=speed.DRY_TOKENS if dry else WAITING_TOKENS, cold=True))
    turns, body, at = [], list(agent["head"]), 0
    for k, n in enumerate(TURN_RESULTS):
        n = n // 4 if dry else n
        if k:
            body += agent["calls"][k % len(agent["calls"])]
        body += agent["pool"][at:at + n]
        at += n
        turns.append(body + agent["close"] + agent["after"])
    cases.append(dict(name="talk", kind="talk", set="agent", turns=turns, talks=1 if dry else TALKS, max_tokens=TURN_TOKENS, cold=True))
    return dict(dry=dry, cases=cases)


def prompts(out, src, sample, tok=None):
    dry = speed.dry_size()
    tok = tok or speed.tokenizer()
    parts = out / "parts"
    soak.prompts(parts, sample=sample, tok=tok)
    read = lambda name: json.loads((parts / name).read_text())  # noqa: E731
    sizes = {"16K": 4000, "64K": 8000} if dry else {"16K": 16_000, "64K": 64_000}
    agents = {label: agent_prompts(tok, src, n) for label, n in sizes.items()}
    got = build(read("speed.json"), read("batch_speed.json"), read("soak.json")["agent"], agents, dry)
    (out / "cases.json").write_text(json.dumps(got))
    for c in got["cases"]:
        what = [len(p) for p in c.get("turns") or c.get("prompts") or [c["prompt"]]]
        print(f"VERSUS CASE {c['name']}: {what} tokens")


# ======================================================================= one pass


def send(url, prompt, seed, most, ignore_end):
    """One streamed answer: its text, the numbers of its usage, and the times of its events."""
    u = urllib.parse.urlsplit(url)
    body = dict(model=speed.model_name(), prompt=prompt, max_tokens=most, seed=seed, stream=True,
                stream_options=dict(include_usage=True), **SAMPLING)
    if ignore_end:
        body["ignore_eos"] = True
    headers = {"Content-Type": "application/json", **speed.key_headers()}
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=900)
    usage, stamps, text = None, [], []
    try:
        data = json.dumps(body)
        start = time.perf_counter()
        conn.request("POST", "/v1/completions", data, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(500).decode(errors='replace')}")
        for line in iter(response.readline, b""):
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("error"):
                raise RuntimeError(f"stream error: {event['error']}")
            usage = event.get("usage") or usage
            if event.get("choices"):
                stamps.append(time.perf_counter())
                text.append(event["choices"][0].get("text") or "")
    finally:
        conn.close()
    if not usage or not stamps:
        raise RuntimeError("an answer without usage or without a token")
    tokens = usage["completion_tokens"]
    if usage["prompt_tokens"] != len(prompt):
        raise RuntimeError(f"{usage['prompt_tokens']} prompt tokens reported, {len(prompt)} sent")
    if ignore_end and tokens != most:
        raise RuntimeError(f"{tokens} tokens instead of {most}")
    cached, first, last = speed.cached_of(usage), stamps[0] - start, stamps[-1] - start
    gaps = sorted(b - a for a, b in zip(stamps, stamps[1:]))
    return "".join(text), dict(
        prompt=len(prompt), cached=cached, tokens=tokens, events=len(stamps), ttft=first, last=last,
        read=(len(prompt) - cached) / first, decode=(tokens - 1) / (last - first) if tokens > 1 and last > first else None,
        gap_p95=gaps[95 * (len(gaps) - 1) // 100] if gaps else None)


def drafting(url):
    """The drafting counters once the server is idle and they stand still, or None."""
    before = None
    for _ in range(40):
        try:
            with urllib.request.urlopen(url + "/metrics", timeout=10) as r:
                text = r.read().decode()
        except OSError:
            return None
        found = spec_counts.counts((name, value) for (name, _), value in soak.parsed(text).items())
        if found is None or (found == before and soak.idle(text)):
            return found
        before = found
        time.sleep(.25)
    return before


class Pass:
    def __init__(self, cases, url, engine, number, ran, answers=None, digest=None):
        self.cases, self.url, self.engine, self.number, self.ran = cases, url.rstrip("/"), engine, number, ran
        self.answers, self.digest, self.variant = answers, digest, 0

    def cold(self, case, prompts):
        """The prompts of one send, or of one run of sessions, as no earlier one of this server had them."""
        if not case["cold"]:
            return prompts
        self.variant += 1
        return [speed.cold(p, self.variant) for p in prompts]

    def keep(self, name, text):
        if self.answers:
            (self.answers / f"{name}.txt").write_text(text, encoding="utf-8")

    def row(self, case, **values):
        row = {"engine": self.engine, "pass": self.number, "case": case["name"], "kind": case["kind"], "set": case["set"],
               "cold": case["cold"], "cases_sha256": self.digest, "session": os.environ.get("RLLM_SESSION"), "t": time.time(),
               "dry": bool(self.cases["dry"]), "greedy": GREEDY, "ran": self.ran, **values}
        return row

    def one(self, case):
        for seed in range(case["seeds"]):
            text, got = send(self.url, self.cold(case, [case["prompt"]])[0], seed, case["max_tokens"], case.get("ignore_end"))
            self.keep(f"{case['name']}-{seed}", text)
            if "passcode" in case:
                got["passcode_ok"] = case["passcode"] in text[:case["passcode_within"]]
            yield self.row(case, seed=seed, **got)

    def together(self, case, prompts, r, after=None, seeds=0):
        """The answers to prompts that are sent at once, or each so many seconds after the one before, and the
        seconds for all. The seeds count up from `seeds`."""
        k = len(prompts)
        group, out, wrong = self.cold(case, prompts), [None] * k, []

        def ask(s):
            try:
                text, out[s] = send(self.url, group[s], seeds + s, case["max_tokens"], True)
                self.keep(f"{case['name']}-{k}x-{s}-{r}", text)
            except Exception as e:  # noqa: BLE001: said below, with its session
                wrong.append(f"session {s}: {type(e).__name__}: {e}")
        threads = [threading.Thread(target=ask, args=(s,)) for s in range(k)]
        start = time.perf_counter()
        for t, wait in zip(threads, after or [0] * k):
            if wait:
                time.sleep(wait)
            t.start()
        for t in threads:
            t.join()
        if wrong:
            raise RuntimeError(f"{case['name']} x{k}: {'; '.join(wrong)}")
        return out, time.perf_counter() - start

    def queue(self, case):
        """Information only, so a request that fails is said in its row and ends nothing."""
        for r in range(case["rounds"]):
            try:
                out, wall = self.together(case, case["prompts"], r, case["after"])
                found = dict(each=out, wall=wall)
            except RuntimeError as e:
                found = dict(each=[], wall=None, error=str(e))
            yield self.row(case, round=r, after=case["after"], **found)

    def many(self, case):
        for r in range(case["rounds"]):
            for k in case["sessions"]:
                prompts, seeds = case["prompts"], 0
                if case["set"] == "agent":
                    # The session that is read last is nearly always the last one: it must not be the same request each time.
                    at = r % len(prompts)
                    prompts, seeds = prompts[at:] + prompts[:at], r * len(prompts)
                out, wall = self.together(case, prompts[:k], r, seeds=seeds)
                yield self.row(case, sessions=k, round=r, each=out, wall=wall, slowest=min(x["decode"] for x in out),
                               all_first=max(x["ttft"] for x in out), total=sum(x["tokens"] for x in out) / wall)

    def talk(self, case):
        for n in range(case["talks"]):
            turns = []
            for t, prompt in enumerate(self.cold(case, case["turns"])):
                text, got = send(self.url, prompt, t, case["max_tokens"], True)
                self.keep(f"talk-{n}-{t}", text)
                turns.append(got)
            yield self.row(case, talk=n, turns=turns)

    def run(self, only=None):
        first = self.cases["cases"][0]
        for _ in range(2):                       # not measured: the first requests of a server are slower
            send(self.url, first["prompt"], 0, 16, True)
        for case in self.cases["cases"]:
            if only and case["name"] not in only:
                continue
            before = drafting(self.url)
            for row in getattr(self, case["kind"])(case):       # a generator: one row, then the counters
                after = drafting(self.url)
                each = spec_counts.tokens_per_round(before, after)
                before = after
                print("VS", json.dumps(dict(row, tokens_per_round=each), ensure_ascii=False), flush=True)


def wait(url, seconds):
    end = time.monotonic() + seconds
    while True:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        if time.monotonic() > end:
            raise RuntimeError(f"no /health 200 from {url} within {seconds:.0f} s")
        time.sleep(1)


# ======================================================================= the report

OURS, THEIRS = "rllm", "vllm"
UNITS = dict(decode="tok/s drawn", read="tok/s read", ttft="s to the first token", slowest="tok/s, slowest session",
             all_first="s until all have a token", wall="s for all", turns_ttft="s to the first token, turns 2 on",
             turns_decode="tok/s drawn")
LOWER = {"ttft", "all_first", "wall", "turns_ttft"}


def label(row):
    return f"{row['case']} x{row['sessions']}" if row["kind"] == "many" else row["case"]


def measures(row):
    """{measure: value} of a row, the ones that are judged first. None of `waiting`: it is information."""
    if row["kind"] == "queue":
        return {}
    if row["kind"] == "many":
        return dict(slowest=row["slowest"], **(dict(all_first=row["all_first"], wall=row["wall"]) if row["cold"] else {}))
    if row["kind"] == "talk":
        turns = row["turns"]
        # The time of the draws from the numbers of each turn: tokens - 1 over the rate.
        drawn = sum(t["tokens"] - 1 for t in turns)
        return dict(turns_ttft=sum(t["ttft"] for t in turns[1:]), turns_decode=drawn / sum((t["tokens"] - 1) / t["decode"] for t in turns))
    if row["set"] == "agent":
        return dict(decode=row["decode"], ttft=row["ttft"])
    return dict(read=row["read"], decode=row["decode"]) if row["cold"] else dict(decode=row["decode"])


def criteria(row, measure):
    """The criteria that a measure belongs to."""
    if row["set"] == "sessions":
        return ("ALL-CASES", "MAIN-CASES") if measure == "slowest" else ()
    if row["set"] == "r6":
        return ("ALL-CASES", "MAIN-CASES") if row["case"] in ("code", "explain", "long") else ("ALL-CASES",)
    return ("AGENTS",)


def noise(passes):
    """(median, median of each pass, relative standard error of the median, all values) of {pass: [values]}."""
    values = [v for p in passes.values() for v in p]
    mid = statistics.median(values)
    each = [statistics.median(p) for p in passes.values()]
    error = 1.25 * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else math.inf
    return mid, each, error / mid, values


def judge(ours, theirs, lower):
    """One measure: a dict with ratio, spread, verdict."""
    a, each_a, error_a, all_a = noise(ours)
    b, each_b, error_b, all_b = noise(theirs)
    better = lambda x, y: y / x if lower else x / y  # noqa: E731
    ratio = better(a, b)
    ratios = [better(x, y) for x in each_a for y in each_b]
    drift_a, drift_b = (max(each_a) - min(each_a)) / a, (max(each_b) - min(each_b)) / b
    seeds = 2 * math.hypot(error_a, error_b)
    once = min(len(each_a), len(each_b)) < 2
    spread = max(drift_a, drift_b, seeds, LEAST_SPREAD)
    # The pair of passes that is worst for the verdict has to carry it, not only the medians.
    verdict = ("not decided" if once else "win" if min(ratios) - 1 > spread else "loss" if 1 - max(ratios) > spread
               else "not decided")
    return dict(ours=a, theirs=b, ours_range=(min(all_a), max(all_a)), theirs_range=(min(all_b), max(all_b)), ratio=ratio,
                drift=(drift_a, drift_b), seeds=seeds, spread=spread, verdict=verdict, once=once)


def load(paths):
    rows = []
    for path in paths:
        got = [json.loads(x[3:]) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.startswith("VS ")]
        if not got:
            raise ValueError(f"no rows in {path}")
        rows += got
    return rows


def wrong_data(rows):
    """What makes the logs no comparison at all. The faults of `waiting` are said beside it."""
    rows = [r for r in rows if r["kind"] != "queue"] or rows
    wrong = []
    if len({bool(r.get("greedy")) for r in rows}) > 1:
        wrong.append("some rows are drawn at temperature 0 and some are not")
    for key, what in (("cases_sha256", "cases"), ("session", "sessions"), ("dry", "sizes")):
        if len({r[key] for r in rows}) > 1:
            wrong.append(f"the logs hold different {what}")
    if any(not r["session"] for r in rows):
        wrong.append("rows without a session")
    engines = {r["engine"] for r in rows}
    if not {OURS, THEIRS} <= engines:
        wrong.append(f"needs {OURS} and {THEIRS}, has {sorted(engines)}")
    for e in sorted(engines):
        if len({json.dumps(r["ran"], sort_keys=True) for r in rows if r["engine"] == e}) > 1:
            wrong.append(f"{e} did not run the same in all its passes")
    rows = [r for r in rows if r["kind"] != "queue"]
    count = {}
    for r in rows:
        count.setdefault((label(r), (r["engine"], r["pass"])), []).append(r)
    names = {name for name, _ in count}
    passes = {p for _, p in count}
    for name in sorted(names):
        sizes = {p: len(count.get((name, p), [])) for p in passes}
        if len(set(sizes.values())) > 1:
            wrong.append(f"{name}: not as many rows in every pass: { {f'{e}-{n}': v for (e, n), v in sorted(sizes.items())} }")
    for r in rows:
        parts = r.get("each") or r.get("turns") or [r]
        if r["cold"]:
            for x in parts[:1] if r["kind"] == "talk" else parts:
                if x["cached"] > max(64, COLD_SHARE * x["prompt"]):
                    wrong.append(f"{r['engine']} pass {r['pass']} {label(r)}: {x['cached']} of {x['prompt']} tokens cached, not a cold prompt")
        if any(x["decode"] is None for x in parts):
            wrong.append(f"{r['engine']} pass {r['pass']} {label(r)}: an answer without a speed")
        if r.get("passcode_ok") is False and r["engine"] == OURS:
            wrong.append(f"{r['engine']} pass {r['pass']} {label(r)} seed {r['seed']}: wrong passcode")
    return wrong


def table(rows, other):
    """[(row, measure, judged)] of rllm against `other`, in the order of the cases."""
    groups = {}
    for r in rows:
        if r["engine"] in (OURS, other):
            for m, v in measures(r).items():
                g = groups.setdefault((label(r), m), dict(row=r))
                g.setdefault(r["engine"], {}).setdefault(r["pass"], []).append(v)
    return [(g["row"], m, judge(g[OURS], g[other], m in LOWER)) for (_, m), g in groups.items() if OURS in g and other in g]


def rounds_of(rows, engine, name):
    found = [r["tokens_per_round"] for r in rows if r["engine"] == engine and label(r) == name and r.get("tokens_per_round")]
    return f"{statistics.fmean(found):.2f}" if found else "-"


def number(x):
    return f"{x:.0f}" if abs(x) >= 1000 else f"{x:.1f}" if abs(x) >= 20 else f"{x:.2f}"


def show(rows, judged, other):
    print(f"| Case | Measure | rllm (least..most) | {other} (least..most) | Ratio | Spread | Tokens a round | Verdict |\n"
          "| --- | --- | --- | --- | ---: | ---: | --- | --- |")
    for row, m, j in judged:
        name = label(row)
        print(f"| {name} | {UNITS[m]} | {number(j['ours'])} ({number(j['ours_range'][0])}..{number(j['ours_range'][1])}) | "
              f"{number(j['theirs'])} ({number(j['theirs_range'][0])}..{number(j['theirs_range'][1])}) | {j['ratio']:.3f} | "
              f"{j['spread']:.1%} | {rounds_of(rows, OURS, name)} / {rounds_of(rows, other, name)} | {j['verdict']}{', one pass' if j['once'] else ''} |")


def show_turns(rows, engines):
    talks = [r for r in rows if r["kind"] == "talk"]
    if not talks:
        return
    print("\n| Turn | Prompt | " + " | ".join(f"{e}: cached, s to first token, tok/s" for e in engines) + " |\n"
          "| ---: | ---: |" + " --- |" * len(engines))
    for t in range(len(talks[0]["turns"])):
        cells = []
        for e in engines:
            got = [r["turns"][t] for r in talks if r["engine"] == e]
            mid = lambda k: statistics.median(x[k] for x in got)  # noqa: E731
            cells.append(f"{mid('cached'):.0f}, {mid('ttft'):.3f}, {mid('decode'):.1f}")
        print(f"| {t + 1} | {talks[0]['turns'][t]['prompt']} | " + " | ".join(cells) + " |")


def show_whole_answers(rows, engines):
    """Information: of sessions at once, when each has all its tokens, from its own send. A token that comes early
    costs nothing here, as it does in the speed of the slowest session."""
    ends = {}
    for r in rows:
        if r["kind"] == "many" and all("last" in x for x in r["each"]):
            last = [x["last"] for x in r["each"]]
            ends.setdefault((label(r), r["each"][0]["tokens"]), {}).setdefault(r["engine"], []).append((min(last), statistics.fmean(last), max(last)))
    if not ends:
        return
    print("\nINFORMATION, not judged: seconds from the send of a session until it has its whole answer; the earliest, the mean and the latest\n"
          "of the sessions of a run, medians over the runs. The ratio is that of the means, above 1 when rllm is better.\n"
          "| Case | Tokens | " + " | ".join(engines) + " | " + " | ".join(f"{e} / rllm" for e in engines[1:]) + " |\n"
          "| --- | ---: |" + " --- |" * len(engines) + " ---: |" * len(engines[1:]))
    for (name, tokens), by in ends.items():
        mid = {e: [statistics.median(v) for v in zip(*got)] for e, got in by.items()}
        cells = [" / ".join(number(v) for v in mid[e]) if e in mid else "-" for e in engines]
        ratios = [f"{mid[e][1] / mid[OURS][1]:.3f}" if e in mid and OURS in mid else "-" for e in engines[1:]]
        print(f"| {name} | {tokens} | " + " | ".join(cells + ratios) + " |")


def after_reading(rows):
    """{(case, engine): {(round, session): tok/s of the session whose first token came last}}. No prompt of the case is
    read any more while it generates. The order of reading still has a small part in it: who was read first tends to end first, and
    leaves the last one fewer sessions beside it. The passes of a round are one mean: rllm gives the same answers in all of them."""
    found = {}
    for r in rows:
        if r["kind"] == "many" and len(r["each"]) > 1 and all("last" in x for x in r["each"]):
            late = max(range(len(r["each"])), key=lambda s: r["each"][s]["ttft"])
            found.setdefault((label(r), r["engine"]), {}).setdefault((r["round"], late), []).append(r["each"][late]["decode"])
    return {key: {n: statistics.geometric_mean(v) for n, v in rounds.items()} for key, rounds in found.items()}


def paired(ours, theirs):
    """(ratio, least, most, rounds) of two {(round, session): tok/s}: the geometric mean over the rounds in which the same
    session, so the same request, was the last of both, and its interval of 95% by drawing those rounds again. None, None
    with too few of them."""
    by = {}
    for n in sorted(set(ours) & set(theirs)):
        by.setdefault(n[0], []).append(math.log(ours[n] / theirs[n]))
    logs = [statistics.fmean(v) for v in by.values()]
    if not logs:
        return None, None, None, 0
    ratio = math.exp(statistics.fmean(logs))
    if len(logs) < LEAST_ROUNDS:
        return ratio, None, None, len(logs)
    rng = random.Random(1)
    means = sorted(statistics.fmean(rng.choices(logs, k=len(logs))) for _ in range(4000))
    return ratio, math.exp(means[99]), math.exp(means[3900]), len(logs)


def show_after_reading(rows, engines):
    """Information: the generating alone, of the cases with several sessions."""
    found = after_reading(rows)
    names = list(dict.fromkeys(name for name, _ in found))
    if not names:
        return
    print("\nINFORMATION, not judged: tok/s of the session whose first token came last, when no prompt of the case is read any more;\n"
          "medians over the rounds. The ratio is rllm / the other over the rounds in which the same request was the last of both, with\n"
          "its interval of 95% over those rounds.\n"
          "| Case | Rounds | " + " | ".join(engines) + " | " + " | ".join(f"rllm / {e}" for e in engines[1:]) + " |\n"
          "| --- | ---: |" + " ---: |" * len(engines) + " --- |" * len(engines[1:]))
    for name in names:
        by = {e: found.get((name, e), {}) for e in engines}
        cells = [f"{statistics.median(by[e].values()):.1f}" if by[e] else "-" for e in engines]
        for e in engines[1:]:
            ratio, least, most, n = paired(by[OURS], by[e])
            cells.append("-" if ratio is None else f"{ratio:.3f} ({'too few' if least is None else f'{least:.3f} to {most:.3f}'}, {n} rounds)")
        print(f"| {name} | {len({r for r, _ in by[OURS]})} | " + " | ".join(cells) + " |")


def show_waiting(rows, engines):
    """Information: the case `waiting`. A median over the runs, then the least and the most."""
    runs = [r for r in rows if r["kind"] == "queue"]
    if not runs:
        return
    whole = [r for r in runs if r["each"]]
    for r in runs:
        if r.get("error"):
            print(f"\nWAITING FAILED, not counted: {r['engine']} pass {r['pass']} round {r['round']}: {r['error']}")
        for i, x in enumerate(r["each"]):
            if x["cached"] > max(64, COLD_SHARE * x["prompt"]):
                print(f"\nWAITING NOT COLD: {r['engine']} pass {r['pass']} round {r.get('round')}: {x['cached']} of {x['prompt']} tokens of prompt {i} cached")
    if not whole:
        return
    sizes = [x["prompt"] for x in whole[0]["each"]]
    print("\nINFORMATION, not judged: seconds from the send of each prompt to its first token; the first is being read when the others come\n"
          "| Engine | " + " | ".join(f"{n} tokens" for n in sizes) + " | s for all | Did both wait |\n| --- |" + " ---: |" * (len(sizes) + 1) + " --- |")
    for e in engines:
        got = [r for r in whole if r["engine"] == e]
        if not got:
            continue
        columns = [[r["each"][i]["ttft"] for r in got] for i in range(len(sizes))] + [[r["wall"] for r in got]]
        waited = all(r["each"][0]["ttft"] > sum(r["after"]) for r in got)
        print(f"| {e} | " + " | ".join(f"{statistics.median(c):.2f} ({min(c):.2f}..{max(c):.2f})" for c in columns) + f" | {'yes' if waited else 'NO'} |")


def report(paths, out=None):
    rows = load(paths)
    engines = [OURS, THEIRS, *sorted({r["engine"] for r in rows} - {OURS, THEIRS})]
    order = []
    for r in sorted(rows, key=lambda r: r["t"]):
        if (r["engine"], r["pass"]) not in order:
            order.append((r["engine"], r["pass"]))
    print(f"VERSUS session {rows[0]['session']}, order {' '.join(e for e, _ in order)}")
    for e in engines:
        ran = next((r["ran"] for r in rows if r["engine"] == e), None)
        print(f"VERSUS RAN {e}: {json.dumps(ran, ensure_ascii=False)}")
    wrong = wrong_data(rows)
    greedy = any(r.get("greedy") for r in rows if r["kind"] != "queue")
    verdicts, tables = {}, {}
    if OURS in {r["engine"] for r in rows}:
        for other in engines[1:]:
            judged = tables[other] = table(rows, other)
            if not judged:
                continue
            print(f"\nrllm against {other}" + ("" if other == THEIRS else " (information, not judged)"))
            show(rows, judged, other)
        show_turns(rows, engines)
        show_whole_answers(rows, engines)
        show_after_reading(rows, engines)
        show_waiting(rows, engines)
    print()
    for name, title in (("ALL-CASES", "faster than vLLM with MTP in every case of R6 and with 1 to 4 sessions"),
                        ("MAIN-CASES", "faster in code, explain, long and with 1 to 4 sessions"),
                        ("AGENTS", "coding agents and the talk (in neither of the two)")):
        mine = [(label(r), m, j) for r, m, j in tables.get(THEIRS, []) if name in criteria(r, m)]
        by = {v: [f"{c} {m} {j['ratio']:.3f}" for c, m, j in mine if j["verdict"] == v] for v in ("win", "loss", "not decided")}
        # code, explain, story: 1 each; long ones: 2 each; sessions: 8.
        need = {"ALL-CASES": 3 + 6 + 8, "MAIN-CASES": 2 + 2 + 8, "AGENTS": 1}[name]
        state = "NOT JUDGED" if greedy else "MISSED" if by["loss"] else "NOT DECIDED" if wrong or by["not decided"] or len(mine) < need else "OK"
        verdicts[name] = state
        print(f"VERDICT {name} {state}{' (temperature 0)' if greedy else ''}: {title}; {len(by['win'])} wins, {len(by['loss'])} losses, {len(by['not decided'])} not decided"
              + (f", {len(mine)} of {need} measures" if len(mine) < need else "")
              + (f"; losses: {', '.join(by['loss'])}" if by["loss"] else "")
              + (f"; not decided: {', '.join(by['not decided'])}" if by["not decided"] else ""))
    for w in wrong[:20]:
        print(f"VERSUS DATA WRONG: {w}")
    judged = (verdicts["ALL-CASES"], verdicts["MAIN-CASES"])
    code = 1 if wrong or "MISSED" in judged else 4 if judged != ("OK", "OK") else 0
    dry = any(r["dry"] for r in rows)
    if dry:
        print("DRY RUN: not evidence")
        code = 1 if wrong else 5
    if out:
        Path(out).write_text(json.dumps(dict(
            session=rows[0]["session"], order=order, verdicts=verdicts, wrong=wrong, dry=dry,
            ran={e: next((r["ran"] for r in rows if r["engine"] == e), None) for e in engines},
            measures=[dict(against=o, case=label(r), measure=m, criteria=criteria(r, m), **j) for o, js in tables.items() for r, m, j in js]),
            ensure_ascii=False, indent=1), encoding="utf-8")
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(prog="versus.py")
    modes = parser.add_subparsers(dest="mode", required=True)
    p = modes.add_parser("prompts")
    p.add_argument("dir", type=Path)
    p.add_argument("--src", type=Path, default=Path("/src"))
    p.add_argument("--sample", type=Path)
    h = modes.add_parser("http")
    h.add_argument("cases", type=Path)
    h.add_argument("--engine", required=True)
    h.add_argument("--pass", dest="number", type=int, required=True)
    h.add_argument("--ran", type=Path, required=True, help="JSON: image, flags, binary of the server; it goes into every row")
    h.add_argument("--url", default="http://127.0.0.1:8082")
    h.add_argument("--answers", type=Path)
    h.add_argument("--only")
    h.add_argument("--wait", type=float, default=0)
    r = modes.add_parser("report")
    r.add_argument("logs", type=Path, nargs="+")
    r.add_argument("--json", type=Path)
    a = parser.parse_args(argv)
    if a.mode == "prompts":
        a.dir.mkdir(parents=True, exist_ok=True)
        prompts(a.dir, a.src, a.sample)
        return 0
    if a.mode == "http":
        raw = a.cases.read_bytes()
        # A key or a name that cannot be sent ends the pass here: a thread of `together` would end without a word.
        speed.key_headers()
        speed.model_name()
        if a.wait:
            began = time.monotonic()
            wait(a.url, a.wait)
            print(f"VERSUS READY {a.engine} pass {a.number} after {time.monotonic() - began:.0f} s", flush=True)
        ran = json.loads(a.ran.read_text())
        Pass(json.loads(raw), a.url, a.engine, a.number, ran, a.answers, hashlib.sha256(raw).hexdigest()).run(
            set(a.only.split(",")) if a.only else None)
        return 0
    try:
        return report(a.logs, a.json)
    except (OSError, ValueError, KeyError) as e:
        print(f"VERSUS NO DATA: {type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
