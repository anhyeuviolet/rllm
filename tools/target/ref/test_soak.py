"""Every rule of the soak fails on its own fault, and only that rule;
a clean run passes. The result directory is built here. The stream tests use a local server. The same for the API forms
(rule 12, `soak.py run --api-forms`), against the stand-in of stub_apiforms.py.

python -B test_soak.py

The numbers of the faults are written here, next to their thresholds, and not read from
soak.py: a threshold loosened in soak.py makes its test fail.
"""
import argparse
import contextlib
import copy
import datetime
import functools
import http.server
import io
import json
import math
import os
import random
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import apiforms
import front_metrics
import soak
import speed
import stub_apiforms

T0 = 1_800_000_000.0
LENGTH = 7200
MIB = 2 ** 20
CAP = 16 * 1024 * MIB
BLOCK_BYTES = 22_454_272
LOADED = 2000
MAIN, PEER = "GPU-main", "GPU-peer"
WATCH_PROMPT = 87_893
REASONS = ("short", "restored_short", "refused", "dead", "off", "cancelled", "reviving", "between")
STATES = ("live", "off", "absent", "busy", "too_small", "failed", "dead", "hung", "reviving")


def metrics_text(c, state="live"):
    """/metrics as the server writes it, from a dict of values."""
    labels = 'engine="0",model_name="qwen4-35b-a3b"'
    out = [f'rllm:front_state{{{labels},state="{s}"}} {int(s == state)}' for s in STATES]
    for name in ("front_prompts_total", "front_tokens_total", "front_fell_back_total", "front_seeded_tokens_total",
                 "front_deaths_total", "front_hangs_total", "requests_failed_total", "requests_cancelled_total",
                 "prefix_cache_bytes",
                 "prefix_cache_cap_bytes", "prefix_cache_blocks", "prefix_cache_snapshots"):
        if c.get(name, 0) is not None:
            out.append(f"rllm:{name}{{{labels}}} {c.get(name, 0):.0f}")
    for name in ("num_requests_running", "num_requests_waiting"):
        out.append(f"vllm:{name}{{{labels}}} {c.get(name, 0):.0f}")
    for why in REASONS:
        out.append(f'rllm:front_passed_by_total{{{labels},why="{why}"}} {c.get("passed_" + why, 0):.0f}')
        out.append(f'rllm:front_passed_by_tokens_total{{{labels},why="{why}"}} {c.get("tokens_" + why, 0):.0f}')
    for name in ("prompts_read_between_total", "prompt_held_up_seconds_max", "between_answer_rounds_total",
                 "between_answer_tokens"):
        # A server from before the order of reading has none, one from before the answers that go ahead not the last two.
        if name in c:
            out.append(f"rllm:{name}{{{labels}}} {c[name]:g}")
    if "images" in c:
        # A server with an image encoder (test_soak_pictures.py).
        for name, key in (("image_encoder_up", "up"), ("image_encoder_loads_total", "loads"), ("images_encoded_total", "encoded"),
                          ("image_cache_hits_total", "hits")):
            out.append(f"rllm:{name}{{{labels}}} {c['images'][key]}")
        out.append(f'rllm:image_failures_total{{{labels},kind="encoder"}} {c["images"]["failures"]}')
    for name, value in c.get("forms", {}).items():
        # There from the first such request on (Formed, below).
        if value:
            out.append(f"rllm:{name}_requests_total{{{labels}}} {value}")
    return "\n".join(out) + "\n"


# The host of the soak has a zone of its own; the grader may run anywhere.
OFFSET = "+0700"


@functools.lru_cache(maxsize=None)
def smi(t, offset=OFFSET):
    """A timestamp of nvidia-smi for the time t: the local time of a host with that UTC offset."""
    zone = datetime.datetime.strptime(offset, "%z").tzinfo
    return datetime.datetime.fromtimestamp(t, zone).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]


def store_bytes(t, low=.90):
    """The store fills up to 97% in 50 minutes, then drops to `low` of its cap and fills again by
    turns: from .90, 54 blocks, 1,156 MiB, above the 1,024 of store_memory.SHIFT_MIB."""
    x = t - T0
    if x < 3000:
        return int(CAP * .97 * x / 3000)
    k = int((x - 3000) // 10)
    return int(CAP * (low + (.97 - low) * (k % 6) / 5))


def r6_rows(read=18000.0, decode=150.0, mtp=None, **by_case):
    """The rows of one R6. `mtp="off"`: the pass without drafts, every row says so. `by_case`: {case: decode}
    for the cases whose decode is not `decode`."""
    rows = []
    for name in (*speed.SHORT, *speed.LONG):
        for seed in range(5):
            prompt = speed.LONG.get(name, (0, 40))[1]
            row = dict(engine="rllm", name=name, seed=seed, prompt=prompt, tokens=speed.LONG_TOKENS
                       if name in speed.LONG else 900, ttft=prompt / read, read=read,
                       decode=by_case.get(name, decode), passcode_ok=True if name in speed.LONG else None)
            if mtp:
                row["mtp"] = mtp
            rows.append("R6 " + json.dumps(row))
    return "\n".join(rows) + "\n"


class Soak:
    """A clean run of two hours, every file of a result directory."""

    def __init__(self, low=.90):
        self.requests, self.stamps, self.watch = [], {}, []
        self.low = low
        self.windows = [(T0 + 600 * k, T0 + 600 * k + 15) for k in range(1, 12)]
        self.n = 0
        load = (T0 + 60, T0 + LENGTH - 60)
        self.info = dict(kind="run", session="soak-test", planned_seconds=load[1] - load[0],
                         expect="live", scale=1, seed=0, url="x",
                         watch_every=600, dry=False, t_start=T0, t_load_start=load[0], t_load_end=load[1],
                         t_end=T0 + LENGTH, ended="done")
        for m in range(1, LENGTH // 60 - 1):
            at = T0 + 60 * m
            self.add("long", "long", at, prompt=88_000, read=5, events=64, spacing=.005)
            # Enough requests to account for the 2,000 prompts and the passes of rule 4.
            for i in range(16):
                self.add("long", "long", at + 22 + i / 2, prompt=88_000, read=.25, events=2)
            self.add("short", "code", at + 2, prompt=40, read=.05, events=256, spacing=.005)
            self.add("short", "story", at + 32, prompt=40, read=.05, events=256, spacing=.005)
            for k, s in ((0, 10), (1, 40)):
                self.add("agent", "turn", at + s, prompt=20_480 + 8192, cached=20_480, read=.5, events=64,
                         spacing=.005, conversation=m, turn=k)
            self.add("cancel", "read2", at + 20, prompt=88_000, cut=.3, cancel="read2", events=0)
            if m % 2 == 0:
                for s in range(4):
                    self.add("batch", f"session{s}", at + 45, prompt=86_000, read=2 + .4 * s, events=256,
                             spacing=.006, batch=m, session_of=s)
        for pair, (a, b) in enumerate(self.windows, 1):
            self.add_pair(pair, 1, a, b)
        self.metrics = []
        for k in range(LENGTH // 10 + 1):
            t = T0 + 10 * k
            c = dict(front_prompts_total=2000 * k / (LENGTH // 10), front_tokens_total=1e5 * k, front_fell_back_total=1,
                     front_seeded_tokens_total=5000 * k, passed_off=k, prefix_cache_bytes=store_bytes(t, low),
                     prefix_cache_cap_bytes=CAP, prefix_cache_blocks=store_bytes(t, low) // BLOCK_BYTES)
            c["front_prompts_total"] = round(c["front_prompts_total"])
            # The server cancels every cut of the run once it hears it.
            c["requests_cancelled_total"] = sum(1 for r in self.requests if r["cancelled"] and r["t_end"] <= t)
            self.metrics.append(dict(t=t, values=c, state="live", health=200, body='{"front":"live"}'))
        self.host = []
        for k in range(LENGTH + 1):
            t = T0 + k
            self.host.append([t, "4242", LOADED + store_bytes(t, low) / MIB + self.outside(t), 30_000])
        self.gpu = {MAIN: [[T0 + k, 45_000, 60] for k in range(LENGTH + 1)],
                    PEER: [[T0 + k, 11_000, 55] for k in range(LENGTH + 1)]}
        self.peer = [[T0 + k / 10, self.peer_at(T0 + k / 10)] for k in range(10 * LENGTH + 1)]
        self.r6 = dict(start=r6_rows(), end=r6_rows())
        # The second pass of each R6, without drafts ({"start": rows, "end": rows}, one end or both): its
        # log, and its 31 requests (the warm-up too) in the sent file of that R6.
        self.r6_nodraft = {}
        self.xid = "readable=1 start=3 end=3"
        self.files = {}
        self.events = []

    def off(self, name):
        """The requests of the second pass of one R6 in its sent file: its rows and the warm-up (31 of 30 rows). A
        pass that failed has fewer rows, and the same warm-up."""
        return len(self.r6_nodraft[name].splitlines()) + 1 if name in self.r6_nodraft else 0

    def outside(self, t):
        return 300 if t - T0 < 3000 else 350

    def peer_at(self, t):
        return 11_000

    def add(self, stream, kind, t, prompt, read=None, events=0, spacing=.005, cached=0, cut=None, cancel=None,
            max_tokens=None, front=None, prefix=None, **extra):
        end = t + (read or 0) + events * spacing + .05
        if cut:
            end = t + cut + .01
        if any(a <= end and t <= b for a, b in self.windows) and stream != "watch":
            return None
        self.n += 1
        stamps = [t + read + i * spacing for i in range(events)] if read is not None and not cut else []
        max_tokens = max_tokens or events or 64
        row = dict(id=self.n, stream=stream, kind=kind, t=t, prompt=prompt, max_tokens=max_tokens, seed=0, front=front,
                   prefix=prefix, status=200, done=not cut, error=None, reported=None if cut else prompt,
                   cached=None if cut else cached, tokens=None if cut else max_tokens, events=len(stamps),
                   ttft=stamps[0] - t if stamps else None, t_first=stamps[0] if stamps else None,
                   t_last=stamps[-1] if stamps else None, t_end=end, cancel=cancel, cancelled=bool(cut),
                   cut_at=t + cut if cut else None, cut_phase="read" if cut else None, answer="a", pieces="p", **extra)
        if stream == "agent":
            # soak.py reads rllm:front_seeded_tokens_total just before and just after every turn.
            row.update(t_before=t - .01, seeded_before=10_000 * self.n, t_after=end + .01,
                       seeded_after=10_000 * self.n + (cached if not cut else 0))
        self.requests.append(row)
        self.stamps[self.n] = stamps
        return row

    def prompts(self, r):
        """How many prompts the server counts for a request."""
        return 1

    def add_pair(self, pair, attempt, a, b, first=None, second=None, d1=None, d2=None):
        quiet = dict(front_prompts_total=100 * pair, front_tokens_total=1e7 * pair, front_fell_back_total=1,
                     passed_off=10 * pair, tokens_off=1e6 * pair)
        after1 = dict(quiet, front_prompts_total=quiet["front_prompts_total"] + 1,
                      front_tokens_total=quiet["front_tokens_total"] + WATCH_PROMPT)
        after1.update(d1 or {})
        after2 = dict(after1, passed_off=after1["passed_off"] + 1, tokens_off=after1["tokens_off"] + WATCH_PROMPT)
        after2.update(d2 or {})
        one = self.add("watch", "first", a + 3, prompt=WATCH_PROMPT, read=4, events=128, spacing=.006, pair=pair,
                       attempt=attempt)
        two = self.add("watch", "second", a + 8, prompt=WATCH_PROMPT, read=4, events=128, spacing=.006, pair=pair,
                       attempt=attempt, front="off", prefix="off")
        text = "".join(f"t{i} " for i in range(128))
        answer = lambda r, x: dict(id=r["id"], status=200, done=True, error=None, cached=0, tokens=128,  # noqa: E731
                                   reported=WATCH_PROMPT, text=x, pieces=[f"t{i} " for i in range(128)])
        row = dict(pair=pair, attempt=attempt, variant=pair, prompt=WATCH_PROMPT, t_shut=a - 2, t_open=a, t_close=b,
                   requests=[one["id"], two["id"]], expect="live",
                   metrics=dict(quiet1=metrics_text(quiet), quiet2=metrics_text(quiet), after1=metrics_text(after1),
                                after2=metrics_text(after2)),
                   first=first or answer(one, text), second=second or answer(two, text))
        self.watch.append(row)
        return row

    def write(self, path):
        (path / "run.json").write_text(json.dumps(self.info))
        dry = {"dry": True} if self.info.get("dry") else {}
        tags = dict(session="soak-test", **dry)
        (path / "soak-test.txt").write_text("SESSION_START 2027-01-15T08:00:00Z\nSESSION_DONE 2027-01-15T10:00:00Z\n")
        (path / "events.jsonl").write_text("".join(json.dumps(dict(tags, **e)) + "\n" for e in self.events))
        with open(path / "requests.jsonl", "w", encoding="utf-8") as f:
            for r in self.requests:
                f.write(json.dumps(dict(tags, **r)) + "\n")
        sent = {r["id"]: r["t"] for r in self.requests}
        with open(path / "stamps.jsonl", "w", encoding="utf-8") as f:
            for i, s in self.stamps.items():
                if i not in sent:
                    continue
                t0 = sent[i]
                f.write(json.dumps(dict(id=i, t=t0, t0=t0, ms=[round((x - t0) * 1e3, 2) for x in s], **tags)) + "\n")
        with open(path / "metrics.jsonl", "w", encoding="utf-8") as f:
            for s in self.metrics:
                values = dict(s["values"])
                if s is self.metrics[-1]:
                    # Both R6 runs, including the two warm-ups.
                    values.setdefault("passed_short", sum(map(self.prompts, self.requests)) + 62 + sum(map(self.off, self.r6_nodraft)) - 2000 - 720)
                f.write(json.dumps(dict(kind="sample", t=s["t"], metrics=metrics_text(values, s["state"]),
                                        health=s.get("health"), health_body=s["body"], **tags)) + "\n")
        with open(path / "watch.jsonl", "w", encoding="utf-8") as f:
            for w in self.watch:
                # The first R6 and every send before the gate closed.
                before = 31 + self.off("start") + sum(self.prompts(r) for r in self.requests if r["t"] < w["t_open"])
                short = before - 110 * w["pair"]
                reads = {k: v.replace('why="short"} 0\n', f'why="short"}} {short}\n', 1)
                         for k, v in w["metrics"].items()}
                f.write(json.dumps(dict(w, t=w["t_close"], metrics=reads, **tags)) + "\n")
        (path / "host.txt").write_text("".join(f"{t:.3f} {pid} {anon:.0f} {avail:.0f}\n" for t, pid, anon, avail in self.host))
        (path / "anon-loaded.txt").write_text(f"{LOADED}\n")
        # As nvidia-smi writes them (soak.sh): its timestamp first, local time of the host, no zone.
        (path / "gpu.csv").write_text("".join(f"{smi(t)}, {uuid}, {mem}, {temp}, 2400, 300.5, 0x0\n"
                                              for uuid, rows in self.gpu.items() for t, mem, temp in rows))
        (path / "peer.txt").write_text("".join(f"{smi(t)}, {mem}\n" for t, mem in self.peer))
        (path / "cards.txt").write_text(f"main={MAIN}\npeer={PEER}\nutc_offset={OFFSET}\n")
        (path / "server.log").write_text("front select: state=live chosen=GPU-peer\nfront budget: the second card is "
                                         "expected to take 11,958 MiB at its peak for the band of layers 0..10\n")
        for name, text in self.r6.items():
            t = T0 if name == "start" else T0 + LENGTH
            rows = [dict(tags, t=t, **json.loads(line[3:])) for line in text.splitlines()]
            for row in rows:
                if dry and row["name"] in speed.LONG_DRY:
                    row.update(prompt=speed.LONG_DRY[row["name"]][1], tokens=speed.DRY_TOKENS)
            (path / f"r6-{name}.log").write_text("".join("R6 " + json.dumps(row) + "\n" for row in rows))
            later = (json.dumps(dict(tags, t=t, tool="r6", mtp="off")) + "\n") * self.off(name)
            (path / f"r6-{name}-sent.jsonl").write_text((json.dumps(dict(tags, t=t, tool="r6")) + "\n") * 31 + later)
            if name in self.r6_nodraft:
                rows = [dict(tags, t=t, **json.loads(line[3:])) for line in self.r6_nodraft[name].splitlines()]
                for row in rows:
                    if dry and row["name"] in speed.LONG_DRY:
                        row.update(prompt=speed.LONG_DRY[row["name"]][1], tokens=speed.DRY_TOKENS)
                (path / f"r6-{name}-nodraft.log").write_text("".join("R6 " + json.dumps(row) + "\n" for row in rows))
        (path / "xid.txt").write_text(self.xid + "\n")
        for name, text in self.files.items():
            (path / name).write_text(text)

    def report(self, r=0.002, gate_code=0, **change):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.write(path)
            a = argparse.Namespace(r=r, host_rule="a", host_limit_mib=17_920, host_flat_mib=128, host_level_mib=512,
                                   host_follow_slope=.5, vllm=[Path("vllm-b.log"), Path("vllm-k.log")], kv="fp8",
                                   front_timeout_ms=1000, peer_budget_mib=None, expect=None,
                                   gate=lambda log, vllm, kv: (gate_code, "MARK long read: rllm 18000 tok/s"))
            for k, v in change.items():
                setattr(a, k, v)
            # The soak of this fixture is two hours long, not six: a run of that length is one in
            # full, unless a test sets soak_seconds to the real length.
            with patch.dict(os.environ, RLLM_SESSION_FILE=str(path / "soak-test.txt"), RLLM_SESSION="soak-test"), \
                    contextlib.redirect_stdout(io.StringIO()) as out, \
                    patch.object(soak, "SOAK_SECONDS", getattr(self, "soak_seconds", self.info["planned_seconds"])):
                rules, code = soak.report(path, a)
            self.out = out.getvalue()
        return {rule.n: rule for rule in rules}, code


class Rules(unittest.TestCase):
    def test_e7_complete_streams(self):
        s = Soak()
        w = s.watch[0]
        for change in (dict(pieces=[""] * 127), dict(done=False), dict(error="stream error")):
            pair = dict(w, first=dict(w["first"], **change), second=dict(w["second"], **change))
            self.assertEqual(soak.pair_evidence(pair)["outcome"], "failed")
        s.requests[0]["done"] = False
        self.only(s, 2)
        self.assertIn("[DONE] False", s.out)

    def test_e7_load_windows(self):
        s = Soak()
        s.info.update(t_load_start=T0 + 1200, t_load_end=T0 + 6000)
        s.peer = [[t, 11_100 if t > s.info["t_load_end"] else mem] for t, mem in s.peer]
        for q in s.requests:
            if q["stream"] == "short" and q["t"] > s.info["t_load_end"]:
                q["t_last"] += 1
        rules, _ = s.report()
        self.assertEqual((rules[5].state, rules[7].state), ("OK", "OK"))
        self.assertIn("peer card peak 11100 MiB", s.out)
        del s.info["t_load_start"]
        rules, _ = s.report()
        self.assertEqual((rules[5].state, rules[7].state), ("NOT JUDGED", "NOT JUDGED"))

    def test_e7_no_status(self):
        s = Soak()
        q = next(q for q in s.requests if q["t"] > s.watch[0]["t_close"])
        q.update(status=None, error="ConnectionResetError")
        s.metrics[-1]["values"]["front_prompts_total"] -= 1
        rules, _ = s.report()
        self.assertEqual((rules[2].state, rules[4].state), ("MISSED", "NOT JUDGED"))
        self.assertNotIn("PIPE COUNT pair 1 try", s.out)
        self.assertIn("PIPE COUNT pair 2 try 1 quiet1: a request got no HTTP status", s.out)
        self.assertIn("PIPE COUNT end: a request got no HTTP status", s.out)

    def only(self, s, n, state="MISSED", code=1, **kw):
        """Rule n ends as `state`, no other rule is missed, and the exit code is `code`."""
        rules, got = s.report(**kw)
        msg = s.out
        self.assertEqual(rules[n].state, state, msg)
        for k, rule in rules.items():
            if k != n:
                self.assertNotIn(rule.state, ("MISSED", "NOT ENOUGH LOAD"), f"rule {k}: {msg}")
        self.assertEqual(got, code, msg)
        return rules

    def clean(self, s, **kw):
        rules, code = s.report(**kw)
        self.assertEqual([rule.state for rule in rules.values()], ["OK"] * 10, s.out)
        self.assertEqual(code, 0, s.out)
        self.assertIn("SOAK VERDICT OK", s.out)
        return rules

    def test_a_clean_run_passes_every_rule_with_its_numbers(self):
        s = Soak()
        rules = self.clean(s)
        for n in range(1, 11):
            self.assertTrue(rules[n].lines, f"rule {n} printed no number")
        self.assertIn("SOAK 4 fell_back 1 and refused 0 of N=2000", s.out)
        self.assertNotIn("DRY RUN", s.out)

    # ---- rule 1
    def test_rule1_batch_runs_and_time_short_of_overlap(self):
        s = Soak()
        for batch, gap in ((2, 1.25), (4, 0)):
            rows = [q for q in s.requests if q.get("batch") == batch]
            rows[-1]["t_first"] = min(q["t_last"] for q in rows) + gap
        for q in s.requests:
            if q.get("batch") == 6:
                q.update(status=503, tokens=None, t_first=None, t_last=None)
        rules, _ = s.report()
        self.assertEqual(rules[1].state, "OK")
        self.assertIn("SOAK 1 batch: 59 runs, 56 counted", s.out)
        self.assertIn("SOAK 1 batch 2: last first token minus first last token 1.250 s", s.out)
        self.assertIn("SOAK 1 batch 4: last first token minus first last token 0.000 s", s.out)
        self.assertIn("SOAK 1 batch 6: gap unavailable", s.out)
        self.assertNotIn("SOAK 1 batch 8:", s.out)

    def test_rule1_too_few_cuts_is_not_enough_load_not_a_miss(self):
        s = Soak()
        cut = [r for r in s.requests if r["cancelled"]]
        self.assertGreaterEqual(len(cut), 101)
        for r in cut[99:]:
            s.requests.remove(r)
        rules = self.only(s, 1, "NOT ENOUGH LOAD", code=3)
        self.assertIn("99 cuts, at least 100", " ".join(rules[1].why))
        self.assertIn("NOT ENOUGH LOAD: run again", s.out)

    def test_rule1_a_hundred_cuts_are_enough(self):
        s = Soak()
        for r in [r for r in s.requests if r["cancelled"]][100:]:
            s.requests.remove(r)
        self.clean(s)

    def test_rule1_counts_only_the_cuts_it_measured(self):
        """A cut counts once the server cancelled it (rllm:requests_cancelled_total), and a cut aimed
        at the seed of the band is a case that a client cannot make: not counted, and said so."""
        s = Soak()
        for m in s.metrics:
            m["values"]["requests_cancelled_total"] = 7
        rules = self.only(s, 1, "NOT ENOUGH LOAD", code=3)
        self.assertIn("0 cuts, at least 100", " ".join(rules[1].why))
        s = Soak()
        cut = [r for r in s.requests if r["cancelled"]]
        for r in cut[99:]:
            r["cancel"] = "seed"
        rules = self.only(s, 1, "NOT ENOUGH LOAD", code=3)
        self.assertIn("99 cuts, at least 100", " ".join(rules[1].why))
        said = " ".join(rules[1].lines)
        self.assertIn("the case cannot be made", said)
        self.assertIn(f"{len(cut) - 99} such cuts are not counted", said)
        self.assertIn("cut aimed at read2, before the first token: 99, 0.30..0.30 s after the send", said)
        self.assertIn("the chunk that the server read at a cut is not measured", said)
        # Without the counter of the server no cut is known to have reached it.
        s = Soak()
        for m in s.metrics:
            m["values"]["requests_cancelled_total"] = None
        rules = self.only(s, 1, "NOT ENOUGH LOAD", code=3)
        self.assertIn("no rllm:requests_cancelled_total in /metrics", " ".join(rules[1].why))

    def test_rule1_too_few_seeded_restores_and_runs_of_four(self):
        s = Soak()
        for r in [r for r in s.requests if r["stream"] == "agent"][99:]:
            r["cached"] = 0
        self.only(s, 1, "NOT ENOUGH LOAD", code=3)
        s = Soak()
        for b in sorted({r["batch"] for r in s.requests if r["stream"] == "batch"})[49:]:
            for r in [r for r in s.requests if r.get("batch") == b]:
                s.requests.remove(r)
        self.only(s, 1, "NOT ENOUGH LOAD", code=3)

    def test_rule1_a_restore_counts_as_seeded_only_when_the_seeded_tokens_grew_around_it(self):
        """rllm:front_seeded_tokens_total grows over the run, but a turn counts only by the growth
        around itself: 99 turns that seeded and the rest that did not are not enough load."""
        s = Soak()
        agent = [r for r in s.requests if r["stream"] == "agent"]
        self.assertGreater(len(agent), 150)
        for r in agent[99:]:
            r["seeded_after"] = r["seeded_before"]
        rules = self.only(s, 1, "NOT ENOUGH LOAD", code=3)
        self.assertIn("99 restores then seeded", " ".join(rules[1].why))
        # Beside a cut aimed at the seed, the growth is not the turn's own; without the reads it is unknown.
        s = Soak()
        agent = [r for r in s.requests if r["stream"] == "agent"]
        for r in agent[99:]:
            r.pop("seeded_after")
        self.only(s, 1, "NOT ENOUGH LOAD", code=3)
        s = Soak()
        agent = [r for r in s.requests if r["stream"] == "agent"]
        for r in agent[99:]:
            s.add("cancel", "seed", r["t"] + .1, prompt=28_672, cut=.05, cancel="seed")
        rules = self.only(s, 1, "NOT ENOUGH LOAD", code=3)
        self.assertIn(f"{len(agent) - 99} beside another request that restores", " ".join(rules[1].lines))

    def test_rule1_a_store_below_95_percent_is_not_enough_load(self):
        s = Soak()
        for m in s.metrics:
            m["values"]["prefix_cache_bytes"] = min(m["values"]["prefix_cache_bytes"], int(CAP * .949))
        self.only(s, 1, "NOT ENOUGH LOAD", code=3)

    def test_rule1_a_load_that_ended_early_is_not_enough_load(self):
        s = Soak()
        s.info["t_load_end"] = s.info["t_load_start"] + .98 * s.info["planned_seconds"]
        self.only(s, 1, "NOT ENOUGH LOAD", code=3)

    # ---- rule 2
    def test_rule2_a_failed_request(self):
        s = Soak()
        agent = next(r for r in s.requests if r["stream"] == "agent")
        agent["status"] = 500
        self.only(s, 2)
        s = Soak()
        agent = next(r for r in s.requests if r["stream"] == "agent")
        agent["tokens"] = agent["max_tokens"] - 1
        self.only(s, 2)
        s = Soak()
        s.metrics[-1]["values"]["requests_failed_total"] = 1
        self.only(s, 2)

    def test_rule2_a_client_that_left_with_every_token_in_hand_is_no_failure(self):
        s = Soak()
        short = next(r for r in s.requests if r["stream"] == "short")
        short.update(done=False, cut_at=short["t_last"])
        self.clean(s)
        # Without the usage, which had not come yet.
        short.update(tokens=None, reported=None)
        self.clean(s)
        # The same without a client that left, or with a token less, or with an error, is one.
        for change in (dict(cut_at=None), dict(tokens=short["max_tokens"] - 1), dict(error="stream error: x")):
            before = {k: short[k] for k in change if k in short}
            short.update(change)
            self.only(s, 2)
            short.update(before)

    # ---- rule 3
    def test_rule3_another_answer_of_the_bit_watch(self):
        s = Soak()
        w = s.watch[3]
        w["second"] = dict(w["second"], pieces=w["second"]["pieces"][:-1] + ["x "])
        w["second"]["text"] = "".join(w["second"]["pieces"])
        rules = self.only(s, 3)
        self.assertIn("differ", " ".join(rules[3].why))

    def test_rule3_the_tokens_of_the_pipe_grow_by_another_number(self):
        s = Soak()
        s.watch = []
        for pair, (a, b) in enumerate(s.windows, 1):
            d1 = dict(front_tokens_total=1e7 * pair + WATCH_PROMPT - 1) if pair == 4 else None
            s.add_pair(pair, 1, a, b, d1=d1)
        self.only(s, 3)

    def test_rule3_three_pairs_without_evidence_of_the_pipe(self):
        s = Soak()
        s.watch = [w for w in s.watch if w["pair"] != 5]
        a, b = s.windows[4]
        for attempt in (1, 2, 3):
            fell = dict(front_fell_back_total=2, front_tokens_total=5e7)
            s.add_pair(5, attempt, a + 4 * attempt, a + 4 * attempt + 3.9, d1=fell)
        rules = self.only(s, 3)
        self.assertIn("3 tries in a row without evidence", " ".join(rules[3].why))

    def test_rule3_two_pairs_without_evidence_then_one_with_it_pass(self):
        s = Soak()
        s.watch = [w for w in s.watch if w["pair"] != 5]
        a, b = s.windows[4]
        for attempt in (1, 2, 3):
            fell = dict(front_fell_back_total=2, front_tokens_total=5e7 + speed.BLOCK) if attempt < 3 else None
            s.add_pair(5, attempt, a + 4 * attempt, a + 4 * attempt + 3.9, d1=fell)
        self.clean(s)

    def test_rule3_too_few_pairs_for_the_length_of_the_load_is_not_enough_load(self):
        """3.4: a pair every watch_every (600 s) of the load. 7,080 s of load hold 11 slots; one
        pair in two hours, or ten, is not enough load, never OK."""
        s = Soak()
        s.watch = s.watch[:1]
        rules = self.only(s, 3, "NOT ENOUGH LOAD", code=3)
        self.assertIn("1 pairs answered, 11 expected", " ".join(rules[3].why))
        s = Soak()
        s.watch = s.watch[:-1]
        self.only(s, 3, "NOT ENOUGH LOAD", code=3)
        s = Soak()
        rules = self.clean(s)
        self.assertIn("11 pairs answered, 11 expected", " ".join(rules[3].lines))

    def test_rule3_a_request_sent_in_the_quiet_window(self):
        s = Soak()
        a, b = s.windows[2]
        s.windows = []
        s.add("short", "code", a + 5, prompt=40, read=.05, events=256, spacing=.005)
        rules = self.only(s, 3)
        self.assertIn("ran in the quiet window", " ".join(rules[3].why))

    def test_rule3_a_request_still_running_in_the_server_spoils_the_quiet_window(self):
        """A request that its client cut may still run in the server: the counters of the front
        stand still, and the window is not quiet. vllm:num_requests_running and _waiting must be 0
        at both reads (crates/rllm-server/src/metrics.rs:216-217)."""
        for gauge in ("num_requests_running", "num_requests_waiting"):
            s = Soak()
            w = s.watch[6]
            # The quiet counters of pair 7 (Soak.add_pair), and one request in the server.
            busy = metrics_text({"front_prompts_total": 700, "front_tokens_total": 7e7, "front_fell_back_total": 1,
                                 "passed_off": 70, "tokens_off": 7e6, gauge: 1})
            self.assertTrue(soak.quiet_equal(busy, w["metrics"]["quiet2"]))
            w["metrics"]["quiet2"] = busy
            rules = self.only(s, 3)
            self.assertIn("pair 7 try 1: noisy", " ".join(rules[3].why))
        # The run waits for a quiet window by the same test.
        idle = metrics_text({})
        self.assertTrue(soak.quiet_window(idle, idle))
        self.assertFalse(soak.quiet_window(idle, metrics_text(dict(num_requests_running=1))))
        self.assertFalse(soak.quiet_window(idle, idle.replace("vllm:num_requests_waiting", "x")))

    def test_rule3_the_second_sentence_finds_cached_tokens(self):
        s = Soak()
        s.watch[1]["second"] = dict(s.watch[1]["second"], cached=2048)
        self.only(s, 3)

    # ---- rule 4
    def test_rule4_a_sample_with_another_state_of_the_front(self):
        s = Soak()
        s.metrics[100]["state"] = "dead"
        self.only(s, 4)

    def test_rule4_a_death(self):
        s = Soak()
        s.metrics[-1]["values"]["front_deaths_total"] = 1
        self.only(s, 4)

    def test_rule4_fell_back_over_twice_r(self):
        # N = 2000, r = 0.002: at most min(20, max(8, 3)) = 8.
        s = Soak()
        s.metrics[-1]["values"]["front_fell_back_total"] = 9
        self.only(s, 4)
        s.metrics[-1]["values"]["front_fell_back_total"] = 8
        self.clean(s)

    def test_rule4_fell_back_over_one_percent(self):
        # r = 0.01: max(40, 3) = 40, 1% of N = 20.
        s = Soak()
        s.metrics[-1]["values"]["front_fell_back_total"] = 21
        self.only(s, 4, r=.01)
        s.metrics[-1]["values"]["front_fell_back_total"] = 20
        self.clean(s, r=.01)

    def test_rule4_the_floor_of_three_when_r_is_zero(self):
        s = Soak()
        s.metrics[-1]["values"]["front_fell_back_total"] = 3
        self.clean(s, r=0)
        s.metrics[-1]["values"]["front_fell_back_total"] = 4
        self.only(s, 4, r=0)

    # ---- rule 5
    def test_rule5_the_peer_card_rises_while_idle(self):
        s = Soak()
        third = T0 + LENGTH * 2 / 3
        s.peer = [[t, 11_000 + (65 if t > third + (LENGTH / 3) * .7 else 0)] for t, _ in s.peer]
        self.only(s, 5)
        s.peer = [[t, 11_000 + (64 if t > third + (LENGTH / 3) * .7 else 0)] for t, _ in s.peer]
        self.clean(s)

    def test_rule5_over_the_limits_of_the_cards(self):
        s = Soak()
        s.gpu[MAIN][500][1] = 46_593
        self.only(s, 5)
        s = Soak()
        s.peer[500][1] = 11_959
        self.only(s, 5)
        s = Soak()
        s.peer[500][1] = 13_142
        self.only(s, 5, peer_budget_mib=14_000)

    # ---- rule 6
    def test_rule6_outside_the_store_grows(self):
        s = Soak()
        last = T0 + 3000 + (LENGTH - 3000) * 2 / 3
        s.host = [[t, pid, LOADED + store_bytes(t) / MIB + s.outside(t) + (200 if t > last else 0), av]
                  for t, pid, anon, av in s.host]
        rules = self.only(s, 6)
        self.assertIn("outside the store grows", " ".join(rules[6].why))

    def test_rule6_over_the_limit_of_the_host(self):
        s = Soak()
        s.host[4000][2] = LOADED + 17_921
        self.only(s, 6)

    def test_rule6_mem_available_below_8_gib(self):
        s = Soak()
        s.host[4000][3] = 8 * 1024 - 1
        rules = self.only(s, 6)
        self.assertIn("STOPPED", " ".join(rules[6].why))
        s = Soak()
        s.files["memavailable-stop.txt"] = "MemAvailable 8100 MiB below 8192 at 1800004000\n"
        self.only(s, 6)

    def test_rule6_plan_b_stops_without_a_conclusion(self):
        s = Soak()
        s.host[4000][3] = 8 * 1024 - 1
        rules, code = s.report(host_rule="b")
        self.assertEqual(rules[6].state, "NOT JUDGED", s.out)
        self.assertIn("without a conclusion", s.out)
        self.assertEqual(code, 4)

    def test_rule6_a_store_that_never_dropped_1024_mib_of_blocks_is_not_judged(self):
        """A store that only wavers (.93 to .97 of its cap, 31
        blocks, 664 MiB) tested nothing; the rules of a full store are not judged, never OK. The
        limit of the host still holds."""
        s = Soak(low=.93)
        rules = self.only(s, 6, "NOT JUDGED", code=4)
        self.assertIn("less than 1024", " ".join(rules[6].why))
        self.assertIn("dropped up to 664 MiB", " ".join(rules[6].lines))
        s.host[4000][2] = LOADED + 17_921
        self.only(s, 6)

    def test_rule6_needs_the_thresholds_of_the_host(self):
        with tempfile.TemporaryDirectory() as folder:
            Soak().write(Path(folder))
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                soak.main(["report", folder, "--r", "0.002", "--host-rule", "a"])
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                soak.main(["report", folder, "--host-rule", "b"])

    # ---- rule 7
    def test_rule7_r6_at_the_end_slower_than_at_the_start(self):
        s = Soak()
        s.r6["end"] = r6_rows(read=18000 * .979)
        self.only(s, 7)
        s.r6["end"] = r6_rows(read=18000 * .981)
        self.clean(s)

    def test_rule7_the_hard_gate_against_vllm(self):
        s = Soak()
        self.only(s, 7, gate_code=1)
        rules, code = s.report(vllm=[])
        self.assertEqual(rules[7].state, "NOT JUDGED")
        self.assertEqual(code, 4)

    def test_rule7_the_short_prompts_draw_slower_in_the_last_hour(self):
        s = Soak()
        for r in s.requests:
            if r["stream"] == "short" and r["t"] > T0 + LENGTH - 3600:
                r["t_last"] = r["t_first"] + (r["t_last"] - r["t_first"]) / .94
        self.only(s, 7)

    def test_rule7_the_gate_is_speed_py_report_with_marks(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "r6.log"
            log.write_text(r6_rows())
            code, said = soak.gate(log, [Path(folder) / "no-vllm.log"], "fp8")
            self.assertNotEqual(code, 0, said)

    # ---- rule 7, decode without drafts (soak.py run --r6-nodraft)
    CASES = (*speed.SHORT, *speed.LONG)

    def nodraft(self, start=None, end=None, ends=("start", "end")):
        """A run with the second pass of each R6 in the `ends` that have one: `start` and `end` are the rows of
        the pass without drafts (the same speed as the first pass unless given)."""
        s = Soak()
        rows = dict(start=start or r6_rows(mtp="off"), end=end or r6_rows(mtp="off"))
        s.r6_nodraft = {k: rows[k] for k in ends}
        return s

    def lines(self, rule):
        return [x for x in rule.lines if "decode without drafts" in x]

    def test_rule7_decode_without_drafts_is_reported_and_does_not_judge_by_default(self):
        s = self.nodraft()
        rules = self.clean(s)
        said = self.lines(rules[7])
        self.assertEqual(len(said), len(self.CASES) + 1, said)
        self.assertIn("R6 long decode without drafts: start 150.0, end 150.0, +0.0% (at least -2%): within the "
                      "limit, reported only", said)
        # Said plainly: the lines with drafts are unchanged and still the judge, the other only when it is asked to.
        self.assertRegex(said[0], r"REPORTED with its own verdict and does not judge rule 7.*unchanged and still judged as "
                                  r"before.*only when it is asked to")
        # The lines with drafts have their words, and no verdict of their own that was not there before.
        self.assertIn("R6 long decode: 150.0 at the start, 150.0 at the end (+0.0%, at least -2%)", rules[7].lines)
        self.assertFalse([x for x in rules[7].lines if "(drafts on)" in x])
        self.assertNotIn("JUDGES", " ".join(said))

    def test_rule7_decode_without_drafts_beyond_the_limit_is_said_and_not_judged_by_default(self):
        s = self.nodraft(end=r6_rows(mtp="off", long=146.9, story=147))
        rules = self.clean(s)
        self.assertIn("R6 long decode without drafts: start 150.0, end 146.9, -2.1% (at least -2%): BEYOND the "
                      "limit, reported only", rules[7].lines)
        # 147 of 150 is the limit itself, as for the lines with drafts.
        self.assertIn("R6 story decode without drafts: start 150.0, end 147.0, -2.0% (at least -2%): within the "
                      "limit, reported only", rules[7].lines)
        # The decode with drafts judges as it did: the same fall misses there.
        s = self.nodraft()
        s.r6["end"] = r6_rows(decode=146.9)
        rules = self.only(s, 7)
        self.assertIn("R6 code decode -2.1% from the start", rules[7].why)
        self.assertIn("R6 code decode without drafts: start 150.0, end 150.0, +0.0%", " ".join(rules[7].lines))

    def test_rule7_the_switch_makes_decode_without_drafts_the_judge(self):
        # Beyond the limit without drafts: MISSED, by its own line.
        s = self.nodraft(end=r6_rows(mtp="off", long_220k=146.9))
        rules = self.only(s, 7, decode_nodraft_judges=True)
        self.assertEqual(rules[7].why, ["R6 long_220k decode without drafts -2.1% from the start"])
        self.assertIn("JUDGES the decode of rule 7: chosen with --decode-nodraft-judges", " ".join(self.lines(rules[7])))
        # At the limit: passes. 147 of 150.
        s = self.nodraft(end=r6_rows(mtp="off", long_220k=147))
        self.clean(s, decode_nodraft_judges=True)
        # The decode with drafts, a fall of 4.6% as in the soak of 6 hours, is printed with its verdict and does not
        # count; read is still judged, so is a fall of reading.
        s = self.nodraft()
        s.r6["end"] = r6_rows(decode=143.1)
        rules = self.clean(s, decode_nodraft_judges=True)
        self.assertIn("R6 long decode: 150.0 at the start, 143.1 at the end (-4.6%, at least -2%)", rules[7].lines)
        self.assertIn("R6 long decode (drafts on): BEYOND the limit, not counted (--decode-nodraft-judges)", rules[7].lines)
        self.assertIn("R6 long read: 18000.0 at the start, 18000.0 at the end (+0.0%, at least -2%)", rules[7].lines)
        s = self.nodraft()
        s.r6["end"] = r6_rows(read=18000 * .979, decode=143.1)
        rules = self.only(s, 7, decode_nodraft_judges=True)
        self.assertEqual({x.split(" ")[2] for x in rules[7].why}, {"read"}, rules[7].why)
        # The same run without the switch: the decode with drafts misses, as always.
        s = self.nodraft()
        s.r6["end"] = r6_rows(decode=143.1)
        rules = self.only(s, 7)
        self.assertIn("R6 long decode -4.6% from the start", rules[7].why)

    def test_rule7_decode_without_drafts_missing_at_an_end_is_not_judged_never_passed(self):
        for ends, absent in ((("start",), "r6-end-nodraft.log"), (("end",), "r6-start-nodraft.log")):
            # Not the judge: said, and nothing else changes.
            s = self.nodraft(ends=ends)
            rules = self.clean(s)
            self.assertIn(f"decode without drafts: not judged, no {absent} (soak.py run --r6-nodraft)", rules[7].lines)
            self.assertEqual([x for x in rules[7].lines if "decode without drafts: start" in x], [])
            # The judge: NOT JUDGED, and the exit code says it.
            s = self.nodraft(ends=ends)
            rules, code = s.report(decode_nodraft_judges=True)
            self.assertEqual((rules[7].state, code), ("NOT JUDGED", 4), s.out)
            self.assertRegex(" ".join(rules[7].why), rf"decode without drafts: not judged, no {absent}")
        # Neither end: nothing to say when it does not judge, NOT JUDGED when it does.
        s = Soak()
        rules = self.clean(s)
        self.assertEqual(self.lines(rules[7]), [])
        rules, code = s.report(decode_nodraft_judges=True)
        self.assertEqual((rules[7].state, code), ("NOT JUDGED", 4), s.out)
        self.assertIn("no r6-start-nodraft.log and no r6-end-nodraft.log", " ".join(rules[7].why))

    def test_rule7_decode_without_drafts_is_not_read_from_a_log_that_did_not_ask_for_it(self):
        s = self.nodraft(end=r6_rows())
        rules, code = s.report(decode_nodraft_judges=True)
        self.assertEqual((rules[7].state, code), ("NOT JUDGED", 4), s.out)
        self.assertIn("r6-end-nodraft.log has rows that did not ask for x-rllm-mtp: off", " ".join(rules[7].why))
        # A log that lacks a case cannot be read: not judged, and not a pass.
        s = self.nodraft(end="".join(x + "\n" for x in r6_rows(mtp="off").splitlines()[5:]))
        rules, code = s.report(decode_nodraft_judges=True)
        self.assertEqual((rules[7].state, code), ("NOT JUDGED", 4), s.out)
        self.assertIn("cannot be read: ValueError: missing or duplicate samples", " ".join(rules[7].why))

    def test_rule7_a_dry_run_prints_decode_without_drafts_and_judges_nothing(self):
        s = self.nodraft(end=r6_rows(mtp="off", long=100))
        s.info["dry"] = True
        rules, code = s.report(decode_nodraft_judges=True)
        self.assertEqual(rules[7].state, "NOT JUDGED", s.out)
        self.assertEqual(rules[7].why, ["DRY: speed is printed, not judged"])
        self.assertIn("R6 DRY long decode without drafts: start 150.0, end 100.0, -33.3% (at least -2%): BEYOND the "
                      "limit", " ".join(rules[7].lines))

    ERROR = "ConnectionResetError: the server went"

    def failed(self, end):
        """The second pass of the R6 at `end` raised after 7 of its 30 rows: its log has them, its events row says why."""
        s = self.nodraft()
        s.r6_nodraft[end] = "".join(r6_rows(mtp="off").splitlines(True)[:7])
        s.events = [dict(kind="r6", name=f"{end} without drafts", error=self.ERROR, t=T0 + (0 if end == "start" else LENGTH))]
        return s

    def test_rule7_a_failed_pass_without_drafts_is_said_at_its_end_and_does_not_judge_by_default(self):
        for end in ("start", "end"):
            s = self.failed(end)
            rules = self.clean(s)
            self.assertIn(f"decode without drafts: the pass failed at the {end}: {self.ERROR}, reported only", rules[7].lines)
            # Nothing is read from the rows it left, and the decode with drafts is judged as it was.
            self.assertEqual([x for x in rules[7].lines if "decode without drafts: start" in x], [])
            self.assertIn("R6 long decode: 150.0 at the start, 150.0 at the end (+0.0%, at least -2%)", rules[7].lines)
        # A fall of the decode with drafts misses as it always did, with a failed pass beside it.
        s = self.failed("end")
        s.r6["end"] = r6_rows(decode=146.9)
        rules = self.only(s, 7)
        self.assertIn("R6 code decode -2.1% from the start", rules[7].why)

    def test_rule7_a_failed_pass_without_drafts_is_not_judged_when_it_is_the_judge(self):
        for end in ("start", "end"):
            s = self.failed(end)
            rules, code = s.report(decode_nodraft_judges=True)
            self.assertEqual((rules[7].state, code), ("NOT JUDGED", 4), s.out)
            self.assertIn(f"decode without drafts: the pass failed at the {end}: {self.ERROR}", " ".join(rules[7].why))
            self.assertNotIn("MISSED", [rule.state for rule in rules.values()], s.out)
        # Both failed: both are said.
        s = self.failed("start")
        s.events += self.failed("end").events
        rules, code = s.report(decode_nodraft_judges=True)
        self.assertEqual((rules[7].state, code), ("NOT JUDGED", 4), s.out)
        self.assertEqual(len([x for x in rules[7].why if "the pass failed at the" in x]), 2, rules[7].why)

    def test_c22_counts_the_second_pass_of_each_r6(self):
        # Both passes of both R6, 124 requests, counted by the server: clean.
        s = self.nodraft()
        rules = self.clean(s)
        self.assertIn("PIPE COUNT end", s.out)
        # The server counted one request more than were sent: PIPE COUNT misses.
        s = self.nodraft()
        s.metrics[-1]["values"]["passed_cancelled"] = 1
        rules, code = s.report()
        self.assertEqual((rules[4].state, code), ("MISSED", 1), s.out)
        self.assertIn("PIPE COUNT end", " ".join(rules[4].why))
        # The sent file of an end holds the second pass but the log of it says another count: not judged.
        s = self.nodraft()
        s.files["r6-end-sent.jsonl"] = ("".join(json.dumps(dict(session="soak-test", t=T0 + LENGTH, tool="r6")) + "\n"
                                                for _ in range(31)))
        rules, _ = s.report()
        self.assertEqual(rules[4].state, "NOT JUDGED", s.out)
        self.assertIn("PIPE COUNT: expected the R6 requests and warm-up in r6-end-sent.jsonl", " ".join(rules[4].why))
        # Lines of the second pass that did not go out with x-rllm-mtp: off.
        s = self.nodraft()
        plain = "".join(json.dumps(dict(session="soak-test", t=T0 + LENGTH, tool="r6")) + "\n" for _ in range(62))
        s.files["r6-end-sent.jsonl"] = plain
        rules, _ = s.report()
        self.assertEqual(rules[4].state, "NOT JUDGED", s.out)
        # Without the second pass the count is what it was: 31 a R6 (the clean run above).
        self.clean(Soak())

    # ---- rule 8
    def test_rule8_p95_of_an_hour_over_200_ms(self):
        s = Soak()
        for r in s.requests:
            if r["stream"] != "watch" and r["t"] > T0 + 3600 and s.stamps[r["id"]]:
                first = s.stamps[r["id"]][0]
                s.stamps[r["id"]] = [first + i * .201 for i in range(len(s.stamps[r["id"]]))]
        rules = self.only(s, 8)
        self.assertIn("hour 2: p95", " ".join(rules[8].why))

    def test_rule8_the_longest_gap(self):
        s = Soak()
        r = next(r for r in s.requests if r["stream"] == "short" and r["kind"] == "code" and r["t"] > T0 + 1000)
        st = s.stamps[r["id"]]
        s.stamps[r["id"]] = st[:5] + [x + 1.1 for x in st[5:]]
        self.only(s, 8)
        s.stamps[r["id"]] = st[:5] + [x + .99 for x in st[5:]]
        self.clean(s)

    def test_rule8_says_what_it_takes_for_reading(self):
        """The client cannot see when the server began to read a prompt: rule 8 says so."""
        rules = self.clean(Soak())
        self.assertIn("reading is taken from the send of a prompt to its first token or cut, the client knows no "
                      "more: it holds the read of the server, and its waits in the queue", " ".join(rules[8].lines))

    # ---- rule 9
    def test_rule9_no_temperature_for_more_than_60_s(self):
        s = Soak()
        for row in s.gpu[PEER][1000:1061]:
            row[2] = "[N/A]"
        self.only(s, 9)
        s = Soak()
        for row in s.gpu[PEER][1000:1059]:
            row[2] = "[N/A]"
        self.clean(s)

    def test_rules5_and_9_read_the_times_that_nvidia_smi_took_in_the_zone_of_its_host(self):
        """gpu.csv and peer.txt carry the timestamp of nvidia-smi (local time, no zone), not the time
        a line came through a pipe: cards.txt says the UTC offset of the host."""
        s = Soak()
        rules = self.clean(s)
        self.assertIn("main card: 7201 temperatures", " ".join(rules[9].lines))
        self.assertIn("72001 samples of 100 ms", " ".join(rules[5].lines))
        full = s.peer
        s.peer = full[::10]
        rules, _ = s.report()
        self.assertIn("7201 samples of 100 ms", " ".join(rules[5].lines))
        s.peer = full
        # Read in another zone, the samples lie 7 hours away from the run.
        s.files["cards.txt"] = f"main={MAIN}\npeer={PEER}\nutc_offset=+0000\n"
        rules, _ = s.report()
        self.assertEqual(rules[9].state, "MISSED", s.out)
        # Without the offset of the host neither rule is judged.
        s.files["cards.txt"] = f"main={MAIN}\npeer={PEER}\n"
        rules, code = s.report()
        self.assertEqual((rules[5].state, rules[9].state, code), ("NOT JUDGED", "NOT JUDGED", 4), s.out)
        self.assertIn("no utc_offset", " ".join(rules[9].why))
        # A line cut off at the end of a file still written is no sample.
        self.assertIsNone(soak.smi_time("2026/12/20 05:5", OFFSET))
        self.assertEqual(soak.smi_time(smi(T0 + .25), OFFSET), T0 + .25)

    # ---- rule 10
    def test_rule10_health_other_than_200(self):
        s = Soak()
        s.metrics[300]["health"] = 503
        self.only(s, 10)

    def test_rule10_a_restart(self):
        s = Soak()
        for row in s.host[5000:]:
            row[1] = "5151"
        self.only(s, 10)
        s = Soak()
        s.metrics[400]["values"]["passed_off"] = 0
        self.only(s, 10)

    def test_rule10_xid(self):
        s = Soak()
        s.xid = "readable=1 start=3 end=4"
        self.only(s, 10)
        s.xid = "readable=0"
        rules = self.clean(s)
        self.assertIn("not checked", " ".join(rules[10].lines))
        # A ring that lost the lines of the start says nothing.
        s.xid = "readable=1 start=5 end=2"
        rules = self.clean(s)
        self.assertIn("lost lines", " ".join(rules[10].lines))

    def test_rule10_the_server_process_gone_while_it_should_run(self):
        s = Soak()
        for row in s.host[5000:5003]:
            row[1] = "0"
        self.only(s, 10)
        # After t_end soak.sh stops the server itself: no process then is no miss.
        s = Soak()
        s.host.append([T0 + LENGTH + 2, "0", LOADED, 30_000])
        self.clean(s)

    def test_what_fails_after_the_stop_below_8_gib_is_the_stop(self):
        """soak.sh kills the server: requests and /health after that fail, rule 6 alone says why."""
        s = Soak()
        stop = T0 + 4000
        s.files["memavailable-stop.txt"] = f"MemAvailable 8100 MiB below 8192 at {stop:.3f}: the server is stopped\n"
        for q in s.requests:
            if q["t_end"] >= stop:
                q.update(status=None, error="ConnectionRefusedError", tokens=None, reported=None)
        for m in s.metrics:
            if m["t"] >= stop:
                m["health"] = None
        for row in s.host:
            if row[0] >= stop:
                row[1] = "0"
        # Rule 1 may well lack load then: what was sent after the stop is no load.
        rules, code = s.report()
        self.assertEqual((rules[2].state, rules[6].state, rules[10].state, code), ("OK", "MISSED", "OK", 1), s.out)
        self.assertIn("not counted", " ".join(rules[2].lines + rules[10].lines))
        rules, code = s.report(host_rule="b")
        self.assertEqual(rules[6].state, "NOT JUDGED", s.out)
        self.assertNotIn("MISSED", [r.state for r in rules.values()], s.out)
        self.assertNotEqual(code, 0)
        # Before the stop a failure is still a miss.
        q = next(q for q in s.requests if q["stream"] == "agent" and q["t_end"] < stop)
        q["status"] = 500
        rules, code = s.report(host_rule="b")
        self.assertEqual(rules[2].state, "MISSED", s.out)

    # ---- what is never OK
    def test_without_the_samples_of_soak_sh_the_rules_are_not_judged(self):
        s = Soak()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            s.write(path)
            for name in ("gpu.csv", "host.txt", "peer.txt"):
                (path / name).unlink()
            a = argparse.Namespace(r=.002, host_rule="a", host_limit_mib=17_920, host_flat_mib=128, host_level_mib=512,
                                   host_follow_slope=.5, vllm=[Path("v")], kv="fp8", front_timeout_ms=1000,
                                   peer_budget_mib=None, expect=None, gate=lambda *_: (0, ""))
            with patch.dict(os.environ, RLLM_SESSION_FILE=str(path / "soak-test.txt"), RLLM_SESSION="soak-test"), \
                    patch("sys.stdout"), patch.object(soak, "SOAK_SECONDS", s.info["planned_seconds"]):
                rules, code = soak.report(path, a)
        self.assertEqual({n: r.state for n, r in enumerate(rules, 1) if r.state != "OK"},
                         {5: "NOT JUDGED", 6: "NOT JUDGED", 9: "NOT JUDGED", 10: "NOT JUDGED"})
        self.assertEqual(code, 4)

    def test_a_server_without_a_live_front_is_not_judged(self):
        s = Soak()
        s.info["expect"] = "off"
        for m in s.metrics:
            m["state"] = "off"
        for w in s.watch:
            w["expect"] = "off"
        rules, code = s.report()
        self.assertEqual((rules[3].state, rules[4].state), ("NOT JUDGED", "NOT JUDGED"), s.out)
        self.assertEqual(code, 4)

    def test_a_run_planned_shorter_than_the_soak_is_no_evidence(self):
        """Question 4: the soak is 6 hours. A clean run planned for 2 is not a pass."""
        s = Soak()
        s.soak_seconds = 21600
        self.assertEqual(soak.SOAK_SECONDS, 21600)
        rules, code = s.report()
        self.assertEqual([rule.state for rule in rules.values()], ["OK"] * 10, s.out)
        self.assertEqual(code, 5, s.out)
        self.assertIn("SOAK VERDICT NOT EVIDENCE: planned 7080 s, the soak is 21600", s.out)
        self.assertIn("SHORT RUN: not evidence", s.out)
        s.info["planned_seconds"] = None
        self.assertEqual(s.report()[1], 5, s.out)

    def test_dry_rows_say_so_and_mixed_rows_fail(self):
        s = Soak()
        s.info["dry"] = True
        rules, code = s.report()
        self.assertTrue(s.out.rstrip().endswith("DRY RUN: not evidence"), s.out)
        self.assertEqual(rules[7].state, "NOT JUDGED")
        self.assertNotIn("MIXED", s.out)
        # Its own code, not the 4 of a real run without a conclusion; a miss is still a miss.
        self.assertEqual(code, 5, s.out)
        self.assertIn("SOAK VERDICT NOT EVIDENCE: a dry run", s.out)
        s.host[4000][2] = LOADED + 17_921
        rules, code = s.report()
        self.assertEqual((rules[6].state, code), ("MISSED", 1), s.out)
        s.info["dry"] = False
        s.requests[0]["dry"] = True
        rules, code = s.report()
        self.assertIn("MIXED: dry and real rows", s.out)
        self.assertEqual(code, 1)


class Review(unittest.TestCase):
    def test_e10_sessions_and_dry_rows(self):
        s = Soak()
        s.events = [dict(kind="watch-skipped", t=T0 + 30, session="another")]
        self.assertEqual(s.report()[1], 1)
        self.assertIn("events.jsonl", s.out)
        s.events = [dict(kind="watch-skipped", t=T0 - 1)]
        self.assertEqual(s.report()[1], 1)
        self.assertIn("SESSION_START", s.out)
        s.events = []
        s.files["stamps.jsonl"] = json.dumps(dict(id=1, t=T0, t0=T0, session="soak-test", dry=True, ms=[]))
        self.assertEqual(s.report()[1], 1)
        self.assertIn("MIXED: dry and real rows", s.out)
        s.files.clear()
        s.requests[0]["session"] = None
        self.assertEqual(s.report()[1], 1)
        self.assertIn("requests.jsonl", s.out)
        del s.requests[0]["session"]
        s.info["session"] = "other"
        self.assertEqual(s.report()[1], 1)
        self.assertIn("run.json", s.out)

    def test_e10_r6_sent_includes_the_warm_up(self):
        from types import SimpleNamespace

        def send(*args, sent, **kwargs):
            speed.note(sent, "r6", None, dict(prompt_tokens=40))

        with tempfile.TemporaryDirectory() as folder, patch.object(speed, "http", send), \
                patch.dict(os.environ, RLLM_SESSION="test"), contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder)
            load = SimpleNamespace(dir=path, url="unused", speed_cases=None, dry=True, errors=[],
                                   events=SimpleNamespace(write=lambda _: None))
            soak.Load.r6(load, "start")
            self.assertEqual(load.errors, [])
            row, = soak.jsonl(path / "r6-start-sent.jsonl")
            self.assertEqual((row.get("session"), row.get("dry")), ("test", True))
            self.assertIsInstance(row["t"], float)

    def test_e11_counts_and_shares(self):
        s = Soak()
        s.metrics[-1]["values"].update(passed_reviving=1, tokens_reviving=8_000_000)
        rules, code = s.report()
        self.assertEqual((rules[4].state, code), ("MISSED", 1))
        self.assertIn("PIPE COUNT end", s.out)
        self.assertIn("reviving=10.00%", s.out)
        s.metrics[-1]["values"]["passed_reviving"] = 0
        w = s.watch[4]
        for k, v in w["metrics"].items():
            w["metrics"][k] = v.replace('why="cancelled"} 0', 'why="cancelled"} 1')
        self.assertEqual(s.report()[1], 1)
        self.assertIn("PIPE COUNT pair 5", s.out)
        s = Soak()
        s.metrics[-1]["values"]["num_requests_waiting"] = 1
        self.assertEqual(s.report()[0][4].state, "NOT JUDGED")
        s = Soak()
        s.files["r6-start-sent.jsonl"] = ""
        self.assertEqual(s.report()[0][4].state, "NOT JUDGED")

    def test_e11_prompts_between_count_and_a_server_from_before_them_is_judged(self):
        s = Soak()
        values = s.metrics[-1]["values"]
        self.assertEqual(s.report()[1], 0, s.out)
        self.assertIn("between=0.00%", s.out)
        self.assertNotIn("read between two chunks", s.out)
        for n, m in enumerate(s.metrics):
            m["values"].update(prompts_read_between_total=3 + n, prompt_held_up_seconds_max=n / 1000)
        self.assertEqual(s.report()[1], 0, s.out)
        grew, held = len(s.metrics) - 1, (len(s.metrics) - 1) / 1000
        self.assertIn(f"{grew} prompts of all streams were read between two chunks of another", s.out)
        self.assertIn(f"prompts read between two chunks of another: {grew} (rllm:prompts_read_between_total)", s.out)
        self.assertIn(f"held one prompt up: {held:.2f} s", s.out)
        # The rounds of their answers ahead of a chunk change nothing of that.
        said = s.out
        for n, m in enumerate(s.metrics):
            m["values"].update(between_answer_rounds_total=7 * n, between_answer_tokens=256)
        self.assertEqual(s.report()[1], 0, s.out)
        self.assertEqual([x for x in s.out.splitlines() if "between" in x], [x for x in said.splitlines() if "between" in x])
        # One prompt less past the pipe for another reason, and one that was read between two chunks.
        values.update(passed_off=values["passed_off"] - 1, passed_between=1, tokens_between=8_000_000)
        self.assertEqual(s.report()[1], 0, s.out)
        self.assertRegex(s.out, r"between=[1-9]")
        values["passed_between"] = 2
        rules, code = s.report()
        self.assertEqual((rules[4].state, code), ("MISSED", 1))
        # Without the lines of that reason: no prompt was passed by for it. Of another they have to be there.
        for why, state in (("between", "OK"), ("reviving", "NOT JUDGED")):
            with patch.dict(globals(), REASONS=tuple(w for w in REASONS if w != why)):
                s = Soak()
                rules, _ = s.report()
            self.assertEqual(rules[4].state, state, s.out)
            self.assertNotIn(f"{why}=", s.out)

    def test_e12_client_count(self):
        with tempfile.TemporaryDirectory() as folder:
            files = [Path(folder, name) for name in ("before", "after")]
            for n, path in enumerate(files):
                path.write_text(metrics_text(dict(front_prompts_total=n, passed_cancelled=n)) +
                                f'rllm:request_stage_seconds_count{{stage="queue"}} {2*n}\n'
                                f'rllm:requests_finished_total {2*n}\nrllm:front_up 1\n')
            def check(*extra):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    code = front_metrics.main(["check", *map(str, files), *extra])
                return code, out.getvalue()
            self.assertEqual(check("--requests", "3")[0], 1)
            self.assertEqual(check("--requests", "2")[0], 0)
            self.assertEqual(check("--requests", "0")[0], 1)
            self.assertIn("not checked against the clients", check()[1])

    def test_e13_drain(self):
        s = Soak()
        s.t0, s.t1 = T0, T0 + 21900
        s.info.update(planned_seconds=21600, t_load_start=T0, t_load_end=s.t1)
        for n in range(12, 36):
            s.add_pair(n, 1, T0 + n * 600, T0 + n * 600 + 15)
        for count, state in ((35, "OK"), (34, "NOT ENOUGH LOAD")):
            r = soak.Rule(3, "Bits")
            soak.rule3(s, r, "live")
            self.assertEqual(r.end().state, state, r.why)
            self.assertIn(f"{count} pairs answered, 35 expected", " ".join(r.lines))
            s.watch.pop()

    def test_e14_watch_period(self):
        s = Soak()
        s.info["watch_every"] = 601
        self.assertEqual(s.report()[1], 5)
        self.assertIn("NOT EVIDENCE", s.out)
        s.info["watch_every"] = 599
        self.assertEqual(s.report()[1], 0)

    def test_e15_late(self):
        s = Soak()
        a, b = s.windows[0]
        before_last = (WATCH_PROMPT - 1) // speed.BLOCK * speed.BLOCK
        for tokens, outcome in ((0, "no-pipe"), (speed.BLOCK, "no-pipe"), (before_last, "no-pipe"),
                                (-speed.BLOCK, "wrong"), (speed.BLOCK + 1, "wrong"), (WATCH_PROMPT, "wrong"),
                                (before_last + speed.BLOCK, "wrong")):
            with self.subTest(tokens=tokens):
                fell = dict(front_fell_back_total=2, front_tokens_total=1e7 + tokens)
                row = s.add_pair(1, 2, a, b, d1=fell)
                self.assertEqual(soak.pair_evidence(row)["outcome"], outcome)

    def test_e15_fallback(self):
        s = Soak()
        a, b = s.windows[0]
        late = dict(front_fell_back_total=2, front_tokens_total=1e7 + speed.BLOCK)
        refused = dict(front_prompts_total=100, front_tokens_total=1e7, passed_refused=1, tokens_refused=WATCH_PROMPT)
        row = s.add_pair(1, 2, a, b, d1=refused)
        self.assertEqual(soak.pair_evidence(row)["outcome"], "no-pipe")
        for change in (dict(late, passed_short=1), dict(late, front_deaths_total=1), dict(late, front_hangs_total=1),
                       dict(late, front_prompts_total=102), dict(refused, front_tokens_total=1e7 + speed.BLOCK),
                       dict(front_fell_back_total=2, front_tokens_total=1e7 + WATCH_PROMPT - 1),
                       dict(front_fell_back_total=2, passed_short=1),
                       dict(front_fell_back_total=3), dict(passed_refused=1),
                       dict(front_prompts_total=100, front_tokens_total=1e7, passed_refused=1)):
            row = s.add_pair(1, 2, a, b, d1=change)
            self.assertEqual(soak.pair_evidence(row)["outcome"], "wrong", change)

    def test_e16_stamps(self):
        s = Soak()
        q = next(q for q in s.requests if q["stream"] == "short")
        stamps = s.stamps.pop(q["id"])
        self.assertEqual(s.report()[0][8].state, "NOT JUDGED")
        self.assertIn(f"request {q['id']}", s.out)
        s.stamps[q["id"]] = stamps[:-1]
        self.assertEqual(s.report()[0][8].state, "NOT JUDGED")

    def test_e17_coverage(self):
        s = Soak()
        del s.gpu[MAIN][500:506]
        del s.peer[1000:1011]
        del s.host[2000:2006]
        del s.metrics[300:306]
        rules, code = s.report()
        self.assertEqual(code, 4)
        for n in (1, 2, 4, 5, 6, 9, 10):
            self.assertEqual(rules[n].state, "NOT JUDGED", n)
        for where in ("gpu.csv", "peer.txt", "host.txt", "/metrics", "/health", "499", "2990"):
            self.assertIn(where, s.out)
        s = Soak()
        s.peer = s.peer[::2]
        self.assertEqual(s.report()[0][5].state, "NOT JUDGED")
        s = Soak()
        del s.host[:10]
        del s.gpu[PEER][-10:]
        for m in s.metrics[50:56]:
            del m["health"]
        rules, code = s.report()
        self.assertEqual(code, 4)
        for n in (5, 6, 9, 10):
            self.assertEqual(rules[n].state, "NOT JUDGED", n)
        s = Soak()
        del s.metrics[200:204]
        del s.host[100:104]
        del s.peer[300:309]
        self.assertEqual(s.report()[1], 0)

    def test_e18_overlap(self):
        s = Soak()
        for q in s.requests:
            if q.get("session_of") == 3:
                q["t_first"] = q["t"] + 3.55
        rules, code = s.report()
        self.assertEqual((rules[1].state, code), ("NOT ENOUGH LOAD", 3))
        self.assertIn("0 runs of four sessions", s.out)

    def test_e25_boundaries(self):
        s = Soak()
        s.r6["end"] = r6_rows(17640, 147)
        for q in s.requests:
            if q["stream"] == "short":
                q["t_first"] = q["t"] + .125
                q["t_last"] = q["t_first"] + (1.9 if q["t"] < T0 + 3600 else 2)
        self.assertEqual(s.report()[1], 0)
        for q in s.requests:
            if q["stream"] == "short":
                s.stamps[q["id"]] = [q["t_first"] + i * .2 for i in range(q["events"])]
        self.assertEqual(s.report()[0][8].state, "OK")


class Load(unittest.TestCase):
    def test_batch_answer(self):
        load = Mock(cases={"batch": [[1]] * 4}, gate=soak.Gate(threading.Event()))
        load.loop.side_effect = lambda name, one: one()
        load.stop.is_set.return_value = False
        load.cold.return_value = ([1], 0)
        soak.Load.batch_stream(load)
        self.assertEqual(sorted((c.args[1], c.args[3]) for c in load.send.call_args_list),
                         [(f"session{s}", 1024) for s in range(4)])

    def pace_lines(self, seconds, cancelled=50):
        # Advance the load clock without sleeping or opening a connection.
        s = Soak()
        agent = [q for q in s.requests if q["stream"] == "agent"]
        agent[50]["seeded_after"] = agent[50]["seeded_before"]
        batch = [q for q in s.requests if q["stream"] == "batch"][:26 * 4]
        batch[-1]["t_first"] = batch[-4]["t_last"]
        rows = agent[:51] + batch + [q for q in s.requests if q["cancelled"]][:60]
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as out, \
                patch.object(soak, "text_of", return_value=""), patch.object(soak, "sample", return_value={}), \
                patch.object(soak.signal, "signal"), patch.object(soak, "now", return_value=T0) as clock, \
                patch.object(soak.time, "monotonic", clock):
            path = Path(folder)
            (path / "soak.json").write_text(json.dumps(dict(long={"long": list(range(2048))}, batch=[])))
            load = soak.Load(argparse.Namespace(dir=path, cases=path, dry=True, url="test", expect="live",
                                                scale=1, seed=0, watch_every=600))
            for name in ("sampler", "long_stream", "agent_stream", "batch_stream", "cancel_stream",
                         "short_stream", "watch_stream"):
                setattr(load, name, lambda: None)
            for q in rows:
                load.requests.write(q)
            for n in (7, 7 + cancelled):
                load.metrics.write(dict(kind="sample", metrics=metrics_text(dict(requests_cancelled_total=n))))

            def wait(delay):
                clock.return_value += delay
            load.stop.wait = wait
            self.assertEqual(load.run(seconds, r6=False), 0)
        return [line for line in out.getvalue().splitlines() if line.startswith("SOAK PACE")]

    def test_hourly_pace(self):
        self.assertEqual(self.pace_lines(7200), [
            "SOAK PACE after 3600 s: restored 50, cuts 50, four at once 25 of 26 runs; "
            "at this pace 100 / 100 / 50 in 7200 s OK",
            "SOAK PACE after 7200 s: restored 50, cuts 50, four at once 25 of 26 runs; "
            "at this pace 50 / 50 / 25 in 7200 s TOO THIN"])
        self.assertEqual(self.pace_lines(7210, cancelled=49)[0],
                         "SOAK PACE after 3600 s: restored 50, cuts 49, four at once 25 of 26 runs; "
                         "at this pace 100 / 98 / 50 in 7210 s TOO THIN")

    def test_short_pace(self):
        self.assertEqual(self.pace_lines(600), [
            "SOAK PACE after 600 s: restored 50, cuts 50, four at once 25 of 26 runs; "
            "at this pace 50 / 50 / 25 in 600 s TOO THIN"])

    def test_e7_stream_events(self):
        with patch.object(soak.http.client, "HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            lines = [b'data: {"choices":[{"text":""}]}\n', b'data: {"choices":[{"text":"a"}]}\n',
                     b'data: {"choices":[],"usage":{"completion_tokens":2}}\n']
            response.readline.side_effect = lines + [b'data: {"error":{"message":"failed"}}\n', b'data: [DONE]\n', b'']
            got = soak.ask("http://test", [1], 2, 1)
            self.assertIn("failed", str(got["error"]))
            self.assertEqual((got["pieces"], got["done"]), (["", "a"], True))
            response.readline.side_effect = lines + [b'']
            self.assertFalse(soak.ask("http://test", [1], 2, 1)["done"])

    def test_e8_read_to_the_end_after_done(self):
        with patch.object(soak.http.client, "HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            for tail in (b"data: [DONE]\n", b'data: {"choices":[{"text":"late"}]}\n', b": comment\n", b" \n", b"\r\n"):
                with self.subTest(tail=tail):
                    lines = io.BytesIO(b"data: [DONE]\n\n" + tail + b"\n")
                    response.readline.side_effect = lines.readline
                    got = soak.ask("http://test", [1], 2, 1)
                    self.assertTrue(got["done"])
                    self.assertEqual(got["pieces"], [])
                    if tail == b"\r\n":
                        self.assertIsNone(got["error"])
                    else:
                        self.assertIn("after [DONE]", str(got["error"]))
                    self.assertEqual(lines.read(), b"")

    def short_answer(self, hold_s, cut_s):
        release = threading.Event()

        class Server(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"text":"a"}]}\n\n'
                                 b'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n'
                                 b'data: [DONE]\n\n')
                release.wait(hold_s)

        with http.server.HTTPServer(("127.0.0.1", 0), Server) as server:
            server.timeout = 5
            thread = threading.Thread(target=server.handle_request)
            thread.start()
            try:
                load = Mock(url=f"http://127.0.0.1:{server.server_port}")
                return soak.Load.send(load, "cancel", "read1", [1], 64, seed=1, cut_s=cut_s)
            finally:
                release.set()
                thread.join()

    def test_e9_short_answer_ends_before_the_cut(self):
        row = self.short_answer(hold_s=.6, cut_s=.15)
        self.assertEqual((row["status"], row["events"], row["tokens"], row["done"]), (200, 1, 1, True))
        self.assertIsNone(row["error"])
        self.assertFalse(row["cancelled"])
        self.assertIsNone(row["cut_at"])
        run = Mock(requests=[row], events=[])
        run.series.return_value = [(0, 0)]
        rule = soak.Rule(2, "requests")
        soak.rule2(run, rule)
        self.assertEqual(rule.end().state, "MISSED")
        self.assertIn("1 of 64 tokens", rule.why[0])

    def test_e9_cut_callback_already_awake_after_done(self):
        with patch.object(soak.http.client, "HTTPConnection") as conn, patch.object(threading, "Timer") as timer:
            def lines():
                yield b"data: [DONE]\n"
                timer.call_args_list[0].args[1]()
                yield b": late\n"
                yield b""

            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.readline.side_effect = lines()
            got = soak.ask("http://test", [1], 64, 1, cut_s=.1)
            self.assertIsNone(got["cut_at"])
            conn.return_value.sock.shutdown.assert_not_called()
            self.assertIn("after [DONE]", got["error"])

    def test_e9_tail_must_end(self):
        with patch.object(soak, "TAIL_S", .2, create=True):
            row = self.short_answer(hold_s=2, cut_s=None)
        self.assertTrue(row["done"])
        self.assertIn("stream error", str(row["error"]))
        self.assertIn("after [DONE]", row["error"])
        self.assertFalse(row["cancelled"])
        self.assertLess(row["t_end"] - row["t"], 1.5)

    def test_e7_cut_from_status(self):
        with patch.object(soak.http.client, "HTTPConnection") as conn, patch.object(soak.threading, "Timer") as timer:
            order = []
            conn.return_value.request.side_effect = lambda *args: order.append("send")
            response = Mock(status=200, readline=lambda: b"")
            conn.return_value.getresponse.side_effect = lambda: order.append("200") or response
            timer.return_value.start.side_effect = lambda: order.append("start")
            soak.ask("http://test", [1], 2, 1, cut_s=.06)
            self.assertEqual(order, ["send", "200", "start"])
            conn.return_value.getresponse.side_effect = ConnectionResetError()
            got = soak.ask("http://test", [1], 2, 1, cut_s=.06)
            self.assertIn("ConnectionResetError", got["error"])
            self.assertIsNone(got["cut_at"])
            self.assertEqual(timer.call_count, 1)

    def test_e7_wait_for_idle(self):
        w = Soak().watch[0]
        m = w["metrics"]
        busy = metrics_text(dict(num_requests_running=1))
        waiting = metrics_text(dict(num_requests_waiting=1))
        reads = [m["quiet1"], m["quiet2"], busy, m["after1"], waiting, m["after2"], busy, waiting, m["after2"]]
        load = Mock(url="url", cases={"long": {"long": [1]}}, expect="live")
        load.cold.return_value = ([1] * WATCH_PROMPT, 0)
        load.send.side_effect = [dict(w[k], piece_list=w[k]["pieces"]) for k in ("first", "second")]
        with patch.object(soak, "text_of", side_effect=reads), patch.object(soak.time, "sleep") as sleep, \
                patch.object(soak.urllib.request, "urlopen"):
            self.assertEqual(soak.Load.watch_once(load, 1, 1, T0), "ok")
            self.assertEqual(load.watch.write.call_args.args[0]["metrics"], m)
            self.assertEqual(soak.sample("url", final=True)["metrics"], m["after2"])
            self.assertEqual([c.args[0] for c in sleep.call_args_list[1:]], [.05] * 4)
        with patch.object(soak, "text_of", side_effect=[busy, waiting]), patch.object(soak.time, "sleep"), \
                patch.object(soak.time, "monotonic", side_effect=[0, 0, .05, 2]):
            self.assertEqual(soak.idle_metrics("url"), waiting)

    def test_e7_density(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "peer.txt")
            path.write_text(f"{smi(T0)}, 20\n{smi(T0 + .1)}, N/A\n{smi(T0 + .2)}, nan\n{smi(T0 + .3)},\n")
            self.assertFalse(soak.density(path, 8, 1, T0 + .3, OFFSET)[0])
            path.write_text(f"{smi(T0)}, 20\n{smi(T0 + .1)}, 21\n")
            self.assertTrue(soak.density(path, 8, 1, T0 + .3, OFFSET)[0])
            self.assertFalse(soak.density(path, 8, 1, T0 + .3, OFFSET, start=T0 - 2)[0])

    def test_e8_sampler_start_to_first_valid_line(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(soak, "now", return_value=T0 + .3), \
                contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder, "peer.txt")
            offset = datetime.datetime.fromtimestamp(T0).astimezone().strftime("%z")
            path.write_text(f"{smi(T0 - 4, offset)}, N/A\n{smi(T0, offset)}, 20\n{smi(T0 + .1, offset)}, 21\n")
            args = ["samples", str(path), "--least-rate", "8", "--most-gap", "1", "--start"]
            self.assertEqual(soak.main(args + [str(T0 - 5)]), 0)
            self.assertEqual(soak.main(args + [str(T0 - 5.01)]), 1)
            self.assertEqual(soak.main(args + [str(T0 - 2), "--most-start", "1"]), 1)
            with patch.object(soak, "now", return_value=T0 + 1.2):
                self.assertEqual(soak.main(args + [str(T0)]), 1)

    def test_cold_variants_differ_from_each_other_and_from_speed_cold(self):
        prompt = [i % 7 for i in range(3000)]
        seen = {tuple(speed.cold(prompt, v)[:speed.BLOCK]) for v in range(1, 30)}
        for region in soak.REGIONS:
            for n in range(300):
                first = tuple(soak.variant(prompt, region, n)[:speed.BLOCK])
                self.assertNotIn(first, seen, (region, n))
                seen.add(first)
        self.assertEqual(sorted(soak.variant(prompt, "watch", 7)), sorted(prompt))

    def test_the_evidence_of_a_pair_as_run_uses_it(self):
        s = Soak()
        self.assertEqual(soak.pair_evidence(s.watch[0])["outcome"], "ok")
        a, b = s.windows[0]
        fell = dict(front_prompts_total=100, front_tokens_total=1e7, passed_refused=1, tokens_refused=WATCH_PROMPT)
        row = s.add_pair(1, 2, a, b, d1=fell)
        self.assertEqual(soak.pair_evidence(row)["outcome"], "no-pipe")
        row = s.add_pair(1, 3, a, b, d2=dict(front_tokens_total=1e7 + WATCH_PROMPT + 5))
        self.assertEqual(soak.pair_evidence(row)["outcome"], "wrong")

    def test_the_r6_of_synthetic_cases_written_at_full_size_can_be_read(self):
        """`prompts --synthetic FROM` with the cases of a real run (on the fake server): its rows
        are dry, so its long cases have the lengths of a dry run, or speed.summary refuses R6."""
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp, "from"), Path(tmp, "out")
            src.mkdir()
            cases = [dict(name=n, prompt=[7 + i % 50 for i in range(40)], max_tokens=1500) for n in speed.SHORT]
            cases += [dict(name=n, prompt=[(i * 7919) % 150_000 for i in range(tokens)], max_tokens=1024)
                      for n, (_, tokens) in speed.LONG.items()]
            (src / "speed.json").write_text(json.dumps(cases))
            batch = [dict(prompts=[[(i * 31 + s) % 150_000 for i in range(5000)] for s in range(4)])]
            (src / "batch_speed.json").write_text(json.dumps(batch))
            with contextlib.redirect_stdout(io.StringIO()):
                soak.prompts(out, synthetic=src)
            written = json.loads((out / "speed.json").read_text())
            log = out / "r6.log"
            rows = [dict(engine="rllm", name=c["name"], seed=seed, prompt=len(c["prompt"]),
                         tokens=speed.DRY_TOKENS, ttft=0.5, read=1000.0, decode=50.0, passcode_ok=True, dry=True)
                    for c in written for seed in range(5)]
            log.write_text("".join(f"R6 {json.dumps(r)}\n" for r in rows))
            with contextlib.redirect_stdout(io.StringIO()):
                medians = speed.summary(log, say_dry=True)
            self.assertEqual(set(medians), {*speed.SHORT, *speed.LONG})
            for name, (_, tokens) in speed.LONG_DRY.items():
                case = next(c for c in written if c["name"] == name)
                self.assertEqual(len(case["prompt"]), tokens, name)

    def test_the_cases_of_a_dry_size_make_a_dry_soak(self):
        """soak.sh makes the cases in the reference image with RLLM_SIZE of the step: the small cases
        of a dry run (speed.prompts writes them dry) make soak.json dry, and so every row."""
        from unittest import mock
        import batch_speed

        class Tok:
            def __call__(self, text, add_special_tokens=False):
                return dict(input_ids=[len(w) for w in text.split()] or [1])

            def apply_chat_template(self, messages, tokenize=True, **_):
                return "<head>" + messages[-1]["content"] + "<tail>"

        def cases(path, tok, dry):
            rows = [dict(name=n, prompt=[1] * 40, max_tokens=1500) for n in speed.SHORT]
            rows += [dict(name=n, prompt=[2] * tokens, max_tokens=256) for n, (_, tokens) in speed.LONG_DRY.items()]
            path.write_text(json.dumps([dict(r, dry=True) if dry else r for r in rows]))

        def batch(path, tok, dry):
            rows = [dict(name="long", max_tokens=256, prompts=[[3] * 50 for _ in range(4)])]
            path.write_text(json.dumps([dict(r, dry=True) if dry else r for r in rows]))

        for dry in (True, False):
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(speed, "prompts", lambda p, t, d=dry: cases(p, t, d)), \
                    mock.patch.object(batch_speed, "prompts", lambda p, t, d=dry: batch(p, t, d)):
                soak.prompts(Path(tmp), tok=Tok())
                self.assertIs(json.loads(Path(tmp, "soak.json").read_text())["dry"], dry)

    def test_the_r6_at_the_end_is_cold_on_a_server_that_kept_the_one_at_the_start(self):
        """The server keeps the prefixes of what R6 sent at the start: the R6 at the end sends
        other variants (speed.py http --cold-first), or its long prompts hit what is kept."""
        import types
        kept = set()

        def request(url, case, seed, max_tokens, front=None, prompt=None, sent=None, tool="r6"):
            # As speed.request against a server that keeps prefixes: a known first block is a hit.
            prompt = case["prompt"] if prompt is None else prompt
            if len(prompt) > speed.BLOCK:
                head = tuple(prompt[:speed.BLOCK])
                if head in kept:
                    raise ValueError("input length or prefix cache hit")
                kept.add(head)
            usage = dict(prompt_tokens=len(prompt), completion_tokens=max_tokens)
            return "x" * max_tokens, usage, 0.0, 1.0, 2.0

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            long = [dict(name=name, prompt=[(i * 7 + k) % 5000 for i in range(n)], max_tokens=3)
                    for k, (name, (_, n)) in enumerate(speed.LONG.items())]
            cases = d / "speed.json"
            cases.write_text(json.dumps([dict(name="code", prompt=[1, 2], max_tokens=3), *long]))
            self.assertEqual(soak.r6_variants(cases), 15)
            load = types.SimpleNamespace(dir=d, speed_cases=cases, url="http://stand-in", errors=[],
                                         events=types.SimpleNamespace(write=lambda row: None))
            load.r6 = types.MethodType(soak.Load.r6, load)
            with patch.object(speed, "request", request), patch.object(speed, "metric", lambda *a: 0), \
                    patch("sys.stdout", io.StringIO()):
                load.r6("start")
                soak.Load.r6_end(load)
            self.assertEqual(load.errors, [])
            rows = {name: [json.loads(line[3:]) for line in (d / f"r6-{name}.log").read_text().splitlines()]
                    for name in ("start", "end")}
            cold = {name: [r["cold"] for r in rows[name] if r["name"] in speed.LONG] for name in rows}
            self.assertEqual(cold, dict(start=list(range(1, 16)), end=list(range(16, 31))))

    def test_the_pairs_of_the_bit_watch_keep_to_the_clock_of_the_load(self):
        """Slot k at t_load_start + k * watch_every; a pair that runs past the next slot skips it,
        and says so in events.jsonl."""
        import threading
        import types
        started, events = [], []
        load = types.SimpleNamespace(t_load_start=soak.now(), watch_every=.3, stop=threading.Event(),
                                     events=types.SimpleNamespace(write=events.append))

        def pair(n):
            started.append(soak.now() - load.t_load_start)
            time.sleep(.4 if n == 2 else .01)
        load.watch_pair = pair
        load.loop = types.MethodType(soak.Load.loop, load)
        t = threading.Thread(target=soak.Load.watch_stream, args=(load,))
        t.start()
        time.sleep(1.65)
        load.stop.set()
        t.join(2)
        # Slots at .3, .6, (.9 is skipped: pair 2 runs to 1.0), 1.2, 1.5.
        self.assertEqual([round(x / .3) for x in started], [1, 2, 4, 5], started)
        self.assertEqual([e["slots"] for e in events if e["kind"] == "watch-skipped"], [1])

    def test_the_gate_holds_new_requests_until_reopened(self):
        import threading
        stop = threading.Event()
        g = soak.Gate(stop)
        entered = []
        with g.enter():
            t = threading.Thread(target=lambda: g.shut(5))
            t.start()
            t.join(.3)
            self.assertTrue(t.is_alive())
        t.join(2)
        self.assertFalse(t.is_alive())

        def late():
            with g.enter():
                entered.append(1)
        u = threading.Thread(target=late)
        u.start()
        u.join(.3)
        self.assertEqual(entered, [])
        g.reopen()
        u.join(2)
        self.assertEqual(entered, [1])


# ============================================================================ the API forms: apiforms.py, --api-forms, rule 12

KEY = "the-key-of-the-soak"


class FormServer:
    """The stand-in of stub_apiforms.py on a port of its own, and a Load that asks it."""

    def __init__(self, how="right"):
        self.forms, self.auth = stub_apiforms.Forms(how), set()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.auth.add(self.headers.get("Authorization"))
                assert stub_apiforms.is_form(self.path, body)
                outer.forms.serve(self, self.path, body)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.folder = tempfile.TemporaryDirectory()
        self.dir = Path(self.folder.name)
        (self.dir / "soak.json").write_text(json.dumps(dict(dry=True, long={"long": list(range(2048))}, batch=[])))
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.folder.cleanup()

    def load(self, **more):
        return soak.Load(argparse.Namespace(**dict(dict(
            dir=self.dir, cases=self.dir, dry=True, url=f"http://127.0.0.1:{self.server.server_address[1]}", expect="live", scale=1,
            seed=0, watch_every=600, api_forms=True), **more)))


@functools.lru_cache(maxsize=None)
def form_rows(how="right"):
    """(the row of every kind as soak.py writes it, what it printed) of a prelude against a server that is wrong in one way."""
    with FormServer(how) as server, patch.dict(os.environ, NINFER_KEY=KEY), contextlib.redirect_stdout(io.StringIO()) as out:
        load = server.load()
        load.form_prelude()
        rows = list(load.requests.rows())
        everything = "".join(p.read_text(encoding="utf-8") for p in server.dir.iterdir()) + out.getvalue()
        assert server.auth == {"Bearer " + KEY} and KEY not in everything, how
    return {row["kind"]: row for row in rows}, out.getvalue()


class Formed(Soak):
    """The clean run with API forms beside the text: every kind before the load, then one every 15 s."""

    def __init__(self, every=15):
        super().__init__()
        self.info["api_forms"] = True
        for k, kind in enumerate(FORM_KINDS):
            self.add_form(T0 + 1 + 2 * k, kind, prelude=True)
        for k in range(int((LENGTH - 130) // every)):
            self.add_form(T0 + 62 + every * k, FORM_KINDS[k % 13])
        self.count()

    def count(self):
        """The counters of the server, from the requests."""
        for m in self.metrics:
            sent = [r for r in self.requests if r["t_end"] <= m["t"]]
            m["values"]["requests_cancelled_total"] = sum(r["cancelled"] for r in sent)
            m["values"]["forms"] = dict(formed=sum(r["kind"] in FORM_HELD for r in sent),
                                        extras=sum(dict(FORM_BESIDE).get(r["kind"], 0) for r in sent))

    def add_form(self, t, kind, how="right", **change):
        if any(a <= t + 2 and t <= b for a, b in self.windows):
            return None
        self.n += 1
        row = dict(copy.deepcopy(form_rows(how)[0][kind]), id=self.n, t=t, t_end=t + 1, **change)
        for tag in ("session", "dry"):
            row.pop(tag, None)
        if row["cut_at"]:
            row["cut_at"] = t + .9
        self.requests.append(row)
        self.stamps[self.n] = []
        return row

    def forms(self, kind=None):
        return [r for r in self.requests if r["stream"] == "form" and kind in (None, r["kind"])]

    def prompts(self, r):
        return {"chat-several": 2, "chat-refused": 0}.get(r["kind"], 1) if r["stream"] == "form" else 1


# Written here and not read from apiforms.py.
FORM_KINDS = ("responses-text", "responses-schema", "chat-schema", "chat-schema-thinking", "chat-object", "chat-named", "chat-required",
              "responses-tool", "chat-several", "chat-penalties", "chat-budget", "chat-leaves", "chat-refused")
FORM_HELD = ("responses-schema", "chat-schema", "chat-schema-thinking", "chat-object", "chat-named", "chat-required", "responses-tool", "chat-leaves")
FORM_BESIDE = (("chat-several", 2), ("chat-penalties", 1), ("chat-budget", 1))
CALLED = {"chat-named", "chat-required", "responses-tool"}
FILLED = {"responses-schema", "chat-schema", "chat-schema-thinking"}


class ApiForms(unittest.TestCase):
    only = Rules.only

    def clean(self, s, **kw):
        rules, code = s.report(**kw)
        self.assertEqual({n: rule.state for n, rule in rules.items()}, {n: "OK" for n in (*range(1, 11), 12)}, s.out)
        self.assertEqual(code, 0, s.out)
        return rules

    def test_a_good_run_passes_and_the_other_rules_say_what_they_said_without_the_forms(self):
        s, plain = Formed(), Soak()
        self.assertGreater(min(len(s.forms(kind)) for kind in FORM_KINDS), 30)
        rules = self.clean(s)
        before, _ = plain.report()
        said = "\n".join(rules[12].lines)
        self.assertRegex(said, r"(?m)^\d+ API forms of 13 kinds, 0 with a fault, 0 that say they ran into")
        self.assertRegex(said, r"answers that hold what the prompt gave: (\d+) of \1 \(100\.0%\), at least 95%")
        self.assertIn("API forms: rule 12 judges their answers", "\n".join(rules[2].lines))
        self.assertRegex(s.out, r"(?m)^SOAK VERDICT OK \(1 OK, .*, 10 OK, 12 OK\); main card")
        # Every number about the text is the one of the run without them, but for the counts of requests and of the server.
        for n in (1, 3, 5, 6, 7, 8, 9, 10):
            ours = [x for x in rules[n].lines if not x.startswith("cuts: ")]
            self.assertEqual(ours, [x for x in before[n].lines if not x.startswith("cuts: ")], n)
        self.assertRegex("\n".join(rules[1].lines), r"the server cancelled \d+ \(rllm:requests_cancelled_total, 3\d of them API forms")

    def test_a_run_without_them_has_no_rule_12(self):
        rules, code = Soak().report()
        self.assertEqual((sorted(rules), code), (list(range(1, 11)), 0))
        self.assertNotIn("API form", rules[2].lines[0])

    def test_the_counters_of_the_prompts_have_two_for_two_answers_and_none_for_a_refusal(self):
        for kind, off in (("chat-several", -1), ("chat-refused", 1)):
            s = Formed()
            real = s.prompts
            s.prompts = lambda r: real(r) + (off if r["kind"] == kind else 0)
            rules, _ = s.report()
            self.assertEqual((rules[4].state, rules[12].state), ("MISSED", "OK"), kind)
            self.assertIn("PIPE COUNT end", " ".join(rules[4].why))

    def test_a_client_that_leaves_a_form_makes_no_cut_of_rule_1(self):
        s = Formed()
        cut = [r for r in s.requests if r["cancelled"] and r["stream"] == "cancel"]
        # The server heard 99 of the cuts of the text, and every form that was left.
        s.metrics[-1]["values"]["requests_cancelled_total"] = 99 + len(s.forms("chat-leaves"))
        for m in s.metrics[:-1]:
            m["values"]["requests_cancelled_total"] = min(99, m["values"]["requests_cancelled_total"])
        self.assertGreater(len(cut), 100)
        rules = self.only(s, 1, "NOT ENOUGH LOAD", code=3)
        self.assertIn("99 cuts, at least 100", rules[1].why)

    # How the stand-in is wrong: the kinds that show it, all of them, and what is said.
    WRONG = dict(
        json=(CALLED | FILLED | {"chat-object"}, r"no JSON"), field=(CALLED | FILLED, r"lacks (shelf|pieces)"),
        calls=(CALLED, r"2 calls and 0 characters of text, one call asked for"), one=({"chat-several"}, r"1 answers, 2 asked for"),
        taken=({"chat-refused"}, r"HTTP 200 for a schema that has to be refused with a 400"),
        broken=({"chat-refused"}, r"HTTP 500 for a schema that has to be refused with a 400"),
        last=({"responses-text", "responses-tool"}, r"the stream ended after \d+ events without its last one"),
        order=({"responses-text", "responses-tool"}, r"the events of the stream: event 3 has the number 4"),
        budget=({"chat-budget"}, r"32 tokens of reasoning, 16 allowed"), scores=({"chat-several"}, r"scores for \[0, 0\] tokens"),
        fails=(set(FORM_KINDS), r"HTTP 500"))

    def test_every_wrong_server_is_seen_in_the_kinds_that_show_it_and_before_the_load(self):
        rows, said = form_rows()
        self.assertEqual(tuple(rows), FORM_KINDS)
        self.assertIn("SOAK FORMS before the load: 13 of 13 kinds asked, 0 with a fault\n", said)
        self.assertEqual([k for k, row in rows.items() if not apiforms.full(row)], [])
        self.assertEqual({k for k, row in rows.items() if apiforms.right(row) is None}, {"chat-leaves", "chat-refused"})
        self.assertEqual({apiforms.right(row) for row in rows.values()}, {True, None})
        for how, (kinds, words) in self.WRONG.items():
            rows, said = form_rows(how)
            faults = {k: why for k, row in rows.items() if (why := apiforms.fault(row))}
            self.assertEqual(set(faults), kinds, (how, faults))
            for why in faults.values():
                self.assertRegex(why, words, how)
            self.assertIn(f"{len(kinds)} with a fault; ", said)
        # The error held the header of the key. The row holds it without.
        self.assertIn("Bearer ***", rows["chat-refused"]["error"])

    def wrong_run(self, *hows):
        for how in hows:
            kinds, words = self.WRONG[how]
            s = Formed()
            kind = sorted(kinds)[0]
            at = s.requests.index(s.forms(kind)[20])
            t = s.requests[at]["t"]
            s.requests[at] = dict(copy.deepcopy(form_rows(how)[0][kind]), id=s.requests[at]["id"], t=t, t_end=t + 1)
            for tag in ("session", "dry"):
                s.requests[at].pop(tag, None)
            if how == "taken":
                s.count()
                real = s.prompts
                s.prompts = lambda r, bad=s.requests[at]: 1 if r is bad else real(r)
            rules = self.only(s, 12)
            self.assertEqual(len(rules[12].why), 1, rules[12].why)
            self.assertRegex(rules[12].why[0], rf"^request \d+ \({kind}\): .*{words}", how)

    def test_one_broken_answer_in_two_hours_is_a_miss_of_rule_12_alone_1(self):
        self.wrong_run("json", "field", "calls", "one")

    def test_one_broken_answer_in_two_hours_is_a_miss_of_rule_12_alone_2(self):
        self.wrong_run("taken", "last", "order", "scores")

    def test_a_refusal_with_500_is_a_miss(self):
        s = Formed()
        s.forms("chat-refused")[9]["status"] = 500
        rules, code = s.report()
        self.assertEqual((rules[12].state, code), ("MISSED", 1))
        self.assertIn("HTTP 500 for a schema", rules[12].why[0])
        # And a 400 for something else, which did not try the schema.
        s = Formed()
        s.forms("chat-refused")[9]["error"] = "no such model"
        self.assertIn("a 400 that does not name multipleOf: no such model", self.only(s, 12)[12].why[0])

    def test_values_that_are_not_those_of_the_prompt_are_judged_by_their_share(self):
        s = Formed()
        told = [r for r in s.forms() if r["kind"] not in ("chat-leaves", "chat-refused")]
        most = int(len(told) * .05)
        self.assertGreater(most, 10)
        wrong = [r for r in told if r["kind"] in ("responses-schema", "chat-schema")]
        for r in wrong[:most]:
            r["choices"][0]["text"] = json.dumps(dict(article="XXX-0000", pieces=1, shelf="north"))
        rules = self.clean(s)
        self.assertIn(f"{len(told) - most} of {len(told)} (95.", "\n".join(rules[12].lines))
        wrong[most]["choices"][0]["text"] = json.dumps(dict(article="XXX-0000", pieces=1, shelf="north"))
        why = self.only(s, 12)[12].why
        self.assertEqual(len(why), 1)
        self.assertRegex(why[0], rf"^{most + 1} of {len(told)} answers do not hold what the prompt gave, at most {most}: \d+ responses-schema, \d+ chat-schema; ")
        # A kind that never holds them is found, and so it is in a short run, where every kind came four times.
        for few in (None, 4):
            s = Formed()
            for kind in FORM_KINDS:
                for r in s.forms(kind)[few or 999:]:
                    s.requests.remove(r)
            for r in s.forms("chat-named"):
                r["choices"][0]["calls"][0][1] = json.dumps(dict(article="XXX-0000", pieces=1))
            s.count()
            self.assertRegex(" ".join(s.report()[0][12].why), r"\d+ of \d+ answers do not hold what the prompt gave, at most \d+: \d+ chat-named; ")

    def test_an_answer_that_ran_into_its_limit_is_no_fault_and_does_not_count(self):
        s = Formed()
        rows = s.forms("chat-object")
        for r in rows[30:]:
            r["choices"][0].update(finish="length", text='{"article": "KR')
        self.clean(s)
        for r in rows[29:]:
            r["choices"][0].update(finish="length", text='{"article": "KR')
        self.assertEqual(self.only(s, 12, "NOT ENOUGH LOAD", code=3)[12].why, ["29 chat-object answered in full, at least 30"])
        row = dict(copy.deepcopy(form_rows()[0]["responses-schema"]), why="max_output_tokens")
        row["choices"][0].update(finish="incomplete", text="{")
        self.assertIsNone(apiforms.fault(row))
        self.assertIn("incomplete answer because of 'content_filter'", apiforms.fault(dict(row, why="content_filter")))

    def test_no_form_for_a_long_time_and_a_kind_that_was_never_asked(self):
        for a, b in ((-1, 700), (3000, 3700), (6400, 9999)):
            s = Formed(every=12)
            start = s.info["t_load_start"]
            for r in [r for r in s.forms() if start + a < r["t"] < start + b]:
                s.requests.remove(r)
            s.count()
            self.assertRegex(self.only(s, 12)[12].why[0], r"^no API form was asked for \d+ s of the load, from \d+ s on, at most 600$")
        s = Formed()
        for r in s.forms("chat-several"):
            s.requests.remove(r)
        s.count()
        self.assertEqual(self.only(s, 12)[12].why, ["never asked: chat-several"])

    def test_the_counters_of_the_server(self):
        for name, said in (("formed", "rllm:formed_requests_total"), ("extras", "rllm:extras_requests_total")):
            s = Formed()
            have = s.metrics[-1]["values"]["forms"][name]
            s.metrics[-1]["values"]["forms"][name] = have - 1
            # Only the last page counts, and a counter that fell is a miss of rule 10 as well.
            for m in s.metrics[:-1]:
                m["values"]["forms"][name] = min(m["values"]["forms"][name], have - 1)
            self.assertEqual(self.only(s, 12)[12].why, [f"{said} {have - 1}, the client sent {have}"])
        s = Formed()
        for m in s.metrics:
            m["values"]["forms"] = {}
        self.assertIn("rllm:formed_requests_total 0, the client sent", " ".join(self.only(s, 12)[12].why))

    def test_the_schemas_by_the_checker(self):
        good = dict(article="KRT-4417", pieces=23, shelf="north")
        self.assertIsNone(apiforms.misfit(apiforms.STOCK, good))
        for change, said in ((dict(pieces="23"), "pieces is no integer"), (dict(pieces=True), "pieces is no integer"), (dict(shelf="up"), "shelf is none of"),
                             (dict(more=1), "has 'more'"), (dict(article=None), "article is no string")):
            self.assertIn(said, apiforms.misfit(apiforms.STOCK, dict(good, **change)))
        self.assertIn("is no object", apiforms.misfit(apiforms.STOCK, [good]))
        self.assertIsNone(apiforms.misfit(apiforms.NUMBERS, dict(numbers=[1] * 100)))
        self.assertIn("has 99 items", apiforms.misfit(apiforms.NUMBERS, dict(numbers=[1] * 99)))
        self.assertIn("is no integer", apiforms.misfit(apiforms.NUMBERS, dict(numbers=[1] * 99 + ["1"])))

    # ---- the load
    def test_the_stream_against_the_stand_in_and_nothing_of_the_key(self):
        with FormServer() as server, patch.dict(os.environ, NINFER_KEY=KEY), contextlib.redirect_stdout(io.StringIO()) as out, \
                patch.object(soak.signal, "signal"), patch.object(soak, "text_of", return_value=""), patch.object(soak, "sample", return_value={}):
            load, order = server.load(scale=1000), []
            for name in ("long_stream", "agent_stream", "batch_stream", "cancel_stream", "short_stream", "watch_stream", "picture_stream", "sampler"):
                setattr(load, name, lambda: None)
            load.r6 = lambda name, **_: order.append((name, load.ids))
            load.r6_end = lambda: None
            self.assertEqual(load.run(2), 0)
            rows = list(load.requests.rows())
            info = json.loads((server.dir / "run.json").read_text())
            everything = "".join(p.read_text(encoding="utf-8") for p in server.dir.iterdir()) + out.getvalue()
        self.assertEqual(order, [("start", 13)])
        self.assertEqual((info["api_forms"], info["requests"]), (True, len(rows)))
        self.assertEqual(tuple(r["kind"] for r in rows[:26]), FORM_KINDS * 2)
        self.assertEqual([r["prelude"] for r in rows[:14]], [True] * 13 + [False])
        self.assertEqual([(r["kind"], why) for r in rows if (why := apiforms.fault(r))], [])
        self.assertEqual(len({r["about"]["article"] for r in rows}), len(rows))
        self.assertNotIn(KEY, everything)
        self.assertNotIn('"kind": "error"', everything)

    def test_off_by_default_and_the_other_streams_draw_the_same_numbers(self):
        with FormServer() as server, contextlib.redirect_stdout(io.StringIO()):
            loads = [server.load(api_forms=on, pictures=True) for on in (False, True)]
            loads[1].form_prelude()
            for name in ("rng", "picture_rng"):
                a, b = ([getattr(load, name).randrange(1 << 31) for _ in range(50)] for load in loads)
                self.assertEqual(a, b, name)
            self.assertEqual(loads[0].counters, loads[1].counters)
            args = argparse.Namespace(dir=server.dir, cases=server.dir, dry=True, url="x", expect="live", scale=1, seed=0, watch_every=600)
            self.assertFalse(soak.Load(args).api_forms)

    def test_every_body_is_far_below_a_block_and_the_first_of_a_seed_is_always_the_same(self):
        for kind in FORM_KINDS:
            a, b = (apiforms.body_of(kind, apiforms.fact(random.Random("x")), 7) for _ in range(2))
            self.assertEqual(a, b)
            self.assertLess(len(json.dumps(a[1])), 2048)
            self.assertEqual(a[0], "/v1/responses" if kind.startswith("responses-") else "/v1/chat/completions")

    # ---- a short run
    def test_a_short_run_may_have_few_forms_and_no_other_reason(self):
        text = "".join(f"SOAK RULE {n} OK: x\n" for n in range(1, 12)) + "SOAK RULE 12 {}\nSOAK VERDICT NOT EVIDENCE: x\n"
        for said, right in (("OK: API forms", True), ("NOT ENOUGH LOAD: API forms: 4 chat-schema-thinking answered in full, at least 30; "
                                                      "3 chat-refused answered in full, at least 30", True),
                            ("NOT ENOUGH LOAD: API forms: 0 chat-object answered in full, at least 30", False),
                            ("MISSED: API forms: request 9 (chat-object): the answer: no JSON: '{'", False),
                            ("MISSED: API forms: never asked: chat-several", False), ("NOT JUDGED: API forms: no /metrics", False)):
            self.assertEqual(all(ok for ok, _ in soak.short_verdict(text.format(said))), right, said)
        self.assertEqual(soak.short_verdict(text.replace("SOAK RULE 12 {}\n", "")), [(False, "rule 12 is not in the report")])


if __name__ == "__main__":
    unittest.main()
