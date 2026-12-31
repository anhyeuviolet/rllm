"""versus.py without a card: the rule for noise on made-up rows, each measured thing damaged once, whole
passes against stand-ins of both engines (stub_server.py; rllm-server --fake when it is built), and
on Linux versus.sh with stand-ins for docker and nvidia-smi.

python -B test_versus.py            # RLLM_FAKE_SERVER, RLLM_FAKE_CKPT as in test_long_soak.py
"""
import contextlib
import copy
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import speed  # noqa: E402
import stub_server  # noqa: E402
import test_long_soak  # noqa: E402
import versus  # noqa: E402

HERE = Path(__file__).resolve().parent
RAN = dict(rllm=dict(engine="rllm", flags=["--mtp"]), vllm=dict(engine="vllm", flags=["--speculative-config"]), nightly=dict(engine="nightly"), arrival=dict(engine="arrival"), other=dict(engine="other"))
ORDER = (("rllm", 1), ("vllm", 1), ("vllm", 2), ("rllm", 2))


def small_cases(dry=True):
    """cases.json by `build`, from made-up token IDs of small sizes."""
    rng = random.Random(7)
    ids = lambda n: [rng.randrange(100, 90_000) for _ in range(n)]  # noqa: E731
    singles = [dict(name=n, prompt=ids(40), max_tokens=300) for n in speed.SHORT]
    singles += [dict(name=n, prompt=ids(size), max_tokens=256, ignore_end=True)
                for n, size in (("long", 7163), ("long_220k", 9214), ("long_255k", 11_273))]
    batch = [dict(name="short", prompts=[ids(290) for _ in range(4)]), dict(name="long", prompts=[ids(7150) for _ in range(4)])]
    agent = dict(head=ids(2500), pool=ids(40_000), calls=[ids(20) for _ in range(8)], close=ids(4), after=ids(5))
    agents = {label: {ask: ids(n) for ask in versus.ASKS} for label, n in (("16K", 4000), ("64K", 8000))}
    return versus.build(singles, batch, agent, agents, dry)


def made_rows(gain=None, noise=.004, tokens=2.3, orders=ORDER):
    """Rows of a whole session: rllm is `gain` (or gain(case, measure)) times as good as vLLM everywhere."""
    gain = gain if callable(gain) else (lambda case, m, g=gain or 1.1: g)
    rng, rows, t = random.Random(2), [], 1000
    for engine, number in orders:
        def f(case, m, base, better=1):
            g = gain(case, m) if engine == "rllm" else 1
            return base * (g if better > 0 else 1 / g) * (1 + rng.gauss(0, noise))

        def add(case, kind, group, cold, **values):
            nonlocal t
            t += 1
            rows.append({"engine": engine, "pass": number, "case": case, "kind": kind, "set": group, "cold": cold, "cases_sha256": "c",
                         "session": "s", "t": t, "dry": False, "ran": RAN[engine], "tokens_per_round": tokens, **values})
        for case in ("code", "explain", "story", "long", "long_220k", "long_255k"):
            for seed in range(5):
                cold = case.startswith("long")
                add(case, "one", "r6", cold, seed=seed, prompt=88_000 if cold else 40, cached=0, tokens=500, ttft=5,
                    read=f(case, "read", 16_000), decode=f(case, "decode", 220))
        for case in ("edit_16K", "tool_16K", "edit_64K", "tool_64K", "review_64K"):
            for seed in range(3):
                add(case, "one", "agent", True, seed=seed, prompt=16_000, cached=32, tokens=900, read=16_000,
                    ttft=f(case, "ttft", 1, -1), decode=f(case, "decode", 220))
        for case, group, sizes in (("short", "sessions", (1, 2, 3, 4)), ("86K", "sessions", (1, 2, 3, 4)),
                                   ("agent16K", "agent", (1, 2, 4)), ("agent64K", "agent", (1, 2, 4))):
            for r in range(2):
                for k in sizes:
                    add(case, "many", group, case != "short", sessions=k, round=r, wall=f(case, "wall", 30, -1), total=1,
                        each=[dict(prompt=86_000, cached=0, tokens=1000, decode=100, ttft=1)] * k,
                        slowest=f(case, "slowest", 100), all_first=f(case, "all_first", 9, -1))
        for n in range(3):
            add("talk", "talk", "agent", True, talk=n, turns=[
                dict(prompt=4000 * (i + 1), cached=4000 * i, tokens=256, ttft=f("talk", "ttft", .3, -1), decode=f("talk", "decode", 220))
                for i in range(8)])
    return rows


class Rules(unittest.TestCase):
    def report(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for key in dict.fromkeys((r["engine"], r["pass"]) for r in rows):
                path = Path(tmp) / f"{key[0]}-{key[1]}.log"
                path.write_text("".join(f"VS {json.dumps(r)}\n" for r in rows if (r["engine"], r["pass"]) == key), encoding="utf-8")
                paths.append(str(path))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = versus.main(["report", *paths, "--json", f"{tmp}/r.json"])
            text = out.getvalue()
            got = json.loads(Path(tmp, "r.json").read_text(encoding="utf-8"))
        if os.environ.get("SHOW_DAMAGE"):
            print(f"\n== {self._testMethodName}, exit {code}", *(x[:420] for x in text.splitlines() if x.startswith(("VERDICT", "VERSUS DATA"))),
                  sep="\n", file=sys.stderr)
        return got["verdicts"], code, text

    def test_faster_everywhere(self):
        verdicts, code, text = self.report(made_rows(1.1))
        self.assertEqual((verdicts, code), ({"ALL-CASES": "OK", "MAIN-CASES": "OK", "AGENTS": "OK"}, 0), text)
        self.assertIn("17 wins, 0 losses", text)
        self.assertIn("order rllm vllm vllm rllm", text)
        self.assertIn('VERSUS RAN rllm: {"engine": "rllm", "flags": ["--mtp"]}', text)
        self.assertIn("2.30 / 2.30", text)

    def test_one_case_slower(self):
        """story is in ALL-CASES and not in MAIN-CASES."""
        verdicts, code, text = self.report(made_rows(lambda c, m: .95 if c == "story" else 1.1))
        self.assertEqual((verdicts["ALL-CASES"], verdicts["MAIN-CASES"], code), ("MISSED", "OK", 1), text)
        self.assertRegex(text, r"losses: story decode 0\.9")
        verdicts, _, _ = self.report(made_rows(lambda c, m: .95 if c == "short" else 1.1))
        self.assertEqual((verdicts["ALL-CASES"], verdicts["MAIN-CASES"]), ("MISSED", "MISSED"))

    def test_a_win_smaller_than_the_spread_is_no_win(self):
        verdicts, code, text = self.report(made_rows(lambda c, m: 1.02 if c == "code" else 1.5, noise=.05))
        self.assertEqual((verdicts["MAIN-CASES"], code), ("NOT DECIDED", 4), text)
        self.assertRegex(text, r"\| code \| .* \| not decided \|")
        verdicts, code, _ = self.report(made_rows(lambda c, m: 1.007 if c == "code" else 1.5, noise=.0001))
        self.assertEqual((verdicts["MAIN-CASES"], code), ("NOT DECIDED", 4), "the least spread of 1%")

    def test_a_drift_between_the_passes_widens_the_spread(self):
        rows = made_rows(1.06, noise=.001)
        for r in rows:
            if (r["engine"], r["pass"], r["case"]) == ("vllm", 2, "long"):
                r["read"] *= .9                  # the second vLLM read 10% slower: a win of 6% says nothing
        verdicts, code, text = self.report(rows)
        self.assertEqual(verdicts["ALL-CASES"], "NOT DECIDED", text)
        self.assertRegex(text, r"\| long \| tok/s read .* 1[0-9]\.\d% .* not decided")

    def test_one_pass_decides_nothing(self):
        verdicts, code, text = self.report(made_rows(1.5, orders=ORDER[:2]))
        self.assertEqual((verdicts["ALL-CASES"], code), ("NOT DECIDED", 4))
        self.assertIn("one pass", text)

    def test_times_are_better_when_shorter(self):
        verdicts, code, text = self.report(made_rows(lambda c, m: .9 if m == "ttft" else 1.1))
        self.assertEqual((verdicts["ALL-CASES"], verdicts["AGENTS"], code), ("OK", "MISSED", 0), text)
        self.assertRegex(text, r"talk turns_ttft 0\.9")

    def test_data_that_is_no_comparison(self):
        def damaged(change):
            rows = copy.deepcopy(made_rows(1.1))
            change(rows)
            verdicts, code, text = self.report(rows)
            self.assertEqual(code, 1, text)
            self.assertNotEqual(verdicts["ALL-CASES"], "OK")
            return text
        self.assertIn("different cases", damaged(lambda rows: rows[0].update(cases_sha256="d")))
        self.assertIn("different sessions", damaged(lambda rows: rows[0].update(session="other")))
        self.assertIn("did not run the same", damaged(lambda rows: rows[0].update(ran=dict(flags=[]))))
        self.assertIn("not as many rows", damaged(lambda rows: rows.pop(3)))
        self.assertIn("not a cold prompt", damaged(lambda rows: next(r for r in rows if r["case"] == "long").update(cached=80_000)))
        self.assertIn("wrong passcode", damaged(lambda rows: next(r for r in rows if r["case"] == "long").update(passcode_ok=False)))

    def test_only_some_cases_meet_no_criterion(self):
        verdicts, code, text = self.report([r for r in made_rows(1.5) if r["case"] in ("code", "short")])
        self.assertEqual((verdicts["ALL-CASES"], code), ("NOT DECIDED", 4), text)
        self.assertIn("of 17 measures", text)

    def test_the_nightly_is_information(self):
        rows = made_rows(1.1) + [dict(r, engine="nightly", ran=RAN["nightly"], decode=9000) if "decode" in r else dict(r, engine="nightly", ran=RAN["nightly"])
                                 for r in made_rows(1.1) if r["engine"] == "vllm"]
        verdicts, code, text = self.report(rows)
        self.assertEqual(code, 0, text)
        self.assertIn("rllm against nightly (information, not judged)", text)

    def test_temperature_0_has_no_verdict(self):
        rows = made_rows(1.1)
        verdicts, code, text = self.report([dict(r, greedy=True) for r in rows])
        self.assertEqual((set(verdicts.values()), code), ({"NOT JUDGED"}, 4), text)
        self.assertIn("VERDICT ALL-CASES NOT JUDGED (temperature 0)", text)
        self.assertNotIn("DATA WRONG", text)
        # One side alone, and beside rows from before the key.
        for theirs in (dict(greedy=False), {}):
            verdicts, code, text = self.report([dict(r, greedy=True) if r["engine"] == "rllm" else dict(r, **theirs) for r in rows])
            self.assertEqual((set(verdicts.values()), code), ({"NOT JUDGED"}, 1), text)
            self.assertIn("some rows are drawn at temperature 0", text)
        verdicts, code, _ = self.report([dict(r, greedy=False) for r in rows])
        self.assertEqual((verdicts["ALL-CASES"], code), ("OK", 0))

    def test_whole_answers_and_the_waiting_prompts_are_information(self):
        rows, before = made_rows(1.1), self.report(made_rows(1.1))
        self.assertNotIn("INFORMATION", before[2])      # rows from before 2026-12-26 have no `last` here
        for r in rows:
            if r["kind"] == "many":
                late = 3 if r["engine"] == "rllm" else 5
                r["each"] = [dict(x, last=late + i) for i, x in enumerate(r["each"])]
        for engine, number in ORDER:
            mine = next(r for r in rows if (r["engine"], r["pass"]) == (engine, number))
            waits = (12., 17., 12.4) if engine == "rllm" else (17., 20., 19.)
            rows.append({**{k: mine[k] for k in ("engine", "pass", "cases_sha256", "session", "dry", "ran")}, "case": "waiting", "kind": "queue",
                         "set": "queue", "cold": True, "round": 0, "t": 9000 + number, "wall": 25., "after": [0, 1., .3], "tokens_per_round": 2.,
                         "each": [dict(prompt=p, cached=0, tokens=200, decode=90., ttft=t) for p, t in zip((220_000, 86_354, 3000), waits)]})
        verdicts, code, text = self.report(rows)
        # Nothing of it is judged.
        self.assertEqual((verdicts, code), before[:2], text)
        self.assertIn("| 86K x3 | 1000 | 3.00 / 4.00 / 5.00 | 5.00 / 6.00 / 7.00 | 1.500 |", text)
        self.assertIn("| Engine | 220000 tokens | 86354 tokens | 3000 tokens |", text)
        self.assertIn("| rllm | 12.00 (12.00..12.00) | 17.00 (17.00..17.00) | 12.40 (12.40..12.40) | 25.00 (25.00..25.00) | yes |", text)
        # Its faults stay with it: a prompt found in the cache, a request that failed, a row that is missing.
        broken = copy.deepcopy(rows)
        broken[-1]["each"][2]["cached"] = 2048
        broken[-2].update(each=[], wall=None, error="waiting x3: session 1: HTTP 500")
        for change in (broken, rows[:-1]):
            again = self.report(change)
            self.assertEqual(again[:2], before[:2], again[2])
        text = self.report(broken)[2]
        self.assertIn("WAITING NOT COLD: rllm pass 2 round 0: 2048 of 3000 tokens of prompt 2 cached", text)
        self.assertIn("WAITING FAILED, not counted: vllm pass 2 round 0: waiting x3: session 1: HTTP 500", text)
        rows[-1]["each"][0]["ttft"] = 1.2                # read before the last one came
        self.assertRegex(self.report(rows)[2], r"\| rllm \| .* \| NO \|")


class AfterReading(unittest.TestCase):
    def rows(self, rounds, ours=90., theirs=100., passes=2):
        out = []
        for engine, speed_of in (("rllm", ours), ("vllm", theirs)):
            for number in range(passes):
                for r in range(rounds):
                    # The round is as fast or slow for both. The first to generate is slow while the other prompts are read.
                    by = 1 + r / 10
                    each = [dict(ttft=1., last=30., decode=20., tokens=1000), dict(ttft=4., last=14., decode=speed_of * by, tokens=1000)]
                    out.append(dict(engine=engine, kind="many", case="agent16K", sessions=2, round=r, each=each, **{"pass": number}))
        return out

    def test_only_the_session_that_was_read_last_counts(self):
        found = versus.after_reading(self.rows(3))
        self.assertEqual({e: sorted(round(v) for v in got.values()) for (_, e), got in found.items()},
                         {"rllm": [90, 99, 108], "vllm": [100, 110, 120]})

    def test_what_a_round_has_of_its_own_does_not_widen_the_interval(self):
        found = versus.after_reading(self.rows(24))
        (ours, theirs) = (next(v for (_, e), v in found.items() if e == engine) for engine in ("rllm", "vllm"))
        *ratios, rounds = versus.paired(ours, theirs)
        self.assertEqual(rounds, 24)
        for got in ratios:
            self.assertAlmostEqual(got, .9)

    def test_the_interval_holds_the_ratio_and_grows_with_the_noise(self):
        rng, widths = random.Random(3), []
        for noise in (.02, .2):
            ours, theirs = ({(n, 3): 100 * math.exp(rng.gauss(0, noise)) for n in range(24)} for _ in range(2))
            ratio, least, most, _ = versus.paired(ours, theirs)
            self.assertTrue(least < ratio < most)
            widths.append(most - least)
        self.assertGreater(widths[1], 4 * widths[0])

    def test_few_rounds_have_no_interval_and_other_rounds_no_ratio(self):
        self.assertEqual(versus.paired({(0, 3): 90., (1, 3): 90.}, {(0, 3): 100., (1, 3): 100.})[1:], (None, None, 2))
        self.assertEqual(versus.paired({(0, 3): 90.}, {(1, 3): 100.}), (None, None, None, 0))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            versus.show_after_reading(self.rows(2), ["rllm", "vllm"])
        self.assertIn("| agent16K x2 | 2 | 94.5 | 105.0 | 0.900 (too few, 2 rounds) |", out.getvalue())

    def test_rounds_in_which_another_request_was_last_are_no_pair(self):
        ours, theirs = {(n, 3): 90. for n in range(20)}, {(n, 3 if n < 12 else 2): 100. for n in range(20)}
        self.assertEqual(versus.paired(ours, theirs)[3], 12)

    def test_every_round_of_agents_has_other_requests_and_seeds(self):
        sent = []
        run = versus.Pass(dict(dry=False, cases=[]), "http://x", "rllm", 1, 1)
        got = lambda: dict(ttft=1., last=2., decode=9., tokens=9)  # noqa: E731
        with mock.patch.object(versus, "send", lambda url, prompt, seed, most, end: (sent.append((prompt[0], seed)), ("", got()))[1]):
            case = dict(name="agent16K", kind="many", set="agent", prompts=[[1], [2], [3], [4]], sessions=[4], rounds=24, max_tokens=9, cold=False)
            list(run.many(case))
            self.assertEqual(len(set(sent)), 96)
            self.assertEqual(sorted(sent[:4]), [(1, 0), (2, 1), (3, 2), (4, 3)])
            # The last session: each request in as many rounds.
            self.assertEqual(sorted(p for p, seed in sent if seed % 4 == 3), [1] * 6 + [2] * 6 + [3] * 6 + [4] * 6)
            sent.clear()
            list(run.many(dict(case, set="sessions", rounds=2)))
            self.assertEqual(len(set(sent)), 4)


class Cases(unittest.TestCase):
    def test_the_agent_prompts(self):
        class Tok:
            def apply_chat_template(self, messages, tools, **more):
                self.seen = more
                text = json.dumps(tools) + "".join(f"<{m['role']}>{m['content'] or ''}{json.dumps(m.get('tool_calls', ''))}" for m in messages)
                return [ord(c) for c in text[:12]] + [hash(text[i:i + 8]) % 90_000 for i in range(0, len(text), 8)]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "crates/a/src"
            src.mkdir(parents=True)
            for i in range(40):
                (src / f"m{i:02}.rs").write_text(f"fn f{i}() {{}}\n" * 120, encoding="utf-8")
            tok = Tok()
            got = versus.agent_prompts(tok, Path(tmp), 4000)
        self.assertEqual(set(got), {"edit", "tool", "review", "compile"})
        self.assertTrue(all(3700 < len(p) < 4300 for p in got.values()))
        self.assertTrue(tok.seen["enable_thinking"])

    def test_prompts_puts_the_parts_together(self):
        """`prompts` with a made-up tokenizer: the parts are those of soak.prompts, which its own tests check."""
        made = small_cases()

        def parts(out, sample=None, tok=None):
            out.mkdir(parents=True)
            by = {c["name"]: c for c in made["cases"]}
            (out / "speed.json").write_text(json.dumps([dict(name=n, prompt=by[n]["prompt"], max_tokens=9, dry=True) for n in ("code", "long")]))
            (out / "batch_speed.json").write_text(json.dumps([dict(name="short", prompts=by["short"]["prompts"], dry=True)]))
            (out / "soak.json").write_text(json.dumps(dict(agent=dict(head=[1] * 2100, pool=[2] * 40_000, calls=[[3]], close=[4], after=[5]))))
        real, versus.soak.prompts, versus.agent_prompts = (versus.soak.prompts, versus.agent_prompts), parts, lambda tok, src, n: dict.fromkeys(versus.ASKS, [7] * n)
        os.environ["RLLM_SIZE"] = "dry"
        try:
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                versus.prompts(Path(tmp), Path(tmp), None, tok=object())
                got = json.loads(Path(tmp, "cases.json").read_text())
        finally:
            versus.soak.prompts, versus.agent_prompts = real
            del os.environ["RLLM_SIZE"]
        self.assertTrue(got["dry"])
        self.assertEqual([c["name"] for c in got["cases"]], ["code", "long", "short", "edit_16K", "tool_16K", "agent16K", "edit_64K",
                                                               "tool_64K", "review_64K", "agent64K", "talk"])

    def test_the_prompts_that_wait(self):
        for dry in (True, False):
            case = next(c for c in small_cases(dry)["cases"] if c["name"] == "waiting")
            self.assertEqual([len(p) for p in case["prompts"]], [9214, 7150, 3000])
            self.assertEqual((case["max_tokens"], case["rounds"]), (versus.speed.DRY_TOKENS, 1) if dry else (200, 2))

    def test_the_turns_of_the_talk_grow(self):
        turns = next(c for c in small_cases(False)["cases"] if c["kind"] == "talk")["turns"]
        self.assertEqual(len(turns), 8)
        for a, b in zip(turns, turns[1:]):
            self.assertEqual(a[:-9], b[:len(a) - 9])     # all but the closing and the opening of the answer


class Passes(unittest.TestCase):
    """Real passes over HTTP."""

    def serve(self, *flags):
        server = stub_server.serve(["--port", "0", *map(str, flags)])
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def one(self, url, engine, number, cases, only=None, tmp=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            versus.Pass(cases, url, engine, number, RAN[engine], digest="c").run(only)
        return [json.loads(x[3:]) for x in out.getvalue().splitlines()]

    def setUp(self):
        self.env = {k: os.environ.get(k) for k in ("RLLM_SESSION",)}
        os.environ["RLLM_SESSION"] = "test"

    def tearDown(self):
        if self.env["RLLM_SESSION"] is None:
            os.environ.pop("RLLM_SESSION")

    def test_two_passes_of_each(self):
        cases = small_cases()
        rows = []
        for engine, number in ORDER:
            fast = 3 if engine == "rllm" else 1
            rows += self.one(self.serve("--engine", engine, "--accept", 1.5, "--read", 2e5 * fast, "--draw", 500 * fast), engine, number, cases)
        self.assertEqual(versus.wrong_data(rows), [])
        by = {versus.label(r): r for r in rows}
        # Tokens by the usage, although an event holds several.
        self.assertEqual(by["long"]["tokens"], 256)
        self.assertLess(by["long"]["events"], 150)
        self.assertGreater(by["long"]["tokens_per_round"], 1.8)
        self.assertLess(by["long"]["tokens_per_round"], 3)
        self.assertEqual(by["86K x4"]["sessions"], 4)
        self.assertEqual([t["cached"] > 0 for t in by["talk"]["turns"]][1:], [True] * 7)
        self.assertEqual(by["talk"]["ran"], RAN["rllm"])
        self.assertEqual([x["prompt"] for x in by["waiting"]["each"]], [9214, 7150, 3000])
        self.assertGreater(by["waiting"]["wall"], sum(versus.WAITING_AFTER))
        judged = {(versus.label(r), m): j for r, m, j in versus.table(rows, "vllm")}
        # Real time on a busy machine: the ratio is checked, the verdict on made-up rows above.
        self.assertGreater(judged["long", "decode"]["ratio"], 1.5, judged["long", "decode"])
        self.assertNotEqual(judged["long", "decode"]["verdict"], "loss")

    def test_both_engines_get_the_same_prompts(self):
        sent = {}
        real = versus.send

        def spy(url, prompt, *more):
            sent.setdefault(url, []).append((tuple(prompt), *more))
            return real(url, prompt, *more)
        cases = small_cases()
        urls = [self.serve("--engine", e, "--draw", 1e5) for e in ("rllm", "vllm")]
        versus.send = spy
        try:
            for url, e in zip(urls, ("rllm", "vllm")):
                self.one(url, e, 1, cases)
        finally:
            versus.send = real
        self.assertEqual(*(sorted(sent[u], key=str) for u in urls))
        long = [p for p, *_ in sent[urls[0]] if len(p) == 7163]
        self.assertEqual(len(set(long)), len(long), "no cold prompt twice")

    def test_a_server_without_counters_and_one_that_fails(self):
        cases = small_cases()
        rows = self.one(self.serve("--draw", 1e5), "rllm", 1, cases, {"code"})
        self.assertIsNone(rows[0]["tokens_per_round"])
        with tempfile.TemporaryDirectory() as tmp:
            control = Path(tmp) / "c.json"
            control.write_text('{"fail": true}')
            # `waiting` says so in its row, and the pass goes on.
            real, versus.Pass.run = versus.Pass.run, lambda self, only: [print("VS", json.dumps(r)) for c in cases["cases"] if c["name"] in only
                                                                          for r in getattr(self, c["kind"])(c)]
            try:
                row, = self.one(self.serve("--control", control), "rllm", 1, cases, {"waiting"})
            finally:
                versus.Pass.run = real
            self.assertEqual((row["each"], row["wall"]), ([], None))
            self.assertIn("HTTP 500", row["error"])
            with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
                self.one(self.serve("--control", control), "rllm", 1, cases)

    @unittest.skipUnless(test_long_soak.FAKE and test_long_soak.FAKE_CKPT, "RLLM_FAKE_SERVER and RLLM_FAKE_CKPT")
    def test_against_rllm_server_fake(self):
        port = test_long_soak.port()
        p = subprocess.Popen([test_long_soak.FAKE, test_long_soak.FAKE_CKPT, "--fake", "--listen", f"127.0.0.1:{port}"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            versus.wait(f"http://127.0.0.1:{port}", 30)
            rows = self.one(f"http://127.0.0.1:{port}", "rllm", 1, small_cases(), {"code", "long", "short", "talk"})
        finally:
            p.kill()
            p.wait()
        self.assertEqual({versus.label(r) for r in rows}, {"code", "long", "talk", "short x1", "short x2", "short x3", "short x4"})


DOCKER = r'''#!/usr/bin/env bash
# docker: a server is a stand-in on a port of its own name, the client runs on this host.
S=$STUB_STATE
echo "docker $*" >> "$S/docker.log"
case $1 in
    image) case "$*" in *missing*) exit 1 ;; esac; echo "sha256:$(echo "${@: -1}" | cksum | cut -d' ' -f1)" ;;
    inspect) if [[ -e $S/${@: -1}.pid ]] && kill -0 "$(cat "$S/${@: -1}.pid")" 2> /dev/null; then echo true; else echo false; fi ;;
    logs) echo "log of $2" ;;
    stop) kill "$(cat "$S/${@: -1}.pid")" ;;
    rm) kill -KILL "$(cat "$S/${@: -1}.pid")" 2> /dev/null; exit 0 ;;
    run)
        args=("$@") name='' net='' out=''
        for ((i = 0; i < ${#args[@]}; i++)); do
            case ${args[i]} in --name) name=${args[i + 1]} ;; --network) net=${args[i + 1]} ;; *:/out) out=${args[i]%:/out} ;; esac
        done
        case "$*" in
            *" -d "*)
                if [[ "$*" == *"--entrypoint vllm"* ]]; then engine=vllm fast=$STUB_VLLM; else engine=rllm fast=$STUB_RLLM; fi
                if [[ -n ${STUB_DIES:-} && $engine == "$STUB_DIES" ]]; then echo 999999 > "$S/$name.pid"; exit 0; fi
                port=$((20000 + RANDOM % 20000))
                echo $port > "$S/$name.port"
                "$STUB_PYTHON" -B "$STUB_REF/stub_server.py" --port $port --engine $engine --accept 1.5 --read 2e5 --draw "$fast" \
                    > "$S/$name.out" 2>&1 < /dev/null &
                echo $! > "$S/$name.pid" ;;
            *sha256sum*) echo "f00d  /target/release/rllm-server" ;;
            *"versus.py prompts"*) cp "$STUB_CASES" "$out/cases.json" ;;
            *"versus.py http"*)
                more=()
                seen=''
                for a in "${args[@]}"; do
                    if [[ $a == http ]]; then seen=1; fi
                    if [[ -n $seen ]]; then more+=("${a/#\/out/$out}"); fi
                done
                exec "$STUB_PYTHON" -B "$STUB_REF/versus.py" "${more[@]}" --url "http://127.0.0.1:$(cat "$S/${net#container:}.port")" ;;
        esac ;;
esac
'''


@unittest.skipUnless(test_long_soak.ON_LINUX, "bash and flock of a Linux host")
class Script(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        d = self.dir = Path(self.tmp.name)
        (d / "bin").mkdir()
        (d / "stub").mkdir()
        for name, text in (("docker", DOCKER), ("nvidia-smi", "#!/usr/bin/env bash\nexit 0\n")):
            (d / "bin" / name).write_text(text)
            (d / "bin" / name).chmod(0o755)
        (d / "cases.json").write_text(json.dumps(small_cases()))
        self.env = dict(os.environ, PATH=f"{d / 'bin'}:{os.environ['PATH']}", HOME=str(d), STUB_STATE=str(d / "stub"), STUB_REF=str(HERE),
                        STUB_PYTHON=sys.executable, STUB_CASES=str(d / "cases.json"), STUB_RLLM="1500", STUB_VLLM="900", RLLM_NO_BUILD="1",
                        RLLM_RESULTS=str(d / "results"), RLLM_SERVER_FLAGS="--mtp --made-up 3")
        for name in ("RLLM_SESSION", "RLLM_ORDER", "RLLM_SIZE", "RLLM_ONLY"):
            self.env.pop(name, None)

    def versus(self, **env):
        done = subprocess.run(["bash", str(HERE.parent / "versus.sh"), "GPU-main"], env=dict(self.env, **env), capture_output=True, text=True, timeout=300)
        return done.returncode, done.stdout + done.stderr

    def test_a_dry_session(self):
        code, text = self.versus(RLLM_ORDER="rllm vllm nightly nightly vllm rllm", RLLM_ONLY="code,short,talk")
        self.assertEqual(code, 5, text)
        self.assertIn("order rllm vllm nightly nightly vllm rllm", text)
        self.assertRegex(text, r'VERSUS RAN rllm: .*"sha256": "f00d".*"--mtp", "--made-up", "3"')
        docker = (self.dir / "stub/docker.log").read_text()
        served = [x for x in docker.splitlines() if " -d " in x]
        self.assertEqual(len(served), 6)
        vllm = served[1]
        # The configuration of the service, flag by flag.
        for flag in ("--max-model-len 262144", "--max-num-seqs 4", "--gpu-memory-utilization 0.98", "--enable-prefix-caching",
                     "--enable-prompt-tokens-details", "--disable-flashinfer-autotune", "--kv-cache-dtype nvfp4",
                     "--attention-config.indexer_kv_dtype fp8",
                     '--speculative-config {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}',
                     "--reasoning-parser qwen4", "--tool-call-parser qwen4", "--enable-auto-tool-choice",
                     '--override-generation-config {"min_p": 0.05}', '--limit-mm-per-prompt {"image":1,"video":0}', "vllm/vllm-openai:qwen4 "):
            self.assertIn(flag, vllm)
        self.assertNotIn("--no-enable-prefix-caching", vllm)
        self.assertIn("nightly-82b5942db880fba1fd35c972430a595aee493556", served[2])
        self.assertTrue(all("--network none" in x for x in served))

    def test_the_order_of_arrival_beside_our_own(self):
        code, text = self.versus(RLLM_ORDER="rllm arrival vllm vllm arrival rllm", RLLM_ONLY="waiting")
        self.assertEqual(code, 5, text)
        served = [x for x in (self.dir / "stub/docker.log").read_text().splitlines() if " -d " in x]
        self.assertEqual(["--read-order arrival" in x for x in served], [False, True, False, False, True, False])
        self.assertTrue(all("/target/release/rllm-server" in served[i] for i in (0, 1, 4, 5)))
        self.assertRegex(text, r"\| arrival \| \d")
        self.assertRegex(text, r"\| rllm \| \d")

    def test_two_versions_side_by_side(self):
        code, text = self.versus(RLLM_ORDER="rllm other vllm vllm other rllm", RLLM_OTHER_IMAGE="tiny-rllm:before", RLLM_SIZE="dry")
        self.assertEqual(code, 5, text)
        served = [x for x in (self.dir / "stub/docker.log").read_text().splitlines() if " -d " in x]
        self.assertEqual(["tiny-rllm:before" in x for x in served], [False, True, False, False, True, False])
        self.assertEqual(["/opt/rllm/rllm-server" in x for x in served], [False, True, False, False, True, False])
        self.assertIn("rllm against other (information, not judged)", text)
        # What each reads next is on its command line and in its rows. An order of the user's own stands alone.
        for engine, name in (("rllm", "between"), ("other", "short")):
            self.assertRegex(text, rf'VERSUS RAN {engine}: .*"--read-order", "{name}"')
        self.assertEqual([re.findall("--read-order ([a-z]+)", x) for x in served],
                         [["between"], ["short"], [], [], ["short"], ["between"]])
        (self.dir / "stub/docker.log").unlink()
        code, text = self.versus(RLLM_ORDER="rllm other vllm arrival", RLLM_OTHER_IMAGE="tiny-rllm:before", RLLM_SIZE="dry",
                                 RLLM_SERVER_FLAGS="--read-order between --mtp")
        self.assertEqual(code, 5, text)
        served = [x for x in (self.dir / "stub/docker.log").read_text().splitlines() if " -d " in x]
        self.assertEqual([re.findall("--read-order ([a-z]+)", x) for x in served], [["between"], ["between"], [], ["between", "arrival"]])

    def test_the_other_version_needs_its_image(self):
        code, text = self.versus(RLLM_ORDER="rllm other vllm", RLLM_SIZE="dry")
        self.assertEqual(code, 2, text)
        self.assertIn("RLLM_OTHER_IMAGE", text)

    def test_an_order_that_the_report_cannot_judge(self):
        # 2026-12-25: a dry run of "nightly rllm" measured everything and then died in the report.
        for order, missing in (("nightly rllm", "vllm"), ("vllm nightly", "rllm")):
            code, text = self.versus(RLLM_ORDER=order, RLLM_SIZE="dry")
            self.assertEqual(code, 2, text)
            self.assertIn(f"RLLM_ORDER needs {missing}, also in a dry run: {order}", text)
        self.assertFalse((self.dir / "stub/docker.log").exists())

    def test_a_server_that_ends_and_a_missing_image(self):
        code, text = self.versus(STUB_DIES="vllm", RLLM_ONLY="code")
        self.assertEqual(code, 1, text)
        self.assertIn("MISSED vllm pass 1", text)
        code, text = self.versus(RLLM_VLLM_IMAGE="missing:1")
        self.assertEqual(code, 1)
        self.assertIn("no image missing:1", text)
        self.assertNotRegex(text, re.compile("^###", re.M))


if __name__ == "__main__":
    assert shutil                                # used by the stand-ins of test_long_soak
    unittest.main()
