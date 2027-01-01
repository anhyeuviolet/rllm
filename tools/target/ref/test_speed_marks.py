"""speed.py and batch_speed.py: the hard marks, the session checked by the machine, dry runs, and how they, versus.py and soak.py ask a
server. Without a card: made-up logs, a made-up server.

    python3 -B tools/target/ref/test_speed_marks.py

The tests of server.sh are in test_server_shell.py (Linux only).
"""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_speed  # noqa: E402
import front_metrics  # noqa: E402
import soak  # noqa: E402
import speed  # noqa: E402
import versus  # noqa: E402

CASES = (*speed.SHORT, *speed.LONG)
SESSION = "rllm-20261219T101500Z-4242"
START = "2026-12-19T10:15:00Z"
INSIDE = 1797675600.0   # 2026-12-19T10:20:00Z
# The words and sizes of a dry run, written out here and not taken from the tools.
LONG_DRY = {"long": (210, 7163), "long_220k": (269, 9214), "long_255k": (329, 11273)}
DRY_TOKENS = 256
DRY_LONG_LINES = 208
BLOCK = 2048
ONE_CARD = "ONE CARD: the targets of the project are not judged on one card"
DRY_END = "DRY RUN: not evidence"
MIXED = "MIXED: dry and real rows"
STATES = ("live", "off", "absent", "busy", "too_small", "failed", "dead", "hung", "reviving")


def run(call, *args):
    """(the code it ended with, or what it returned; what it printed, one string)."""
    with patch("builtins.print") as printed:
        try:
            got = call(*args)
        except SystemExit as stopped:
            got = stopped.code
    return got, "\n".join(" ".join(map(str, c.args)) for c in printed.call_args_list)


def speed_main(*args):
    with patch("sys.argv", ["speed.py", *map(str, args)]):
        return run(speed.main)


def batch_main(*args):
    with patch("sys.argv", ["batch_speed.py", *map(str, args)]):
        return run(batch_speed.main)


class Logs(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.env = patch.dict(os.environ, {k: v for k, v in os.environ.items()
                                           if k not in ("RLLM_SESSION", "RLLM_SESSION_FILE", "RLLM_SIZE")}, clear=True)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.folder.cleanup()

    def write(self, name, lines):
        path = self.root / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def session(self, done=None, name=SESSION, start=START):
        return self.write(f"{name}.txt", [f"SESSION_START {start}"] + ([f"SESSION_DONE rc=0 {done}"] if done else []))

    def r6(self, name, engine="rllm", dry=False, stamp=True, **change):
        """An R6 log: every case five times, as fast as asked, its rows in SESSION at INSIDE."""
        table, generate = (LONG_DRY, DRY_TOKENS) if dry else (speed.LONG, speed.LONG_TOKENS)
        rows = []
        for case in CASES:
            for seed in range(5):
                row = dict(engine=engine, name=case, seed=seed, prompt=table[case][1] if case in table else 30,
                           tokens=generate if case in table else 900, read=20000.0, decode=200.0, ttft=1,
                           passcode_ok=True if case in table else None)
                if stamp:
                    row.update(session=SESSION, t=INSIDE)
                    if engine == "rllm":
                        row["kv"] = "fp8"
                if dry:
                    row["dry"] = True
                row.update(change.get(case, {}))
                rows.append("R6 " + json.dumps(row))
        return self.write(name, rows)


class HardGate(Logs):
    def test_marks_need_the_engine_and_kv_of_every_row(self):
        vllm = self.vllm()
        for key, value in (("engine", "vllm"), ("engine", None), ("kv", "bf16"), ("kv", None)):
            with self.subTest(key=key, value=value):
                log = self.r6("ours")
                lines = log.read_text().splitlines()
                row = json.loads(lines[1][3:])
                if value is None:
                    del row[key]
                else:
                    row[key] = value
                lines[1] = "R6 " + json.dumps(row)
                code, _ = self.hard(self.write("ours", lines), vllm)
                self.assertIsNotNone(code)
        code, _ = self.hard(self.r6("ours"), self.vllm("mixed", story=dict(engine="rllm")))
        self.assertIn("not a log of vLLM", code)
        code, _ = self.hard(self.r6("ours", **{c: dict(kv="bf16") for c in CASES}), vllm)
        self.assertIn("KV format mismatch", str(code))

    def test_http_records_the_format_the_server_reported(self):
        cases = self.write("speed.json", [json.dumps([dict(name="code", prompt=[1], max_tokens=2)])])
        self.write("server.log", ["ready on 127.0.0.1:8082, keys and values in bf16"])
        with patch.object(speed, "request", return_value=("x", dict(completion_tokens=2), 0, 1, 2)):
            _, output = run(speed.http, cases, "url", "rllm", None)
        self.assertEqual([json.loads(line[3:]).get("kv") for line in output.splitlines()], ["bf16"] * 5)

    def fast(self, **more):
        return dict(dict(long=dict(read=16501.0), long_220k=dict(read=15716.0), long_255k=dict(read=15575.0)), **more)

    def vllm(self, name="vllm", **change):
        marks = dict(long=dict(read=16383.0), long_220k=dict(read=15715.0), long_255k=dict(read=15574.0))
        return self.r6(name, engine="vllm", **{c: dict(marks.get(c, {}), **change.get(c, {})) for c in CASES})

    def hard(self, log, *vllm, more=()):
        return speed_main("report", log, *[a for v in vllm for a in ("--vllm", v)], "--marks", "--kv", "fp8",
                          "--session-file", self.session(), *more)

    def test_two_cards_miss_at_16499_9_and_at_the_speed_of_vllm(self):
        vllm = self.vllm()
        code, text = self.hard(self.r6("fast", **self.fast()), vllm)
        self.assertIsNone(code, text)
        code, _ = self.hard(self.r6("slow", **self.fast(long=dict(read=16499.9))), vllm)
        self.assertIn("long read 16499.9, the mark is above 16500", code)
        # As fast as vLLM is no faster: 88K above 16,500 and at vLLM, then 255K at vLLM.
        code, _ = self.hard(self.r6("even", **self.fast(long=dict(read=17000.0))), self.vllm(long=dict(read=17000.0)))
        self.assertIn("long read 17000.0, the mark is above vLLM 17000.0", code)
        code, _ = self.hard(self.r6("even", **self.fast(long_255k=dict(read=15574.0))), vllm)
        self.assertIn("long_255k read 15574.0, the mark is above vLLM 15574.0", code)

    def test_wrong_data_is_said_beside_a_speed_miss(self):
        vllm = self.vllm()
        slow = dict(read=10000)
        for change, reason in ((slow, ""), (dict(slow, passcode_ok=False), "Wrong passcode:"),
                               (dict(slow, tokens=1), "long length"), (None, "missing or duplicate samples")):
            log = self.r6("ours", long=change or {})
            if change is None:
                self.write("ours", log.read_text().splitlines()[:-1])
            error, table = self.hard(log, vllm)
            self.assertIn(reason or "Speed targets missed:", error)
            if change:
                self.assertIn("Speed targets missed:", error)

    def test_no_way_of_judging_prints_known_gap(self):
        slow = dict(long=dict(read=13900.0), long_220k=dict(read=13000.0), long_255k=dict(read=12900.0))
        log, vllm = self.r6("slow", **slow), self.vllm()
        said = [self.hard(log, vllm), speed_main("report", log, "--vllm", vllm, "--one-card-before", log, "--kv", "fp8"),
                speed_main("report", log, "--one-card-before", log, "--kv", "fp8"),
                speed_main("report", self.r6("dry", dry=True, **slow), "--session-file", self.session())]
        for code, text in said:
            self.assertNotIn("KNOWN GAP", f"{code}\n{text}")
        self.assertIn("long read 13900.0, the mark is above 16500", said[0][0])
        # Without --marks the server is judged as one card: the floors only, and it says so.
        self.assertIsNone(said[1][0], said[1])
        self.assertIn(ONE_CARD, said[1][1])
        self.assertIn("one card: the logs of vLLM are not used", said[1][1])
        self.assertIsNone(said[2][0])
        # There is no flag that lets a gap pass: argparse refuses it.
        with patch("sys.stderr"):
            self.assertEqual(speed_main("report", log, "--known-read-gap")[0], 2)

    def test_logs_of_vllm_are_held_to_the_session_file(self):
        rllm = self.r6("rllm", **self.fast())
        self.assertIsNone(self.hard(rllm, self.vllm())[0])
        wrong = {
            "another session": self.vllm("other", **{c: dict(session="rllm-20261219T090000Z-1") for c in CASES}),
            "no session": self.r6("bare", engine="vllm", stamp=False),
            "before SESSION_START": self.vllm("early", long_220k=dict(t=INSIDE - 3600)),
            "after the time of judging": self.vllm("late", code=dict(t=time.time() + 3600)),
            "no time": self.vllm("untimed", story=dict(t=None)),
        }
        expected = {"another session": "rows of another session", "no session": "rows without a session",
                    "before SESSION_START": "rows before the SESSION_START", "after the time of judging":
                    "rows after the time of judging", "no time": "rows without a time"}
        for case, log in wrong.items():
            code, _ = self.hard(rllm, log)
            self.assertIn(expected[case], str(code), case)
        # The rows of rllm are held as well as those of vLLM.
        code, _ = self.hard(self.r6("rllm-other", **dict(self.fast(), code=dict(session="rllm-x"))), self.vllm())
        self.assertIn("rllm: rows of another session", code)
        # No log of vLLM, no session file: both fail.
        self.assertIn("the hard marks need a log of vLLM", self.hard(rllm)[0])
        code, _ = speed_main("report", rllm, "--vllm", self.vllm(), "--marks", "--kv", "fp8")
        self.assertIn("no session file", code)
        # Once the session ended, its SESSION_DONE is the bound (its second included).
        done = self.session(done="2026-12-19T10:20:00Z")
        code, _ = speed_main("report", rllm, "--vllm", self.vllm(long=dict(t=INSIDE + .5)), "--marks", "--kv", "fp8",
                             "--session-file", done)
        self.assertIsNone(code)
        code, _ = speed_main("report", rllm, "--vllm", self.vllm(long=dict(t=INSIDE + 2)), "--marks", "--kv", "fp8",
                             "--session-file", done)
        self.assertIn("rows after its SESSION_DONE", code)
        # The file comes from the environment too, and RLLM_SESSION must be its name.
        with patch.dict(os.environ, RLLM_SESSION_FILE=str(self.session()), RLLM_SESSION="rllm-else"):
            code, _ = speed_main("report", rllm, "--vllm", self.vllm(), "--marks", "--kv", "fp8")
        self.assertIn("RLLM_SESSION is rllm-else", code)

    def test_without_session_done_the_report_labels_the_exact_time_of_judging(self):
        rllm = self.r6("rllm", **self.fast())
        now = INSIDE + .75
        with patch("speed.time.time", return_value=now):
            code, text = self.hard(rllm, self.vllm(long=dict(t=now)))
            self.assertIsNone(code, text)
            self.assertIn("the session is still open", text)
            self.assertIn(f"to {now}, the time of judging", text)
            code, text = self.hard(rllm, self.vllm(long=dict(t=now + .01)))
            self.assertIn("rows after the time of judging", code)
            self.assertIn("the session is still open", text)
        code, text = speed_main("report", rllm, "--vllm", self.vllm(), "--marks", "--session-file",
                                self.session(done="2026-12-19T10:20:00Z"))
        self.assertIsNone(code, text)
        self.assertIn("its SESSION_DONE", text)
        self.assertNotIn("the session is still open", text)

    def test_the_gate_as_soak_py_calls_it(self):
        """gate() of soak.py: its own process, `report LOG --marks --kv KV --vllm V...`,
        the session file from RLLM_SESSION_FILE."""
        def gate(log, *vllm, session_file=None):
            command = [sys.executable, "-B", str(Path(speed.__file__)), "report", str(log), "--marks", "--kv", "fp8"]
            for v in vllm:
                command += ["--vllm", str(v)]
            env = dict(os.environ, RLLM_SESSION_FILE=str(session_file or self.session()))
            done = subprocess.run(command, capture_output=True, text=True, timeout=120, env=env)
            return done.returncode, done.stdout + done.stderr

        end = self.r6("end", **self.fast(long=dict(read=16700.0)))
        code, said = gate(end, self.vllm("b"), self.vllm("k", long=dict(read=16600.0)))
        self.assertEqual(code, 0, said)
        self.assertIn("VLLM long read: 16383.0 / 16600.0 tok/s, the faster 16600.0", said)
        # The faster log of vLLM counts: rllm above one and below the other misses.
        code, said = gate(end, self.vllm("b"), self.vllm("k", long=dict(read=16800.0)))
        self.assertEqual(code, 1, said)
        self.assertIn("long read 16700.0, the mark is above vLLM 16800.0", said)
        # A log of vLLM of another session, or rows of rllm from before the session, miss.
        code, said = gate(end, self.vllm("b"), self.vllm("k", **{c: dict(session="rllm-x") for c in CASES}))
        self.assertEqual(code, 1)
        self.assertIn("vLLM: rows of another session", said)
        later = self.session(start="2026-12-19T11:00:00Z")
        code, said = gate(end, self.vllm("b"), session_file=later)
        self.assertEqual(code, 1)
        self.assertIn("rows before the SESSION_START", said)

    def four_bits(self, name="fp4.log", kv="fp4", setup="card=A state=live flags= --gpu A", **change):
        """An R6 log in this format, with the setup of the server."""
        return self.r6(name, **{case: dict(kv=kv, setup=setup, **change.get(case, {})) for case in CASES})

    def against(self, log, *bases, more=()):
        args = [x for b in bases for x in ("--against-fp8", b)]
        return speed_main("report", log, *args, "--session-file", self.session(), *more)

    def test_4_bits_are_held_to_98_percent_of_fp8_and_the_short_prompts_have_a_line(self):
        fp8 = self.four_bits("fp8.log", kv="fp8")
        just = dict(read=19600.0, decode=196.0)
        code, said = self.against(self.four_bits(**dict.fromkeys(CASES, just)), fp8)
        self.assertIsNone(code, said)
        self.assertIn("KV SPEED OK fp4: decoding and reading at least 98% of FP8 of the same session", said)
        self.assertRegex(said, r"KV SPEED fp4 long read: 19600\.0 tok/s, FP8 20000\.0, 98\.0%, at least 98%: OK")
        self.assertRegex(said, r"KV SPEED fp4 read of prompts of up to 256 tokens: .*100\.0% \(code 30, explain 30, story 30 tokens: 3000\.0 ms")
        self.assertNotRegex(said, r"KV SPEED fp4 (code|explain|story) read")
        # 97.9% of any one of them is a miss, and says which.
        for case, field, value, what in (("long_220k", "read", 19580.0, "long_220k read 97.9%"), ("story", "decode", 195.8, "story decode 97.9%"),
                                         ("long_255k", "decode", 195.8, "long_255k decode 97.9%"),
                                         ("code", "ttft", 1.1, "read of prompts of up to 256 tokens 96.8%")):
            with self.subTest(case=case, field=field):
                code, said = self.against(self.four_bits(**{case: {field: value}}), fp8)
                self.assertIn("KV SPEED MISSED fp4: below 98% of FP8 in " + what, str(code))
                self.assertIn(": MISSED", said)
                self.assertNotIn("KV SPEED OK", said)

    def test_the_faster_of_two_fp8_counts(self):
        slow, fast = self.four_bits("a.log", kv="fp8"), self.four_bits("b.log", kv="fp8", long=dict(read=20800.0))
        ours = self.four_bits()
        self.assertIsNone(self.against(ours, slow)[0])
        code, said = self.against(ours, slow, fast)
        self.assertIn("long read 96.2%", str(code))
        self.assertIn("FP8 long read: 20000.0 / 20800.0 tok/s, the faster 20800.0; FP8 drifted, 4.0% apart", said)

    def test_only_logs_that_differ_by_the_format_alone_are_compared(self):
        fp8 = self.four_bits("fp8.log", kv="fp8")
        ours = self.four_bits()
        everywhere = lambda **row: dict.fromkeys(CASES, row)  # noqa: E731
        for name, log, base, why in (
                ("another card", self.four_bits("1", setup="card=B state=live flags= --gpu B"), fp8, "not the same setup"),
                ("no setup", self.r6("2", **everywhere(kv="fp4")), fp8, "rows without a setup"),
                ("another session", self.four_bits("3", **everywhere(session="rllm-other")), fp8, "rows of another session"),
                ("before the session", self.four_bits("4", **everywhere(t=INSIDE - 90_000)), fp8, "before the SESSION_START"),
                ("another prompt", self.four_bits("5", code=dict(prompt=31)), fp8, "not the same prompts"),
                ("a wrong passcode", self.four_bits("6", long=dict(passcode_ok=False)), fp8, "wrong passcode, long seed 0"),
                ("a base in 4 bits", ours, self.four_bits("7", kv="fp4b"), "needs a log of FP8, and"),
                ("fp8 against fp8", fp8, fp8, "judges a run in fp4 or fp4b"),
                ("bf16 against fp8", self.four_bits("8", kv="bf16"), fp8, "judges a run in fp4 or fp4b")):
            with self.subTest(name):
                code, said = self.against(log, base)
                self.assertIn(why, str(code))
                self.assertIn("KV SPEED NOT ACCEPTED", str(code))
                self.assertNotIn("KV SPEED OK", said)
        for more in (["--marks"], ["--vllm", fp8], ["--one-card-before", fp8], ["--kv", "fp4b"]):
            with self.subTest(more):
                self.assertTrue(self.against(ours, fp8, more=more)[0])

    def test_the_gate_of_the_soak_takes_a_log_in_4_bits_only_by_its_name(self):
        ours, vllm = self.four_bits(), self.r6("vllm.log", engine="vllm", **dict.fromkeys(CASES, dict(read=15000.0, decode=150.0)))
        marks = ("report", ours, "--marks", "--vllm", vllm, "--session-file", self.session())
        code, said = speed_main(*marks, "--kv", "fp4")
        self.assertIsNone(code, said)
        self.assertIn("no floor is recorded for fp4", said)
        self.assertIn("used fp4, --kv says fp8", str(speed_main(*marks, "--kv", "fp8")[0]))

    def test_without_the_option_4_bits_against_fp8_are_refused_as_before(self):
        fp8, ours = self.four_bits("fp8.log", kv="fp8"), self.four_bits()
        code, _ = speed_main("report", ours, "--one-card-before", fp8)
        self.assertIn("KV format mismatch: current run fp4, previous log", str(code))

    def test_two_logs_of_vllm_give_the_faster_number_and_say_a_drift(self):
        rllm = self.r6("rllm", **self.fast(long=dict(read=16900.0)))
        near, far = self.vllm("one", long=dict(read=16600.0)), self.vllm("two", long=dict(read=16800.0))
        code, text = self.hard(rllm, near, far)
        self.assertIsNone(code, text)
        self.assertIn("VLLM long read: 16600.0 / 16800.0 tok/s, the faster 16800.0", text)
        self.assertNotIn("vLLM drifted", text)
        self.assertIn("MARK long read: rllm 16900.0 tok/s, vLLM 16800.0 tok/s", text)
        code, text = self.hard(rllm, near, self.vllm("three", long=dict(read=17000.0)))
        self.assertIn("long read 16900.0, the mark is above vLLM 17000.0", code)
        self.assertIn("VLLM long read: 16600.0 / 17000.0 tok/s, the faster 17000.0; vLLM drifted, 2.4% apart", text)
        # The decode of the longest prompts too.
        code, text = self.hard(rllm, self.vllm("four", long_255k=dict(read=15574.0, decode=210.0)), far)
        self.assertIn("long_255k decode, vLLM 210.0", code)
        self.assertIn("VLLM long_255k decode: 210.0 / 200.0 tok/s, the faster 210.0; vLLM drifted", text)


class OneCard(Logs):
    def test_c15_needs_both_full_runs(self):
        good = self.r6("good")
        rows = good.read_text().splitlines()
        for bad in (self.write("no255", rows[:-5]), self.write("no220", rows[:-10] + rows[-5:]),
                    self.write("no_code", rows[5:]), self.r6("cut", long_220k=dict(tokens=14)),
                    self.r6("dry", dry=True), self.r6("other", story=dict(engine="vllm")),
                    self.r6("wrong_prompt", code=dict(prompt=6000)), self.r6("empty", story=dict(tokens=0)),
                    self.r6("no_kv", **{c: dict(kv=None) for c in CASES})):
            with self.subTest(log=bad.name):
                for current, before in ((good, bad), (bad, good)):
                    if current.name == "dry":
                        continue  # A dry report prints the real floor without judging it.
                    for previous in ((before,), ("--one-card-before", before)):
                        code, _ = speed_main("report", current, *previous, "--kv", "fp8")
                        self.assertIsNotNone(code)
        self.assertIsNone(speed_main("compare", good, self.root / "no255")[0])

    def test_one_card_refuses_different_kv_formats_before_judging_speed(self):
        run = self.r6("now")
        before = self.r6("run.log", stamp=False, long=dict(read=30000.0))
        rows = before.read_text()
        before.write_text("KV FORMAT bf16\n" + rows)
        for previous in (("--one-card-before", before), (before,)):
            code, text = speed_main("report", run, *previous, "--kv", "fp8")
            self.assertIn("KV format mismatch", str(code))
            self.assertIn("bf16", code)
            self.assertIn("fp8", code)
            self.assertNotIn("regression", code)
            self.assertNotIn(ONE_CARD, text)
        before.write_text("KV FORMAT fp8\n" + rows)
        code, _ = speed_main("report", run, "--one-card-before", before, "--kv", "fp8")
        self.assertIn("long read", code)
        run.write_text("KV FORMAT bf16\n" + run.read_text())
        code, _ = speed_main("report", run, "--one-card-before", before, "--kv", "fp8")
        self.assertIn("KV format mismatch", str(code))

    def test_one_card_reads_the_server_log_when_it_is_with_r6(self):
        run, before = self.r6("now"), self.r6("r6.log", stamp=False)
        self.write("server.log", ["ready on 127.0.0.1:8082, keys and values in fp8"])
        code, text = speed_main("report", run, "--one-card-before", before, "--kv", "fp8")
        self.assertIsNone(code, text)
        self.assertNotIn("not compared", text)
        self.write("server.log", ["ready on 127.0.0.1:8082, keys and values in bf16"])
        code, text = speed_main("report", run, "--one-card-before", before, "--kv", "fp8")
        self.assertIn("KV format mismatch", str(code))
        self.assertNotIn(ONE_CARD, text)

    def test_one_card_checks_the_formats_recorded_in_the_rows(self):
        run = self.r6("now", **{c: dict(kv="fp8") for c in CASES})
        before = self.r6("before", **{c: dict(kv="bf16") for c in CASES})
        command = [sys.executable, "-B", speed.__file__, "report", run, "--one-card-before", before]
        done = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("KV format mismatch", done.stderr)
        self.assertNotIn(ONE_CARD, done.stdout)
        mixed = self.r6("mixed", code=dict(kv="bf16"), story=dict(kv="fp8"))
        code, text = speed_main("report", run, "--one-card-before", mixed)
        self.assertIn("mixed KV formats", str(code))
        self.assertNotIn(ONE_CARD, text)

    def test_one_card_says_when_the_old_http_log_recorded_no_format(self):
        run, before = self.r6("now"), self.r6("r6.log", stamp=False)
        code, text = speed_main("report", run, "--one-card-before", before, "--kv", "fp8")
        self.assertIsNotNone(code)
        self.assertIn(str(before), str(code))
        self.assertNotIn(ONE_CARD, text)
        self.write("server.log", ["ready on 127.0.0.1:18082, keys and values in fp8"])
        code, text = speed_main("report", run, "--one-card-before", before, "--kv", "fp8")
        self.assertIsNone(code, text)
        self.assertNotIn("not compared", text)
        code, text = speed_main("report", run, "--one-card-before", before, "--kv", "bf16")
        self.assertIn("KV format mismatch", str(code))
        self.assertNotIn(ONE_CARD, text)

    def test_one_card_holds_the_floors_only(self):
        before = self.r6("before", long=dict(read=14000.0), code=dict(decode=100.0))
        one = speed_main
        code, text = one("report", self.r6("run", long=dict(read=13900.0), code=dict(decode=100.0)),
                         "--one-card-before", before, "--kv", "fp8")
        self.assertIsNone(code, text)
        self.assertIn(ONE_CARD, text)
        self.assertNotIn("MARK", text)
        # 5% below the last R6 of one card, in reading or decoding, fails.
        code, _ = one("report", self.r6("run", long=dict(read=13299.0)), "--one-card-before", before, "--kv", "fp8")
        self.assertIn("long read", code)
        code, _ = one("report", self.r6("run", long_220k=dict(decode=189.0)), "--one-card-before", before, "--kv", "fp8")
        self.assertIn("long_220k decode", code)
        # 95% of 13,873.
        low = self.r6("low", long=dict(read=13180.0))
        self.assertIsNone(one("report", low, "--one-card-before", low, "--kv", "fp8")[0])
        low = self.r6("low", long=dict(read=13179.0))
        self.assertIn("more than 5% below the 13873 of fp8", one("report", low, "--one-card-before", low, "--kv", "fp8")[0])
        # Without a log of one card before it the floor of 5% is not held: that fails.
        self.assertIn("no R6 log of one card", one("report", before, "--kv", "fp8")[0])


class DryRows(Logs):
    def test_a_dry_log_prints_its_speeds_and_judges_its_data(self):
        slow = dict(long=dict(read=900.0, decode=20.0), code=dict(decode=12.0))
        log = self.r6("dry", dry=True, **slow)
        code, text = speed_main("report", log, "--session-file", self.session(), "--kv", "fp8")
        self.assertIn(code, (None, 0), text)
        lines = text.splitlines()
        self.assertEqual(lines[-1], DRY_END)
        self.assertIn("DRY long read 900.0 tok/s", text)
        self.assertIn("DRY code decode 12.0 tok/s", text)
        for line in lines:
            self.assertFalse(" OK" in line or "MISSED" in line or "KNOWN GAP" in line or line.startswith("MARK"), line)
            if "tok/s" in line:
                self.assertTrue(line.startswith("DRY "), line)
        # With a dry log of vLLM, two of them: still DRY only.
        vllm = self.r6("vllm", engine="vllm", dry=True)
        code, text = speed_main("report", log, "--vllm", vllm, "--vllm", vllm, "--session-file", self.session())
        self.assertIn(code, (None, 0), text)
        self.assertTrue(all(line.startswith("DRY ") or "tok/s" not in line for line in text.splitlines()), text)
        # Wrong data fails, also in a dry run: a passcode, a length, a session, a sample.
        broken = {"passcode": dict(long=dict(passcode_ok=False)), "length": dict(long_220k=dict(tokens=200)),
                  "session": dict(story=dict(session="rllm-else"))}
        for what, change in broken.items():
            code, text = speed_main("report", self.r6("bad", dry=True, **change), "--session-file", self.session())
            self.assertEqual(code, 1, what)
            self.assertEqual(text.splitlines()[-1], DRY_END)
            self.assertIn("DRY RUN DATA WRONG", text)
        rows = self.r6("cut", dry=True).read_text().splitlines()[:-1]
        code, text = speed_main("report", self.write("cut", rows), "--session-file", self.session())
        self.assertEqual(code, 1)
        self.assertIn("missing or duplicate samples for long_255k", text)
        # A dry log without a session file still needs a session and a time on every row.
        code, text = speed_main("report", self.r6("bare", dry=True, stamp=False))
        self.assertEqual(code, 1)
        self.assertIn("rows without a session or a time", text)
        # An earlier real log is printed beside a dry one, never judged against it.
        code, text = speed_main("report", log, "--one-card-before", self.r6("real"), "--session-file", self.session())
        self.assertIn(code, (None, 0), text)
        self.assertIn("DRY long read more than 5% below", text)

    def test_dry_rows_are_no_evidence_and_never_mix_with_real_ones(self):
        dry, real = self.r6("dry", dry=True), self.r6("real")
        code, _ = speed_main("report", dry, "--vllm", self.r6("vllm", engine="vllm", dry=True), "--marks",
                             "--session-file", self.session())
        self.assertIn("dry rows are not evidence", code)
        for args in (("report", dry, "--vllm", self.r6("vllm-real", engine="vllm")),
                     ("report", real, "--vllm", self.r6("vllm-dry", engine="vllm", dry=True), "--marks"),
                     ("report", self.write("both", dry.read_text().splitlines()[:5] + real.read_text().splitlines()[5:]),
                      "--one-card-before", real)):
            code, _ = speed_main(*args, "--session-file", self.session())
            self.assertIn(MIXED, str(code), args)

    def test_compare_still_reads_the_logs_of_m1_and_m2(self):
        old = self.r6("old", stamp=False)
        self.assertIsNone(speed_main("compare", old, self.r6("older", stamp=False))[0])
        self.assertIn("long read", speed_main("compare", self.r6("slow", stamp=False, long=dict(read=100.0)), old)[0])
        # The long answers of a log from before 2026-12-17 ended early: compare does not hold that.
        self.assertIsNone(speed_main("compare", self.r6("short", stamp=False, long=dict(tokens=14)), old)[0])


class Prompts(Logs):
    class Tokenizer:
        """Lengths as the checkpoint's tokenizer gives them, for the documents of the tables."""

        def apply_chat_template(self, messages, **_):
            text = messages[0]["content"]
            lines = text.count("\n") - 1 if text.startswith("Dòng") else None
            for table in (speed.LONG, LONG_DRY):
                for name, (n, tokens) in table.items():
                    if lines == n:
                        return list(range(tokens))
            if text.startswith("Tài liệu"):
                return list(range(text.count("\n") * 35))
            return list(range(40))

    def test_a_dry_run_writes_small_cases_with_the_same_names(self):
        out = self.root / "cases.json"
        with patch.dict(os.environ, RLLM_SIZE="dry"):
            run(speed.prompts, out, self.Tokenizer())
        cases = {c["name"]: c for c in json.loads(out.read_text())}
        self.assertEqual(list(cases), list(CASES))
        self.assertTrue(all(c.get("dry") is True for c in cases.values()))
        for name, (_, tokens) in LONG_DRY.items():
            self.assertEqual((len(cases[name]["prompt"]), cases[name]["max_tokens"]), (tokens, DRY_TOKENS))
            # 4, 5 and 6 chunks, at least 512 tokens from a boundary.
            chunks = -(-tokens // BLOCK)
            self.assertEqual(chunks, {"long": 4, "long_220k": 5, "long_255k": 6}[name])
            self.assertGreaterEqual(min(tokens - (chunks - 1) * BLOCK, chunks * BLOCK - tokens), 512)
        self.assertEqual(cases["code"]["max_tokens"], 1500)
        run(speed.prompts, out, self.Tokenizer())
        self.assertFalse(any("dry" in c for c in json.loads(out.read_text())))
        with patch.dict(os.environ, RLLM_SIZE="small"), self.assertRaises(ValueError):
            speed.prompts(out, self.Tokenizer())
        with patch.dict(os.environ, RLLM_SIZE="dry"):
            run(batch_speed.prompts, out, self.Tokenizer())
        cases = json.loads(out.read_text())
        self.assertEqual([(c["name"], c["max_tokens"], c.get("dry")) for c in cases],
                         [("short", 256, True), ("long", 256, True)])
        self.assertEqual([len(p) for p in cases[1]["prompts"]], [(DRY_LONG_LINES + 1) * 35] * 4)

    def test_a_second_r6_starts_past_the_cold_variants_of_the_first(self):
        """soak.py runs R6 at the start and at the end of the soak on one server that keeps prefixes:
        the second must send no first block of the first."""
        seen = []

        class Server(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(body["prompt"])
                self.send_response(200)
                self.end_headers()
                usage = dict(prompt_tokens=len(body["prompt"]), completion_tokens=body["max_tokens"])
                for event in [dict(choices=[dict(text="x ")])] * body["max_tokens"] + [dict(choices=[], usage=usage)]:
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                    time.sleep(.0005)
                self.wfile.write(b"data: [DONE]\n\n")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        cases = self.root / "cases.json"
        long = [dict(name=n, prompt=list(range(k * 9000, k * 9000 + 4500)), max_tokens=3, ignore_end=True)
                for k, n in enumerate(speed.LONG)]
        cases.write_text(json.dumps([dict(name="code", prompt=[1, 2], max_tokens=3, ignore_end=True), *long]))

        def run_r6(*more):
            seen.clear()
            _, text = run(speed.http, cases, url, "rllm", None, None, True, None, *more)
            rows = [json.loads(line[3:]) for line in text.splitlines()]
            return [r["cold"] for r in rows if r["name"] in speed.LONG], [p[:speed.BLOCK] for p in seen if len(p) > 2]

        try:
            first, heads = run_r6()
            # As today without the parameter: variants 1 to 15, one a long send.
            self.assertEqual(first, list(range(1, 16)))
            self.assertEqual(seen[1 + 5], speed.cold(long[0]["prompt"], 1))
            second, again = run_r6(16)
            self.assertEqual(second, list(range(16, 31)))
            self.assertFalse({tuple(h) for h in heads} & {tuple(h) for h in again})
            # The command line of http takes it too.
            with patch("sys.argv", ["speed.py", "http", str(cases), "--url", url, "--engine", "rllm", "--cold",
                                    "--cold-first", "31"]):
                _, text = run(speed.main)
            self.assertEqual([json.loads(line[3:])["cold"] for line in text.splitlines()
                              if json.loads(line[3:])["name"] in speed.LONG][0], 31)
            with self.assertRaises(ValueError):
                speed.http(cases, url, "rllm", None, None, True, None, 0)
        finally:
            server.shutdown()
            server.server_close()

    def test_every_row_of_both_tools_carries_the_session_the_time_and_dry(self):
        class Server(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(200)
                self.end_headers()
                tokens = body["max_tokens"] if body.get("ignore_eos") else 3
                usage = dict(prompt_tokens=len(body["prompt"]), completion_tokens=tokens)
                events = [dict(choices=[dict(text="Mật mã là 4729-XANH. ")])] * tokens
                for event in events + [dict(choices=[], usage=usage)]:
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                    time.sleep(.0005)
                self.wfile.write(b"data: [DONE]\n\n")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            cases = self.root / "cases.json"
            long = dict(name="long", prompt=[1, 2], max_tokens=4, ignore_end=True, passcode="4729-XANH",
                        passcode_within=200, dry=True)
            cases.write_text(json.dumps([dict(name="code", prompt=[1], max_tokens=9, dry=True), long]))
            began = time.time()
            with patch.dict(os.environ, RLLM_SESSION=SESSION):
                _, text = run(speed.http, cases, url, "vllm", None)
                rows = [json.loads(line[3:]) for line in text.splitlines()]
                self.assertEqual(len(rows), 10)
                self.assertTrue(all(r["session"] == SESSION and r["dry"] is True and began <= r["t"] <= time.time()
                                    for r in rows), rows)
                _, text = run(speed.pairs, cases, url, "rllm", None, None, 1)
                self.assertTrue(all("session" in json.loads(line[3:]) for line in text.splitlines()))
                cases.write_text(json.dumps([dict(name="short", prompts=[[1], [1, 2]], max_tokens=4, dry=True)]))
                _, text = run(batch_speed.http, cases, url, "vllm", None)
                rows = [json.loads(line[6:]) for line in text.splitlines()]
                self.assertTrue(all(r["session"] == SESSION and r["dry"] is True and "t" in r for r in rows), rows)
            # A real case is no dry one, and without a session there is no field.
            cases.write_text(json.dumps([dict(name="code", prompt=[1], max_tokens=9)]))
            _, text = run(speed.http, cases, url, "vllm", None)
            row = json.loads(text.splitlines()[0][3:])
            self.assertNotIn("dry", row)
            self.assertNotIn("session", row)
            self.assertIn("t", row)
        finally:
            server.shutdown()
            server.server_close()


class Asks(unittest.TestCase):
    """The key and the name of the model that reach a server."""

    def setUp(self):
        seen = self.seen = []

        class Server(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((self.headers["Authorization"], body["model"]))
                self.send_response(200)
                self.end_headers()
                usage = dict(prompt_tokens=len(body["prompt"]), completion_tokens=body["max_tokens"])
                for event in (dict(choices=[dict(text="a")]), dict(choices=[dict(text="b")]), dict(choices=[], usage=usage)):
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        self.tools = dict(speed=lambda: speed.send(url, [1, 2], 0, 2, True),
                          batch_speed=lambda: batch_speed.request(url, [1, 2], 0, 2, time.perf_counter(), {}),
                          versus=lambda: versus.send(url, [1, 2], 0, 2, True),
                          soak=lambda: soak.ask(url, [1, 2], 2, 0))

    def test_the_key_and_the_name_of_the_environment_are_sent(self):
        for env, want in ((dict(NINFER_KEY="", RLLM_MODEL=""), (None, "qwen4-35b-a3b")),
                          (dict(NINFER_KEY="s3cret", RLLM_MODEL="my-model_1.5"), ("Bearer s3cret", "my-model_1.5"))):
            for name, ask in self.tools.items():
                with self.subTest(tool=name, env=env), patch.dict(os.environ, env):
                    self.seen.clear()
                    ask()
                    self.assertEqual(self.seen, [want])
        with patch.dict(os.environ):
            os.environ.pop("RLLM_MODEL", None)
            self.assertEqual(speed.model_name(), "qwen4-35b-a3b")

    def test_a_name_that_the_service_would_refuse_is_not_sent(self):
        for wrong in ("two words", "a/b", "line\n", '"'):
            for name, ask in self.tools.items():
                with self.subTest(tool=name, wrong=wrong), patch.dict(os.environ, RLLM_MODEL=wrong), \
                        self.assertRaisesRegex(SystemExit, "RLLM_MODEL is letters, digits"):
                    ask()
        self.assertEqual(self.seen, [])


class BatchDry(Logs):
    def test_c14_requires_every_case_round_and_session_on_both_sides(self):
        held = ("--session-file", self.session())
        rows = []
        for name in ("short", "long"):
            for k in range(1, 5):
                for i in range(3 if (name, k) == ("long", 4) else 1):
                    rows.append(dict(name=name, sessions=k, round=i, max_tokens=1000,
                                     prompts=[300 if name == "short" else 86000] * k,
                                     stamps=[[s / 10 + j / 100 for j in range(1000)] for s in range(k)],
                                     session=SESSION, t=INSIDE))

        def report(ours, theirs):
            def log(engine, group):
                return self.write(engine, ["BATCH " + json.dumps(dict({"engine": engine}, **r)) for r in group])
            return batch_main("report", log("rllm", ours), log("vllm", theirs), *held)[0]

        self.assertIsNone(report(rows, rows))
        for engine in ("rllm", "vllm"):
            log = self.write(engine, ["BATCH " + json.dumps(dict(r, engine=engine)) for r in rows])
            self.assertIsNone(batch_main("report", log, *held)[0])
        last = rows[-1]
        for bad in (rows[1:], rows[:-1], rows[:-1] + [rows[-2]], rows[:1],
                    rows[:-1] + [dict(last, stamps=last["stamps"][:1])],
                    rows[:-3] + [dict(r, prompts=r["prompts"][:1]) for r in rows[-3:]],
                    rows[:-1] + [dict(last, max_tokens=256)],
                    rows[:-1] + [dict(last, stamps=last["stamps"][:1] * 4)]):
            with self.subTest(size=len(bad), fields=bad[-1]["prompts"]):
                self.assertIsNotNone(report(bad, bad))
        for engine in (None, "mtp", "rllm"):
            with self.subTest(engine=engine):
                self.assertIsNotNone(report(rows, rows[:-1] + [dict(last, engine=engine)]))
        self.assertIsNotNone(report(rows[:-1] + [dict(last, engine="vllm")], rows))
        self.assertIsNotNone(report(rows, rows[:-1] + [dict(last, stamps=last["stamps"][:1])]))
        self.assertIsNotNone(report(rows[:-1] + [dict(last, stamps=last["stamps"][:1])], rows))

    def batch(self, name, dry=True, overlap=True, engine="rllm", **row):
        tokens = DRY_TOKENS if dry else 1000
        rows = []
        for case in ("short", "long"):
            for k in range(1, 5):
                # Even disjoint sessions draw every token.
                delay = 3 if not overlap and (case, k) == ("long", 2) else .5
                stamps = [[s * delay + i / 100 for i in range(tokens)] for s in range(k)]
                prompts = [7135, 7155, 7145, 7165][:k] if case == "long" else [300] * k
                base = dict(engine=engine, name=case, sessions=k, max_tokens=tokens,
                            prompts=prompts, stamps=stamps, session=SESSION, t=INSIDE)
                if dry:
                    base["dry"] = True
                if (case, k) == ("long", 2):
                    base.update(row)
                rounds = 3 if not dry and (case, k) == ("long", 4) else 1
                for i in range(rounds):
                    rows.append("BATCH " + json.dumps(dict(base, round=i)))
        return self.write(name, rows)

    def test_a_dry_report_of_sessions_prints_and_checks_the_data(self):
        held = ("--session-file", self.session())
        code, text = batch_main("report", self.batch("ours", overlap=False), self.batch("theirs", engine="vllm"), *held)
        self.assertIn(code, (None, 0), text)
        self.assertIn("the sessions hardly overlap (not judged: a dry run)", text)
        self.assertIn("DRY long-x2 slowest", text)
        self.assertEqual(text.splitlines()[-1], DRY_END)
        self.assertNotIn("targets missed", text)
        code, text = batch_main("report", self.batch("ours"), *held)
        self.assertIn(code, (None, 0), text)
        rows = self.batch("ours").read_text().splitlines()
        code, text = batch_main("report", self.write("cut", rows[:-1]), *held)
        self.assertEqual(code, 1)
        self.assertIn("missing cases", text)
        self.assertEqual(text.splitlines()[-1], DRY_END)
        code, text = batch_main("report", self.batch("ours"),
                                self.batch("theirs", engine="vllm", session="rllm-else"), *held)
        self.assertEqual(code, 1)
        self.assertIn("vLLM: rows of another session", text)
        code, text = batch_main("report", self.batch("ours"), self.batch("theirs", engine="vllm", prompts=[7135, 7156]), *held)
        self.assertEqual(code, 1)
        code, _ = batch_main("report", self.batch("ours"), self.batch("theirs", engine="vllm", dry=False), *held)
        self.assertIn(MIXED, code)

    def test_a_real_report_of_sessions_is_held_to_the_session(self):
        ours = self.batch("ours", dry=False)
        theirs = self.batch("theirs", engine="vllm", dry=False, session="rllm-else")
        code, _ = batch_main("report", ours, theirs, "--session-file", self.session())
        self.assertIn("rows of another session", code)
        code, _ = batch_main("report", ours, self.batch("theirs", engine="vllm", dry=False))
        self.assertIn("no session file", code)


def metrics(state="live", running=0, **values):
    every = 'engine="0",model_name="m"'
    lines = [f'rllm:front_state{{{every},state="{s}"}} {int(s == state) if isinstance(state, str) else int(s in state)}'
             for s in STATES]
    lines.append(f"vllm:num_requests_running{{{every}}} {running}")
    for key, value in dict(dict(front_up=1, front_prompts_total=1, front_tokens_total=10), **values).items():
        name, _, why = key.partition("__")
        lines.append(f'rllm:{name}{{{every},why="{why}"}} {value}' if why else f"rllm:{name}{{{every}}} {value}")
    return "\n".join(lines) + "\n"


class FrontMetrics(Logs):
    def check(self, before, after, *more):
        a, b = self.write("from.txt", [before]), self.write("end.txt", [after])
        return run(front_metrics.main, ["check", str(a), str(b), *map(str, more)])

    def sent(self, rows):
        return self.write("sent.jsonl", [json.dumps(dict(tool="r6", front=f, prompt=p, cached=0)) for f, p in rows])

    def test_the_new_reasons_count_and_the_equality_is_judged_when_quiet(self):
        sent = self.sent([("on", 90000), ("on", 1000)])
        good = dict(front_prompts_total=2, front_passed_by_total__short=1, front_passed_by_total__cancelled=0,
                    front_passed_by_total__reviving=0)
        code, text = self.check(metrics(), metrics(**good), "--sent", sent)
        self.assertEqual(code, 0, text)
        self.assertIn("cancelled=0 reviving=0", text)
        for change, said in ((dict(front_passed_by_total__cancelled=1), "passed_by cancelled 1, expected 0"),
                             (dict(front_tokens_total=5), "counters that fell"),
                             (dict(running=1), "not quiet at the end")):
            running = change.pop("running", 0)
            code, text = self.check(metrics(), metrics(running=running, **dict(good, **change)), "--sent", sent)
            self.assertEqual(code, 1, change)
            self.assertIn(said, text)

    def test_the_state_of_the_front_has_one_label_at_one_and_the_one_asked(self):
        sent = self.sent([("on", 90000)])
        end = dict(front_prompts_total=2)
        self.assertEqual(self.check(metrics(), metrics(**end), "--sent", sent)[0], 0)
        for state, said in (("dead", "front_state is dead at the end, expected live"),
                            (("live", "dead"), "2 labels at 1"), ((), "0 labels at 1")):
            code, text = self.check(metrics(), metrics(state, **end), "--sent", sent)
            self.assertEqual(code, 1, state)
            self.assertIn(said, text)
        code, text = self.check(metrics(), metrics("off", **end), "--sent", sent, "--state", "off")
        self.assertEqual(code, 0, text)
        code, text = self.check(metrics(), metrics(**end).replace('state="hung"', 'state="asleep"'), "--sent", sent)
        self.assertIn("labels that the interface does not name", text)
        code, text = self.check(metrics(), "\n".join(line for line in metrics(**end).splitlines()
                                                     if "front_state" not in line), "--sent", sent)
        self.assertIn("/metrics has no rllm:front_state", text)

    @staticmethod
    def served(opened, finished, failed=0, cancelled=0, **front):
        """/metrics of the server with its own count of requests (metrics.rs)."""
        every = 'engine="0",model_name="m"'
        return metrics(**front) + "".join(
            [f'rllm:request_stage_seconds_count{{{every},stage="{s}"}} {opened + (s == "open")}\n'
             for s in ("parse", "template", "queue", "open", "read", "first_token")]
            + [f"rllm:requests_{name}_total{{{every}}} {n}\n"
               for name, n in (("finished", finished), ("failed", failed), ("cancelled", cancelled))])

    def test_without_a_list_of_requests_the_requests_of_the_server_count(self):
        # server.sh api: no sent.jsonl. 1 + 16 requests opened (the stage "open" counts the warm-up
        # too): 9 through the pipe, 3 cancelled past it, 4 short; one more cancelled as it waited.
        start = self.served(1, 1, front_prompts_total=1)
        good = dict(front_prompts_total=10, front_passed_by_total__cancelled=3, front_passed_by_total__short=4)
        code, text = self.check(start, self.served(17, 13, cancelled=5, **good))
        self.assertEqual(code, 0, text)
        self.assertIn("requests that opened in the server (stage queue)=16, that ended (finished, failed, cancelled)=17",
                      text)
        for end, said in ((self.served(18, 13, cancelled=6, **good), "9 prompts through the pipe and 7 past it, "
                           "17 requests opened in the server"),
                          (self.served(17, 13, cancelled=1, **good), "16 requests opened in the server, only 13 ended"),
                          (metrics(**good), "/metrics has no rllm:requests_finished_total")):
            code, text = self.check(start, end)
            self.assertEqual(code, 1, end)
            self.assertIn(said, text)
        for change in (dict(front_passed_by_total__dead=1), dict(front_up=0)):
            code, text = self.check(start, self.served(17, 17, **dict(good, **change)))
            self.assertEqual(code, 1, change)
        self.assertEqual(self.check(start, self.served(17, 17, **dict(good, front_prompts_total=1)))[0], 1)
        self.assertEqual(self.check(metrics(), metrics("dead", front_prompts_total=9))[0], 1)


if __name__ == "__main__":
    unittest.main(buffer=True)
