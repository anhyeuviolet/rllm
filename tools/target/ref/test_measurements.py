"""CPU checks for the short-prefix, long-trace and speed gates."""
import gzip
import hashlib
import http.server
import json
import math
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import batch_speed
import check_profile
import front_metrics
import front_pair
import host_memory
import long_states
import pair_blocks
import speed
from batch_speed import report, speeds
from check_second import RULE, RULES, prefix


def setUpModule():
    clean = patch.dict(os.environ, {k: v for k, v in os.environ.items() if not k.startswith("RLLM_")}, clear=True)
    clean.start()
    unittest.addModuleCleanup(clean.stop)


def r6_row(name, seed, **change):
    prompt = speed.LONG.get(name, (0, 30))[1]
    tokens = speed.LONG_TOKENS if name in speed.LONG else 900
    row = dict(engine="rllm", name=name, seed=seed, prompt=prompt, tokens=tokens, read=20000 + seed,
               decode=200 + seed, ttft=1, passcode_ok=True if name in speed.LONG else None, kv="bf16")
    return "R6 " + json.dumps(dict(row, **change))


class Gates(unittest.TestCase):
    def test_the_host_session_is_outside_the_tests(self):
        self.assertEqual([key for key in os.environ if key.startswith("RLLM_")], [])

    def test_matching_tie_does_not_mask_later_error(self):
        clear = dict(id=1, alt_id=1, emulated_id=1, gap=1, alt=0, emulated=0)
        tie = dict(clear, emulated_id=2)
        steps = [tie, clear, tie, clear]
        self.assertEqual(prefix(steps, 1, RULES[RULE]), (1, False))
        self.assertEqual(prefix(steps, 2, RULES[RULE]), (1, True))
        self.assertEqual(prefix(steps, None, RULES[RULE]), (2, True))
        with self.assertRaises(ValueError):
            prefix(steps, len(steps), RULES[RULE])

    def test_trace_must_match_through_cached_decode(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ids = list(range(2049))
            (root / "long_prompts.json").write_text(json.dumps([dict(name="long_test", ids=ids, code="ok")]))
            (root / "test.json").write_text(json.dumps(dict(prompt=ids, text="ok", tokens=[2, 3])))
            trace = "BLOCK 2048 aaa\nBLOCK 1 bbb\nBLOCK 1 ccc\n"
            (root / "long_blocks.sha256").write_text(hashlib.sha256(trace.encode()).hexdigest() + "  test\n")
            with patch.object(check_profile, "__file__", str(root / "check_profile.py")):
                log = root / "test.log"
                log.write_text(trace)
                check_profile.check(root, root, "check", "test")
                for broken in (trace.replace("ccc", "ddd"), trace.split("BLOCK 1 ccc")[0]):
                    log.write_text(broken)
                    with self.assertRaises(ValueError):
                        check_profile.check(root, root, "check", "test")

    def test_live_profile_needs_every_frame_and_the_same_states(self):
        n, digest = long_states.PROMPTS["88k"]
        rows = [2048] * (n // 2048) + [n % 2048] + [1] * 63
        # The prompt before it only warms up.
        lines = ["LIVE 2048 {}", f"PROMPT 88k tokens={n} sha256={digest}", "STATE a 88k.read"]
        lines += [f"LIVE {r} " + json.dumps(dict(host_ms=1, read_ms=.5, main=dict(a=3, wait_aux_x=1), aux=dict(b=2)))
                  for r in rows]
        # The first step, right after the digest.
        lines[-63] = "LIVE 1 " + json.dumps(dict(host_ms=90, read_ms=.5, main=dict(a=90), aux=dict(b=2)))
        lines += ["STATE b 88k.decoded", f"TOKENS 88k {list(range(64))}", "LONG DIGEST OK"]

        def time(seconds, ms):
            # The two kinds of step tell a mean from a median.
            return "TIME 88k " + json.dumps(dict(prompt_seconds=seconds, step_ms=[99] + [ms - 1] * 31 + [ms + 1] * 31))

        with tempfile.TemporaryDirectory() as folder:
            plain, timed = Path(folder) / "plain.log", Path(folder) / "live.log"
            plain.write_text("\n".join([line for line in lines if line[:4] != "LIVE"] + [time(5, 7)]))
            timed.write_text("\n".join(lines + [time(5.1, 10.5)]))
            with patch("builtins.print") as printed:
                check_profile.live(plain, timed, ["88k"])
            text = "\n".join(str(call.args[0]) for call in printed.call_args_list)
            self.assertIn("88k prompt: wall 5000.000 ms plain, 5100.000 ms timed, +2.0%, within 5%", text)
            self.assertIn("88k step: wall 7.000 ms plain, 10.000 ms timed, +42.9%, over 5%", text)
            self.assertIn("88k step, main stream: 4.000 ms\n  a                     3.000 ms   75.0%", text)
            self.assertIn("88k prompt, aux stream: 86.000 ms", text)
            self.assertIn("88k step: means over 62 steps. The first one, right after the digest, is left out "
                          "(99.000 ms plain, 98.500 ms timed)", text)
            self.assertIn("88k step, host launching: 1.000 ms", text)
            self.assertNotIn("prompt, host launching", text)
            for broken in (lines[:5] + lines[6:], [line.replace("STATE b", "STATE c") for line in lines]):
                timed.write_text("\n".join(broken + [time(5, 7)]))
                with self.assertRaises(ValueError):
                    check_profile.live(plain, timed, ["88k"])

    def test_long_states_of_a_kv_format_are_held_to_its_own_file(self):
        def log(root, name, kind=None, pattern="00000000"):
            lines = ([f"KV FORMAT {kind}"] if kind else []) + [f"POISON {pattern}"]
            for i, (size, (length, digest)) in enumerate(long_states.PROMPTS.items()):
                lines += [f"PROMPT {size} tokens={length} sha256={digest}", f"STATE {i}r {size}.read",
                          f"STATE {i}d {size}.decoded", f"TOKENS {size} {list(range(64))}"]
            (root / name).write_text("\n".join(lines + ["LONG DIGEST OK"]))
            return root / name

        self.assertEqual(long_states.baseline().name, "long_states.sha256")
        self.assertEqual(long_states.baseline("fp8").name, "long_states.fp8.sha256")
        with self.assertRaises(ValueError):
            long_states.baseline("../fp8")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plain, fp8 = log(root, "plain"), log(root, "fp8", "fp8")
            self.assertEqual((long_states.kv_format(plain), long_states.kv_format(fp8)), ("bf16", "fp8"))
            # Two formats never make one record, also when their states happen to agree.
            with self.assertRaises(ValueError):
                long_states.record(plain, log(root, "other", "fp8", pattern="46404640"))
            self.assertIn("0r  88k.read", long_states.record(fp8, log(root, "again", "fp8", pattern="46404640")))
            # Without a file given, each is looked up beside this script, by its format.
            asked = []
            with patch.object(long_states, "recorded", side_effect=lambda path: asked.append(path.name) or {}):
                for run in (plain, fp8):
                    with self.assertRaises(ValueError):
                        long_states.check(run)
            self.assertEqual(asked, ["long_states.sha256", "long_states.fp8.sha256"])
        # What is in Git holds every state of every size, in both formats, and they differ.
        one, two = long_states.recorded(long_states.baseline()), long_states.recorded(long_states.baseline("fp8"))
        self.assertEqual(list(one), [f"{s}.{at}" for s in long_states.PROMPTS for at in ("read", "decoded")])
        self.assertEqual(list(two), list(one))
        self.assertFalse(set(one.values()) & set(two.values()))

    def test_long_states_tell_a_changed_baseline_from_a_bad_run(self):
        def log(root, name, states="abcdef", tokens=64, end="LONG DIGEST OK", pattern="00000000"):
            lines = [f"POISON {pattern}", "warm-up"]
            for i, (size, (length, digest)) in enumerate(long_states.PROMPTS.items()):
                lines += [f"PROMPT {size} tokens={length} sha256={digest}",
                          f"STATE {states[2 * i]} {size}.read", f"STATE {states[2 * i + 1]} {size}.decoded",
                          f"TOKENS {size} {list(range(tokens))}"]
            (root / name).write_text("\n".join(lines + [end]))
            return root / name

        def code(call, *args):
            with self.assertRaises(SystemExit) as stopped:
                call(*args)
            return stopped.exception.code

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            good, baseline = log(root, "good"), root / "long_states.sha256"
            self.assertEqual(code(long_states.check, good, baseline), 2)
            # Two runs over the same bytes prove less.
            with self.assertRaises(ValueError):
                long_states.record(good, log(root, "again"))
            baseline.write_text(long_states.record(good, log(root, "again", pattern="46404640")))
            self.assertEqual(baseline.read_text().splitlines()[:2], ["a  88k.read", "b  88k.decoded"])
            long_states.check(good, baseline)
            other = log(root, "other", states="abcdeg", pattern="46404640")
            self.assertEqual(code(long_states.check, other, baseline), 3)
            self.assertEqual(code(long_states.record, good, other), 4)
            for bad in (log(root, "short", tokens=63), log(root, "cut", end="")):
                with self.assertRaises(ValueError):
                    long_states.check(bad, baseline)
            # A prompt of another text must not look like a changed state.
            good.write_text(good.read_text().replace("sha256=f", "sha256=0"))
            with self.assertRaises(ValueError):
                long_states.check(good, baseline)
            rows = [dict(name=f"long_{n}k", ids=[n] * n) for n in (4, 16, 64)]
            (root / "long_prompts.json").write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                long_states.prompts(root)

    def test_r6_uses_five_samples_per_case(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "run.log"
            rows = [r6_row(name, i) for name in (*speed.SHORT, *speed.LONG) for i in range(5)]
            log.write_text("\n".join(rows))
            medians = speed.summary(log)
            self.assertEqual({name: m["decode"] for name, m in medians.items()},
                             dict.fromkeys((*speed.SHORT, *speed.LONG), 202))
            for broken in (rows + rows[:1], rows[:-5], [row.replace("219613", "219612") for row in rows]):
                log.write_text("\n".join(broken))
                with self.assertRaises(ValueError):
                    speed.summary(log)

    def test_r6_judges_what_both_logs_measured_alike(self):
        def code(*args):
            with patch("sys.argv", ["speed.py", *map(str, args)]):
                try:
                    speed.main()
                except SystemExit as stopped:
                    return stopped.code
            return None

        def log(name, cases=(*speed.SHORT, *speed.LONG), engine="rllm", kv="bf16", **change):
            path = root / name
            def row(case, seed):
                values = dict(engine=engine, kv=kv)
                values.update(change.get(case, {}))
                return r6_row(case, seed, **values)
            path.write_text("\n".join(row(c, i) for c in cases for i in range(5)))
            return path

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = log("run")
            # Without --marks it is one card: the floors against an R6 of one card.
            self.assertIn("no R6 log of one card", code("report", run))
            self.assertIsNone(code("report", run, "--one-card-before", run))
            self.assertIsNone(code("report", run, run))
            old = log("old")
            self.assertIsNone(code("report", run, old))
            self.assertIsNone(code("report", run, "--one-card-before", old))
            self.assertIn("story decode", code("report", run, log("old", story=dict(decode=220))))
            self.assertIn("story decode", code("report", run, "--one-card-before",
                                               log("old", story=dict(decode=220))))
            self.assertIn("long read", code("compare", run, log("new", long=dict(read=40000))))
            self.assertIn("long_255k decode", code("compare", run, log("new", long_255k=dict(decode=220))))
            # One card holds no target of the project: neither 138 tok/s nor vLLM.
            slow = log("slow", code=dict(decode=130))
            self.assertIsNone(code("report", slow, slow))
            self.assertIsNone(code("report", run, run, "--vllm", log("vllm", engine="vllm", long_220k=dict(read=40000))))
            # Reading 88,000 tokens: no more than 5% below what the same KV format read last.
            said = code("report", log("slow", long=dict(read=13703)), root / "slow")
            self.assertIn("long read 13703.0, more than 5% below the 14425 of bf16", said)
            self.assertIsNone(code("report", log("slow", long=dict(read=13704)), root / "slow"))
            self.assertIsNone(code("report", log("slow", kv="fp8", long=dict(read=13703)), root / "slow", "--kv", "fp8"))
            self.assertIsNone(code("report", log("slow", kv="fp8", long=dict(read=13180)), root / "slow", "--kv", "fp8"))
            said = code("report", log("slow", kv="fp8", long=dict(read=13179)), root / "slow", "--kv", "fp8")
            self.assertIn("long read 13179.0, more than 5% below the 13873 of fp8", said)
            self.assertIn("long length", code("report", log("short", long=dict(tokens=60)), run))
            # A slow vLLM does not hide that rllm fell.
            self.assertIn("long_255k read", code("report", log("fell", long_255k=dict(read=10000)), run,
                                                 "--vllm", log("vllm", engine="vllm", long_255k=dict(read=9000))))
            # Another engine is no yardstick, and neither is a log that does not name its own.
            for engine in ("mtp", "rllm", None):
                other = log("other", **{name: dict(engine=engine) for name in (*speed.SHORT, *speed.LONG)})
                self.assertIn("not a log of vLLM", code("report", run, run, "--vllm", other))
            # Every wrong passcode is named, next to what else failed, after the whole table.
            rows = [r6_row(c, i, **({"passcode_ok": False} if (c, i) in (("long", 3), ("long_255k", 0)) else {}))
                    for c in (*speed.SHORT, *speed.LONG) for i in range(5)]
            (root / "wrong").write_text("\n".join(rows))
            for mode in ("report", "compare"):
                with patch("builtins.print") as printed:
                    said = code(mode, root / "wrong", log("fast", story=dict(decode=220)))
                self.assertIn("Wrong passcode: long seed 3, long_255k seed 0", said)
                self.assertIn("story decode", said)
                self.assertTrue(any("long_255k decode median" in str(c.args[0]) for c in printed.call_args_list))
            self.assertIn("long seed 0", code("report", log("silent", long=dict(passcode_ok=None)), run))

    def test_server_mode_saves_answers_and_wants_the_passcode_early(self):
        bodies = []

        class Server(http.server.BaseHTTPRequestHandler):
            answer = "Mật mã là 4729-XANH."

            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                bodies.append(body)
                self.send_response(200)
                self.end_headers()
                tokens = body["max_tokens"] if body.get("ignore_eos") else 3
                usage = dict(prompt_tokens=len(body["prompt"]), completion_tokens=tokens)
                for event in (dict(choices=[dict(text=self.answer)]), dict(choices=[dict(text=" Hết.")]),
                              dict(choices=[], usage=usage)):
                    time.sleep(.002)
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with tempfile.TemporaryDirectory() as folder:
                cases, answers = Path(folder) / "cases.json", Path(folder) / "answers"
                answers.mkdir()
                long = dict(name="long", prompt=[1, 2], max_tokens=500, ignore_end=True,
                            passcode="4729-XANH", passcode_within=200)
                cases.write_text(json.dumps([dict(name="code", prompt=[1], max_tokens=1500), long]))
                with patch("builtins.print") as printed:
                    speed.http(cases, url, "other", answers)
                rows = [json.loads(call.args[1]) for call in printed.call_args_list]
                self.assertEqual([r["engine"] for r in rows], ["other"] * 10)
                self.assertEqual([r["tokens"] for r in rows], [3] * 5 + [500] * 5)
                self.assertEqual([r["passcode_ok"] for r in rows], [None] * 5 + [True] * 5)
                self.assertEqual([b.get("ignore_eos", False) for b in bodies], [False] * 6 + [True] * 5)
                self.assertEqual((answers / "long-4.txt").read_text(encoding="utf-8"), "Mật mã là 4729-XANH. Hết.")
                self.assertEqual(len(list(answers.iterdir())), 10)
                Server.answer = "x" * 200 + "4729-XANH"
                with patch("builtins.print") as printed:
                    speed.http(cases, url, "other", answers)
                rows = [json.loads(call.args[1]) for call in printed.call_args_list]
                self.assertEqual([r["passcode_ok"] for r in rows], [None] * 5 + [False] * 5)

                cases.write_text(json.dumps([dict(name="short", prompts=[[1], [1, 2]], max_tokens=4)]))
                with patch("builtins.print") as printed:
                    batch_speed.http(cases, url, "other", answers)
                self.assertEqual([json.loads(call.args[1])["engine"] for call in printed.call_args_list], ["other"] * 2)
                self.assertTrue((answers / "short-2x-1.txt").read_text(encoding="utf-8").endswith(" Hết."))
                with patch("builtins.print") as printed:
                    batch_speed.http(cases, url, "other", answers, rounds=3)
                rows = [json.loads(call.args[1]) for call in printed.call_args_list]
                self.assertEqual([(r["sessions"], r["round"]) for r in rows], [(1, 0), (2, 0), (2, 1), (2, 2)])
                self.assertTrue((answers / "short-2x-1-2.txt").is_file())
        finally:
            server.shutdown()
            server.server_close()

    def test_e7_one_timestamp_per_rllm_token(self):
        row = dict(engine="rllm", name="short", sessions=1, round=0, prompts=[10], max_tokens=1000,
                   stamps=[[i / 100 for i in range(500)]])
        with self.assertRaisesRegex(ValueError, "one timestamp"):
            speeds(row)
        wrong = batch_speed.check_cases({("short", 1): [row]}, "rllm")
        self.assertIn("one timestamp", str(wrong))
        self.assertAlmostEqual(speeds(dict(row, engine="vllm"))[0][0], 200)
        row["stamps"] = [[i / 100 for i in range(1000)]]
        self.assertAlmostEqual(speeds(row)[0][0], 100)
        row["stamps"][0].append(10.)
        with self.assertRaisesRegex(ValueError, "one timestamp"):
            speeds(row)

    def test_sessions_count_only_while_all_generate(self):
        # The first session draws at 100/s, at 10/s while the second reads, then at 50/s.
        one = [i / 100 for i in range(100)] + [1 + i / 10 for i in range(20)] + [3 + i / 50 for i in range(200)]
        two = [3 + i / 50 for i in range(300)]

        def rows(engine, *factors):
            """The complete short and long matrix expected from batch_speed.http."""
            factors = factors or (1,)
            streams = [[i / 50 + offset for i in range(1000)] for offset in (0, .01, .02, .03)]
            prompts = (9, 19, 29, 39)
            made = []
            for name in ("short", "long"):
                for sessions in range(1, 5):
                    count = 3 if name == "long" and sessions == 4 else 1
                    for round_no in range(count):
                        factor = factors[round_no] if round_no < len(factors) else factors[-1]
                        made.append(dict(engine=engine, name=name, sessions=sessions, round=round_no,
                                         max_tokens=1000, prompts=list(prompts[:sessions]),
                                         stamps=[[t / factor for t in streams[i]] for i in range(sessions)],
                                         session="rllm-20261219T101500Z-7", t=1797675600.0))
            return made

        def write(path, engine, *factors):
            path.write_text("\n".join("BATCH " + json.dumps(r) for r in rows(engine, *factors)))

        # With a log of vLLM both are held to one session.
        row = dict(name="long", sessions=2, prompts=[9, 9], stamps=[one, two], session="rllm-20261219T101500Z-7",
                   t=1797675600.0)
        rates, gap = speeds(row)
        self.assertAlmostEqual(min(rates), 50, places=3)
        self.assertAlmostEqual(gap, 100, places=3)
        # The only long gap is the one in which the second prompt ends.
        stall = [0, .01, .16] + [.17 + i / 100 for i in range(200)]
        other = [.15 + i / 100 for i in range(200)]
        self.assertAlmostEqual(speeds(dict(row, stamps=[stall[1:], other]))[1], 150, places=3)
        # Two tokens per event are twice the speed.
        self.assertAlmostEqual(speeds(dict(row, stamps=[two, two], max_tokens=600))[0][0], 100, places=3)
        with self.assertRaises(ValueError):
            speeds(dict(row, stamps=[[0, 1], [1, 2]]))
        with tempfile.TemporaryDirectory() as folder:
            ours, theirs = Path(folder) / "ours", Path(folder) / "theirs"
            held = Path(folder) / "rllm-20261219T101500Z-7.txt"
            held.write_text("SESSION_START 2026-12-19T10:15:00Z\n")
            write(ours, "rllm")
            write(theirs, "vllm")
            report(ours, theirs, held)
            write(theirs, "vllm", 2)
            with self.assertRaises(SystemExit):
                report(ours, theirs, held)

            # Several rounds: each is printed, and the medians decide.
            def rounds(path, *factors, engine):
                made = rows(engine, *factors)
                if len(factors) == 1:
                    made = [r for r in made if (r["name"], r["sessions"], r["round"]) != ("long", 4, 1)
                            and (r["name"], r["sessions"], r["round"]) != ("long", 4, 2)]
                path.write_text("\n".join("BATCH " + json.dumps(r) for r in made))

            def said():
                with patch("builtins.print") as printed:
                    try:
                        report(ours, theirs, held)
                        why = None
                    except SystemExit as stopped:
                        why = stopped.code
                return why, "\n".join(str(c.args[0]) for c in printed.call_args_list)

            rounds(ours, 1.1, .5, 1.2, engine="rllm")
            rounds(theirs, 1, 1.5, 1, engine="vllm")
            why, text = said()
            self.assertIsNone(why)
            self.assertIn("long x4 round 2: slowest session 25.0 tok/s, p95 gap 40 ms", text)
            self.assertIn("long x4 rounds of vllm: 50.0, 75.0, 50.0 tok/s", text)
            self.assertIn("long x4: median of 3, slowest session 55.0 tok/s, p95 gap while others read 18 ms, vllm 50.0 tok/s", text)
            rounds(ours, .99, 2, .5, engine="rllm")
            self.assertIn("speed", said()[0])
            # One round against three is no comparison.
            rounds(ours, 2, engine="rllm")
            self.assertIn("expected rounds 0 to 2 once each", said()[0])

    def test_two_cards_are_held_to_every_chunk_and_to_the_drawn_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)

            def card(who, hashes, token=7, lost=0, loads=()):
                loads = dict(loads)
                rows = list(zip(pair_blocks.chunks(5000), hashes))[:3 - lost]
                (out / f"{who}.check.log").write_text("noise\n" + "".join(f"BLOCK {n} {h}\n" for n, h in rows))
                (out / f"{who}.check.json").write_text(json.dumps({"prompt": [1] * 5000, "tokens": [token]}))
                (out / f"{who}.time.log").write_text("".join(
                    f"PROFILE {n} " + json.dumps({"moe": 10.0 * (i + 1), "embed": 1.0, **loads}) + "\n"
                    for i, n in enumerate(pair_blocks.chunks(5000))))
                (out / f"{who}.time.json").write_text(json.dumps({"prompt_seconds": 2.0 if who == "main" else 4.0}))

            def said():
                with patch("builtins.print") as printed:
                    code = pair_blocks.compare(out)
                return code, "\n".join(str(c.args[0]) for c in printed.call_args_list)

            self.assertEqual(pair_blocks.chunks(5000), [2048, 2048, 904])
            card("main", "abc")
            card("peer", "abc")
            code, text = said()
            self.assertEqual(code, 0)
            self.assertIn("PAIR BLOCKS OK: 3 chunks of 5000 tokens", text)
            # 10 + 20 + 30 over the chunks, and 30 in the last one alone.
            self.assertRegex(text, r"moe\s+60\.0\s+60\.0\s+1\.00\s+30\.0\s+30\.0\s+1\.00")
            self.assertIn("peer: prompt 4.0 s with the layers streamed, 1250 tok/s", text)
            # Without the label that holds the loads, no total is free of them, and that is said.
            self.assertIn("NO LABEL hyper_attn", text)
            card("main", "abc", loads={"hyper_attn": 100.0})
            card("peer", "abc", loads={"hyper_attn": 300.0})
            code, text = said()
            self.assertNotIn("NO LABEL", text)
            self.assertRegex(text, r"all\s+363\.0\s+963\.0\s+2\.65")
            self.assertRegex(text, r"all but hyper_attn\s+63\.0\s+63\.0\s+1\.00\s+31\.0\s+31\.0\s+1\.00")
            card("peer", "abd")
            code, text = said()
            self.assertEqual(code, 3)
            self.assertIn("PAIR BLOCKS DIFFER: chunks [2] of 3, the drawn token is the same", text)
            card("peer", "abc", token=8)
            self.assertEqual(said()[0], 3)
            # A run that stopped early is no agreement.
            card("peer", "abc", lost=1)
            with self.assertRaisesRegex(ValueError, "the peer card hashed chunks of"):
                pair_blocks.compare(out)

    def test_front_and_split_agree_on_every_chunk_at_the_cut_and_on_the_band(self):
        with tempfile.TemporaryDirectory() as tmp:
            def log(name, mode="front", cuts=("aa", "bb", "cc"), digest="dd", lost=(), repeat=1, times=None,
                    odd=()):
                lines = [f"FRONT MODE mode={mode} k=8 kv=fp8 prompt=88k tokens=5000 chunks=3 probe=1 "
                         f"keep_prefixes=0 repeat={repeat}", "KV FORMAT fp8"]
                for rep in range(repeat):
                    for c, (tokens, cut) in enumerate(zip((2048, 2048, 904), cuts)):
                        if (rep, c) in lost:
                            continue
                        if (rep, c) in odd:
                            cut = "zz"
                        front, back = times[rep][c] if times else (1.0, 2.0)
                        lines.append(f"FRONT CHUNK rep={rep} chunk={c} tokens={tokens} front_ms={front:.3f} "
                                     f"back_ms={back:.3f} cut={cut}")
                    lines.append(f"FRONT BAND rep={rep} layers=8 digest={digest}")
                    lines.append(f"FRONT TOTAL rep={rep} tokens=5000 ms=9.000 tok_s=1.0 probe=1 token=7")
                path = Path(tmp) / f"{name}.log"
                path.write_text("\n".join(lines) + "\n")
                return str(path)

            def said(*logs):
                with patch("builtins.print") as printed:
                    code = front_pair.compare(*logs)
                return code, "\n".join(str(c.args[0]) for c in printed.call_args_list)

            peer = log("peer")
            code, text = said(peer, log("main", mode="split"))
            self.assertEqual(code, 0, text)
            self.assertIn("FRONT PAIR OK: 3 chunks, 1 and 1 repeats, band of 8 layers dd", text)
            main = log("main", cuts=("aa", "bX", "cc"))
            code, text = said(peer, main)
            self.assertEqual(code, 3)
            self.assertIn(f"rep 0 chunk 1 of {main}: the hidden rows at the cut differ from rep 0 of {peer}", text)
            self.assertNotIn("chunk 0", text)
            main = log("main", lost={(0, 2)})
            code, text = said(peer, main)
            self.assertEqual(code, 3)
            self.assertIn(f"rep 0 chunk 2: missing in {main}", text)
            # The same chunk lost in both is still lost.
            code, text = said(log("peer1", lost={(0, 1)}), log("main1", lost={(0, 1)}))
            self.assertEqual(code, 3)
            self.assertEqual(text.count("rep 0 chunk 1: missing in"), 2)
            code, text = said(peer, log("main", digest="de"))
            self.assertEqual(code, 3)
            self.assertIn("band digest ('8', 'de') against ('8', 'dd')", text)
            # Every repeat counts, the second as much as the first, and the faster card may repeat
            # more often than the other.
            code, text = said(log("peer2", repeat=3), log("main2", repeat=2, lost={(1, 0)}))
            self.assertEqual(code, 3)
            self.assertIn("rep 1 chunk 0: missing in", text)
            code, text = said(log("peer2", repeat=3), log("main2", repeat=2))
            self.assertEqual(code, 0, text)
            self.assertIn("FRONT PAIR OK: 3 chunks, 3 and 2 repeats", text)
            code, text = said(log("peer2", repeat=3, odd={(2, 0)}), log("main2", repeat=2))
            self.assertEqual(code, 3)
            self.assertIn("rep 2 chunk 0 of", text)
            # Another prompt is no comparison.
            other = Path(tmp) / "other.log"
            other.write_text(Path(peer).read_text().replace("chunks=3", "chunks=4"))
            self.assertIn("3 chunks in", said(peer, str(other))[1])
            # A run without --probe has nothing to compare.
            bare = Path(tmp) / "bare.log"
            bare.write_text(Path(peer).read_text().replace("FRONT CHUNK", "#"))
            self.assertEqual(said(peer, str(bare))[0], 1)

            # How `predict` counts: f = 10, 12, 9 on the peer and b = 30 on the main card. The peer is never
            # the slower one, so the loop is 10 + 3 x (30 + h): 112 ms with h = 4, 124 with h = 8.
            slow = [[(10.0, 0.0), (12.0, 0.0), (9.0, 0.0)]]
            front = log("front", times=slow)
            split = log("split", mode="split", times=[[(0.0, 30.0)] * 3])
            with patch("builtins.print"):
                got = front_pair.predict(front, split, 5000, read_ms=200.0, loop_ms=120.0, store_ms=1.0)
            self.assertEqual([(h, kept) for h, kept, *_ in got], [(4, "off"), (4, "on"), (8, "off"), (8, "on")])
            self.assertEqual([round(loop, 3) for _, _, loop, _, _ in got], [112.0, 112.0, 124.0, 124.0])
            self.assertEqual([round(read, 3) for _, _, _, read, _ in got], [192.0, 195.0, 204.0, 207.0])
            self.assertAlmostEqual(got[0][4], 5000 / 0.192)
            # A peer slower than the main card holds the next chunk back: 10 + (40 + 4) + 2 x (30 + 4).
            front = log("front", times=[[(10.0, 0.0), (40.0, 0.0), (9.0, 0.0)]])
            with patch("builtins.print"):
                self.assertEqual(front_pair.predict(front, split, 5000, 200.0, 120.0)[0][2], 122.0)
            # The median over the repeats, chunk by chunk.
            front = log("front", repeat=3, times=[[(10.0, 0)] * 3, [(50.0, 0)] * 3, [(11.0, 0)] * 3])
            split = log("split", mode="split", repeat=3, times=[[(0, 30.0)] * 3] * 3)
            with patch("builtins.print"):
                self.assertEqual(front_pair.predict(front, split, 5000, 200.0, 120.0)[0][2], 113.0)
            # The peer repeats more often, and what it read after the main card ended does not count.
            front = log("front", repeat=5, times=[[(10.0, 0)] * 3, [(50.0, 0)] * 3, [(11.0, 0)] * 3] + [[(1.0, 0)] * 3] * 2)
            with patch("builtins.print"):
                self.assertEqual(front_pair.predict(front, split, 5000, 200.0, 120.0)[0][2], 113.0)
            # Both runs whole, and of the same band.
            with self.assertRaisesRegex(ValueError, "no chunk 2 in rep 0"):
                front_pair.predict(log("front", lost={(0, 2)}), log("split", mode="split"), 5000, 200.0, 120.0)
            with self.assertRaisesRegex(ValueError, "expected front K and split K"):
                front_pair.predict(log("front"), log("whole", mode="whole"), 5000, 200.0, 120.0)
            # The loop of one card: the three chunks of a whole run, and of no other run.
            whole = log("whole", mode="whole", times=[[(40.0, 0.0), (41.0, 0.0), (39.5, 0.0)]])
            self.assertEqual(front_pair.loop(whole), 120.5)
            with self.assertRaisesRegex(ValueError, "expected a whole run"):
                front_pair.loop(split)

    def test_a_piped_read_is_held_to_the_bits_of_one_card_and_to_the_speed_it_buys(self):
        with tempfile.TemporaryDirectory() as tmp:
            def piped(name, paths=("one", "pipe", "pipe", "one", "one", "pipe"), ms=None, change=None,
                      lost=(), steps="5,6", probe=0):
                alternate = int("one" in paths)
                repeat = len(paths) // (1 + alternate)
                lines = [f"FRONT MODE mode=pipe k=10 kv=fp8 prompt=88k tokens=5000 chunks=3 probe={probe} "
                         f"keep_prefixes=0 repeat={repeat} alternate={alternate} steps=2"]
                for rep, path in enumerate(paths):
                    if rep in lost:
                        continue
                    row = dict(rep=rep, pair=rep // 2, path=path, tokens=5000,
                               ms=(ms or {}).get(path, dict(one=100.0, pipe=80.0)[path]), tok_s=1.0,
                               piped=3 if path == "pipe" else 0, digest="dd", token=7, steps=steps)
                    row.update((change or {}).get(rep, {}))
                    lines.append("FRONT READ " + " ".join(f"{k}={v}" for k, v in row.items()))
                path = Path(tmp) / f"{name}.log"
                path.write_text("\n".join(lines) + "\n")
                return str(path)

            def whole(name, times=(100.0, 101.0, 99.0), probe=0):
                lines = [f"FRONT MODE mode=whole k=0 kv=fp8 prompt=88k tokens=5000 chunks=3 probe={probe} "
                         "keep_prefixes=0 repeat=3"]
                lines += [f"FRONT TOTAL rep={i} tokens=5000 ms={t:.3f} tok_s=1.0 probe={probe} token=7"
                          for i, t in enumerate(times)]
                path = Path(tmp) / f"{name}.log"
                path.write_text("\n".join(lines) + "\n")
                return str(path)

            def said(*argv):
                with patch("builtins.print") as printed:
                    code = front_pair.main(["pipe", *argv])
                return code, "\n".join(str(c.args[0]) for c in printed.call_args_list)

            good = piped("good")
            code, text = said(good)
            self.assertEqual(code, 0, text)
            self.assertIn("PIPE PAIR OK: 6 reads, 3 of them through the pipe with all 3 chunks, k=10 fp8, "
                          "digest dd", text)
            self.assertEqual(said(piped("alone", paths=("pipe",) * 3))[0], 0)
            for name, change in (("digest", {2: dict(digest="xx")}), ("token", {5: dict(token=8)}),
                                 ("steps", {1: dict(steps="5,9")}), ("short", {2: dict(piped=2)}),
                                 ("sneaked", {3: dict(piped=3)}), ("path", {0: dict(path="whole")})):
                with self.subTest(name):
                    code, text = said(piped(name, change=change))
                    self.assertEqual(code, 3, text)
                    self.assertIn("PIPE PAIR DIFFER", text)
            self.assertEqual(said(piped("lost", lost={4}))[0], 3)
            self.assertEqual(said(piped("twice", change={4: dict(rep=3)}))[0], 3)
            self.assertEqual(said(piped("no-pipe", paths=("one", "one"), change={1: dict(piped=0)}))[0], 3)
            self.assertEqual(said(piped("uneven", paths=("one", "pipe", "pipe", "pipe")))[0], 3)
            self.assertEqual(said(piped("one-step", steps="5"))[0], 3)
            code, text = said(piped("empty", paths=()))
            self.assertEqual((code, text), (1, f"PIPE PAIR NO READS in {Path(tmp) / 'empty.log'}"))

            # One card 100 ms, the pipe 80: R6 of 110 ms would take 90, which is 55,556 tok/s.
            speed = ("--whole", whole("whole"), "--r6-tokens", "5000", "--r6-ms", "110")
            code, text = said(good, *speed, "--above", "50000", "--above", "40000")
            self.assertEqual(code, 0, text)
            self.assertIn("PIPE SPEED tokens=5000 one_ms=100.0 one_range=99.0..101.0 two_ms=80.0 "
                          "two_range=80.0..80.0 saving_ms=20.0 paired_saving_ms=20.0 drift=0 r6_tokens=5000 "
                          "r6_ms=110.0 implied_ms=90.0 implied_tok_s=55556", text)
            self.assertIn("PIPE SPEED OK: 55556 tok/s, above 50000, 40000", text)
            code, text = said(good, *speed, "--above", "55400")
            self.assertEqual(code, 0, text)
            self.assertIn("PIPE SPEED EDGE: 55556 tok/s is above 55400, but less than 1% above 55400", text)
            code, text = said(good, *speed, "--above", "50000", "--above", "55556")
            self.assertEqual(code, 4, text)
            self.assertIn("PIPE SPEED MISSED: 55556 tok/s, needed above 50000, 55556", text)
            # Inside the pairs one card took 110 ms: the saving of the pairs is 30, not 20.
            code, text = said(piped("drift", ms=dict(one=110.0)), *speed, "--above", "50000")
            self.assertEqual(code, 0, text)
            self.assertIn("paired_saving_ms=30.0 drift=1", text)
            self.assertIn("PIPE SPEED EDGE", text)
            # The prompt of R6 may be a little longer: the saving grows with it.
            code, text = said(good, "--whole", whole("whole"), "--r6-tokens", "5025", "--r6-ms", "110",
                              "--above", "50000")
            self.assertIn("implied_ms=89.9 implied_tok_s=55895", text)
            self.assertEqual(said(good, *speed, "--above", "50000")[0], 0)
            with self.assertRaisesRegex(ValueError, "without --probe"):
                said(good, "--whole", whole("probed", probe=1), *speed[2:], "--above", "1")
            with self.assertRaisesRegex(ValueError, "the pipe was probed"):
                said(piped("pipe-probed", probe=1), *speed, "--above", "1")
            with self.assertRaisesRegex(ValueError, "too few"):
                said(good, "--whole", whole("two", times=(1.0, 2.0)), *speed[2:], "--above", "1")
            with self.assertRaisesRegex(ValueError, "R6 reads 6000 tokens"):
                said(good, "--whole", whole("whole"), "--r6-tokens", "6000", "--r6-ms", "110", "--above", "1")
            # The read of R6 from its own lines: five samples of the case, the median counts.
            r6 = Path(tmp) / "r6.log"
            r6.write_text("".join(r6_row("long", seed, read=87893 / (100.0 + seed) * 1e3) + "\n"
                                  for seed in range(5)))
            self.assertEqual(front_pair.r6_read(r6, "long"), (87893, 102.0))
            with self.assertRaisesRegex(ValueError, "missing or duplicate samples"):
                front_pair.r6_read(r6, "long_220k")
            with patch("builtins.print") as printed:
                self.assertEqual(front_pair.main(["total", whole("whole"), "--at-most", "100"]), 0)
                self.assertEqual(front_pair.main(["total", whole("whole"), "--at-most", "99.9"]), 4)
            self.assertEqual(printed.call_args_list[0].args[0],
                             "TOTAL mode=whole tokens=5000 reads=3 median_ms=100.0 range=99.0..101.0")
            with self.assertRaisesRegex(ValueError, "without --probe"):
                front_pair.main(["total", whole("probed", probe=1)])
            # A read that differs is never timed.
            code, text = said(piped("bad", change={2: dict(digest="xx")}), *speed, "--above", "1")
            self.assertEqual(code, 3)
            self.assertNotIn("PIPE SPEED", text)


def printed_by(call, *args):
    """(what the call returned, or the code it ended with; what it printed, one string)."""
    with patch("builtins.print") as printed:
        try:
            got = call(*args)
        except SystemExit as stopped:
            got = stopped.code
    return got, "\n".join(" ".join(map(str, c.args)) for c in printed.call_args_list)


def speed_main(*args):
    with patch("sys.argv", ["speed.py", *map(str, args)]):
        return printed_by(speed.main)


class TwoCardsOverHttp(unittest.TestCase):
    """The judges of a server on two cards, on made-up logs."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def write(self, name, lines):
        path = self.root / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def r6(self, name, **change):
        return self.write(name, [r6_row(c, i, kv="fp8", **change.get(c, {})) for c in (*speed.SHORT, *speed.LONG)
                                 for i in range(5)])

    def test_cold_prompts_keep_their_length_and_never_share_a_first_block(self):
        prompt = list(range(5000))
        variants = [speed.cold(prompt, v) for v in range(1, 200)]
        self.assertTrue(all(len(v) == len(prompt) and sorted(v) == prompt for v in variants))
        self.assertEqual(len({tuple(v[:speed.BLOCK]) for v in variants} | {tuple(prompt[:speed.BLOCK])}), 200)
        self.assertTrue(all(v[speed.BLOCK:] == prompt[speed.BLOCK:] and v[:speed.COLD_FROM] == prompt[:speed.COLD_FROM]
                            for v in variants))
        with self.assertRaises(ValueError):
            speed.cold([5] * 5000, 1)

    def session(self, name="rllm-20261219T101500Z-7", start="2026-12-19T10:15:00Z", done=None):
        """A session file, as the head of soak.sh describes it."""
        lines = [f"SESSION_START {start}"] + ([f"SESSION_DONE rc=0 {done}"] if done else [])
        return self.write(f"{name}.txt", lines)

    def r6s(self, name, session="rllm-20261219T101500Z-7", t=1797675600.0, engine="rllm", **change):
        """An R6 log whose rows carry the session and a time inside it."""
        return self.r6(name, **{c: dict(dict(session=session, t=t, engine=engine), **change.get(c, {}))
                                for c in (*speed.SHORT, *speed.LONG)})

    def test_hard_marks_fail_below_16500_and_below_vllm(self):
        held = ("--session-file", self.session())
        vllm = self.r6s("vllm", engine="vllm", long=dict(read=16383), long_220k=dict(read=15715),
                        long_255k=dict(read=15574))
        fast = dict(long=dict(read=16501), long_220k=dict(read=15716), long_255k=dict(read=15575))
        code, text = speed_main("report", self.r6s("fast", **fast), "--vllm", vllm, "--marks", "--kv", "fp8", *held)
        self.assertIsNone(code)
        self.assertIn("MARK long_255k read: rllm 15575.0 tok/s, vLLM 15574.0 tok/s, +0.0%", text)
        self.assertNotIn("KNOWN GAP", text)
        code, _ = speed_main("report", self.r6s("slow", **dict(fast, long=dict(read=16500))), "--vllm", vllm,
                             "--marks", "--kv", "fp8", *held)
        self.assertIn("long read 16500.0, the mark is above 16500", code)
        code, _ = speed_main("report", self.r6s("slow", **dict(fast, long_220k=dict(read=15715))), "--vllm", vllm,
                             "--marks", "--kv", "fp8", *held)
        self.assertIn("long_220k read 15715.0, the mark is above vLLM 15715.0", code)
        code, _ = speed_main("report", self.r6s("slow", **dict(fast, long=dict(read=16600))), "--vllm",
                             self.r6s("vllm", engine="vllm", long=dict(read=16700)), "--marks", "--kv", "fp8", *held)
        self.assertIn("long read 16600.0, the mark is above vLLM 16700.0", code)
        code, _ = speed_main("report", self.r6s("fast", **fast), "--marks", "--kv", "fp8", *held)
        self.assertIn("the hard marks need a log of vLLM", code)
        # Decoding: the short cases at 138, the two longest at vLLM.
        code, _ = speed_main("report", self.r6s("slow", **dict(fast, code=dict(decode=137))), "--vllm", vllm,
                             "--marks", "--kv", "fp8", *held)
        self.assertIn("code decode", code)
        code, _ = speed_main("report", self.r6s("slow", **dict(fast, long_220k=dict(read=15716, decode=190))),
                             "--vllm", self.r6s("vllm", engine="vllm", long_220k=dict(read=15715, decode=300)), "--marks", *held)
        self.assertIn("long_220k decode, vLLM 300.0", code)
        # Without the marks the same run is judged as one card: no gap, no target.
        code, text = speed_main("report", self.r6s("slow", **dict(fast, long=dict(read=16500))), "--kv", "fp8",
                                "--one-card-before", self.r6s("before", **dict(fast, long=dict(read=16500))))
        self.assertIsNone(code)
        self.assertIn(speed.ONE_CARD, text)
        self.assertNotIn("KNOWN GAP", text)

    def pairs_log(self, on=.7, off=1.0, answer=lambda pair, front: f"a{pair}", pairs=5, name="pairs"):
        rows = []
        for case, (_, tokens) in speed.LONG.items():
            for pair in range(pairs):
                for front in speed.ORDER[2 * (pair % 2):][:2]:
                    rows.append("R6 " + json.dumps(dict(engine="rllm", name=case, seed=pair, pair=pair, front=front,
                                                        prompt=tokens, tokens=500, read=1, decode=200,
                                                        ttft=on if front == "on" else off,
                                                        answer=answer(pair, front))))
        return self.write(name, rows)

    def test_pairs_report_the_saving_and_take_the_worse_one_when_the_base_drifted(self):
        alone = self.r6("alone", long=dict(ttft=1.0), long_220k=dict(ttft=1.0), long_255k=dict(ttft=1.0))
        code, text = speed_main("pair-report", self.pairs_log(), "--alone", alone)
        self.assertIsNone(code)
        self.assertIn("PAIR long tokens=87893 on_ms=700.0 off_ms=1000.0 alone_ms=1000.0 saving_ms=300.0 "
                      "saving_pct=30.0 used_ms=300.0 used_pct=30.0 drift=0 in_process_pct=27.9 on_tok_s=125561", text)
        code, text = speed_main("pair-report", self.pairs_log(off=1.05), "--alone", alone)
        self.assertIsNone(code)
        self.assertIn("off_ms=1050.0 alone_ms=1000.0 saving_ms=350.0 saving_pct=33.3 used_ms=300.0 used_pct=30.0 "
                      "drift=1", text)
        self.assertIn("PAIR DRIFT long_255k", text)
        # Within 1% is no drift.
        self.assertIn("drift=0", speed_main("pair-report", self.pairs_log(off=1.01), "--alone", alone)[1])
        code, _ = speed_main("pair-report", self.pairs_log(answer=lambda p, f: f"a{p}{f}" if p == 3 else "a"),
                             "--alone", alone)
        self.assertIn("long: the answers with and without the pipe differ in pairs [3]", code)
        code, _ = speed_main("pair-report", self.pairs_log(pairs=2), "--alone", alone)
        self.assertIn("long: 2 reads with the pipe", code)

    def hit_log(self, on=100.0, off=150.0, cached=None, sweep=None, answer=None, old=False, name="hit.log",
                text=None):
        """HIT rows as speed.hit prints them. `cached` changes one row, `sweep` the gain by chunks,
        `answer` the text of the again-sent requests {(group, tail): text}, `text` that of every
        request {(group, rest, kind, tail): text}. `old`: as in old logs, the sweep without answers and
        rows with only the hash of the text."""
        rows = []

        def row(**r):
            said = (text or {}).get((r["group"], r["rest"], r["kind"], r["tail"]), r.pop("said"))
            r.update(answer=speed.answer_of(said))
            if not old:
                r.update(sweep=r["sweep"], tokens=16 if said else 0, text=said, pieces=speed.answer_of(json.dumps([said])))
            else:
                r.pop("sweep")
            rows.append(r)

        for g, (group, hit, rests, is_sweep) in enumerate(speed.HIT_GROUPS):
            check = not (old and is_sweep)
            row(group=group, answers=check, sweep=is_sweep, hit=hit, rest=0, kind="prime", tail=0, front="on",
                prompt=hit + 1024, reported=hit + 1024, cached=0, planned=0, ttft=1, said="p")
            for rest in rests:
                chunks = math.ceil(rest / speed.BLOCK)
                for i in range(2 * speed.PAIRS):
                    front = speed.ORDER[i % 4]
                    ms = off if front == "off" else (off * (1 - sweep[chunks]) if is_sweep else on)
                    row(group=group, answers=check, sweep=is_sweep, hit=hit, rest=rest, kind="timed", tail=i,
                        front=front, prompt=hit + rest, reported=hit + rest, cached=hit, planned=hit, ttft=ms / 1e3,
                        said=f"t{i}")
                if check:
                    for i in range(2 * speed.PAIRS):
                        if speed.ORDER[i % 4] == "on":
                            n = hit + rest
                            row(group=group, answers=check, sweep=is_sweep, hit=hit, rest=rest, kind="again", tail=i,
                                front="off", prompt=n, reported=n, cached=speed.last_block(n),
                                planned=speed.last_block(n), ttft=1, said=(answer or {}).get((group, i), f"t{i}"))
        if cached:
            rows[cached[0]]["cached"] = cached[1]
        return self.write(name, ["HIT " + json.dumps(r) for r in rows])

    def test_hit_then_continue_checks_every_cached_count_and_finds_r(self):
        self.assertEqual([(n, h) for n, h, *_ in speed.HIT_GROUPS][:3],
                         [("hit8k", 8192), ("hit100k", 102400), ("hit200k", 204800)])
        sweep = {3: .01, 4: .025, 6: .03, 8: .05}
        code, text = speed_main("hit-report", self.hit_log(sweep=sweep))
        self.assertIsNone(code)
        self.assertIn("HIT hit8k hit=8192 rest=81920 chunks=40 on_ms=100.0 off_ms=150.0 gain_pct=33.3", text)
        self.assertIn("HIT THRESHOLD R=4 chunks", text)
        _, text = speed_main("hit-report", self.hit_log(sweep={3: .03, 4: .01, 6: .03, 8: .05}))
        self.assertIn("HIT THRESHOLD R=6 chunks", text)
        _, text = speed_main("hit-report", self.hit_log(sweep={3: .03, 4: .03, 6: .03, 8: .01}))
        self.assertIn("HIT THRESHOLD NONE", text)
        code, _ = speed_main("hit-report", self.hit_log(sweep=sweep, cached=(3, 6144)))
        self.assertIn("6144 cached of", code)
        code, _ = speed_main("hit-report", self.hit_log(on=150.0, sweep=sweep))
        self.assertIn("hit8k rest 81920: the pipe took 150.0 ms, 150.0 without it", code)
        code, _ = speed_main("hit-report", self.hit_log(sweep=sweep, answer={("hit100k", 3): "other"}))
        self.assertIn("hit100k rest 20480: other answers without the pipe for tails [3]", code)
        # The answers of the sweep are checked as well, and never pass empty.
        code, text = speed_main("hit-report", self.hit_log(sweep=sweep))
        self.assertIn("HIT ANSWERS sweep100k rest=6144: 5 with the pipe, each the same sent again without it", text)
        code, _ = speed_main("hit-report", self.hit_log(sweep=sweep, answer={("sweep100k", 4): "other"}))
        self.assertIn("sweep100k rest 6144: other answers without the pipe for tails [4]", code)
        self.assertIn("sweep100k rest 16384: other answers without the pipe for tails [4]", code)
        empty = {(g, r, k, t): "" for g, _, rests, _ in speed.HIT_GROUPS for r in rests
                 for k in ("timed", "again") for t in range(10)}
        code, _ = speed_main("hit-report", self.hit_log(sweep=sweep, text=empty))
        self.assertIn("sweep100k rest 6144 again 0 (off): no text", code)
        self.assertIn("hit8k rest 81920 timed 0 (on): no text", code)
        # An old log: the sweep without answers, judged as it was then.
        code, text = speed_main("hit-report", self.hit_log(sweep=sweep, old=True))
        self.assertIsNone(code)
        self.assertIn("HIT THRESHOLD R=4 chunks", text)
        self.assertNotIn("HIT ANSWERS sweep100k", text)
        # One card: the pipe is not faster and R means nothing; counts and answers still count.
        code, text = speed_main("hit-report", self.hit_log(on=150.0, sweep={3: 0, 4: 0, 6: 0, 8: 0}), "--one-card")
        self.assertIsNone(code)
        self.assertIn("HIT THRESHOLD not judged: one card", text)
        code, _ = speed_main("hit-report", self.hit_log(sweep=sweep, cached=(3, 6144)), "--one-card")
        self.assertIn("6144 cached of", code)

    def test_every_answer_on_two_cards_is_that_of_one_card(self):
        sweep = {3: .03, 4: .03, 6: .03, 8: .05}
        one = self.hit_log(on=150.0, sweep={3: 0, 4: 0, 6: 0, 8: 0}, name="one.log")
        code, text = speed_main("hit-compare", one, self.hit_log(sweep=sweep, name="two.log"))
        self.assertIsNone(code)
        # Seven rests of ten tails, and the 35 sent with the pipe sent again without it.
        self.assertIn("HIT SAME AS ONE CARD: 35 requests with the pipe and 70 without it give the answer of one card, "
                      "of 105", text)
        other = self.hit_log(sweep=sweep, name="other.log", text={("sweep100k", 8192, "timed", 3): "x"})
        code, _ = speed_main("hit-compare", one, other)
        self.assertIn("sweep100k 8192 timed 3 (on): other answers, 't3' on one card, 'x' on two", code)
        empty = self.hit_log(sweep=sweep, name="empty.log", text={("hit8k", 81920, "timed", 0): ""})
        both = self.hit_log(on=150.0, sweep={3: 0, 4: 0, 6: 0, 8: 0}, name="both.log",
                            text={("hit8k", 81920, "timed", 0): ""})
        code, _ = speed_main("hit-compare", both, empty)
        self.assertIn("hit8k 81920 timed 0 on one card: no text", code)
        code, _ = speed_main("hit-compare", one, self.hit_log(sweep=sweep, name="old.log", old=True))
        self.assertIn("other requests", code)

    def test_hit_prompts_are_as_long_as_planned_and_find_only_the_prefix(self):
        class Letters:
            """A tokenizer of one token per character, with a chat template around the text."""
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [ord(c) for c in text]}

            def apply_chat_template(self, messages, **_):
                return "<|user|>" + messages[0]["content"] + "<|assistant|>"

        path = self.root / "hit.json"
        printed_by(speed.hit_prompts, path, Letters())
        groups = json.loads(path.read_text())
        self.assertEqual([(g["name"], len(g["prefix"]), [r["rest"] for r in g["runs"]]) for g in groups],
                         [(n, h, list(r)) for n, h, r, _ in speed.HIT_GROUPS])
        for g in groups:
            self.assertEqual(len(g["prefix"] + g["prime"]) // speed.BLOCK * speed.BLOCK, g["hit"])
            self.assertTrue(all(len(t) == r["rest"] and len(t) % speed.BLOCK == 0 and len(g["prefix"] + t) < 262144
                                for r in g["runs"] for t in r["tails"]))
            self.assertTrue(all(len(r["tails"]) == 2 * speed.PAIRS for r in g["runs"]))

    def test_the_rounds_of_the_sweep_stop_before_two_tails_share_a_seed(self):
        def seeds(rounds):
            return [speed.tail_seed(g, r, j) for g, (_, _, rests, sweep) in enumerate(speed.HIT_GROUPS)
                    for r in range(len(rests)) for j in range(2 * speed.PAIRS * (rounds if sweep else 1))]

        top = speed.SWEEP_ROUNDS_MAX
        self.assertEqual(top, 11)
        self.assertEqual(len(set(seeds(top))), len(seeds(top)))
        self.assertLess(len(set(seeds(top + 1))), len(seeds(top + 1)))
        # The first round has the seeds it always had.
        self.assertEqual(seeds(1), [1000 + 100 * g + 10 * r + j for g, (_, _, rests, _) in enumerate(speed.HIT_GROUPS)
                                    for r in range(len(rests)) for j in range(2 * speed.PAIRS)])
        for wrong in (0, top + 1, 100):
            with patch.dict("os.environ", {speed.SWEEP_ROUNDS_ENV: str(wrong)}), \
                    self.assertRaisesRegex(ValueError, f"{speed.SWEEP_ROUNDS_ENV}={wrong}: from 1 to {top}"):
                speed.hit_prompts(self.root / "hit.json", object())
        self.assertFalse((self.root / "hit.json").exists())

    def batch_log(self, name, factors):
        one = ([.5 + i / 100 for i in range(100)] + [1.5 + i / 10 for i in range(20)]
               + [3.5 + i / 50 for i in range(180)])
        two = [3.5 + i / 50 for i in range(300)]
        rows = []
        for i, (front, factor) in enumerate(factors):
            row = dict(engine="rllm", name="long", sessions=2, round=i // 2, prompts=[9, 9], max_tokens=300,
                       stamps=[[t * factor for t in one], [t * factor for t in two]])
            if front:
                row["front"] = front
            rows.append("BATCH " + json.dumps(row))
        return self.write(name, rows)

    def test_many_sessions_with_the_pipe_lose_nothing_against_the_better_base(self):
        alone = self.batch_log("alone", [(None, 1.0)] * 3)
        same = [("on", 1.0), ("off", 1.0), ("off", 1.0), ("on", 1.0), ("on", 1.0), ("off", 1.0)]
        missed, text = printed_by(batch_speed.pair_report, self.batch_log("same", same), alone)
        self.assertEqual(missed, [])
        self.assertIn("BATCH PAIR long x2: 3 runs each way, drift=0, OK", text)
        slow = [(f, 1.03 if f == "on" else 1.0) for f, _ in same]
        missed, _ = printed_by(batch_speed.pair_report, self.batch_log("slow", slow), alone)
        self.assertEqual([m.split(" +")[0] for m in missed],
                         ["first token at read position 1", "first token at read position 2", "whole run",
                          "draws -2.9%"])
        # The runs without the pipe drifted 5%: the pipe at +3% would pass against them, not against
        # the separate run.
        drifted = [(f, 1.03 if f == "on" else 1.05) for f, _ in same]
        missed, text = printed_by(batch_speed.pair_report, self.batch_log("drifted", drifted), alone)
        self.assertIn("BATCH PAIR DRIFT", text)
        self.assertIn("whole run +3.0%", missed)
        missed, _ = printed_by(batch_speed.pair_report, self.batch_log("odd", same[:5]), alone)
        self.assertEqual(missed, ["3 runs with the pipe and 2 without"])

    def recorded(self, part):
        """BATCH lines of a real run (batch_pairs.json.gz): the stamps back from microseconds and gaps."""
        data = json.loads(gzip.decompress((Path(__file__).parent / "batch_pairs.json.gz").read_bytes()))
        lines = []
        for row in data[part]:
            stamps = []
            for gaps in row["stamps"]:
                at, out = 0, []
                for g in gaps:
                    at += g
                    out.append(at / 1e6)
                stamps.append(out)
            lines.append("BATCH " + json.dumps(dict(row, stamps=stamps)))
        return self.write(f"recorded-{part}.log", lines)

    def test_many_sessions_are_compared_by_read_position_as_a_recorded_run_shows(self):
        # By session number session 0 was 19% slower with the pipe, for it was read
        # third with the pipe and second without; at every place in the queue the pipe was faster.
        missed, text = printed_by(batch_speed.pair_report, self.recorded("pairs"), self.recorded("alone"))
        self.assertEqual(missed, [])
        for k, (a, b, pct) in enumerate(((4861.2, 6211.2, -21.7), (10008.2, 12737.8, -21.4),
                                         (15217.7, 19326.2, -21.3), (20495.5, 25988.9, -21.1)), 1):
            self.assertIn(f"first token at read position {k}: {a} ms with the pipe, {b} without, {pct:+.1f}%", text)
        self.assertIn("first token of session 0: 15217.7 ms with the pipe, 12787.3 without, +19.0% "
                      "(by session number: information, not judged)", text)
        self.assertIn("order with the pipe [1, 2, 0, 3], without [0, 1, 2, 3]", text)
        self.assertIn("whole run: 30806.7 ms with the pipe, 36295.3 without, -15.1%", text)
        self.assertIn("BATCH PAIR long x4: 3 runs each way, drift=0, OK", text)

    def queued(self, name, runs):
        """Runs of four sessions read one after another: RUNS is (front, first tokens by read
        position in s, the order of the sessions). Each draws 401 tokens 50 ms apart."""
        rows = []
        for i, (front, firsts, order) in enumerate(runs):
            stamps = [None] * 4
            for at, s in zip(firsts, order):
                stamps[s] = [at + j * .05 for j in range(401)]
            row = dict(engine="rllm", name="long", sessions=4, round=i // 2, prompts=[9] * 4, max_tokens=401,
                       stamps=stamps)
            if front:
                row["front"] = front
            rows.append("BATCH " + json.dumps(row))
        return self.write(name, rows)

    def test_a_place_in_the_queue_that_is_really_slower_misses(self):
        base = [5.0, 10.0, 15.0, 20.0]
        orders = ([0, 1, 2, 3], [3, 1, 0, 2], [2, 3, 1, 0], [1, 0, 3, 2], [0, 2, 1, 3], [3, 2, 1, 0])
        alone = self.queued("alone", [(None, base, [0, 1, 2, 3])] * 3)
        fronts = ("on", "off", "off", "on", "on", "off")
        # The order changes from run to run and no place is slower: by session number that would
        # look 50% slower or faster, by place it is even.
        same = [(f, base, o) for f, o in zip(fronts, orders)]
        missed, text = printed_by(batch_speed.pair_report, self.queued("same", same), alone)
        self.assertEqual(missed, [])
        self.assertIn("first token at read position 2: 10000.0 ms with the pipe, 10000.0 without, +0.0%", text)
        # The second place 3% slower with the pipe in every run, whatever session holds it.
        slow = [(f, [5.0, 10.3, 15.0, 20.0] if f == "on" else base, o) for f, o in zip(fronts, orders)]
        missed, _ = printed_by(batch_speed.pair_report, self.queued("slow", slow), alone)
        self.assertEqual(missed, ["first token at read position 2 +3.0%"])
        # Within 2% it holds.
        near = [(f, [5.0, 10.19, 15.0, 20.0] if f == "on" else base, o) for f, o in zip(fronts, orders)]
        self.assertEqual(printed_by(batch_speed.pair_report, self.queued("near", near), alone)[0], [])

    def metrics(self, name, state="live", **values):
        # As the server prints them: crates/rllm-server/src/metrics.rs,
        # the_lines_of_the_front_carry_the_labels_of_every_line. The nine states of the front.
        every = 'engine="0",model_name="m"'
        lines = ["# TYPE rllm:front_up gauge"]
        lines += [f'rllm:front_state{{{every},state="{s}"}} {int(s == state)}' for s in front_metrics.STATES]
        for key, value in values.items():
            metric, _, why = key.partition("__")
            lines.append(f'rllm:{metric}{{{every},why="{why}"}} {value}' if why
                         else f"rllm:{metric}{{{every}}} {value}")
        return self.write(name, lines)

    def test_metrics_count_every_request_once_for_its_reason(self):
        before = self.metrics("from", front_up=1, front_prompts_total=2, front_passed_by_total__short=1)
        sent = self.write("sent.jsonl", [json.dumps(dict(tool="r6", front=f, prompt=p, cached=c)) for f, p, c in (
            ("off", 90000, 0), ("off", 90000, 0), ("on", 1000, 0), ("on", 90000, 0), ("on", 90000, 0),
            ("on", 100000, 98304), ("on", 118784, 98304))])
        # Recorded on a server that kept prefixes; replayed to one that keeps nothing.
        turns = self.write("turns.json", [json.dumps([dict(got=dict(prompt=88000, cached=86016))])])
        good = dict(front_up=1, front_prompts_total=2 + 3 + 1, front_passed_by_total__short=2,
                    front_passed_by_total__off=2, front_passed_by_total__restored_short=1,
                    front_passed_by_total__refused=0, front_passed_by_total__dead=0)

        def check(*more, **change):
            return front_metrics_main("check", before, self.metrics("end", **dict(good, **change)), "--sent", sent,
                                      "--turns", turns, *more)

        code, text = check()
        self.assertEqual(code, 0)
        self.assertIn("FRONT METRICS requests=8 off=2 short=1 fresh_long=3 restored=2 restored_long=1 | "
                      "front_prompts=4 short=1 restored_short=1 refused=0 dead=0 off=2", text)
        self.assertIn("the threshold of seeding was not given", text)
        self.assertEqual(check("--rest-chunks", "10")[0], 0)
        self.assertEqual(check("--rest-chunks", "11")[0], 1)
        # Nothing seeded is in the range too, when R is not known.
        self.assertEqual(check(front_prompts_total=5, front_passed_by_total__restored_short=2)[0], 0)
        # A prompt that the peer card refused for want of room was one for the pipe.
        code, text = check("--rest-chunks", "10", front_prompts_total=5, front_passed_by_total__refused=1)
        self.assertEqual(code, 0)
        self.assertIn("the peer card refused 1 prompts", text)
        self.assertEqual(check(front_prompts_total=6, front_passed_by_total__refused=1)[0], 1)
        for change in (dict(front_passed_by_total__dead=1), dict(front_passed_by_total__off=1),
                       dict(front_up=0), dict(front_prompts_total=7), dict(front_passed_by_total__other=1)):
            code, text = check(**change)
            self.assertEqual(code, 1, change)
            self.assertIn("FRONT METRICS MISSED", text)

    def test_a_prompt_read_between_two_chunks_of_another_is_missing_from_one_other_count(self):
        # A server from before that reason has no line for it (the test above): 0 of them.
        before = self.metrics("from", front_up=1, front_prompts_total=0)
        sent = self.write("sent.jsonl", [json.dumps(dict(tool="batch", front=f, prompt=p, cached=c)) for f, p, c in (
            ("off", 90000, 0), ("on", 1000, 0), ("on", 1000, 0), ("on", 90000, 0), ("on", 9000, 0),
            ("on", 100000, 98304), ("on", 118784, 98304))])

        def check(short, piped, restored, between, *more, **engine):
            engine = engine or dict(prompts_read_between_total=between)
            end = self.metrics("end", **engine, front_up=1, front_prompts_total=piped, front_passed_by_total__short=short,
                               front_passed_by_total__off=1, front_passed_by_total__restored_short=restored,
                               front_passed_by_total__between=between)
            return front_metrics_main("check", before, end, "--sent", sent, *more)

        # Prompts that are short, through the pipe, restored and short, and between: 7 less the one with `off`.
        for counts in ((2, 3, 1, 0), (1, 3, 1, 1), (0, 3, 1, 2), (2, 2, 1, 1), (2, 3, 0, 1), (1, 2, 1, 2), (0, 2, 0, 4)):
            for more in ((), ("--rest-chunks", "10")):
                code, text = check(*counts, *more)
                self.assertEqual(code, 0, (counts, more, text))
                self.assertIn(f"reviving=0 between={counts[3]}", text)
        for counts, said in (((3, 3, 0, 0), "passed_by short 3, expected 2"),
                             ((3, 2, 0, 1), "passed_by short 3, expected 2 less at most 1 read between"),
                             ((1, 3, 1, 0), "requests sent"),
                             ((1, 3, 2, 0), "passed_by short 1, expected 2"),
                             ((2, 1, 2, 1), "prompts through the pipe, expected 2 fresh and 1 restored less at most 1 read between"),
                             ((2, 4, 0, 0), "prompts through the pipe, expected 2 fresh and 1 restored")):
            code, text = check(*counts, "--rest-chunks", "10")
            self.assertEqual(code, 1, (counts, text))
            self.assertIn(said, text)
        # The engine may count more: those with `off` went between too. Fewer, or no such line at all, and
        # prompts that the second card should have read are hidden behind this reason.
        self.assertEqual(check(1, 3, 1, 1, prompts_read_between_total=2)[0], 0)
        # The rounds of their answers ahead of a chunk are no requests.
        self.assertEqual(check(1, 3, 1, 1, prompts_read_between_total=1, between_answer_rounds_total=86,
                               between_answer_tokens=256)[0], 0)
        for counts in ((0, 0, 0, 6), (1, 3, 1, 1)):
            for engine in (dict(prompts_read_between_total=counts[3] - 1), dict(prompt_held_up_seconds_max=0)):
                code, text = check(*counts, **engine)
                self.assertEqual(code, 1, (counts, engine, text))
                went = engine.get("prompts_read_between_total", 0)
                self.assertIn(f"passed_by between {counts[3]}, but the engine read {went} between", text)

    def fault_log(self, kind="fail", result="read", digest="ab", ms=6100.0, deadline=1000, at=None, piped=None,
                  live=0, error="the front died", token="7", steps=None):
        # As rllm-front prints a fault that fired: a failure at chunk 21 of 43, a hang at chunk 0.
        at = (0 if kind == "hang" else 21) if at is None else at
        piped = at if piped is None else piped
        same = ",".join(map(str, range(16)))
        steps = same if steps is None else steps
        lines = ["FRONT MODE mode=pipe k=10 kv=fp8 prompt=88k tokens=87893 chunks=43 probe=0 keep_prefixes=0 "
                 "repeat=1 alternate=1 steps=16 cut_one=0 fault=" + kind]
        for rep, path in enumerate(("one", "pipe")):
            lines.append(f"FRONT READ rep={rep} pair=0 path={path} tokens=87893 ms=6000.0 tok_s=14648.8 "
                         f"piped={43 if path == 'pipe' else 0} digest=ab token=7 steps={same}")
        lines.append(f"FRONT FAULT kind={kind} at={at} deadline_ms={deadline} tokens=87893 ms={ms} result={result} "
                     f"piped={piped} digest={digest} token={token} steps={steps} live={live}")
        if result == "error" and error is not None:
            lines.append(f"FRONT FAULT ERROR {error}")
        return self.write(f"fault-{kind}.log", lines)

    def test_a_spoiled_read_ends_with_the_bits_of_one_card(self):
        def code(log):
            return printed_by(front_pair.main, ["fault", str(log)])

        self.assertEqual(code(self.fault_log())[0], 0)
        self.assertEqual(code(self.fault_log(digest="cd"))[0], 3)
        got, text = code(self.fault_log(result="error"))
        self.assertEqual(got, 3)
        self.assertIn("error: the front died", text)
        self.assertEqual(code(self.fault_log("hang", ms=6000 + 2000 + 1000))[0], 0)
        self.assertEqual(code(self.fault_log("hang", ms=9001.0))[0], 4)
        # A fault that never fired leaves the bits of one card all the same.
        for kind, change in (("fail", dict(live=1)), ("fail", dict(piped=43)), ("fail", dict(piped=0)),
                             ("hang", dict(live=1)), ("hang", dict(piped=43)), ("hang", dict(ms=900.0))):
            got, text = code(self.fault_log(kind, **change))
            self.assertEqual(got, 3, (kind, change))
            self.assertIn("the fault did not fire", text)
        self.assertEqual(code(self.fault_log("rule2", digest="cd"))[0], 0)
        self.assertEqual(code(self.fault_log("rule2"))[0], 3)
        log = self.fault_log()
        log.write_text("\n".join(x for x in log.read_text().splitlines() if "FAULT" not in x))
        self.assertEqual(code(log)[0], 1)

    def test_rule_2_broken_differs_in_its_bits_or_in_logits_without_a_token(self):
        def code(log):
            return printed_by(front_pair.main, ["fault", str(log)])

        not_finite = "logits are empty or not finite"
        # Other bits: the digest, the first token, or a token after it.
        for change in (dict(digest="cd"), dict(token="8"), dict(steps="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,99")):
            got, text = code(self.fault_log("rule2", **change))
            self.assertEqual(got, 0, change)
            self.assertIn("the read differs from one card", text)
        got, text = code(self.fault_log("rule2"))
        self.assertEqual(got, 3)
        self.assertIn("gave the bits of one card", text)
        # Both were seen: no first token; and a first token, then a step without a token. Either counts only with a state after
        # the read that differs from one card.
        for change in (dict(digest="cd", token="-", steps="-"), dict(digest="cd", steps="0,1,2"),
                       dict(digest="cd", steps="0")):
            got, text = code(self.fault_log("rule2", result="error", error=f"step 4: {not_finite}", **change))
            self.assertEqual(got, 0, change)
            self.assertIn("no token drawn from its values", text)
        self.assertEqual(code(self.fault_log("rule2", result="error", error=not_finite, digest="cd", token="-",
                                             steps="-"))[0], 0)
        # Values without a token and no digest, or the digest of one card, prove nothing about rule 2.
        for change in (dict(digest="-", token="-", steps="-"), dict(steps="0,1,2"), dict(digest="ab", token="-")):
            got, text = code(self.fault_log("rule2", result="error", error=f"step 4: {not_finite}", **change))
            self.assertEqual(got, 3, change)
            self.assertIn("FAULT MISSED: breaking rule 2 left no token, but the state after the read is", text)
        # An error for any other reason, or none said, says nothing about rule 2, whatever the digest.
        for error in ("the front died", "step 3: CUDA error: an illegal memory access was encountered", None):
            for digest in ("ab", "cd", "-"):
                got, text = code(self.fault_log("rule2", result="error", error=error, digest=digest))
                self.assertEqual(got, 3, (error, digest))
                self.assertIn("FAULT MISSED", text)
        # Logits without a token are no pass for the other faults: they must end as one card.
        got, _ = code(self.fault_log(result="error", error=f"step 4: {not_finite}", steps="0,1,2"))
        self.assertEqual(got, 3)
        # A real log: the run ended in the step, before it printed its FRONT FAULT line.
        log = self.fault_log("rule2")
        lines = [x for x in log.read_text().splitlines() if "FAULT" not in x]
        log.write_text("\n".join(lines + [f'Error: Invalid("{not_finite}")']))
        got, text = code(log)
        self.assertEqual(got, 1)
        self.assertIn("FAULT NONE", text)

    def test_layers_and_a_wider_band_are_measured(self):
        lines = ["FRONT MODE mode=pipe k=10 kv=fp8 prompt=88k tokens=10240 chunks=5 probe=1 keep_prefixes=0 "
                 "repeat=1 alternate=1 steps=0 cut_one=1 fault=none",
                 "FRONT READ rep=0 pair=0 path=one tokens=10240 ms=100 tok_s=1 piped=0 digest=a token=1 steps=-",
                 "FRONT READ rep=1 pair=0 path=pipe tokens=10240 ms=90 tok_s=1 piped=5 digest=a token=1 steps=-"]
        lines += [f"FRONT CHUNK rep=0 chunk={c} tokens=2048 front_ms=1 back_ms={10 + c % 2} cut=x" for c in range(5)]
        lines += [f"FRONT PIPE rep=1 chunk={c} tokens=2048 wait_ms=0 up_ms=0 back_ms=12 stage_ms=0 front_ms=1 down_ms=0"
                  for c in range(5)]
        got, text = printed_by(front_pair.main, ["layers", str(self.write("layers.log", lines))])
        self.assertEqual(got, 0)
        # Chunks 2, 3 and 4: the first two wait for the band and are left out.
        self.assertIn("LAYERS one_cut_ms=10.000 pipe_ms=12.000 pipe_slower_pct=+20.0 chunks_one=3 chunks_pipe=3", text)
        self.assertEqual(printed_by(front_pair.main, ["layers", str(self.write("none.log", lines[:3]))])[0], 1)

        def band(name, k, ms):
            return str(self.write(name, [
                f"FRONT MODE mode=pipe k={k} kv=fp8 prompt=88k tokens=87893 chunks=43 probe=0 keep_prefixes=0 "
                "repeat=1 alternate=1 steps=16"] + [
                f"FRONT READ rep={r} pair=0 path={p} tokens=87893 ms={ms if p == 'pipe' else 6000} tok_s=1 "
                f"piped=0 digest=a token=1 steps=-" for r, p in enumerate(("one", "pipe"))]))

        ten, eleven, close = band("k10", 10, 1000), band("k11", 11, 980), band("k11b", 11, 985)
        _, text = printed_by(front_pair.main, ["widen", "--case", "88k", ten, eleven, "12941",
                                               "--case", "255k", ten, eleven, "12000"])
        self.assertIn("WIDEN 88k k10_ms=1000.0 k11_ms=980.0 gain_pct=+2.0 peer_MiB=12941 room_MiB=200", text)
        self.assertIn("WIDEN PROPOSE 11", text)
        for case in (["88k", ten, eleven, "12942"], ["88k", ten, close, "12000"], ["88k", ten, eleven, "0"]):
            _, text = printed_by(front_pair.main, ["widen", "--case", *case, "--case", "255k", ten, eleven, "12000"])
            self.assertIn("WIDEN KEEP 10", text)

    def test_two_runs_through_the_store_agree_line_by_line(self):
        def log(name, tail="d1", time="1.0", kv=None, end="LONG DIGEST OK", tails=True):
            lines = [f"KV FORMAT {kv}"] if kv else []
            lines += ["PROMPT 88k tokens=87893 sha256=x", "PIPED 88k chunks=43 of=43 band=10", "STATE a 88k.read",
                      "STATE b 88k.decoded", "TOKENS 88k [1]", f"TIME 88k {time}",
                      "STORE 88k prompts=1 hits=0 hit_tokens=0 cut_short=0 failed=0 blocks=42 snapshots=1 bytes=9"]
            if tails:
                lines += [f"TAIL 88k tokens=88000 cached=86016 planned=86016 digest={tail} token=3 steps=1",
                          f"TAILED 88k piped=1 of=1 band=10 ms={time}"]
            return self.write(name, lines + [end])

        def code(a, b):
            return printed_by(long_states.same, a, b)[0]

        one = log("one")
        with patch("builtins.print") as printed:
            long_states.same(one, log("two", time="2.0"))
        self.assertEqual(printed.call_args.args[0], "STORE RUNS SAME 6 lines bf16")
        self.assertEqual(code(one, log("two", tail="d2")), 3)
        self.assertEqual(code(one, log("two", kv="fp8")), 1)
        self.assertEqual(code(one, log("two", end="")), 1)
        self.assertEqual(code(log("plain", tails=False), log("plain2", tails=False)), 1)

    def test_requests_say_what_they_asked_of_the_pipe_and_what_was_cached(self):
        heard = []

        class Server(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"rllm:prefix_cache_bytes 4096\n")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                heard.append((self.headers.get(speed.FRONT_HEADER), body["prompt"]))
                self.send_response(200)
                self.end_headers()
                usage = dict(prompt_tokens=len(body["prompt"]), completion_tokens=body["max_tokens"],
                             prompt_tokens_details=dict(cached_tokens=Server.cached))
                for event in (dict(choices=[dict(text="4729-XANH")]), dict(choices=[dict(text=".")]),
                              dict(choices=[], usage=usage)):
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        Server.cached = 0
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            cases = self.write("cases.json", [json.dumps([
                dict(name="code", prompt=[1], max_tokens=4),
                dict(name="long", prompt=list(range(3000)), max_tokens=2, ignore_end=True, passcode="4729-XANH",
                     passcode_within=200)])])
            sent = self.root / "sent.jsonl"
            _, text = printed_by(speed.http, cases, url, "rllm", None, None, True, sent)
            rows = [json.loads(line[3:]) for line in text.splitlines() if line.startswith("R6 ")]
            self.assertEqual([r["cold"] for r in rows], [None] * 5 + [1, 2, 3, 4, 5])
            self.assertEqual({r.get("prefix_cache_bytes") for r in rows}, {4096})
            longs = [p for _, p in heard if len(p) == 3000]
            self.assertEqual(len({tuple(p[:speed.BLOCK]) for p in longs}), 5)
            self.assertEqual(len(sent.read_text().splitlines()), 11)
            heard.clear()
            printed_by(speed.pairs, cases, url, "rllm", None, sent)
            self.assertEqual([h for h, p in heard if len(p) == 3000], [None, "off", "off", None, None, "off", "off",
                                                                         None, None, "off"])
            self.assertEqual(sum(json.loads(x)["front"] == "off" for x in sent.read_text().splitlines()), 5)
            Server.cached = 2048
            with self.assertRaisesRegex(ValueError, "prefix cache hit"):
                printed_by(speed.http, cases, url, "rllm", None, None, True, sent)
        finally:
            server.shutdown()
            server.server_close()


class HostMemory(unittest.TestCase):
    """host_memory.py: what the server holds beyond its store, against its sends."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_every_send_of_hit_says_what_the_server_held_after_it(self):
        sends = []

        class Server(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                n = len(sends)
                self.wfile.write((f'# TYPE rllm:prefix_cache_bytes gauge\nrllm:prefix_cache_bytes{{engine="0"}} {n << 20}\n'
                                  f'rllm:requests_finished_total{{engine="0"}} {n}\n'
                                  f'rllm:front_seeded_tokens_total{{engine="0"}} {2048 * n}\n'
                                  f'rllm:prefix_cache_blocks{{engine="0"}} {3 * n}\n'
                                  f'rllm:prefix_cache_snapshots{{engine="0"}} {n + 1}\n').encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                sends.append(body)
                self.send_response(200)
                self.end_headers()
                usage = dict(prompt_tokens=len(body["prompt"]), completion_tokens=body["max_tokens"],
                             prompt_tokens_details=dict(cached_tokens=0 if len(sends) == 1 else 4))
                for event in [dict(choices=[dict(text=f"w{i} ")]) for i in range(body["max_tokens"])] + [
                        dict(choices=[], usage=usage)]:
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            cases = self.root / "hit.json"
            cases.write_text(json.dumps([dict(name="g", hit=4, sweep=True, answers=True, prefix=[1, 2, 3, 4], prime=[9],
                                              runs=[dict(rest=3, tails=[[5, 6, t] for t in range(10)])])]))
            with patch.object(speed, "rss_mib", lambda pid: 1000.0 + len(sends)):
                wrong, text = printed_by(speed.hit, cases, f"http://127.0.0.1:{server.server_port}", "rllm", None, 77)
        finally:
            server.shutdown()
            server.server_close()
        # This server finds the 4 tokens of the prefix for every request; the again-sent ones were to
        # find their own snapshot, which a prompt of 7 tokens does not have.
        self.assertEqual([w.split(":")[0] for w in wrong], [f"g rest 3 again {t} (off)" for t in (0, 3, 4, 7, 8)])
        rows = [json.loads(x[4:]) for x in text.splitlines() if x.startswith("HIT ")]
        # The prime, ten timed and five sent again.
        self.assertEqual(len(rows), 16)
        # Each gauge under its own name (blocks and snapshots for store_memory.py); one that
        # /metrics does not have is None.
        self.assertEqual(rows[3]["after"] | dict(t=0), dict(t=0, rss_mib=1004.0, store=4 << 20, finished=4,
                                                           seeded=8192, piped=None, blocks=12, snapshots=5))
        self.assertTrue(rows[1]["sweep"] and rows[1]["tokens"] == 16 and rows[1]["text"].startswith("w0 w1"))
        self.assertEqual(rows[1]["events"], 16)

    def run_dir(self, name, outside, loaded=800, sends=60, seeded=(), store=lambda n: min(n * 400, 16300)):
        """A result directory of `server.sh speed` with hit: OUTSIDE(n) MiB beyond the store after
        send n, the sends in SEEDED seeded, and a sample a second."""
        path = self.root / name
        path.mkdir()
        (path / "anon-loaded.txt").write_text(f"{loaded}\n")
        rows, grown, samples = [], 0, []
        for n in range(1, sends + 1):
            grown += 2048 if n in seeded else 0
            above = store(n) + outside(n)
            rows.append("HIT " + json.dumps(dict(group="g", kind="timed", front="on", after=dict(
                t=n, rss_mib=loaded + above, store=store(n) * 2**20, finished=n, seeded=grown, piped=n))))
            samples.append(f"40000 {int(loaded + above)} 50000 9000 {n}.0")
        (path / "hit.log").write_text("\n".join(rows) + "\n")
        (path / "memory.txt").write_text("\n".join(samples) + "\n")
        return path

    def compare(self, one, two):
        return printed_by(host_memory.main, ["compare", str(one), str(two)])

    def test_the_part_outside_the_store_is_read_by_the_rule_written_before(self):
        def grows(n):
            return 55.0 * n

        one = self.run_dir("one", grows)
        seeded = set(range(20, 61, 2))
        code, text = self.compare(one, self.run_dir("same", lambda n: grows(n) + 100, seeded=seeded))
        self.assertEqual(code, 0)
        self.assertIn("HOST PEAK OUTSIDE one card 3300 MiB, two cards 3400 MiB, difference +100 MiB", text)
        self.assertIn("HOST READING (its rule was written before the run): the store's own", text)
        self.assertIn("does not grow with seeding", text)
        self.assertIn("HOST one card growth outside the store over the last third (sends 41..60): +1100 MiB, "
                      "+55.0 per send", text)
        self.assertIn("Does not level off", text)
        # Thirty MiB more for every seeded send: the share of the front, and it grows with seeding.
        code, text = self.compare(one, self.run_dir("front", lambda n: grows(n) + 30 * sum(s <= n for s in seeded),
                                                    seeded=seeded))
        self.assertIn("HOST READING (its rule was written before the run): the share of the front", text)
        self.assertIn("+28.6 MiB per seeded send over 21: grows with seeding", text)
        # Ten MiB a seeded send stays within 256 MiB at the peak, and still grows with seeding:
        # undecided, as is a constant 400 MiB.
        _, text = self.compare(one, self.run_dir("ten", lambda n: grows(n) + 10 * sum(s <= n for s in seeded),
                                                 seeded=seeded))
        self.assertIn("HOST READING (its rule was written before the run): undecided", text)
        _, text = self.compare(one, self.run_dir("between", lambda n: grows(n) + 400, seeded=seeded))
        self.assertIn("HOST READING (its rule was written before the run): undecided", text)
        self.assertIn("does not grow with seeding", text)
        # A part outside the store that stops growing levels off; the number is printed.
        _, text = self.compare(self.run_dir("flat", lambda n: min(n, 40) * 20.0), self.run_dir("flat2", lambda n: 800.0))
        self.assertIn("HOST one card growth outside the store over the last third (sends 41..60): +0 MiB", text)
        self.assertIn("Levels off", text)

    def test_the_old_limit_is_information_on_one_card_and_the_criterion_on_two(self):
        one = self.run_dir("one", lambda n: 30.0 * n)
        two = self.run_dir("two", lambda n: 30.0 * n)
        _, text = self.compare(one, two)
        self.assertIn("HOST one card LIMIT above loaded: peak 18100 MiB (samples 18100, sends 18100), the old limit "
                      "17920: over (information, not a criterion on one card)", text)
        self.assertIn("HOST two cards LIMIT above loaded: peak 18100 MiB (samples 18100, sends 18100), the old limit "
                      "17920: over (criterion; server.sh judges and counts it in its step)", text)
        low = self.run_dir("low", lambda n: 10.0 * n)
        self.assertIn("17920: within (information", self.compare(low, self.run_dir("low2", lambda n: 10.0 * n))[1])

    def test_a_run_without_the_memory_after_every_send_is_missed(self):
        one = self.run_dir("one", lambda n: 1.0)
        bare = self.root / "bare"
        bare.mkdir()
        (bare / "anon-loaded.txt").write_text("800\n")
        (bare / "hit.log").write_text("HIT " + json.dumps(dict(group="g", kind="timed", front="on")) + "\n")
        code, text = self.compare(one, bare)
        self.assertEqual(code, 1)
        self.assertIn("HOST MEMORY MISSED: send 1 of", text)
        self.assertEqual(self.compare(one, self.run_dir("short", lambda n: 1.0, sends=59))[0], 1)


def front_metrics_main(*args):
    return printed_by(front_metrics.main, [str(a) for a in args])


if __name__ == "__main__":
    unittest.main(buffer=True)
