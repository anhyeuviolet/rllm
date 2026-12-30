"""ask.py with a made-up server and made-up answers. python test_ask.py"""
import contextlib
import http.server
import io
import json
import math
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

import ask

CASES = dict(contexts=[dict(id="16k-1", tokens=16000, variant=v, text="fn a() {}\n" * 40, cuts=[50, 200] if v == "a" else [], questions=[
    dict(id="16k-1.1", kind="flip", depth=.1, ask="flip?", answer=w), dict(id="16k-1.2", kind="copy", depth=.5, ask="copy?", answer="12345")]) for v, w in (("a", "true"), ("b", "false"))])


def arm(name, wrong=(), shift=0.0, blind=()):
    """Answers of 40 flips and 40 copies; `wrong` holds (id, variant)."""
    rows = []
    for i in range(80):
        kind = "flip" if i < 40 else "copy"
        for v in "ab":
            for way in ("greedy", "think", "blind"):
                if way == "blind" and v == "b":
                    continue
                key = (f"16k-1.{i}", v)
                ok = key[0] in blind if way == "blind" else key not in wrong
                rows.append(dict(id=key[0], variant=v, tokens_asked=16000, kind=kind, depth=.5, way=way, answer="true" if v == "a" else "false", status=200, finish="stop",
                                 reply=("true" if v == "a" else "false") if ok else "nothing", top={"x": math.log(.7 - shift), "y": math.log(.2 + shift)}))
    return dict(arm=name, seconds=1, rows=rows)


class Report(unittest.TestCase):
    def out(self, *arms):
        with tempfile.TemporaryDirectory() as d:
            files = []
            for a in arms:
                files.append(Path(d, a["arm"]))
                files[-1].write_text(json.dumps(a), encoding="utf-8")
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                self.assertEqual(ask.main(["report", *map(str, files)]), 0)
        return text.getvalue()

    def test_a_flip_needs_both_variants_and_a_copy_counts_each(self):
        out = self.out(arm("base"), arm("other", wrong={("16k-1.0", "a"), ("16k-1.1", "a"), ("16k-1.1", "b"), ("16k-1.50", "a"), ("16k-1.50", "b")}))
        self.assertIn("| greedy | flip | 40 / 40 | 38 / 40 |", out)
        self.assertIn("| greedy | copy | 80 / 80 | 78 / 80 |", out)
        self.assertIn("| other | greedy | 0 | 4 | 0.125 |", out)
        self.assertIn("NOTE lost by other, greedy: 16k-1.0 (flip, depth 50%) [\"a: 'true' -> 'nothing'\"]", out)

    def test_a_constant_answer_scores_no_flip(self):
        wrong = {(f"16k-1.{i}", "b") for i in range(40)}
        self.assertIn("| greedy | flip | 40 / 40 | 0 / 40 |", self.out(arm("base"), arm("other", wrong=wrong)))

    def test_right_without_the_code_is_left_out_but_for_flips(self):
        out = self.out(arm("base", blind={"16k-1.2", "16k-1.60"}), arm("other"))
        self.assertIn("left out: 1", out)
        self.assertIn("| greedy | copy | 78 / 78 | 78 / 78 |", out)

    def test_an_arm_without_a_way_does_not_empty_the_table(self):
        short = arm("short")
        short["rows"] = [r for r in short["rows"] if r["way"] != "think"]
        out = self.out(arm("base"), arm("other", wrong={("16k-1.50", "a")}), short)
        self.assertIn("| think | all | 120 / 120 | 119 / 120 | - |", out)
        self.assertIn("| greedy | all | 120 / 120 | 119 / 120 | 120 / 120 |", out)
        self.assertIn("| other | think | 0 | 1 | 1.000 |", out)
        self.assertNotIn("| short | think |", out)

    def test_the_interval_goes_by_contexts_and_the_ways_stay_apart(self):
        # Four contexts of two copies asked once: one context loses both. By hand: loss -2/8, the variance
        # 4/3 * (1.5^2 + 3 * .5^2) / 8^2 = .25^2, and t of 3 degrees 3.182.
        base = {(f"16k-{c}.{q}", "a"): True for c in range(4) for q in range(2)}
        lost = {u: u[0].split(".")[0] != "16k-0" for u in base}
        of, contexts, loss, half = ask.paired(base, lost)
        self.assertEqual((of, contexts, loss), (8, 4, -25))
        self.assertAlmostEqual(half, 100 * .25 * 3.18245, places=3)
        # The same losses in two contexts say more: whoever takes questions for independent sees no difference.
        spread = {u: u[0] not in ("16k-0.0", "16k-1.0") for u in base}
        self.assertLess(ask.paired(base, spread)[3], half)
        self.assertEqual(ask.paired(base, base), (8, 4, 0, 0))
        self.assertIsNone(ask.paired({("16k-0.0", "a"): True}, {("16k-0.0", "a"): False})[3])
        self.assertAlmostEqual(ask.student(.975, 49), 2.00958, places=4)

    def test_the_paired_table_has_a_line_for_each_way(self):
        fp8, fp4 = arm("rllm-fp8"), arm("rllm-fp4", wrong={("16k-1.50", "a"), ("16k-1.0", "a"), ("16k-1.0", "b")})
        for a in (fp8, fp4):
            for r in a["rows"]:
                n = int(r["id"].split(".")[1])
                r["id"] = f"16k-{n % 5}.{n}"
        for r in fp4["rows"]:
            # With thinking only the copy is lost.
            if r["way"] == "think" and r["kind"] == "flip":
                r["reply"] = r["answer"]
        out = self.out(fp8, fp4)
        self.assertRegex(out, r"\| rllm-fp4 \| thinking off \| 120 \| 5 \| -1\.7 \| -[0-9.]+ to \+[0-9.]+ \|")
        self.assertRegex(out, r"\| rllm-fp4 \| thinking on, temperature 0 \| 120 \| 5 \| -0\.8 \| -[0-9.]+ to \+[0-9.]+ \|")

    def test_arms_that_were_asked_other_questions_are_refused(self):
        other = arm("rllm-fp4")
        next(r for r in other["rows"] if r["id"] == "16k-1.50" and r["way"] == "think")["answer"] = "12346"
        with tempfile.TemporaryDirectory() as d:
            files = [Path(d, "a"), Path(d, "b")]
            for f, a in zip(files, (arm("rllm-fp8"), other)):
                f.write_text(json.dumps(a), encoding="utf-8")
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                self.assertEqual(ask.main(["report", *map(str, files)]), 1)
        self.assertIn("REFUSED: rllm-fp4 was asked other questions than rllm-fp8", text.getvalue())
        self.assertNotIn("paired", text.getvalue())

    def test_questions_of_one_arm_only_are_said(self):
        short = arm("rllm-fp4")
        short["rows"] = [r for r in short["rows"] if (r["id"], r["way"]) != ("16k-1.50", "think")]
        out = self.out(arm("rllm-fp8"), short)
        self.assertIn("NOTE rllm-fp4, thinking on, temperature 0: 2 questions were answered for one of the two only", out)

    def test_the_tables_of_likelihoods(self):
        out = self.out(arm("base"), arm("same"), arm("moved", shift=.3))
        self.assertIn("| same, answer to a question | all | 160 | 0.0000 | 0.0000 | 0.0000 | 100.0% |", out)
        self.assertIn("| moved, answer to a question | all | 160 | 0.2", out)
        self.assertIn(" 0.0% |", out)

    def test_divergence_and_the_sign_test(self):
        p = {"x": math.log(.5), "y": math.log(.5)}
        self.assertAlmostEqual(ask.divergence(p, p), 0, places=4)
        self.assertAlmostEqual(ask.divergence(p, {"x": math.log(.25), "y": math.log(.75)}), .5 * math.log(2) + .5 * math.log(2 / 3), places=4)
        self.assertGreater(ask.divergence(p, {"x": math.log(.99), "z": math.log(.001)}), 1)
        self.assertAlmostEqual(ask.sign_test(5, 0), 2 / 32)
        self.assertEqual(ask.sign_test(3, 3), 1)
        self.assertEqual(ask.sign_test(0, 0), 1)

    def test_right_is_the_whole_answer(self):
        for reply, answer, ok in (("`True`.", "true", 1), ('"12345"', "12345", 1), ("12345 us", "12345", 0), ("", "true", 0), ("12354", "12345", 0)):
            self.assertEqual(ask.right(dict(reply=reply, answer=answer)), bool(ok), reply)


def hop_arm(name, wrong=(), cut=(), contexts=10, each=10, way="think", **more):
    """An arm of a set of hops. `wrong` and `cut` are numbers of questions, counted through all contexts."""
    rows = []
    for c in range(contexts):
        for q in range(each):
            n = c * each + q
            reply = "ivory-1111" if n in wrong else "" if n in cut else "**amber-1234**\n\nIt is `PROFILE_X`, not ivory-1111."
            rows.append(dict(dict(id=f"16k-{c + 1}.{q + 1}", variant="a", tokens_asked=16000, kind="hop", depth=(q + .5) / each, way=way, answer="amber-1234", status=200,
                                  finish="length" if n in cut else "stop", prompt=100 + c, reply=reply), **more))
    return dict(arm=name, seconds=1, rows=rows)


class Hops(unittest.TestCase):
    def out(self, base, arm):
        with tempfile.TemporaryDirectory() as d:
            files = [Path(d, "a"), Path(d, "b")]
            for f, a in zip(files, (base, arm)):
                f.write_text(json.dumps(a), encoding="utf-8")
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                code = ask.main(["hops", *map(str, files)])
        return code, text.getvalue()

    def test_the_rule(self):
        for (loss, half, base), word, words in (((0, 2.9, 95), "HOLDS", "is out"), ((-1.5, 1.4, 95), "HOLDS", "a smaller one is sure"), ((-3.9, 1.4, 95), "WORSE", "a loss is sure"),
                                                ((-3, 2.9, 95), "WORSE", "3 points or more"), ((-2.9, 1.4, 95), "OPEN", "and a loss is sure"), ((-2, 2.5, 95), "OPEN", "is not out"),
                                                ((-3.9, 4, 95), "OPEN", "is not out"), ((0, 3, 95), "OPEN", "is not out"), ((-9, 1, 79.9), "OPEN", "fewer than 80 %"), ((0, None, 95), "OPEN", "one context")):
            got = ask.settle(loss, half, base)
            self.assertEqual(got[0], word, (loss, half, base))
            self.assertIn(words, got[1])
        self.assertNotIn("sure", ask.settle(-2, 2.5, 95)[1])

    def test_the_first_line_counts_and_a_cut_one_is_not_right(self):
        # None of 400 differs: the interval is still 370 / 400 wide on each side, never nothing.
        code, out = self.out(hop_arm("fp8", contexts=40), hop_arm("fp4b", contexts=40))
        self.assertEqual(code, 0)
        self.assertIn("| all | 400 | 400, 0, 0 | 400, 0, 0 | 0, 0 | +0.0 | -0.9 to +0.9 |", out)
        lost = range(0, 100, 10)
        code, out = self.out(hop_arm("fp8"), hop_arm("fp4b", wrong=lost, cut=range(1, 100, 10)))
        self.assertEqual(code, 1)
        self.assertIn("| all | 100 | 100, 0, 0 | 80, 10, 10 | 20, 0 | -20.0 | -23.7 to -16.3 | -11.1", out)
        self.assertTrue(out.strip().splitlines()[-1].startswith("HOP VERDICT WORSE: fp4b against fp8, think, -20.0 points"), out)

    def test_nothing_is_judged_on_unlike_or_missing_answers(self):
        other, short, failed, seen = hop_arm("b"), hop_arm("b"), hop_arm("b"), hop_arm("b")
        other["rows"][3]["answer"] = "amber-9999"
        short["rows"].pop()
        failed["rows"][5] = dict({k: v for k, v in failed["rows"][5].items() if k not in ("finish", "reply", "prompt")}, status=500)
        seen["rows"][7]["prompt"] += 1
        for arm_ in (other, short, failed, seen, hop_arm("b", way="service"), hop_arm("b", variant="b")):
            code, out = self.out(hop_arm("a"), arm_)
            self.assertEqual(code, 1)
            self.assertIn("HOP VERDICT ERROR", out)
        self.assertIn("HOP VERDICT ERROR", self.out(hop_arm("a", way="service"), hop_arm("b", way="service"))[1])


class Run(unittest.TestCase):
    def test_a_server_that_is_gone_is_left_alone(self):
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(ask.time, "sleep"), unittest.mock.patch.object(ask, "post", return_value=dict(status=None, error="refused", seconds=0)) as post:
            Path(d, "cases.json").write_text(json.dumps(dict(contexts=[dict(CASES["contexts"][0], id=f"16k-{n}", questions=[dict(q, id=f"16k-{n}.{k}") for k, q in enumerate(CASES["contexts"][0]["questions"])]) for n in range(30)])))
            with contextlib.redirect_stdout(io.StringIO()):
                code = ask.main(["run", str(Path(d, "cases.json")), str(Path(d, "out.json")), "--url", "http://127.0.0.1:1", "--arm", "x", "--plain", "--no-cuts", "--ways", "think", "--parallel", "1"])
            rows = json.loads(Path(d, "out.json").read_text(encoding="utf-8"))["rows"]
        self.assertEqual((code, post.call_count), (1, 16))
        self.assertEqual(len(rows), 30 * len(CASES["contexts"][0]["questions"]))

    def test_chosen_ways_and_one_more_try(self):
        seen = []

        class Server(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(data)
                bad = len(seen) == 2
                reply = json.dumps(dict(choices=[dict(message=dict(content="true"), finish_reason="stop")], usage=dict(prompt_tokens=9, completion_tokens=1))).encode()
                self.send_response(503 if bad else 200)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *_):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            Path(d, "cases.json").write_text(json.dumps(CASES))
            line = ["run", str(Path(d, "cases.json")), str(Path(d, "out.json")), "--url", f"http://127.0.0.1:{server.server_port}", "--arm", "x", "--plain", "--no-cuts", "--ways"]
            with contextlib.redirect_stdout(io.StringIO()):
                code = ask.main([*line, "think,service"])
                refused = ask.main([*line, "thinking"])
            rows = json.loads(Path(d, "out.json").read_text(encoding="utf-8"))["rows"]
        server.shutdown()
        server.server_close()
        self.assertEqual((code, refused), (0, 2))
        questions = sum(len(c["questions"]) for c in CASES["contexts"])
        self.assertEqual({w: sum(r["way"] == w for r in rows) for w in {r["way"] for r in rows}}, dict(think=questions, service=questions))
        self.assertEqual([r["again"]["status"] for r in rows if "again" in r], [503])
        self.assertEqual(len(seen), 2 * questions + 1)
        self.assertEqual({b["reasoning_effort"] for b in seen}, {"high"})
        self.assertNotIn("logprobs", seen[0])

    def test_every_way_goes_out_and_the_key_stays_out(self):
        seen = []

        class Server(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((self.path, data))
                usage = dict(prompt_tokens=9, completion_tokens=1, prompt_tokens_details=dict(cached_tokens=4))
                if self.path == "/v1/completions":
                    got, code = dict(choices=[dict(text="a", finish_reason="length", logprobs=dict(top_logprobs=[{"a": -.1, "b": -3.0}]))], usage=usage), 200
                elif data.get("seed"):
                    got, code = dict(error=self.headers["Authorization"]), 500
                else:
                    got, code = dict(choices=[dict(message=dict(content="true"), finish_reason="stop", logprobs=dict(content=[dict(top_logprobs=[dict(token="true", logprob=-.2)])]))], usage=usage), 200
                reply = json.dumps(got).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *_):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            Path(d, "cases.json").write_text(json.dumps(CASES))
            ask.os.environ["NINFER_KEY"] = "s3cret"
            with contextlib.redirect_stdout(io.StringIO()):
                code = ask.main(["run", str(Path(d, "cases.json")), str(Path(d, "out.json")), "--url", f"http://127.0.0.1:{server.server_port}", "--arm", "x"])
            text = Path(d, "out.json").read_text(encoding="utf-8")
        server.shutdown()
        server.server_close()
        self.assertEqual(code, 1)
        self.assertNotIn("s3cret", text)
        rows = json.loads(text)["rows"]
        count = {w: sum(r["way"] == w for r in rows) for w in ("greedy", "think", "service", "blind", "cut")}
        self.assertEqual(count, dict(greedy=4, think=4, service=4, blind=2, cut=2))
        self.assertEqual({r["status"] for r in rows if r["way"] == "service"}, {500})
        self.assertTrue(all(r["top"] and r["cached"] == 4 for r in rows if r["way"] in ("greedy", "cut")))
        self.assertEqual([len(b["prompt"]) for p, b in seen if p == "/v1/completions"], [50, 200])
        self.assertEqual(sum("fn a()" not in b["messages"][0]["content"] for p, b in seen if p != "/v1/completions"), 2)


if __name__ == "__main__":
    unittest.main()
