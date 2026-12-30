"""quality.py with made-up answers: each rule met, and each broken once; again.py against a stand-in of a server.
python test_quality.py"""
import contextlib
import http.server
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path

import again
import quality


def rows(wrong=(), blind=(), tokens=100, text="một hai ba", n=60, status=200):
    """`n` questions, `wrong` of them (id numbers) answered wrong in every way."""
    out = []
    for i in range(n):
        for way in (*quality.WAYS, "blind"):
            ok = i in blind if way == "blind" else i not in wrong
            out.append(dict(picture=f"orders-{i % 3}", id=f"q{i:03}", kind="exact", way=way, answer=f"A{i}", status=status, reply=f"A{i}" if ok else "khác",
                            finish="stop", prompt_tokens=tokens, tokens=5, seconds=1))
    for way in (*quality.WAYS, "blind"):
        out.append(dict(picture="page-1", id="t1", kind="text", way=way, answer="một hai ba", status=status, reply=text, finish="stop", prompt_tokens=tokens, tokens=5, seconds=1))
    return dict(engine="x", seconds=1.0, rows=out)


class Report(unittest.TestCase):
    def judge(self, ours, theirs):
        with tempfile.TemporaryDirectory() as d:
            files = []
            for name, data in (("a", ours), ("b", theirs)):
                files.append(Path(d, name))
                files[-1].write_text(json.dumps(data), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = quality.main(["report", *map(str, files)])
        return code, out.getvalue()

    def test_alike_is_ok(self):
        code, out = self.judge(rows(wrong=(1, 2)), rows(wrong=(2, 3)))
        self.assertEqual(code, 0, out)
        self.assertIn("rllm better in 1 questions, worse in 1", out)
        self.assertIn("QUALITY OK", out)

    def test_better_than_vllm_is_ok(self):
        self.assertEqual(self.judge(rows(), rows(wrong=range(20)))[0], 0)

    def test_more_than_two_points_lower_is_missed(self):
        code, out = self.judge(rows(wrong=(1, 2)), rows())
        self.assertEqual(code, 1, out)
        self.assertIn("MISSED Q2: right rllm 96.7%, vllm 100.0%", out)

    def test_worse_by_the_sign_test_is_missed_within_two_points(self):
        # 5 of 400 questions worse and none better: 1.25 points, p = 1/32.
        code, out = self.judge(rows(wrong=range(5), n=400), rows(n=400))
        self.assertEqual(code, 1, out)
        self.assertIn("p 0.031", out)
        self.assertEqual(self.judge(rows(wrong=range(4), n=400), rows(n=400))[0], 0)

    def test_a_question_right_without_the_picture_does_not_count(self):
        code, out = self.judge(rows(wrong=(1, 2), blind=(1,)), rows(blind=(2,)))
        self.assertEqual(code, 0, out)
        self.assertIn("left out: 2, counted 58", out)

    def test_too_many_right_blind_is_not_judged(self):
        code, out = self.judge(rows(blind=range(16)), rows())
        self.assertEqual(code, 3, out)
        self.assertIn("NOT JUDGED Q4: 16 of 60", out)

    def test_a_worse_copy_is_missed(self):
        code, out = self.judge(rows(text="một hai bốn"), rows())
        self.assertEqual(code, 1, out)
        self.assertIn("MISSED Q3", out)

    def test_other_tokens_a_failed_request_and_other_questions_are_missed(self):
        self.assertIn("MISSED Q1", self.judge(rows(tokens=101), rows())[1])
        self.assertIn("without a 200", self.judge(rows(status=500), rows())[1])
        ours = rows()
        for key in ("reply", "finish", "prompt_tokens"):
            del ours["rows"][0][key]
        ours["rows"][0]["status"] = None
        code, out = self.judge(ours, rows())
        self.assertEqual(code, 1, out)
        self.assertIn("MISSED Q1: 1 requests", out)
        self.assertIn("| all | 60 |", out)
        code, out = self.judge(rows(n=59), rows())
        self.assertEqual(code, 1, out)


class Judge(unittest.TestCase):
    def test_what_counts_as_right(self):
        for answer, reply in (("7.244.000", "7.244.000 đồng"), ("DH-T48CXE", " **dh-t48cxe**."), ("<=", "`≤`"), ("8,6%", "8,6"), ("Đà Nẵng", "đà nẵng."), ("105", "105 V"), ("96.7", "96.7 s"), ("DH-ABCD5S", "DH-ABCD5S"), ("net/a.cpp:80", "net/a.cpp:80")):
            self.assertTrue(quality.right(answer, reply), (answer, reply))
        for answer, reply in (("7.244.000", "7.244.00"), ("<=", "<"), ("có", "không"), ("105", "106 V"), ("DH-T48CXE", "DH-T4BCXE"), ("5", ""), ("Kho", "Khó"), ("5", "Có 5 mũi tên"),
                              ("DH-ABCDES", "DH-ABCDE"), ("DH-ABCDES", "DH-ABCDEV"), ("DH-ABCD5S", "DH-ABCD5"), ("SN-23V", "SN-23")):
            self.assertFalse(quality.right(answer, reply), (answer, reply))

    def test_edits(self):
        self.assertEqual(quality.edits("abcd", "abcd"), 0)
        self.assertEqual(quality.edits("abcd", "abxd"), .25)
        self.assertEqual(quality.edits("abcd", ""), 1)
        self.assertEqual(quality.edits("a  b\nc", "a b c"), 0)


class Ask(unittest.TestCase):
    def test_every_question_goes_out_four_ways_and_the_key_stays_out_of_the_file(self):
        seen = []

        class Server(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((self.headers["Authorization"], data))
                broken = data.get("seed") == 2
                reply = json.dumps(dict(error=self.headers["Authorization"]) if broken else dict(choices=[]) if data.get("seed") == 1 else dict(
                    choices=[dict(message=dict(content="A"), finish_reason="stop")], usage=dict(prompt_tokens=9, completion_tokens=1))).encode()
                self.send_response(500 if broken else 200)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *_):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            Path(d, "p-1.png").write_bytes(b"\x89PNG")
            Path(d, "cases.json").write_text(json.dumps([dict(name="p-1", file="p-1.png", questions=[dict(id="p-1.1", ask="?", answer="A", kind="exact")])]))
            quality.os.environ["NINFER_KEY"] = "s3cret"
            with contextlib.redirect_stdout(io.StringIO()):
                code = quality.main(["ask", d, str(Path(d, "out.json")), "--url", f"http://127.0.0.1:{server.server_port}", "--engine", "x"])
            text = Path(d, "out.json").read_text(encoding="utf-8")
        server.shutdown()
        server.server_close()
        self.assertEqual(code, 1)
        self.assertNotIn("s3cret", text)
        self.assertEqual([r["way"] for r in json.loads(text)["rows"]], ["blind", "greedy", "high-1", "high-2"])
        self.assertEqual([r["status"] for r in json.loads(text)["rows"]], [200, 200, None, 500])
        self.assertEqual({a for a, _ in seen}, {"Bearer s3cret"})
        pictures = [any(p["type"] == "image_url" for p in b["messages"][0]["content"]) for _, b in seen]
        self.assertEqual(sorted(pictures), [False, True, True, True])
        greedy = [b for _, b in seen if "temperature" in b]
        self.assertEqual({(b["temperature"], b["reasoning_effort"]) for b in greedy}, {(0, "none")})


class Again(unittest.TestCase):
    def test_the_first_question_on_a_picture_stands_apart(self):
        made = [dict(picture=f"long_page-{p}", id=f"long_page-{p}.{q}", way=way, status=200, seconds=10 * q + p)
                for p in (1, 2) for q in (3, 1, 2) for way in ("greedy", "high-1")]
        made += [dict(picture="page-1", id="page-1.1", way="greedy", status=200, seconds=99),
                 dict(picture="long_page-3", id="long_page-3.1", way="greedy", status=500, seconds=99)]
        self.assertEqual(again.split(made, "long_page"), {0: [11, 12], 1: [21, 22], 2: [31, 32]})

    def test_what_the_server_did_stands_beside_the_times(self):
        seen, bodies = set(), []

        class Stub(http.server.BaseHTTPRequestHandler):
            def reply(self, text):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(text.encode())

            def do_GET(self):
                self.reply(f'rllm:images_decoded_total{{engine="0"}} {len(seen)}\nrllm:image_cache_hits_total{{engine="0"}} {len(bodies) - len(seen)}\n')

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                bodies.append(body)
                url = body["messages"][0]["content"][0]["image_url"]["url"]
                cached = 2048 if url in seen else 0
                seen.add(url)
                self.reply(json.dumps(dict(usage=dict(prompt_tokens=3522, prompt_tokens_details=dict(cached_tokens=cached)))))

            def log_message(self, *_):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(out):
            picture = Path(d, "a.png")
            picture.write_bytes(b"not looked at")
            again.ask(picture, f"http://127.0.0.1:{server.server_port}", 3)
        server.shutdown()
        server.server_close()
        rows = [[v.strip() for v in line.split("|")[1:-1]] for line in out.getvalue().splitlines()[2:]]
        self.assertEqual([r[0] for r in rows], ["first", "the same again", "another question"])
        self.assertEqual([len(r[1].split()) for r in rows], [1, 3, 3])
        self.assertEqual([r[3] for r in rows], ["0", "2048", "2048"])
        # Decoded once, then never; a counter that the server lacks is no number.
        self.assertEqual([r[4:] for r in rows], [["1", "-", "0", "-"], ["0", "-", "3", "-"], ["0", "-", "3", "-"]])
        self.assertEqual(len({b["messages"][0]["content"][1]["text"] for b in bodies}), 2)
        self.assertTrue(all(b["max_tokens"] == 1 for b in bodies))


if __name__ == "__main__":
    unittest.main()
