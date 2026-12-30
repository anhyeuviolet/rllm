"""full_context.py against a made-up server. python test_full_context.py"""
import contextlib
import http.server
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

import full_context

CONTEXTS = [dict(id=f"c-{n}", variant=v, tokens=1, text="x" * 1000, cuts=[], questions=[
    dict(id=f"c-{n}.1", kind="copy", depth=.5, ask=f"What is the value of `K{n}_US`?", answer=f"{n}777")]) for n in range(3) for v in "ab"]


class Full(unittest.TestCase):
    def run_it(self, wrong=None, one_at_a_time=False, refuse=None, length=1000):
        gate, seen = threading.Lock(), []

        class Server(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.answer(200, b'# HELP x\nrllm:kv_pages_reserved{engine="0"} 41\nvllm:num_requests_running{engine="0"} 3\n')

            def answer(self, code, data):
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                text = data["messages"][0]["content"][-1]["text"]
                prompt = text.count("x")
                seen.append((prompt, data["max_tokens"], len(data["messages"][0]["content"])))
                n = text.split("`K")[1][0]
                if refuse and data["max_tokens"] > 1 and n == refuse:
                    return self.answer(500, b"{}")
                if prompt + data["max_tokens"] > 5000 - 4100:
                    return self.answer(400, b"too long")
                self.send_response(200)
                self.end_headers()
                with gate if one_at_a_time else contextlib.nullcontext():
                    for i in range(1, 2 if data["max_tokens"] == 1 else 60):
                        piece = (f"{n}{'000' if n == wrong else '777'}\n" if i == 1 else "word ")
                        chunk = dict(choices=[dict(delta=dict(content=piece), finish_reason=None)])
                        try:
                            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                            self.wfile.flush()
                        except OSError:
                            return
                        time.sleep(.003)
                with contextlib.suppress(OSError):
                    self.wfile.write(b"data: " + json.dumps(dict(choices=[], usage=dict(prompt_tokens=prompt, completion_tokens=1))).encode() + b"\n\ndata: [DONE]\n\n")

            def log_message(self, *_):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(out):
            Path(d, "c.json").write_text(json.dumps(dict(contexts=[dict(c, text="x" * length) for c in CONTEXTS])))
            Path(d, "i.png").write_bytes(b"png")
            code = full_context.main([str(Path(d, "c.json")), "--url", f"http://127.0.0.1:{server.server_port}", "--context", "900", "--tokens", "20", "--image", str(Path(d, "i.png"))])
        server.shutdown()
        server.server_close()
        return code, out.getvalue(), seen

    def setUp(self):
        self.kept, full_context.SPARE = full_context.SPARE, 20

    def tearDown(self):
        full_context.SPARE = self.kept

    def test_three_at_once_that_fill_the_context(self):
        code, out, seen = self.run_it()
        self.assertEqual(code, 0, out)
        self.assertIn("OK FULL: 3 sessions of up to 900", out)
        last = seen[-3:]
        self.assertTrue(all(prompt <= 800 and prompt + most == 900 for prompt, most, _ in last), last)
        self.assertEqual(sorted(parts for _, _, parts in last), [1, 1, 2])
        self.assertIn("'rllm:kv_pages_reserved': 41.0", out)

    def test_a_wrong_value_one_after_another_and_a_failed_request_are_missed(self):
        for how in (dict(wrong="1"), dict(one_at_a_time=True), dict(refuse="2"), dict(length=500)):
            code, out, _ = self.run_it(**how)
            self.assertEqual(code, 1, (how, out))
            self.assertIn("MISSED FULL", out)


if __name__ == "__main__":
    unittest.main()
