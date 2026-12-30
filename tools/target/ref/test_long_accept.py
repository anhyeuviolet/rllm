"""long_accept.py against a stand-in of a server with a context of 6,000 "tokens": python3 -B tools/target/ref/test_long_accept.py

The stand-in reads one prompt at a time and slowly, keeps what it read, draws beside a read, and has one fault at a time: each has to be
seen. What it says about a real model: nothing."""
import contextlib
import http.server
import io
import json
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_accept  # noqa: E402

CONTEXT = 6000
WORDS, NAMES = {}, []


def ids(text):
    out = []
    for word in re.findall(r"\d|[^\W\d]+|\s|[^\w\s]|_", text):
        if word not in WORDS:
            WORDS[word] = len(NAMES)
            NAMES.append(word)
        out.append(WORDS[word])
    return out


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def reply(self, value, status=200, kind="application/json"):
        body = value.encode() if isinstance(value, str) else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        s = self.server
        if self.path == "/metrics":
            return self.reply(f"vllm:kv_cache_usage_perc {s.used}\n", kind="text/plain")
        self.reply({"data": [{"id": "m", "max_model_len": CONTEXT}]})

    def do_POST(self):
        s, body = self.server, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            got = ids(body["prompt"])
            return self.reply({"tokens": got} if len(got) <= CONTEXT else {"error": {"message": "too many"}}, 200 if len(got) <= CONTEXT else 400)
        image = False
        if "messages" in body:
            content = body["messages"][0]["content"]
            if isinstance(content, list):
                image = any(p["type"] == "image_url" for p in content)
                content = "".join(p.get("text", "") for p in content)
            prompt = ids(content)
        else:
            prompt = body["prompt"]
        size = len(prompt) + 64 * image
        if size + 1 > CONTEXT:
            return self.reply({"error": {"message": f"the context is {CONTEXT} tokens"}}, 400)
        text = "".join(NAMES[i] for i in prompt)
        off = self.headers.get("x-rllm-mtp") == "off"
        answer = self.answer(text, body, size, image, off)
        key = tuple(prompt)
        s.used += 0.5
        try:
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.flush()
            cached = self.read_prompt(key, size, body.get("stream"))
            if cached is None:
                return
            if not body.get("stream"):
                return self.reply({"choices": [{"text": "".join(answer), "logprobs": self.scores(prompt, answer)}]})
            for piece in answer:
                self.event({"choices": [{"delta": {"content": piece}, "finish_reason": None}]})
                time.sleep(0.0005 if "truyện dài" in text else 0)
            self.event({"choices": [{"delta": {}, "finish_reason": "length" if body.get("ignore_eos") else "stop"}]})
            self.event({"choices": [], "usage": {"prompt_tokens": size, "completion_tokens": len(answer), "prompt_tokens_details": {"cached_tokens": cached}}})
            self.wfile.write(b"data: [DONE]\n\n")
        finally:
            if not (s.fault == "pages stay" and self.gone):
                s.used -= 0.5
            self.close_connection = True

    gone = False

    def event(self, value):
        self.wfile.write(b"data: " + json.dumps({"id": "x", **value}).encode() + b"\n\n")
        self.wfile.flush()

    def read_prompt(self, key, size, stream):
        """Tokens from the store, or None when the reader left."""
        s = self.server
        with s.reading:
            if s.fault == "a short one fails" and size < 60 and s.read_long:
                self.event({"error": {"message": "no room"}})
                return None
            known = max((n for kept, n in s.kept.items() if key[:n] == kept[:n]), default=0) if s.fault != "nothing is kept" else 0
            known = min(known, size)
            for at in range(known, size, 100):
                time.sleep(0.02)
                try:
                    if stream and at % 1000 < 100:
                        self.wfile.write(b": reading\n\n")
                        self.wfile.flush()
                except OSError:
                    self.gone = True
                    s.kept[key] = at // 1000 * 1000
                    return None
            s.kept[key] = size
            s.read_long |= size > 1000
            return known

    def answer(self, text, body, size, image, off):
        most, fault = body.get("max_tokens", 100), self.server.fault
        if "Liệt kê đủ" in text:
            codes = re.findall(r"Mã số \d của tài liệu này là (\d+)", text)
            if fault == "a code is lost" and size > 5000:
                codes[-1] = "00000"
            if fault == "the store changes the answer" and len(self.server.kept) and tuple(ids(text)) in self.server.kept:
                codes[0] = "00000"
            return [c + "\n" for c in codes] + (["blue" if fault == "the wrong colour" else "red"] if image else [])
        number = re.search(r"^(\d+) cộng 1", text)
        if number:
            return [str(int(number[1]) + 1)]
        if fault == "drafts change the text" and off:
            return ["x "] * most
        return [f"{i % 10}" for i in range(most)]

    def scores(self, prompt, answer):
        """The next digit is that after the last one: the same whether it was drawn or read."""
        first = 0
        if NAMES[prompt[-1]].isdigit() and len(answer) == 1:
            first = (int(NAMES[prompt[-1]]) + 1) % 10
        off = 0.6 if self.server.fault == "a read is another" and len(answer) == 1 and len(prompt) > 5000 else 0.0
        tops = [{str((first + i) % 10): -0.1 - off, "z": -3.0} for i in range(len(answer))]
        return {"tokens": list(answer), "top_logprobs": tops}


class Accept(unittest.TestCase):
    def run_with(self, fault=None, only=long_accept.PARTS):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        server.fault, server.used, server.kept, server.reading, server.read_long = fault, 0.0, {}, threading.Lock(), False
        threading.Thread(target=server.serve_forever, daemon=True).start()
        small = dict(SPARE=300, YARD=800, STATES=1000, TALK=2500)
        try:
            with tempfile.TemporaryDirectory() as made, contextlib.redirect_stdout(io.StringIO()) as said, \
                    mock.patch.multiple(long_accept, **small), mock.patch.dict(long_accept.pictures.SIZES, large=(256, 256)), \
                    mock.patch.object(long_accept.time, "sleep", lambda s, real=time.sleep: real(min(s, 0.2))):
                code = long_accept.main(["--url", f"http://127.0.0.1:{server.server_port}", "--out", made, "--read-at-most", "1.0", "--only", *only])
        finally:
            server.shutdown()
            server.server_close()
        return code, said.getvalue()

    def test_a_right_server(self):
        code, said = self.run_with()
        self.assertEqual(code, 0, said)
        for criterion in ("same text", "codes", "store", "too long", "beside"):
            self.assertIn(f"OK {criterion}:", said)
        self.assertNotIn("Traceback", said)

    def test_every_fault_is_seen(self):
        for fault, criterion, only in (
                ("a code is lost", "codes", ["read"]), ("the wrong colour", "codes", ["read"]), ("nothing is kept", "store", ["read"]),
                ("the store changes the answer", "store", ["read"]), ("drafts change the text", "same text", ["end"]),
                ("a read is another", "same text", ["steps"]), ("pages stay", "beside", ["cut"]), ("nothing is kept", "beside", ["cut"]),
                ("a short one fails", "beside", ["sizes", "wait"])):
            with self.subTest(fault=fault, only=only):
                code, said = self.run_with(fault, only)
                self.assertEqual(code, 1, said)
                self.assertIn(f"MISSED {criterion}:", said)


if __name__ == "__main__":
    unittest.main()
