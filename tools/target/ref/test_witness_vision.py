"""CPU checks for the questions with images, against a made-up vLLM. No card, no real service.

  python3 -B test_witness_vision.py
"""
import base64
import contextlib
import hashlib
import http.server
import io
import json
import os
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import stub_policy
import witness_vision as w
from witness_api import png

KEY, WORDS = "stub-key-5f1c", 30


class Stub(http.server.BaseHTTPRequestHandler):
    """Counts 64 tokens and two marks for an image, and refuses as vLLM's code says it does."""
    extra, images_allowed, rllm, seen = 0, 1, False, []

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.headers["Authorization"] == "Bearer " + KEY
        text = json.dumps(body, ensure_ascii=False)
        type(self).seen.append((self.path, body))
        if self.rllm and (why := stub_policy.refused(self.path, body)):
            return self.reply(400, {"error": {"message": why, "code": 400}})
        count = len(re.findall(r'"type": "(?:image|image_url)"', text))
        if count > self.images_allowed:
            return self.reply(400, {"error": {"message": "At most 1 image(s) may be provided in one prompt.", "code": 400}})
        if "@@@@" in text or "not-base64" in text:
            return self.reply(400, {"error": {"message": "bad image", "code": 400}})
        tokens = WORDS + count * (66 + self.extra)
        if self.path.endswith("count_tokens"):
            return self.reply(200, {"input_tokens": tokens})
        if self.path == "/tokenize":
            return self.reply(200, {"count": tokens, "tokens": [1] * tokens})
        if self.path == w.MESSAGES:
            return self.reply(200, {"content": [{"type": "text", "text": "Đỏ và xanh."}], "usage": {"input_tokens": tokens - 5, "cache_read_input_tokens": 5}})
        usage = {"prompt_tokens": tokens, "prompt_tokens_details": {"cached_tokens": 16}}
        if not body.get("logprobs"):
            return self.reply(200, {"choices": [{"message": {"content": "Đỏ và xanh."}, "logprobs": None}], "usage": usage})
        top = [{"token": "Đỏ", "logprob": -0.1}, {"token": "Xanh", "logprob": -2.5}]
        self.reply(200, {"choices": [{"message": {"content": "Đỏ và xanh."}, "logprobs": {"content": [{"token": "Đỏ", "logprob": -0.1, "top_logprobs": top}]}}],
                         "usage": usage})

    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Witness(unittest.TestCase):
    def setUp(self):
        Stub.extra, Stub.images_allowed, Stub.rllm, Stub.seen = 0, 1, False, []
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        data = base64.b64decode(png().split(",")[1])
        for name in ("images", "files"):
            (self.dir / name).mkdir()
        for name in ("halves", "gradient"):
            (self.dir / "images" / f"{name}.png").write_bytes(data)
        (self.dir / "images/images.json").write_text(json.dumps({n: {"tokens": 64} for n in ("halves", "gradient")}))
        listed = {}
        for name, content in (("plain.png", data), ("cut.jpg", b"\xff\xd8half")):
            (self.dir / "files" / name).write_bytes(content)
            listed[name] = {"sha256": hashlib.sha256(content).hexdigest()}
        (self.dir / "files/files.json").write_text(json.dumps({"files": listed}))

    def ask(self, name, *more):
        out = self.dir / name
        base = f"http://127.0.0.1:{self.server.server_address[1]}"
        with mock.patch.dict(os.environ, {"RLLM_WITNESS_KEY": KEY}), contextlib.redirect_stdout(io.StringIO()) as said:
            code = w.main(["ask", str(self.dir / "images"), str(self.dir / "files"), str(out), "--base", base, *more])
        self.assertNotIn(KEY, said.getvalue() + out.read_text(encoding="utf-8"))
        return code, json.loads(out.read_text(encoding="utf-8")), said.getvalue()

    def compare(self, a, b):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            code = w.main(["compare", str(self.dir / a), str(self.dir / b)])
        return code, said.getvalue()

    def test_records_answers_counts_and_refusals(self):
        code, report, said = self.ask("a.json")
        self.assertEqual((code, report["not_as_expected"]), (0, []))
        self.assertIn("WITNESS_VISION_DONE", said)
        rows = {r["name"]: r for r in report["rows"]}
        self.assertEqual(len(rows), len(report["rows"]), "two requests with one name")
        self.assertEqual(len(rows), len(Stub.seen))
        image = rows["image.gradient"]
        self.assertEqual((image["status"], image["prompt_tokens"], image["first"], image["cached"]), (200, WORDS + 66, "Đỏ", 16))
        self.assertEqual(rows["messages.image"]["prompt_tokens"], WORDS + 66)
        self.assertEqual(rows["count_tokens.image"]["prompt_tokens"], WORDS + 66)
        self.assertEqual((rows["two.one_message"]["status"], rows["two.earlier_turn"]["status"]), (400, 400))
        self.assertIn("At most 1 image", rows["two.one_message"]["text"])
        self.assertEqual({"file.plain.png", "file.cut.jpg"}, {n for n in rows if n.startswith("file.")})

    def test_images_are_sent_whole_and_written_short(self):
        code, report, _ = self.ask("a.json")
        sent = Stub.seen[[r["name"] for r in report["rows"]].index("image.halves")][1]
        url = sent["messages"][0]["content"][0]["image_url"]["url"]
        self.assertEqual(url, png())
        self.assertNotIn(url, json.dumps(report))
        for _, body in Stub.seen:
            self.assertEqual(body["temperature"] if "temperature" in body else 0, 0)

    def test_another_token_count_is_reported(self):
        Stub.extra = 1
        code, report, _ = self.ask("a.json")
        self.assertEqual((code, [w[0] for w in report["not_as_expected"]]), (1, ["image.gradient"]))

    def test_a_server_that_refuses_logprobs_is_asked_without_them(self):
        """rllm (policy.rs): the record of vLLM asks for them, that of rllm does not, and the two still compare."""
        self.ask("vllm.json")
        self.assertTrue(all(b["logprobs"] is True and b["top_logprobs"] == 5 for p, b in Stub.seen if p == w.CHAT))
        Stub.rllm, Stub.seen = True, []
        code, report, _ = self.ask("rllm.json", "--no-logprobs")
        self.assertEqual((code, report["not_as_expected"], report["logprobs"]), (0, [], False))
        self.assertFalse([b for _, b in Stub.seen if "logprobs" in b or "top_logprobs" in b])
        rows = {r["name"]: r for r in report["rows"]}
        self.assertEqual((rows["image.gradient"]["status"], rows["image.gradient"]["prompt_tokens"], rows["image.gradient"]["first"]), (200, WORDS + 66, None))
        # The one case whose own fields the server refuses, and nothing else, is what parts from vLLM.
        self.assertEqual(rows["form.fewer_pixels"]["status"], 400)
        code, said = self.compare("vllm.json", "rllm.json")
        self.assertEqual((code, said.splitlines()[-1]), (1, "different in status, prompt tokens or presence: ['form.fewer_pixels']"))

    def test_answers_are_written_also_when_the_text_alone_has_no_count(self):
        Stub.rllm = True
        code, report, _ = self.ask("a.json")   # with logprobs: every chat case is a 400
        self.assertEqual((code, report["not_as_expected"]), (1, [["text_only", 400, None, None]]))
        self.assertEqual(len(report["rows"]), len(Stub.seen))

    def test_compare_sees_counts_statuses_and_missing_rows(self):
        self.ask("a.json")
        self.ask("b.json")
        self.assertEqual(self.compare("a.json", "b.json")[0], 0)
        Stub.images_allowed = 9
        self.ask("c.json")
        code, said = self.compare("a.json", "c.json")
        self.assertEqual(code, 1)
        self.assertIn("two.one_message", said.splitlines()[-1])
        short = json.loads((self.dir / "b.json").read_text(encoding="utf-8"))
        gone = short["rows"].pop()
        (self.dir / "d.json").write_text(json.dumps(short), encoding="utf-8")
        code, said = self.compare("a.json", "d.json")
        self.assertEqual(code, 1)
        self.assertIn(gone["name"], said.splitlines()[-1])


if __name__ == "__main__":
    unittest.main(buffer=True)
