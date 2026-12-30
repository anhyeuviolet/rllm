"""Self-test of constrain_check.py: its check of schemas, and small fake servers that are right or wrong in one way.
Standard library only.

  python test_constrain_check.py [-v]     RLLM_SERVER=<rllm-server> RLLM_TOKENIZER=<dir> also asks the real program with --fake,
                                          whose model draws at random from what may come
"""
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import client  # noqa: E402
import constrain_check as script  # noqa: E402
from test_api import SECRET, Server  # noqa: E402

GOOD = {  # one value that fits, by the name of the schema
    "person": {"name": "Bích", "age": 34, "email": None},
    "people": [{"name": "a", "age": 0, "email": "x"}, {"name": "b", "age": 150, "email": None}],
    "color": {"color": "đỏ", "why": "ấm"}, "score": {"score": 0.4, "label": "vừa phải"},
    "tree": {"name": "a", "children": [{"name": "b", "children": []}]},
    "step": {"steps": [{"say": "chào"}, {"wait_seconds": 5}]}, "counts": {"c": 1, "h": 2},
    "code": {"code": "ABC-200", "day": "2026-05-03"}, "pair": ["Hà Nội", 8.5],
    "nested": {"order": {"lines": [{"sku": "a", "quantity": 1}], "paid": True}},
    "choice": {"kind": None, "value": [1]}, "number": 391,
}
BAD = {
    "person": [{"name": "a", "age": 151, "email": None}, {"name": "a", "age": 1}, {**GOOD["person"], "x": 1}, {**GOOD["person"], "age": True}],
    "people": [[GOOD["person"]], GOOD["person"]], "color": [{"color": "tím", "why": ""}],
    "score": [{"score": 1.1, "label": "abc"}, {"score": 1, "label": "ab"}], "tree": [{"name": "a", "children": [{"name": "b"}]}],
    "step": [{"steps": []}, {"steps": [{"wait_seconds": 0}]}], "counts": [{"a": "1"}], "code": [
        {"code": "ABC-200\n", "day": "2026-05-03"}, {"code": "ABC-200", "day": "2026-02-30"}],
    "pair": [["a"], ["a", 1, 2], [1, "a"]], "nested": [{"order": {"lines": [], "paid": True}}], "choice": [{"kind": "fax", "value": 1}],
    "number": [10, 1.5, "17"],
}
ARGUMENTS = {"write_file": {"path": "a", "content": "b"}, "search_stock": {"query": ["a"], "price": {"from": 1, "to": 2}}, "today": {}}


class Checks(unittest.TestCase):
    def test_the_check_knows_right_from_wrong(self):
        self.assertEqual({name for name, *_ in script.SCHEMAS}, set(GOOD))
        for name, schema, _ in script.SCHEMAS:
            self.assertIsNone(script.misfit(schema, schema, GOOD[name]), name)
            for bad in BAD[name]:
                self.assertIsNotNone(script.misfit(schema, schema, bad), f"{name} {bad}")
        for name, parameters, _ in script.TOOLS:
            self.assertIsNone(script.misfit(parameters, parameters, ARGUMENTS[name]), name)


def answer(path, body):
    """What a server that is right says."""
    form = body.get("response_format")
    if path == script.MESSAGES:
        name = body["tool_choice"].get("name", "today")
        return 200, {"content": [{"type": "tool_use", "name": name, "input": ARGUMENTS[name]}], "stop_reason": "tool_use"}
    if body.get("tool_choice"):
        named = body["tool_choice"] != "required"
        name = body["tool_choice"]["function"]["name"] if named else "today"
        call = {"function": {"name": name, "arguments": json.dumps(ARGUMENTS[name])}}
        message, reason = {"content": "", "tool_calls": [call]}, "stop" if named else "tool_calls"
    elif form["type"] == "json_object":
        message, reason = {"content": "{}"}, "stop"
    else:
        schema = form["json_schema"]["schema"]
        for word, refused in script.REFUSED:
            if refused == schema:
                return 400, {"error": {"message": f"`{word}` is not supported"}}
        name = next(name for name, one, _ in script.SCHEMAS if one == schema)
        message, reason = {"content": json.dumps(GOOD[name])}, "stop"
    choice = {"finish_reason": reason, "message": message}
    if path == script.TEXT:
        choice["text"] = message["content"]
    return 200, {"choices": [choice]}


def run(change=None, *more):
    """(exit code, output) over a fake whose replies `change(path, body, status, reply)` may make wrong."""
    def serve(method, path, headers, body):
        if path == "/v1/models":
            status, reply = 200, {"data": [{"id": "m"}]}
        else:
            ask = json.loads(body)
            status, reply = answer(path, ask)
            if change:
                status, reply = change(path, ask, status, reply)
        return status, "application/json", json.dumps(reply).encode()
    out = io.StringIO()
    with Server(serve) as s, contextlib.redirect_stdout(out):
        code = script.main(["--url", s.url, "--count", "48", "--only", "object", "schema", "tools", "refused", *more])
    return code, out.getvalue()


def content(new, form="json_schema", every=False):
    """Puts `new` in the place of the text of the first answer of that form, or of all."""
    done = []

    def change(path, body, status, reply):
        if status == 200 and (body.get("response_format") or {}).get("type") == form and (every or not done):
            done.append(1)
            reply["choices"][0]["message"]["content"] = reply["choices"][0]["text"] = new
        return status, reply
    return change


class Faults(unittest.TestCase):
    def test_a_server_that_is_right_passes(self):
        code, out = run()
        self.assertEqual(code, 0, out)
        self.assertIn("CONSTRAIN OK object=ok schema=ok tools=ok refused=ok", out)
        self.assertIn("schema: asked=48 fine=48 cut=0 wrong=0", out)

    def test_every_fault_is_seen(self):
        def reason(new, path=script.CHAT):
            def change(at, body, status, reply):
                if at == path and status == 200:
                    reply.update({"stop_reason": new}) if path == script.MESSAGES else reply["choices"][0].update(finish_reason=new)
                return status, reply
            return change

        def calls(edit):
            def change(path, body, status, reply):
                if path == script.CHAT and body.get("tool_choice"):
                    edit(reply["choices"][0]["message"]["tool_calls"])
                return status, reply
            return change
        for name, change, part, words in (
            ("no JSON", content("{"), "schema", "no JSON"),
            ("fenced", content("```json\n{}\n```", "json_object"), "object", "no JSON"),
            ("a list", content("[]", "json_object"), "object", "type"),
            ("not the schema", content('{"x": 1}'), "schema", "WRONG"),
            ("the reason", reason("tool_calls"), "schema", "finish_reason tool_calls"),
            ("the reason of a named tool", reason("tool_calls"), "tools", "finish_reason tool_calls"),
            ("no call", calls(lambda c: c.clear()), "tools", "no call"),
            ("another tool", calls(lambda c: c[0]["function"].update(name="nobody")), "tools", "called 'nobody'"),
            ("bad arguments", calls(lambda c: c[0]["function"].update(arguments="{")), "tools", "no JSON"),
            ("two calls", calls(lambda c: c.append(c[0])), "tools", "2 calls"),
            ("the reason of messages", reason("end_turn", script.MESSAGES), "tools", "stop_reason end_turn"),
            ("ignored", lambda p, b, s, r: (200, {"choices": []}) if s == 400 else (s, r), "refused", "HTTP 200"),
            ("not named", lambda p, b, s, r: (s, {"error": {"message": "no"}}) if s == 400 else (s, r), "refused", "does not name"),
            ("an error", lambda p, b, s, r: (500, {}) if "tools" in b else (s, r), "tools", "HTTP 500"),
            ("another shape", lambda p, b, s, r: (200, {}) if "tools" in b else (s, r), "tools", "another shape"),
        ):
            code, out = run(change)
            self.assertEqual(code, 1, name + out)
            self.assertIn(f"{part}=FAIL", out, name)
            self.assertIn(words, out, name)

    def test_answers_cut_at_max_tokens_are_no_failure_unless_many(self):
        def cut(every):
            seen = []

            def change(path, body, status, reply):
                if status == 200 and "response_format" in body:
                    seen.append(1)
                    if len(seen) % every == 0:
                        reply["choices"][0]["finish_reason"] = "length"
                return status, reply
            return change
        code, out = run(cut(20))
        self.assertEqual(code, 0, out)
        self.assertIn("wrong=0", out)
        self.assertEqual(run(cut(3))[0], 1)

    def test_no_answer_is_printed_unless_asked_for(self):
        secret = '{"x": "bí mật 7391"}'
        self.assertNotIn("7391", run(content(secret))[1])
        self.assertIn("7391", run(content(secret), "--show")[1])

    def test_a_server_that_is_not_there(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(script.main(["--url", f"http://127.0.0.1:{port}"]), 2)


class Real(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("RLLM_SERVER") and os.environ.get("RLLM_TOKENIZER"), "RLLM_SERVER and RLLM_TOKENIZER are not set")
    def test_the_real_program_passes_with_a_model_that_draws_at_random(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            at = f"127.0.0.1:{s.getsockname()[1]}"
        server = subprocess.Popen([os.environ["RLLM_SERVER"], os.environ["RLLM_TOKENIZER"], "--fake", "--listen", at],
                                  env={**os.environ, client.KEY_ENV: SECRET}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(300):
                with contextlib.suppress(OSError):
                    if client.request("http://" + at, "/health", timeout=5).status == 200:
                        break
                time.sleep(0.1)
            code = script.main(["--url", "http://" + at, "--only", "object", "schema", "tools", "refused", "speed"])
            # Its free answer is a few words, too short to measure pauses in: that has to be a FAIL and not a hang or an OK.
            short = script.main(["--url", "http://" + at, "--only", "hostile"])
        finally:
            server.kill()
            server.wait()
        self.assertEqual((code, short), (0, 1))


class Pauses(unittest.TestCase):
    def test_a_stream_is_timed_until_the_end_of_its_time_and_a_short_one_is_nothing(self):
        def serve(method, path, headers, body):
            def events():
                for _ in range(80):
                    time.sleep(0.01)
                    yield b"data: {}\n\n"
                yield b"data: [DONE]\n\n"
            return 200, "text/event-stream", events()
        with Server(serve) as s:
            server = script.Server(s.url, "m", None, 10)
            self.assertGreater(len(script.pauses(server, 0.2)), 5)
            self.assertEqual(script.pauses(server, 30), [])


if __name__ == "__main__":
    os.environ[client.KEY_ENV] = SECRET
    unittest.main()
