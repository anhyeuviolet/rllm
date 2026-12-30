"""Self-test of compare_replies.py, functional_check.py, measure_sessions.py, multi_turn.py, kv_pages.py and greedy_answers.py against small fake servers on 127.0.0.1.

  python test_api.py [-v] [--replies PATH]     (or RLLM_REPLIES=PATH)

Standard library only. Every check of the three scripts is shown to catch the fault it is meant for: a fake
server is made wrong in one way at a time and the script must name that fault and nothing else.
Needs replies.json (outside Git) for the compare_replies part; without it that part is skipped with a message. So are the
tests of the later cases without replies-more.json and load.json beside it.
"""
import contextlib
import copy
import io
import json
import os
import re
import secrets
import select
import socket
import socketserver
import sys
import tempfile
import threading
import time
import unittest
import zlib
from unittest import mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import functional_check  # noqa: E402
import client  # noqa: E402
import measure_sessions  # noqa: E402
import kv_pages  # noqa: E402
import multi_turn  # noqa: E402
import compare_replies  # noqa: E402
import greedy_answers  # noqa: E402

SECRET = "k-" + secrets.token_hex(8)
os.environ[client.KEY_ENV] = SECRET
MODEL = compare_replies.MODEL
REPLIES = [None]
HERE = threading.local()        # per request thread: alive() tells a fake model whether the client is still there


class Server:
    """serve(method, path, headers, body) -> (status, content type, bytes | iterator of bytes)."""

    def __init__(self, serve):
        outer = serve

        class Handler(BaseHTTPRequestHandler):
            wbufsize = 1 << 16               # headers and body in one packet: no Nagle / delayed-ACK stall

            def log_message(self, *_):
                pass

            def finish(self):               # a client that left is not an error here
                try:
                    super().finish()
                except OSError:
                    pass

            def peer_alive(self):
                try:
                    readable, _, _ = select.select([self.connection], [], [], 0)
                    return not readable or self.connection.recv(1, socket.MSG_PEEK) != b""
                except OSError:
                    return False

            def handle_any(self):
                size = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(size) if size else b""
                HERE.alive = self.peer_alive
                status, kind, payload = outer(self.command, self.path, self.headers, body)
                self.send_response(status)
                if kind:
                    self.send_header("Content-Type", kind)
                if isinstance(payload, bytes):
                    self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if isinstance(payload, bytes):
                    self.wfile.write(payload)
                    return
                try:
                    for piece in payload:
                        self.wfile.write(piece)
                        self.wfile.flush()
                except OSError:
                    pass
                finally:
                    payload.close()

            do_GET = do_POST = handle_any

        class Quick(ThreadingHTTPServer):
            daemon_threads = True

            def server_bind(self):          # HTTPServer.server_bind asks DNS for the host name: seconds on Windows
                socketserver.TCPServer.server_bind(self)
                self.server_port = self.server_address[1]

            def handle_error(self, *_):
                pass

        self.http = Quick(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.http.shutdown()
        self.http.server_close()


def dies(*_):
    """A server that takes the connection and answers nothing: quick to fail, unlike a refused port on Windows."""
    raise ConnectionError("no answer")


def authorized(headers):
    return headers.get("Authorization") == "Bearer " + SECRET or headers.get("x-api-key") == SECRET


def canon(body):
    """Requests are matched by content, not by key order. Broken JSON stays as text."""
    try:
        return json.dumps(body if isinstance(body, dict) else json.loads(body), sort_keys=True, ensure_ascii=False)
    except ValueError:
        return body.decode() if isinstance(body, bytes) else body


# ---- editing recorded replies ----------------------------------------------------------------------------

def edit_json(fn):
    """Mutation: fn(obj) edits the parsed JSON body in place."""
    def apply(reply):
        obj = json.loads(reply["body"])
        fn(obj)
        return {**reply, "body": json.dumps(obj, ensure_ascii=False)}
    return apply


def parse_sse(text):
    out = []
    for event, data in client.sse_blocks(text):
        out.append([event, data if data == "[DONE]" else json.loads(data)])
    return out


def dump_sse(events):
    return "".join((f"event: {e}\n" if e else "") + "data: " + (d if isinstance(d, str) else json.dumps(d, ensure_ascii=False)) + "\n\n"
                   for e, d in events)


def edit_sse(fn):
    """Mutation: fn(list of [event, data]) returns the new list."""
    return lambda reply: {**reply, "body": dump_sse(fn(parse_sse(reply["body"])))}


def with_status(status):
    return lambda reply: {**reply, "status": status}


class Replay:
    """The recorded vLLM answers, served by request body. `mutate` maps a case name to a function(reply) -> reply."""

    def __init__(self, replies, mutate=None, exact=False):
        self.by_request = {}
        for r in replies:       # error_effort_medium and chat_effort_medium ask the same: the first one answers
            if "sent_as" not in r:
                self.by_request.setdefault((r["path"], canon(r["request"]) if r["request"] is not None else None), r)
        self.mutate, self.exact = mutate or {}, exact
        self.by_name = {r["name"]: r for r in replies}

    def __call__(self, method, path, headers, body):
        if path == "/health":
            return self.send("health", self.by_name["health"])
        if not authorized(headers):
            return self.send("error_key", self.by_name["error_key"])
        if body and client.media(headers.get("Content-Type")) != "application/json":
            return self.send("text_plain", self.by_name["text_plain"])
        ref = self.by_request.get((path, canon(body) if body else None))
        if ref is None:
            return 404, "application/json", b'{"error":{"message":"unknown request","type":"x","param":null,"code":404}}'
        if ref["name"] in compare_replies.EXPECT_400 and not self.exact:
            words = " and ".join(compare_replies.EXPECT_400[ref["name"]])
            err = {"error": {"message": f"{words} is not supported yet", "type": "BadRequestError", "param": words, "code": 400}}
            return self.send(ref["name"], {**ref, "status": 400, "content_type": "application/json", "body": json.dumps(err)})
        return self.send(ref["name"], ref)

    def send(self, name, ref):
        reply = copy.deepcopy(ref)
        if name in self.mutate:
            reply = self.mutate[name](reply)
        return reply["status"], reply["content_type"], reply["body"].encode()


def find_replies(override=None):
    path = Path(override or os.environ.get("RLLM_REPLIES") or "") if (override or os.environ.get("RLLM_REPLIES")) else compare_replies.find_replies()
    return path if path and path.is_file() else None


def load_replies():
    if REPLIES[0] is None:
        path = find_replies(ARGS["replies"])
        REPLIES[0] = compare_replies.load(path) if path else False
    return REPLIES[0]


ARGS = {"replies": None}


class SoMau(unittest.TestCase):
    def setUp(self):
        self.replies = load_replies()
        if not self.replies:
            self.skipTest("replies.json not found: pass --replies or set RLLM_REPLIES")

    def results(self, mutate=None, exact=False):
        with Server(Replay(self.replies, mutate, exact)) as s:
            return {r["name"]: r for r in compare_replies.run(s.url, self.replies)}

    def expect(self, mutate, fails, exact=False):
        """Exactly the named cases fail, and each failure text contains the given words."""
        got = self.results(mutate, exact)
        failed = {n for n, r in got.items() if r["state"] == "fail"}
        self.assertEqual(failed, set(fails), {n: got[n]["issues"].fail for n in failed ^ set(fails) if n in got})
        for name, words in fails.items():
            text = "\n".join(got[name]["issues"].fail)
            for word in words if isinstance(words, tuple) else (words,):
                self.assertIn(word, text, name)

    # -- the honest cases ------------------------------------------------------------------------------

    def test_replay_with_three_expected_400_passes_everything(self):
        got = self.results()
        self.assertEqual(len(got), len(self.replies))
        self.assertEqual({n: r["issues"].fail for n, r in got.items() if r["state"] != "pass"}, {})

    def test_verbatim_replay_fails_only_the_image(self):
        self.expect({}, {"image": "HTTP status 200, expected 400"}, exact=True)

    def test_logprobs_that_are_given_are_held_to_those_of_vllm(self):
        def without_bytes(reply):
            body = json.loads(reply["body"])
            for one in body["choices"][0]["logprobs"]["content"]:
                del one["bytes"]
            return {**reply, "body": json.dumps(body)}
        self.expect({"chat_logprobs": without_bytes}, {"image": "expected 400", "chat_logprobs": "bytes"}, exact=True)

    def test_a_server_that_reads_images_is_held_to_the_reply_of_vllm(self):
        """--images on: the recorded 200 passes, the 400 of a server without images does not, nor another count of the prompt."""
        def judged(mutate, exact):
            with Server(Replay(self.replies, mutate, exact)) as s:
                return next(r for r in compare_replies.run(s.url, self.replies, ("image",), images=True))
        got = judged({}, True)
        self.assertEqual((got["state"], got["issues"].fail), ("pass", []))
        self.assertIn("HTTP status 400, expected 200", "".join(judged({}, False)["issues"].fail))
        fewer = edit_json(lambda o: o["usage"].update(prompt_tokens=30, total_tokens=30 + o["usage"]["completion_tokens"]))
        self.assertIn("prompt tokens 30, vLLM counted 94", "".join(judged({"image": fewer}, True)["issues"].fail))
        # The other two stay refused, and off is the default.
        self.assertEqual(set(compare_replies.expected_400(True)), {"chat_logprobs", "completion_ids"})
        self.assertEqual(compare_replies.expected_400(), compare_replies.EXPECT_400)

    def test_expected_400_must_name_the_field(self):
        def vague(reply):
            err = {"error": {"message": "bad request", "type": "BadRequestError", "param": None, "code": 400}}
            return {**reply, "body": json.dumps(err)}
        self.expect({"chat_logprobs": vague, "image": vague}, {"chat_logprobs": "does not name the field", "image": "does not name the field"})

    def test_expected_400_with_the_wrong_code_fails(self):
        def wrong(reply):
            err = {"error": {"message": "logprobs", "type": "x", "param": "logprobs", "code": 500}}
            return {**reply, "body": json.dumps(err)}
        self.expect({"chat_logprobs": wrong}, {"chat_logprobs": "error.code"})

    def test_only_the_endless_case_is_asked_again_and_only_once(self):
        refs = [{**r, "name": name} for r in self.replies if r["name"] == "completion_stream"
                for name in ("completion_sum_too_long", "completion_stream")]
        answer = Replay(self.replies)
        for slow, states, asked in ((1, ["pass", "pass"], 3), (2, ["fail", "pass"], 3)):
            calls = []

            def serve(method, path, headers, body):
                if path == refs[0]["path"]:
                    calls.append(path)
                    if len(calls) <= slow:
                        time.sleep(1)
                return answer(method, path, headers, body)
            with Server(serve) as s, mock.patch.object(compare_replies, "ANSWER_WAIT", 0.4):
                got = compare_replies.run(s.url, refs)
            self.assertEqual(([r["state"] for r in got], len(calls)), (states, asked), got)
            self.assertIn("ASKED AGAIN", got[0]["note"])
            self.assertNotIn("ASKED AGAIN", got[1]["note"] or "")
        with Server(lambda *_: time.sleep(1)) as s, mock.patch.object(compare_replies, "ANSWER_WAIT", 0.3):
            self.assertEqual([(r["state"], r["note"]) for r in compare_replies.run(s.url, refs[1:])], [("fail", None)])

    # -- what witness_more.py recorded later ---------------------------------------------------------------------

    def later(self):
        if "chat_sum_too_long" not in {r["name"] for r in self.replies}:
            self.skipTest("replies-more.json is not beside replies.json")

    def test_the_later_cases_are_optional(self):
        self.later()
        self.assertEqual(len(self.replies), 27 + 19 + 1)
        with tempfile.TemporaryDirectory(prefix="rllm-b8-") as d:
            alone = Path(d) / "replies.json"
            alone.write_bytes(find_replies(ARGS["replies"]).read_bytes())
            self.assertEqual(len(compare_replies.load(alone)), 27)
            alone.with_name("load.json").write_text('{"text_plain": {"valid": false, "error": "OSError"}}', encoding="utf-8")
            self.assertEqual(len(compare_replies.load(alone)), 27)

    def test_a_server_that_refuses_the_sum_of_prompt_and_max_tokens_fails(self):
        self.later()
        names = ("chat_sum_too_long", "completion_sum_too_long", "messages_sum_too_long")
        self.expect({n: with_status(400) for n in names}, {n: "HTTP status 400, expected 200" for n in names})

    def test_faults_in_the_effort_levels_and_in_thinking(self):
        self.later()
        thought = {"type": "thinking", "thinking": "x", "signature": "s"}
        self.expect({"chat_effort_minimal": with_status(200), "messages_effort_max": with_status(200),
                     "chat_effort_xhigh": edit_json(lambda o: o["usage"].update(prompt_tokens=32, total_tokens=57)),
                     "messages_effort_low": edit_json(lambda o: o["content"].pop(0)),
                     "messages_no_thinking": edit_json(lambda o: o["content"].insert(0, thought)),
                     "messages_adaptive": edit_json(lambda o: o.update(stop_reason="max_tokens"))},
                    {"chat_effort_minimal": "HTTP status 200, expected 400", "messages_effort_max": "HTTP status 200, expected 400",
                     "chat_effort_xhigh": "prompt tokens 32, vLLM counted 33", "messages_effort_low": "message parts",
                     "messages_no_thinking": "message parts", "messages_adaptive": "finish 'max_tokens'"})

    def test_errors_of_messages_keep_the_anthropic_shape_and_type(self):
        self.later()
        openai = {"error": {"message": "model", "type": "NotFoundError", "param": "model", "code": 404}}
        self.expect({"messages_error_model": lambda r: {**r, "body": json.dumps(openai)},
                     "messages_effort_medium": edit_json(lambda o: o["error"].update(type="api_error"))},
                    {"messages_error_model": "missing field type", "messages_effort_medium": "error.type 'api_error'"})

    def test_a_body_that_is_not_json_is_sent_as_text_and_must_be_refused(self):
        self.later()
        self.expect({"text_plain": with_status(200)}, {"text_plain": "HTTP status 200, expected 400"})
        self.expect({"text_plain": edit_json(lambda o: o["error"].update(message="no"))}, {"text_plain": "does not name the field"})

    # -- negative controls: things a real server changes on every run ------------------------------------------

    def test_noise_does_not_fail(self):
        def chat(o):
            o["id"], o["created"] = "chatcmpl-other", 1
            o["choices"][0]["message"]["content"] = "một câu khác hẳn"
            o["choices"][0]["message"]["reasoning"] = "other thinking"
            o["usage"]["completion_tokens"] += 7
            o["usage"]["total_tokens"] += 7
            o["usage"]["completion_tokens_details"]["reasoning_tokens"] = 3

        def stop(o):
            o["choices"][0]["logprobs"] = None
            o["choices"][0]["message"]["content"] = "Thủ đô "

        def more_deltas(events):
            out = []
            for e, d in events:
                if d != "[DONE]":
                    d["id"], d["created"] = "chatcmpl-9", 5
                out.append([e, d])
                if d != "[DONE]" and d.get("choices") and "reasoning" in d["choices"][0].get("delta", {}):
                    out.append([e, copy.deepcopy(d)])
            return out

        def anthropic(events):
            out = []
            for e, d in events:
                out.append([e, d])
                delta = d.get("delta", {})
                if delta.get("type") == "thinking_delta":
                    out.append([e, copy.deepcopy(d)])
                if delta.get("type") == "signature_delta":
                    delta["signature"] = "0" * 32
                if d.get("type") == "message_start":
                    d["message"]["id"] = "msg_other"
            return out

        def message(o):
            o["id"] = "msg_x"
            o["content"][0]["signature"] = "zz"
            o["content"][1]["text"] = "Hà Nội."
            o["usage"]["output_tokens"] = 99
        self.expect({"chat_high": edit_json(chat), "chat_stop": edit_json(stop), "chat_stream": edit_sse(more_deltas),
                     "messages_stream": edit_sse(anthropic), "messages": edit_json(message)}, {})

    # -- faults in JSON replies -------------------------------------------------------------------------------

    def test_missing_field(self):
        self.expect({"chat_high": edit_json(lambda o: o.pop("usage")),
                     "chat_off": edit_json(lambda o: o["choices"][0].pop("finish_reason"))},
                    {"chat_high": "missing field usage", "chat_off": "missing field choices[].finish_reason"})

    def test_missing_nested_field_and_vllm_null_is_listed_apart(self):
        def drop(o):
            del o["choices"][0]["message"]["reasoning"]
            o["choices"][0]["message"].pop("refusal")
        got = self.results({"chat_high": edit_json(drop)})
        self.assertEqual(got["chat_high"]["state"], "fail")
        self.assertIn("missing field choices[].message.reasoning", got["chat_high"]["issues"].fail)
        self.assertEqual(got["chat_high"]["issues"].null, ["choices[].message.refusal"])

    def test_wrong_type_and_bool_is_not_int(self):
        def wrong(o):
            o["usage"]["prompt_tokens"] = "33"
            o["usage"]["total_tokens"] = True
            o["created"] = 1.5
        self.expect({"chat_off": edit_json(wrong)}, {"chat_off": ("usage.prompt_tokens: type", "usage.total_tokens: type", "created: type")})

    def test_vllm_null_that_is_text_here_fails(self):
        self.expect({"chat_off": edit_json(lambda o: o["choices"][0]["message"].update(reasoning="x"))},
                    {"chat_off": ("reasoning", "message parts")})

    def test_reasoning_content_is_forbidden(self):
        def rename(o):
            m = o["choices"][0]["message"]
            m["reasoning_content"] = m.pop("reasoning")
        self.expect({"chat_high": edit_json(rename)}, {"chat_high": ("reasoning_content", "missing field choices[].message.reasoning")})

    def test_wrong_finish_reason(self):
        self.expect({"chat_length": edit_json(lambda o: o["choices"][0].update(finish_reason="stop")),
                     "tool_call": edit_json(lambda o: o["choices"][0].update(finish_reason="stop")),
                     "messages_tool": edit_json(lambda o: o.update(stop_reason="end_turn"))},
                    {"chat_length": "finish 'stop'", "tool_call": "finish 'stop'", "messages_tool": "finish 'end_turn'"})

    def test_length_must_use_the_max_tokens(self):
        def short(o):
            o["usage"]["completion_tokens"] = 4
            o["usage"]["total_tokens"] -= 1
        self.expect({"chat_length": edit_json(short)}, {"chat_length": "max_tokens fixes it at 5"})

    def test_prompt_tokens_must_equal_vllm(self):
        def more(o):
            o["usage"]["prompt_tokens"] += 1
            o["usage"]["total_tokens"] += 1
        self.expect({"chat_off": edit_json(more), "count_tokens": edit_json(lambda o: o.update(input_tokens=33)),
                     "messages": edit_json(lambda o: o["usage"].update(input_tokens=31))},
                    {"chat_off": "prompt tokens 34", "count_tokens": "prompt tokens 33", "messages": "prompt tokens 31"})

    def test_total_tokens_must_add_up(self):
        self.expect({"chat_off": edit_json(lambda o: o["usage"].update(total_tokens=99))}, {"chat_off": "total_tokens 99"})

    def test_tool_arguments_must_be_json(self):
        def bad(o):
            o["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{ma_hang"
        self.expect({"tool_call": edit_json(bad)}, {"tool_call": "not a JSON object"})

    def test_tool_call_without_the_call_fails(self):
        def none(o):
            m = o["choices"][0]["message"]
            m.pop("tool_calls")
            m["content"] = "Kho còn 5 thùng"
            o["choices"][0]["finish_reason"] = "stop"
        self.expect({"tool_call": edit_json(none)}, {"tool_call": ("message parts", "finish 'stop'")})

    def test_tool_call_with_a_sentence_before_it_passes(self):
        def talk(o):
            o["choices"][0]["message"]["content"] = "Tôi sẽ tra kho."
        self.expect({"tool_call": edit_json(talk)}, {})

    def test_health_and_models(self):
        self.expect({"health": with_status(503), "models": edit_json(lambda o: o["data"][0].pop("max_model_len"))},
                    {"health": "HTTP status 503", "models": "missing field data[].max_model_len"})

    def test_wrong_media_type(self):
        self.expect({"chat_off": lambda r: {**r, "content_type": "text/plain"}}, {"chat_off": "media type text/plain"})

    # -- faults in errors -------------------------------------------------------------------------------------

    def test_error_status_and_shape(self):
        self.expect({"error_model": with_status(400),
                     "error_no_messages": edit_json(lambda o: (o.clear(), o.update(detail="x"))),
                     "error_json": lambda r: {**r, "status": 200}},
                    {"error_model": "HTTP status 400, expected 404", "error_no_messages": "needs a JSON body with an error",
                     "error_json": "HTTP status 200, expected 400"})

    def test_error_code_must_equal_the_status(self):
        self.expect({"error_model": edit_json(lambda o: o["error"].update(code=400))}, {"error_model": "error.code 400"})

    def test_error_must_name_the_field(self):
        def vague(o):
            o["error"]["message"] = "bad value"
            o["error"]["param"] = None
        self.expect({"error_effort_off": edit_json(vague), "error_messages": edit_json(vague)},
                    {"error_effort_off": "does not name the field", "error_messages": "does not name the field"})

    def test_error_in_anthropic_shape_fails_decision_4(self):
        def anthropic(o):
            o.clear()
            o.update(type="error", error={"type": "invalid_request_error", "message": "max_tokens"})
        self.expect({"error_messages": edit_json(anthropic)}, {"error_messages": ("missing field error.param", "missing field error.code")})

    def test_wrong_key_accepted_fails(self):
        self.expect({"error_key": lambda r: {**r, "status": 200, "body": "{}"}}, {"error_key": "HTTP status 200, expected 401"})

    def test_401_in_openai_error_object_passes(self):
        err = json.dumps({"error": {"message": "bad key", "type": "AuthenticationError", "param": None, "code": 401}})
        self.expect({"error_key": lambda r: {**r, "body": err}}, {})

    # -- faults in streams ------------------------------------------------------------------------------------

    def test_chat_stream_missing_usage_chunk(self):
        def cut(events):
            return [e for e in events if e[1] == "[DONE]" or e[1].get("choices")]
        self.expect({"chat_stream": edit_sse(cut), "tool_call_stream": edit_sse(cut), "completion_stream": edit_sse(cut)},
                    {"chat_stream": ("stream events differ", "missing field usage"),
                     "tool_call_stream": "stream events differ", "completion_stream": "stream events differ"})

    def test_chat_stream_order_swapped(self):
        def swap(events):
            events[0], events[1] = events[1], events[0]
            return events

        def late_finish(events):
            finish = next(e for e in events if e[1] != "[DONE]" and e[1]["choices"] and e[1]["choices"][0].get("finish_reason"))
            events.remove(finish)
            events.insert(2, finish)
            return events
        self.expect({"chat_stream": edit_sse(swap), "tool_call_stream": edit_sse(late_finish)},
                    {"chat_stream": "stream events differ", "tool_call_stream": "stream events differ"})

    def test_chat_stream_without_done_and_with_changing_id(self):
        def no_done(events):
            return events[:-1]

        def new_id(events):
            events[2][1]["id"] = "chatcmpl-other"
            return events
        self.expect({"chat_stream": edit_sse(no_done), "completion_stream": edit_sse(new_id)},
                    {"chat_stream": "does not end with [DONE]", "completion_stream": "id changes"})

    def test_chat_stream_finish_in_its_own_chunk_passes(self):
        def split(events):
            out = []
            for e, d in events:
                if d != "[DONE]" and d["choices"] and d["choices"][0].get("finish_reason") and d["choices"][0]["delta"].get("content"):
                    text = {**copy.deepcopy(d), "choices": [{**d["choices"][0], "finish_reason": None}]}
                    d["choices"][0]["delta"] = {}
                    out.append([e, text])
                out.append([e, d])
            return out
        self.expect({"chat_stream": edit_sse(split)}, {})

    def test_stream_without_the_role_chunk(self):
        def no_role(events):
            events[0][1]["choices"][0]["delta"].pop("role")
            return events
        self.expect({"chat_stream": edit_sse(no_role)}, {"chat_stream": "stream events differ"})

    def test_anthropic_stream_faults(self):
        def no_stop(events):
            return [e for e in events if e[1]["type"] != "message_stop"]

        def stop_early(events):
            i = next(i for i, e in enumerate(events) if e[1]["type"] == "content_block_stop")
            j = next(i for i, e in enumerate(events) if e[1]["type"] == "message_delta")
            events[i], events[j] = events[j], events[i]
            return events

        def no_signature(events):
            return [e for e in events if e[1].get("delta", {}).get("type") != "signature_delta"]

        def no_usage(events):
            next(e for e in events if e[1]["type"] == "message_delta")[1].pop("usage")
            return events

        def wrong_event_line(events):
            events[1][0] = "message_start"
            return events
        self.expect({"messages_stream": edit_sse(no_stop), "messages_tool_stream": edit_sse(no_signature)},
                    {"messages_stream": "message_stop", "messages_tool_stream": "stream events differ"})
        self.expect({"messages_stream": edit_sse(stop_early), "messages_tool_stream": edit_sse(no_usage)},
                    {"messages_stream": "stream events differ", "messages_tool_stream": "missing field message_delta.usage"})
        self.expect({"messages_stream": edit_sse(wrong_event_line)}, {"messages_stream": "event line"})

    def test_anthropic_stream_finish_and_message(self):
        def wrong(events):
            next(e for e in events if e[1]["type"] == "message_delta")[1]["delta"]["stop_reason"] = "max_tokens"
            return events
        self.expect({"messages_tool_stream": edit_sse(wrong), "messages": edit_json(lambda o: o["content"].pop(0))},
                    {"messages_tool_stream": "finish 'max_tokens'", "messages": "message parts"})

    # -- the key never reaches the screen -----------------------------------------------------------------------

    def test_key_is_scrubbed_from_the_report(self):
        leak = {"chat_length": edit_json(lambda o: o["choices"][0].update(finish_reason=SECRET)),
                "chat_stream": edit_sse(lambda ev: ev[:2] + [[None, {**ev[2][1], "id": SECRET}]] + ev[3:])}
        with Server(Replay(self.replies, leak)) as s, contextlib.redirect_stdout(io.StringIO()) as out:
            code = compare_replies.main(["--url", s.url, "--replies", str(find_replies(ARGS["replies"]))])
        self.assertEqual(code, 1)
        self.assertNotIn(SECRET, out.getvalue())
        self.assertIn("***", out.getvalue())

    def test_main_exit_code_and_missing_file(self):
        with Server(Replay(self.replies)) as s, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(compare_replies.main(["--url", s.url, "--replies", str(find_replies(ARGS["replies"]))]), 0)
        n = len(self.replies)
        self.assertIn(f"{n} cases: {n} pass, 0 fail", out.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(compare_replies.main(["--url", "http://127.0.0.1:9", "--replies", "does-not-exist.json"]), 2)
        self.assertIn("not found", out.getvalue())

    def test_dead_server_fails_every_case(self):
        with Server(dies) as s:
            results = compare_replies.run(s.url, self.replies, only=("health", "models"))
        self.assertEqual([r["state"] for r in results], ["fail", "fail"])
        self.assertIn("no reply", results[0]["issues"].fail[0])

    def test_without_a_key_the_key_case_is_skipped(self):
        saved = os.environ.pop(client.KEY_ENV)
        try:
            with Server(lambda *a: Replay(self.replies)("GET", a[1], {"Authorization": "Bearer " + SECRET}, a[3])) as s:
                got = {r["name"]: r for r in compare_replies.run(s.url, self.replies)}
        finally:
            os.environ[client.KEY_ENV] = saved
        self.assertEqual(got["error_key"]["state"], "skip")

    # -- review: faults that used to be reported as PASS ------------------------------------------------------

    def test_a_200_without_content_fails(self):
        only_done = edit_sse(lambda ev: [e for e in ev if e[1] == "[DONE]"])
        nothing = lambda r: {**r, "body": ""}
        self.expect({"chat_stream": only_done, "tool_call_stream": only_done, "completion_stream": only_done,
                     "messages_stream": nothing, "chat_off": nothing, "chat_high": edit_json(lambda o: o.clear())},
                    {"chat_stream": "nothing in the reply", "tool_call_stream": "nothing in the reply",
                     "completion_stream": "nothing in the reply", "messages_stream": "nothing in the reply",
                     "chat_off": "cannot read the reply", "chat_high": "missing field"})

    def test_chat_stop_must_report_the_stop_string_and_cut_before_it(self):
        self.expect({"chat_stop": edit_json(lambda o: o["choices"][0].update(stop_reason=None))}, {"chat_stop": "stop_reason None"})
        self.expect({"chat_stop": edit_json(lambda o: o["choices"][0].update(stop_reason=12))}, {"chat_stop": "stop_reason 12"})
        self.expect({"chat_stop": edit_json(lambda o: o["choices"][0]["message"].update(content="Hà Nội"))},
                    {"chat_stop": "contains the stop string"})

    def test_a_key_that_is_in_every_vllm_chunk_must_be_in_every_chunk_here(self):
        def chunk_without(key):
            def apply(events):
                real = [e for e in events if e[1] != "[DONE]" and e[1].get("choices")]
                del real[2][1][key]
                return events
            return apply

        def no_index(events):
            real = [e for e in events if e[1] != "[DONE]" and e[1].get("choices")]
            del real[1][1]["choices"][0]["index"]
            return events

        def thinking_without_text(events):
            hit = [e for e in events if e[1].get("delta", {}).get("type") == "thinking_delta"]
            del hit[-1][1]["delta"]["thinking"]
            return events
        self.expect({"chat_stream": edit_sse(chunk_without("model")), "tool_call_stream": edit_sse(no_index),
                     "messages_stream": edit_sse(thinking_without_text)},
                    {"chat_stream": "not in every chunk here, but vLLM always sends: model",
                     "tool_call_stream": "choices[].index", "messages_stream": "delta.thinking"})

    def test_a_chunk_of_a_kind_vllm_never_sent_owes_the_common_keys(self):
        def split(drop):
            def apply(events):
                out = []
                for e, d in events:
                    if d != "[DONE]" and d.get("choices") and d["choices"][0].get("finish_reason") and d["choices"][0]["delta"].get("content"):
                        text = {**copy.deepcopy(d), "choices": [{**d["choices"][0], "finish_reason": None}]}
                        d["choices"][0]["delta"] = {}
                        if drop:
                            del d[drop]
                        out.append([e, text])
                    out.append([e, d])
                return out
            return apply
        # only a stream whose last text and finish travel together can be split; chat_stream is recorded that way
        self.expect({"chat_stream": edit_sse(split(None))}, {})
        self.expect({"chat_stream": edit_sse(split("model"))},
                    {"chat_stream": ("chunk:finish (a kind vLLM never sent): not in every chunk here, but vLLM always sends: model",)})

    def test_fields_that_only_vllm_has_are_listed_not_failed(self):
        got = self.results({
            "chat_off": edit_json(lambda o: (o.pop("system_fingerprint"), o["usage"]["prompt_tokens_details"].pop("created_cache_tokens"))),
            "models": edit_json(lambda o: o["data"][0].pop("root")),
            "count_tokens": edit_json(lambda o: o.pop("context_management"))})
        self.assertEqual({n: r["state"] for n, r in got.items() if r["state"] != "pass"}, {})
        self.assertEqual(sorted(got["chat_off"]["issues"].listed), ["system_fingerprint", "usage.prompt_tokens_details.created_cache_tokens"])
        self.assertEqual(got["models"]["issues"].listed, ["data[].root"])
        self.assertEqual(got["count_tokens"]["issues"].listed, ["context_management"])

    def test_fields_that_vllm_always_sends_stay_required(self):
        def no_signature(events):
            return [e for e in events if e[1].get("delta", {}).get("type") != "signature_delta"]
        self.expect({"chat_off": edit_json(lambda o: o["usage"]["prompt_tokens_details"].pop("cached_tokens")),
                     "models": edit_json(lambda o: o["data"][0].pop("owned_by")),
                     "chat_high": edit_json(lambda o: o.pop("created")),
                     "messages_tool_stream": edit_sse(no_signature)},
                    {"chat_off": "missing field usage.prompt_tokens_details.cached_tokens", "models": "missing field data[].owned_by",
                     "chat_high": "missing field created", "messages_tool_stream": "stream events differ"})

    def test_several_tool_calls_read_like_one(self):
        def two_calls(o):
            calls = o["choices"][0]["message"]["tool_calls"]
            calls.append({**copy.deepcopy(calls[0]), "id": "call_x"})

        def two_blocks(o):
            o["content"].append({**copy.deepcopy(next(b for b in o["content"] if b["type"] == "tool_use")), "id": "toolu_x"})

        def two_streamed_calls(events):
            calls = [e for e in events if e[1] != "[DONE]" and e[1].get("choices") and e[1]["choices"][0]["delta"].get("tool_calls")]
            extra = copy.deepcopy(calls)
            for e in extra:
                for call in e[1]["choices"][0]["delta"]["tool_calls"]:
                    call["index"] = 1
                    if call.get("id"):
                        call["id"] = "call_x"
            at = events.index(calls[-1]) + 1
            return events[:at] + extra + events[at:]

        def two_streamed_blocks(events):
            first = next(i for i, e in enumerate(events) if e[1].get("content_block", {}).get("type") == "tool_use")
            last = next(i for i, e in enumerate(events) if i > first and e[1]["type"] == "content_block_stop")
            extra = copy.deepcopy(events[first:last + 1])
            for e in extra:
                e[1]["index"] += 1
            for e in events[last + 1:]:
                if "index" in e[1]:
                    e[1]["index"] += 1
            return events[:last + 1] + extra + events[last + 1:]
        self.expect({"tool_call": edit_json(two_calls), "messages_tool": edit_json(two_blocks),
                     "tool_call_stream": edit_sse(two_streamed_calls), "messages_tool_stream": edit_sse(two_streamed_blocks)}, {})

    def test_completion_stream_stop_and_length_agree_with_the_token_count(self):
        def end(finish, tokens):
            def apply(events):
                for _, d in events:
                    if d != "[DONE]" and d.get("choices"):
                        d["choices"][0]["finish_reason"] = finish if d["choices"][0].get("finish_reason") else None
                    if d != "[DONE]" and d.get("usage"):
                        d["usage"].update(completion_tokens=tokens, total_tokens=5 + tokens)
                return events
            return edit_sse(apply)
        self.expect({"completion_stream": end("stop", 4)}, {"completion_stream": "finish 'stop' but 4 tokens"})
        self.expect({"completion_stream": end("stop", 3)}, {})
        self.expect({"completion_stream": end("length", 3)}, {"completion_stream": "max_tokens fixes it at 4"})

    def test_the_anthropic_prompt_is_new_plus_read_plus_written(self):
        self.assertEqual(compare_replies.prompt_of({"input_tokens": 10, "cache_read_input_tokens": 5, "cache_creation_input_tokens": 3}), 18)

        def split(o):
            o["usage"].update(input_tokens=o["usage"]["input_tokens"] - 5, cache_creation_input_tokens=5)
        self.expect({"messages": edit_json(split)}, {})

    def test_a_stream_that_repeats_its_text_fails_the_recount(self):
        def doubled(events):
            out = []
            for e, d in events:
                words = d != "[DONE]" and ((d.get("choices") or [{}])[0].get("delta") or d.get("delta") or {})
                if words and any(k in words for k in ("reasoning", "content", "thinking", "text")) and words.get("content", "x"):
                    again = copy.deepcopy(d)
                    for ch in again.get("choices") or []:
                        ch["finish_reason"] = None       # only the words are repeated, not the end
                    out.append([e, again])      # the copy first: the original keeps the end of the stream
                out.append([e, d])
            return out

        def tokenizer(replay, per_char):         # a /tokenize that agrees with the recording: tokens = characters * rate
            def serve(method, path, headers, body):
                if path == "/tokenize":
                    n = round(len(json.loads(body)["prompt"]) * per_char)
                    return 200, "application/json", json.dumps({"count": n, "tokens": [1] * n}).encode()
                return replay(method, path, headers, body)
            return serve

        for name in ("chat_stream", "messages_stream"):
            ref = next(r for r in self.replies if r["name"] == name)
            seen = compare_replies.view(name, ref["path"], ref["status"], ref["content_type"], ref["body"])
            rate = seen["usage"]["completion"] / len(seen["written"])
            outcomes = {}
            for label, mutate in (("honest", None), ("doubled", {name: edit_sse(doubled)}), ("no tokenize", "none")):
                replay = Replay(self.replies, None if mutate == "none" else mutate)
                with Server(replay if mutate == "none" else tokenizer(replay, rate)) as s:
                    outcomes[label] = {r["name"]: r for r in compare_replies.run(s.url, self.replies, only=(name,))}[name]
            self.assertEqual(outcomes["honest"]["state"], "pass", outcomes["honest"]["issues"].fail)
            self.assertIn("tokens counted again", outcomes["honest"]["note"])
            self.assertEqual(outcomes["doubled"]["state"], "fail", name)
            self.assertEqual(len(outcomes["doubled"]["issues"].fail), 1, outcomes["doubled"]["issues"].fail)
            self.assertIn("does not match completion_tokens", outcomes["doubled"]["issues"].fail[0])
            self.assertEqual(outcomes["no tokenize"]["state"], "pass")
            self.assertIn("token recount NOT done (no /tokenize (HTTP 404))", outcomes["no tokenize"]["note"])

    def test_only_with_a_wrong_name_is_an_error(self):
        with Server(Replay(self.replies)) as s, contextlib.redirect_stdout(io.StringIO()) as out:
            code = compare_replies.main(["--url", s.url, "--replies", str(find_replies(ARGS["replies"])), "--only", "chat_hgih"])
        self.assertEqual(code, 2)
        self.assertIn("no such case: chat_hgih", out.getvalue())

    def test_a_skipped_case_fails_the_run_unless_no_key(self):
        saved = os.environ.pop(client.KEY_ENV)
        args = ["--replies", str(find_replies(ARGS["replies"])), "--only", "error_key"]
        try:
            with Server(lambda *a: Replay(self.replies)("GET", a[1], {"Authorization": "Bearer " + SECRET}, a[3])) as s, \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(compare_replies.main(["--url", s.url, *args]), 1)
                self.assertIn("skipped", out.getvalue())
                self.assertEqual(compare_replies.main(["--url", s.url, *args, "--no-key"]), 0)
        finally:
            os.environ[client.KEY_ENV] = saved


# ---- a scripted model for functional_check.py and measure_sessions.py -----------------------------------------------------------

def tok(text):
    return [zlib.crc32(w.encode()) % 150000 for w in re.findall(r"\w+|[^\w\s]", text)]


def flat(content):
    """The text of an OpenAI or Anthropic message content."""
    if isinstance(content, str) or content is None:
        return content or ""
    parts = []
    for b in content:
        kind = b.get("type")
        parts.append(b.get("text", "") if kind == "text" else b.get("name", "") + json.dumps(b.get("input", "")) if kind == "tool_use"
                     else flat(b.get("content")) if kind == "tool_result" else b.get("thinking", "") if kind == "thinking" else "")
    return " ".join(parts)


def thinking_on(req):
    kw = req.get("chat_template_kwargs") or {}
    return not (req.get("reasoning_effort") == "none" or kw.get("enable_thinking") is False or kw.get("reasoning_effort") == "off")


BILLING = "x-anthropic-billing-header:"
FRANCE = [760, 6511, 314, 9338, 369]


def prompt_ids(req, thinking, count_billing=False, skip=()):
    """One counter for /tokenize, chat, messages, count_tokens: the template is the same for all.
    The billing block of Claude Code is dropped before the model sees it (count_billing: a fault)."""
    system = req.get("system")
    texts = [system] if isinstance(system, str) else [flat([b]) for b in system or []]
    texts = [t for t in texts if count_billing or not t.startswith(BILLING)]
    if "system" in skip:
        texts = []
    if "tools" in skip:
        req = {k: v for k, v in req.items() if k != "tools"}
    for m in req.get("messages") or []:
        texts.append(flat(m.get("content")))
        texts += [c["function"]["name"] + c["function"]["arguments"] for c in m.get("tool_calls") or []]
    if req.get("tools"):
        texts.append(json.dumps(req["tools"]))
    return tok(" ".join(texts)) + [1] * (3 * len(req.get("messages") or []) + 2) + ([] if thinking else [2])


def piece_json(piece):
    return b"data: " + (piece if isinstance(piece, bytes) else json.dumps(piece, ensure_ascii=False).encode()) + b"\n\n"


def sse_piece(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


class Prompt(int):
    """The prompt token count, with the part that came from a cache and the part written to it."""
    cached = creation = 0


class Smart:
    """A scripted model behind the real routes. `faults` make it wrong in one way at a time."""

    def __init__(self, faults=()):
        self.faults, self.running, self.lock = set(faults), 0, threading.Lock()
        self.kv, self.cancelled_in_prefill, self.prefilled, self.rejected_history = 0.0, 0, 0, 0
        self.requests, self.heads, self.turn, self.deaths = [], set(), threading.Lock(), 2

    def bump(self, d):
        with self.lock:
            self.running += d
            if "kv_leak" not in self.faults or d > 0:
                self.kv += 0.3 * d              # the KV pages of one request; a leak never gives them back

    def reply(self, status, obj):
        return status, "application/json", json.dumps(obj, ensure_ascii=False).encode()

    def anthropic_error(self, status, kind, text):
        if "msg_error_openai" in self.faults:
            return self.reply(status, {"error": {"message": text, "type": kind, "param": None, "code": status}})
        return self.reply(status, {"type": "error", "error": {"type": kind, "message": text}})

    def __call__(self, method, path, headers, body):
        route, f = path.split("?")[0], self.faults
        if route == "/health":
            return (503 if "health_503" in f else 200), None, b""
        if route == "/metrics":
            if "metrics_dies" in f:
                raise ConnectionError("the connection drops")
            lines = ['# HELP vllm:num_requests_waiting x', 'vllm:num_requests_waiting{model_name="m"} 0',
                     'vllm:num_preemptions_total{model_name="m"} 0']
            if "metrics_no_running" not in f:
                lines.append('vllm:num_requests_running{model_name="m"} %d' % (0 if "gauge_flat" in f else self.running))
            if "no_kv" not in f:
                lines.append('vllm:kv_cache_usage_perc{model_name="m"} %.3f' % (0.02 + (0 if "kv_flat" in f else self.kv)))
            return 200, "text/plain; version=0.0.4", "\n".join(lines).encode()
        bearer = headers.get("Authorization") == "Bearer " + SECRET
        if "no_auth" not in f and not (bearer or headers.get("x-api-key") == SECRET):
            return 401, "application/json", b'{"error":"Unauthorized"}'
        if "echo_key" in f:
            return 500, "text/plain", ("boom " + SECRET).encode()
        if "echo_key_edge" in f:        # the key straddles the 200th character
            return 500, "text/plain", ("x" * 195 + SECRET).encode()
        req = json.loads(body) if body else {}
        with self.lock:
            self.requests.append((route, req))
        if route == "/v1/models":
            return self.reply(200, {"object": "list", "data": [{"id": "other" if "models_wrong_id" in f else MODEL, "object": "model",
                                                                "max_model_len": 131072 if "models_wrong_len" in f else 262144}]})
        if route == "/tokenize":
            if "no_tokenize" in f:
                return self.reply(404, {"error": {"message": "no route", "type": "NotFound", "param": None, "code": 404}})
            if "flaky_tokenize" in f:
                with self.lock:
                    self.deaths -= 1
                    dies = self.deaths >= 0
                if dies:
                    raise ConnectionError("the connection drops")
            if req.get("prompt") == "The capital of France is":
                return self.reply(200, {"count": 5, "max_model_len": 262144, "tokens": FRANCE[::-1] if "tokenize_wrong_ids" in f else FRANCE})
            ids = prompt_ids(req, thinking_on(req)) if "messages" in req else tok(req["prompt"])
            if "messages" in req:
                ids = ids[:-1] if "tokenize_mismatch" in f else ids + [1, 1, 1] if "tok_plus" in f else ids
            return self.reply(200, {"count": len(ids), "max_model_len": 262144, "tokens": ids})
        if route == "/v1/messages/count_tokens":
            skip = [x for x in ("system", "tools") if f"count_ignores_{x}" in f]
            return self.reply(200, {"input_tokens": len(prompt_ids(req, True, "count_billing" in f, skip)) + ("count_mismatch" in f)})
        if route == "/v1/messages":
            if req.get("model") != MODEL:
                return self.anthropic_error(404 if "msg_error_status" not in f else 400, "not_found_error", f"The model `{req.get('model')}` does not exist.")
            if "max_tokens" not in req:         # a validation error: vLLM answers it in the OpenAI shape (recorded error_messages)
                return self.reply(400, {"error": {"message": "1 validation error: body.max_tokens Field required", "type": "Bad Request",
                                                  "param": "body.max_tokens", "code": 400}})
            if not self.history_ok(req):
                self.rejected_history += 1
                return self.anthropic_error(400, "invalid_request_error", "messages: the assistant turn before a tool_result needs the thinking and tool_use blocks it made")
        if route == "/v1/completions":
            ids = req["prompt"] if isinstance(req["prompt"], list) else tok(req["prompt"])
            n = min(req.get("max_tokens", 4), 4)
            return self.reply(200, {"id": "cmpl-1", "object": "text_completion", "model": MODEL, "created": 1,
                                    "choices": [{"index": 0, "text": " Paris. The capital"[:n * 5], "finish_reason": "length"}],
                                    "usage": {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}})
        if route in ("/v1/chat/completions", "/v1/messages"):
            return self.generate(route == "/v1/messages", req)
        return self.reply(404, {"error": {"message": "no route", "type": "NotFound", "param": None, "code": 404}})

    @staticmethod
    def history_ok(req):
        """A tool_result must follow an assistant turn that holds the tool_use it answers (same id) and, since the
        model thought before calling, the thinking block: what Claude Code sends back."""
        msgs = req.get("messages") or []
        for i, m in enumerate(msgs):
            blocks = m["content"] if isinstance(m.get("content"), list) else []
            ids = [b.get("tool_use_id") for b in blocks if b.get("type") == "tool_result"]
            if not ids:
                continue
            before = msgs[i - 1]["content"] if i and isinstance(msgs[i - 1].get("content"), list) else []
            if msgs[i - 1]["role"] != "assistant" if i else True:
                return False
            if not any(b.get("type") == "thinking" for b in before):
                return False
            if not set(ids) <= {b.get("id") for b in before if b.get("type") == "tool_use"}:
                return False
        return True

    def plan(self, req, anth, thinking):
        f, msgs = self.faults, req["messages"]
        everything = " ".join(flat(m.get("content")) for m in msgs)
        result = None
        if anth and isinstance(msgs[-1]["content"], list):
            result = " ".join(flat(b["content"]) for b in msgs[-1]["content"] if b.get("type") == "tool_result") or None
        elif not anth and msgs[-1]["role"] == "tool":
            result = msgs[-1]["content"]
        reasoning = ["Người dùng ", "đang ", "hỏi. "] if thinking and "no_reasoning" not in f else []
        if reasoning and "fffd_reasoning" in f:
            reasoning[1] = "đ\ufffd ng "
        if reasoning and "long_reasoning" in f:
            reasoning[1] = "đang suy nghĩ rất lâu về chuyện này vì câu hỏi có nhiều cách hiểu khác nhau và không dễ trả lời. "
        calls, content = [], []
        tools = req.get("tools") or []
        code = re.search(r"MẬT MÃ KÉT SẮT LÀ (\d+-XANH)", everything)
        if tools and result is None:
            if anth:
                names = [t["name"] for t in tools]
                name = "Read" if "Read" in names else names[0]
                calls = [("toolu_1", name, json.dumps({"file_path": "/work/hello.txt"} if name == "Read" else {"command": "cat /work/hello.txt"}))]
                if "dup_call" in f:
                    calls.append(("toolu_2",) + calls[0][1:])
            else:
                args = json.dumps({"ma_hang": "ABC-201" if "wrong_code" in f else "ABC-200", "kho": "HN"})
                calls = [("call_1", tools[0]["function"]["name"], "{ma_hang: " if "bad_args" in f else args)]
                if "dup_call" in f:
                    calls.append(("call_2",) + calls[0][1:])
        elif result is not None:
            content = ["Không ", "rõ."] if "ignores_result" in f else ["Theo ", "kết ", "quả: ", result]
        elif code:
            answer = "9999-XANH" if "wrong_code_s1" in f and code.group(1).startswith("4717") else code.group(1)
            content = ["Mật mã két sắt là ", answer, ". "] + ["Bảo quản ", "nơi ", "khô ráo. "] * 30
        elif "thủ đô" in everything.lower():
            content = ["Sài Gòn"] if "no_hanoi" in f else ["Hà ", "Nội\ufffd"] if "fffd_short" in f else ["Hà ", "Nội"]
        elif "Viết một bài" in everything:
            content = ["Sơn ", "chống ", "thấm "] * 500
        elif "Giải thích" in everything:
            text = "Sơn chống thấm cần nơi khô ráo vì độ ẩm làm sơn vón cục và mất khả năng chống nước. "
            content = [text] * 5
            if "ascii" in f:
                content = ["Son chong tham can noi kho rao. "] * 5
            if "fffd" in f:
                content = [text, "Độ \ufffd m cao. "] + [text] * 3
            if "special_token" in f:
                content = [text] * 4 + ["<|im_end|>"]
        else:
            content = ["Xin ", "chào."]
        return reasoning, content, calls

    def generate(self, anth, req):
        f = self.faults
        if "http_500_s1" in f and "4717" in json.dumps(req, ensure_ascii=False):     # the session whose code is 4717-XANH
            return self.reply(500, {"error": {"message": "engine failed", "type": "InternalError", "param": None, "code": 500}})
        thinking = True if anth else thinking_on(req)
        reasoning, content, calls = self.plan(req, anth, thinking)
        n_prompt = Prompt(len(prompt_ids(req, thinking, "count_billing" in f, self.skips())))
        head = flat(req["messages"][0].get("content"))[:100]
        with self.lock:
            if "prefix_cache" in f and head in self.heads:         # a prompt that opens like an earlier one comes from the cache
                n_prompt.cached = max(0, n_prompt - 10)
            self.heads.add(head)
        if "cache_creation" in f:
            n_prompt.creation = 10
        pieces = [("reasoning", p) for p in reasoning] + [("content", p) for p in content]
        finish = "tool_calls" if calls and not anth else "tool_use" if calls else "end_turn" if anth else "stop"
        cap = req.get("max_tokens")
        if isinstance(cap, int) and len(pieces) + 3 * len(calls) > cap:
            pieces, calls, finish = pieces[:cap], [], "max_tokens" if anth else "length"
        if "tool_finish_stop" in f and calls:
            finish = "stop"
        used = max(len(pieces), len(tok("".join(p for _, p in pieces)))) + 3 * len(calls)     # what /tokenize says of the text
        if isinstance(cap, int):
            used = min(used, cap)           # a server never charges for more than max_tokens
        if "tokens_one" in f:
            used = 1
        slow = 0.004 if len(pieces) > 400 else 0.003 if len(pieces) > 40 else 0.0005
        if "staggered" in f:
            slow = 0.01
        if not req.get("stream"):
            return self.reply(200, self.whole(anth, pieces, calls, finish, n_prompt, used))
        return 200, "text/event-stream", self.stream(anth, req, pieces, calls, finish, n_prompt, used, slow)

    def on_the_wire(self, pieces):
        """What the stream carries. A fault sends the second piece of the answer (or of the reasoning) twice, or leaves
        it out, while the usage stays that of the true text."""
        f, seen, out = self.faults, {}, []
        for kind, p in pieces:
            seen[kind] = seen.get(kind, 0) + 1
            second = seen[kind] == 2
            if second and kind == "content" and "lose_piece" in f:
                continue
            out.append((kind, p))
            if second and ((kind == "content" and "dup_piece" in f) or (kind == "reasoning" and "dup_thought" in f)):
                out.append((kind, p))
        return out

    def skips(self):
        return [x for x in ("system", "tools") if f"count_ignores_{x}" in self.faults]

    @staticmethod
    def anthropic_usage(n_prompt, used):
        """The prompt is split the way a cache would: new, read, written. Their sum is the prompt."""
        creation, read = n_prompt.creation, n_prompt.cached
        return {"input_tokens": n_prompt - creation - read, "output_tokens": used, "cache_creation_input_tokens": creation,
                "cache_read_input_tokens": read}

    def openai_usage(self, n_prompt, used, think):
        if "usage_types" in self.faults:
            return {"prompt_tokens": "many", "completion_tokens": [used], "total_tokens": None, "prompt_tokens_details": "none"}
        return {"prompt_tokens": n_prompt, "completion_tokens": used, "total_tokens": n_prompt + used,
                "prompt_tokens_details": {"cached_tokens": n_prompt.cached},
                "completion_tokens_details": {"reasoning_tokens": think}}

    def whole(self, anth, pieces, calls, finish, n_prompt, used):
        text = lambda kind: "".join(p for k, p in pieces if k == kind)
        think = sum(k == "reasoning" for k, _ in pieces)
        if anth:
            blocks = ([{"type": "thinking", "thinking": text("reasoning"), "signature": "sig"}] if think else [])
            blocks += [{"type": "text", "text": text("content")}] if text("content") else []
            blocks += [{"type": "tool_use", "id": i, "name": n, "input": json.loads(a)} for i, n, a in calls]
            return {"id": "msg_1", "type": "message", "role": "assistant", "model": MODEL, "content": blocks, "stop_reason": finish,
                    "stop_sequence": None, "usage": self.anthropic_usage(n_prompt, used)}
        message = {"role": "assistant", "content": text("content") or None, "refusal": None, "reasoning": text("reasoning") or None}
        if calls:
            message["tool_calls"] = [{"id": i, "type": "function", "function": {"name": n, "arguments": a}} for i, n, a in calls]
        return {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": MODEL,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": self.openai_usage(n_prompt, used, think)}

    def stream(self, anth, req, pieces, calls, finish, n_prompt, used, slow):
        f = self.faults
        if "serialize" in f:            # one request at a time: the sessions never generate together
            self.turn.acquire()
        if "early_event" in f:          # an event leaves before the prompt is read: the prefill is already over for the client
            yield piece_json({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
                              "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        self.bump(1)
        staggered = False
        try:
            # Reading the prompt. A long one takes a second: the server notices a client that left and stops (vLLM
            # aborts the request), unless the fault says it does not.
            wait = 1.0 if n_prompt > 10000 else min(0.2, n_prompt * 2e-6)
            end = time.perf_counter() + wait
            while time.perf_counter() < end:
                if "no_cancel_in_prefill" not in f and not HERE.alive():
                    self.cancelled_in_prefill += 1
                    return
                time.sleep(0.01)
            self.prefilled += 1
            if "staggered" in f:        # counted as running all the time, but each one generates alone
                self.turn.acquire()
                staggered = True
            yield from (self.anthropic_events if anth else self.openai_chunks)(req, pieces, calls, finish, n_prompt, used, slow)
        finally:
            if "stuck" not in f:
                self.bump(-1)
            if "serialize" in f or staggered:
                self.turn.release()

    def openai_chunks(self, req, pieces, calls, finish, n_prompt, used, slow):
        f = self.faults
        chunk = lambda delta, fin=None: {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
                                         "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
        yield piece_json(chunk({"role": "assistant", "content": ""}))
        if "one_chunk" in f:            # nothing is streamed: the whole answer in one piece
            yield piece_json(chunk({"content": "".join(p for k, p in pieces if k == "content")}))
            pieces = []
        for n, (kind, p) in enumerate(self.on_the_wire(pieces)):
            if "error_midstream" in f and n == 1:
                yield piece_json({"error": {"message": "engine died: out of memory", "type": "InternalServerError", "param": None, "code": 500}})
                yield b"data: [DONE]\n\n"
                return
            yield piece_json(chunk({kind: p}))
            time.sleep(slow)
        for n, (i, name, args) in enumerate(calls):
            yield piece_json(chunk({"tool_calls": [{"id": i, "type": "function", "index": n, "function": {"name": name}}]}))
            for a in (args[:4], args[4:9], args[9:]):
                yield piece_json(chunk({"tool_calls": [{"index": n, "function": {"arguments": a}}]}))
        yield piece_json(chunk({}, finish))
        if (req.get("stream_options") or {}).get("include_usage") and "no_usage_chunk" not in f and "no_usage" not in f:
            think = sum(k == "reasoning" for k, _ in pieces)
            yield piece_json({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": MODEL, "choices": [],
                              "usage": self.openai_usage(n_prompt, used, think)})
        yield b"data: [DONE]\n\n"

    def anthropic_events(self, req, pieces, calls, finish, n_prompt, used, slow):
        f = self.faults
        yield sse_piece("message_start", {"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "content": [], "model": MODEL, "stop_reason": None,
            "usage": self.anthropic_usage(n_prompt, 0)}})
        index = 0
        for kind, delta_type, key in (("reasoning", "thinking_delta", "thinking"), ("content", "text_delta", "text")):
            mine = [p for k, p in self.on_the_wire(pieces) if k == kind]
            if not mine:
                continue
            start = {"type": "thinking", "thinking": ""} if kind == "reasoning" else {"type": "text", "text": ""}
            yield sse_piece("content_block_start", {"type": "content_block_start", "index": index, "content_block": start})
            for n, p in enumerate(mine):
                if "error_midstream" in f and n == 2:
                    yield sse_piece("error", {"type": "error", "error": {"type": "api_error", "message": "engine died: out of memory"}})
                    return
                yield sse_piece("content_block_delta", {"type": "content_block_delta", "index": index, "delta": {"type": delta_type, key: p}})
                time.sleep(slow)
            if kind == "reasoning" and "no_signature" not in f:
                yield sse_piece("content_block_delta", {"type": "content_block_delta", "index": index,
                                                        "delta": {"type": "signature_delta", "signature": "sig"}})
            yield sse_piece("content_block_stop", {"type": "content_block_stop", "index": index})
            index += 1
        for i, name, args in calls:
            yield sse_piece("content_block_start", {"type": "content_block_start", "index": index,
                                                    "content_block": {"type": "tool_use", "id": i, "name": name, "input": {}}})
            for a in (args[:4], args[4:9], args[9:]):
                yield sse_piece("content_block_delta", {"type": "content_block_delta", "index": index,
                                                        "delta": {"type": "input_json_delta", "partial_json": a}})
            yield sse_piece("content_block_stop", {"type": "content_block_stop", "index": index})
            index += 1
        yield sse_piece("message_delta", {"type": "message_delta", "delta": {"stop_reason": finish, "stop_sequence": None},
                                          "usage": {"input_tokens": n_prompt - n_prompt.creation - n_prompt.cached, "output_tokens": used}})
        if "no_message_stop" not in f:
            yield sse_piece("message_stop", {"type": "message_stop"})

LONG_TOKENS = 36 * 800      # a prompt that the fake reads for a second (the real one: 88000)


class Cham(unittest.TestCase):
    def checks(self, faults=(), only=(), wait=1.0, token=SECRET, with_smart=False, **ctx):
        smart = Smart(faults)
        with Server(smart) as s:
            ctx = functional_check.Ctx(s.url, MODEL, token, wait, **{"long_tokens": LONG_TOKENS, **ctx})
            got = {n: (state, detail) for n, state, detail, _ in functional_check.run_checks(ctx, only)}
        return (got, smart) if with_smart else got

    def expect(self, faults, fails, only=None, wait=1.0, **ctx):
        """Exactly the named checks fail (the rest pass), each with the given words in its message."""
        got = self.checks(faults, only or (), wait, **ctx)
        failed = {n for n, (state, _) in got.items() if state == "FAIL"}
        self.assertEqual(failed, set(fails), {n: got[n] for n in failed ^ set(fails) if n in got})
        for name, words in fails.items():
            for word in (words,) if isinstance(words, str) else words:
                self.assertIn(word, got[name][1], name)
        return got

    def test_honest_server_passes_everything(self):
        got = self.checks()
        self.assertEqual({n: v for n, v in got.items() if v[0] != "PASS"}, {})
        self.assertEqual(len(got), len(functional_check.CHECKS))

    def test_vietnamese_answer(self):
        self.expect({"no_reasoning"}, {"vi_chat": "reasoning is empty"}, only=("vi_chat", "vi_chat_off"))
        self.expect({"ascii"}, {"vi_chat": "no Vietnamese letters"}, only=("vi_chat", "vi_chat_off"))

    def test_tool_call(self):
        both = ("tool_chat", "tool_chat_stream")
        self.expect({"wrong_code"}, {n: "ABC-200" for n in both}, only=both)
        self.expect({"bad_args"}, {n: "do not parse as JSON" for n in both}, only=both)
        self.expect({"tool_finish_stop"}, {n: "finish_reason 'stop'" for n in both}, only=both)
        self.expect({"no_usage_chunk"}, {"tool_chat_stream": "include_usage"}, only=both)

    def test_messages(self):
        names = ("messages_hanoi", "messages_hanoi_stream", "messages_x_api_key")
        self.expect({"no_hanoi"}, {n: "Hà Nội" for n in names} | {"vi_chat_off": "Hà Nội"}, only=names + ("vi_chat_off",))
        self.expect({"no_message_stop"}, {"messages_hanoi_stream": "message_stop", "tool_loop": "message_stop"}, only=names + ("tool_loop",))

    def test_tool_loop_uses_the_tool_result(self):
        self.expect({"ignores_result"}, {"tool_loop": "120 thùng"}, only=("tool_loop",))

    def test_tool_loop_without_signature_still_runs(self):
        got = self.expect({"no_signature"}, {}, only=("tool_loop",))
        self.assertEqual(got["tool_loop"][0], "PASS")

    def test_counts_must_agree(self):
        self.expect({"count_mismatch"}, {"count_tokens": "count_tokens says"}, only=("count_tokens",))
        self.expect({"tokenize_mismatch"}, {"tokenize": "/tokenize chat form gives"}, only=("tokenize",))

    def test_models_health_metrics(self):
        self.expect({"models_wrong_id"}, {"models": "model id"}, only=("models",))
        self.expect({"health_503"}, {"health": "HTTP 503"}, only=("health",))
        self.expect({"metrics_no_running"}, {"metrics": "num_requests_running", "disconnect_chat": "num_requests_running",
                                             "disconnect_messages": "num_requests_running"},
                    only=("metrics", "disconnect_chat", "disconnect_messages"))

    def test_server_that_accepts_any_key_fails_auth(self):
        self.expect({"no_auth"}, {"auth": "expected 401"}, only=("auth",))

    def test_auth_is_skipped_without_a_key(self):
        got = self.checks(token=None, only=("auth",))
        self.assertEqual(got["auth"][0], "SKIP")

    def test_disconnect_must_free_the_server(self):
        both = ("disconnect_chat", "disconnect_messages")
        got = self.expect({"stuck"}, {n: "does not return to 0" for n in both}, only=both)
        self.assertIn("1 s", got["disconnect_chat"][1])

    def test_disconnect_does_not_pass_when_the_gauge_never_moves(self):
        self.expect({"gauge_flat"}, {n: "while a stream is open" for n in ("disconnect_chat", "disconnect_messages")},
                    only=("disconnect_chat", "disconnect_messages"))

    def test_report_shows_the_time_to_free(self):
        got = self.checks(only=("disconnect_chat",))
        self.assertRegex(got["disconnect_chat"][1], r"gauge 1 -> 0 in \d\.\d\d s")

    def test_dead_server(self):
        with Server(dies) as s:         # answers nothing at all; a closed port is slow to refuse on Windows
            got = {n: v for n, v, _, _ in functional_check.run_checks(functional_check.Ctx(s.url, MODEL, SECRET, 1), ("models", "health"))}
        self.assertEqual(got, {"models": "FAIL", "health": "FAIL"})

    # -- review: faults that a broken server could hide behind a PASS ---------------------------------------

    def test_streamed_vietnamese_is_checked_too(self):
        both = ("vi_chat", "vi_chat_stream")
        self.expect({"ascii"}, {n: "no Vietnamese letters" for n in both}, only=both)
        self.expect({"no_reasoning"}, {"vi_chat": "reasoning is empty", "vi_chat_stream": "no reasoning"}, only=both)

    def test_replacement_character_and_special_tokens_fail(self):
        both = ("vi_chat", "vi_chat_stream")
        self.expect({"fffd"}, {n: "'\ufffd'" for n in both}, only=both)
        self.expect({"special_token"}, {n: "'<|'" for n in both}, only=both)
        names = ("vi_chat_off", "messages_hanoi", "messages_hanoi_stream", "messages_x_api_key")
        self.expect({"fffd_short"}, {n: "'\ufffd'" for n in names}, only=names)
        tools = ("vi_chat", "vi_chat_stream", "tool_chat", "tool_chat_stream")
        self.expect({"fffd_reasoning"}, {n: "the reasoning contains" for n in tools}, only=tools)

    def test_an_error_in_the_middle_of_a_stream_is_shown(self):
        names = ("vi_chat_stream", "tool_chat_stream", "messages_hanoi_stream", "tool_loop")
        self.expect({"error_midstream"}, {n: "engine died: out of memory" for n in names}, only=names)

    def test_the_same_tool_call_twice_fails(self):
        names = ("tool_chat", "tool_chat_stream", "tool_loop")
        self.expect({"dup_call"}, {n: "the same tool call 2 times" for n in names}, only=names)

    def test_a_completion_count_of_one_fails(self):
        names = ("vi_chat", "vi_chat_stream", "tool_chat", "messages_hanoi", "messages_hanoi_stream")
        self.expect({"tokens_one"}, {n: "too small" for n in names}, only=names)

    def test_models_must_tell_the_context_length(self):
        self.expect({"models_wrong_len"}, {"models": "max_model_len 131072, expected 262144"}, only=("models",))
        self.expect({}, {}, only=("models",), max_model_len=262144)
        self.expect({}, {"models": "expected 100"}, only=("models",), max_model_len=100)

    def test_count_tokens_must_react_to_system_and_tools_and_ignore_the_billing_block(self):
        self.expect({"count_ignores_system"}, {"count_tokens": "a system prompt does not raise the count"}, only=("count_tokens",))
        self.expect({"count_ignores_tools"}, {"count_tokens": "tools do not raise the count"}, only=("count_tokens",))
        self.expect({"count_billing"}, {"count_tokens": "x-anthropic-billing-header block counts"}, only=("count_tokens",))

    def test_cache_creation_tokens_belong_to_the_prompt(self):
        got = self.expect({"cache_creation"}, {}, only=("count_tokens", "messages_hanoi", "messages_hanoi_stream"))
        self.assertEqual({v[0] for v in got.values()}, {"PASS"})

    def test_tokenize_must_give_the_qwen4_ids(self):
        self.expect({"tokenize_wrong_ids"}, {"tokenize": "The capital of France is"}, only=("tokenize",))

    def test_messages_errors_have_the_anthropic_shape(self):
        self.expect({"msg_error_openai"}, {"messages_errors": "not the Anthropic error shape"}, only=("messages_errors",))
        self.expect({"msg_error_status"}, {"messages_errors": "HTTP 400, expected 404"}, only=("messages_errors",))

    def test_the_recorded_validation_error_of_messages_is_not_asked_in_the_anthropic_shape(self):
        """compare_replies demands the OpenAI shape for a missing max_tokens (the recorded error_messages): functional_check must not
        demand the other one, or no server could pass both."""
        with Server(Smart()) as s:
            r = client.request(s.url, "/v1/messages", {"model": MODEL, "messages": functional_check.ONE_WORD}, SECRET)
        self.assertEqual((r.status, sorted(r.json()["error"])), (400, ["code", "message", "param", "type"]))
        self.assertEqual(self.checks(only=("messages_errors",))["messages_errors"][0], "PASS")

    def test_every_generation_asks_for_temperature_0_and_the_history_is_complete(self):
        names = [c.__name__ for c in functional_check.CHECKS if c.__name__ != "auth"]
        got, smart = self.checks(only=names, with_smart=True)
        self.assertEqual({n: v for n, v in got.items() if v[0] != "PASS"}, {})
        sent = [(route, req) for route, req in smart.requests if route in ("/v1/chat/completions", "/v1/messages")]
        self.assertGreater(len(sent), 8)
        self.assertEqual([r for r, q in sent if q.get("temperature") != 0], [])
        self.assertEqual(smart.rejected_history, 0)

    def test_the_fake_server_rejects_a_history_without_thinking_or_tool_use(self):
        use = {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {}}
        think = {"type": "thinking", "thinking": "x", "signature": "s"}
        result = {"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}

        def post(assistant):
            body = {"model": MODEL, "max_tokens": 10, "messages": [{"role": "user", "content": "đọc tệp"},
                                                                    {"role": "assistant", "content": assistant},
                                                                    {"role": "user", "content": [result]}]}
            with Server(Smart()) as s:
                return client.request(s.url, "/v1/messages", body, SECRET).status
        self.assertEqual(post([think, use]), 200)
        self.assertEqual(post([use]), 400)                              # the thinking block was dropped
        self.assertEqual(post([think]), 400)                            # the tool_use was dropped
        self.assertEqual(post([think, {**use, "id": "toolu_9"}]), 400)  # another id

    def test_a_long_prompt_is_cut_before_the_first_event(self):
        got, smart = self.checks(only=("disconnect_prefill",), with_smart=True, wait=2.0, cut_after=0.05)
        self.assertEqual(got["disconnect_prefill"][0], "PASS", got)
        self.assertEqual((smart.cancelled_in_prefill, smart.prefilled), (1, 0))      # the server saw it leave while reading
        self.assertIn("tokens cut before the first event", got["disconnect_prefill"][1])
        self.assertRegex(got["disconnect_prefill"][1], r"gauge 1 -> 0 in \d\.\d\d s; vllm:kv_cache_usage_perc 0\.020 -> 0\.020 in")

    def test_a_server_that_reads_on_after_the_cut_fails(self):
        self.expect({"no_cancel_in_prefill"}, {"disconnect_prefill": "does not return to 0 within 0.3 s"}, only=("disconnect_prefill",), wait=0.3)

    def test_kv_pages_that_are_not_given_back_fail(self):
        self.expect({"kv_leak"}, {"disconnect_prefill": "KV pages were not given back", "disconnect_chat": "KV pages were not given back"},
                    only=("disconnect_prefill", "disconnect_chat"), wait=0.5)

    def test_without_a_kv_gauge_the_report_says_pages_are_not_checked(self):
        both = ("disconnect_prefill", "disconnect_chat")
        self.expect({"kv_flat"}, {n: "never rose above 0.020 in 0.3 s" for n in both}, only=both, rise_wait=0.3)
        got = self.expect({"no_kv"}, {}, only=("disconnect_prefill",), wait=2.0)
        self.assertIn("pages are NOT checked", got["disconnect_prefill"][1])

    def test_prefill_check_needs_a_sane_length_and_a_gauge_that_moves(self):
        self.expect({}, {"disconnect_prefill": "must be between"}, only=("disconnect_prefill",), long_tokens=0)
        self.expect({"gauge_flat"}, {"disconnect_prefill": "never rose above 0 in 0.3 s"}, only=("disconnect_prefill",), rise_wait=0.3)

    def test_an_event_before_the_cut_means_the_prompt_was_too_short(self):
        self.expect({"early_event"}, {"disconnect_prefill": ("an event had already come back", "raise --long-tokens")},
                    only=("disconnect_prefill",), wait=2.0)

    def test_every_prefill_prompt_is_new(self):
        sent = []
        for _ in range(2):
            got, smart = self.checks(only=("disconnect_prefill",), with_smart=True, wait=2.0)
            self.assertEqual(got["disconnect_prefill"][0], "PASS", got)
            sent += [q["messages"][0]["content"].splitlines()[0] for route, q in smart.requests if route == "/v1/chat/completions"]
        self.assertEqual(len(sent), 2)
        self.assertNotEqual(sent[0], sent[1])
        self.assertTrue(all(re.fullmatch(r"Số phiên \d{24}\.", line) for line in sent), sent)

    # -- review 3: a stream that repeats or loses text, with a usage that is the true one ---------------------

    def test_a_piece_sent_twice_or_lost_fails_the_recount(self):
        for fault in ("dup_piece", "lose_piece"):
            self.expect({fault}, {"vi_chat_stream": "the text does not match completion_tokens"}, only=("vi_chat", "vi_chat_stream"))

    def test_the_recount_covers_the_anthropic_thinking_too(self):
        self.expect({"long_reasoning", "dup_thought"}, {"messages_hanoi_stream": "the text does not match completion_tokens"},
                    only=("messages_hanoi", "messages_hanoi_stream"))

    def test_honest_text_is_recounted_and_a_server_without_tokenize_is_told_so(self):
        got = self.expect({"long_reasoning"}, {}, only=("vi_chat", "vi_chat_stream", "vi_chat_off", "messages_hanoi", "messages_hanoi_stream"))
        for name in got:
            self.assertRegex(got[name][1], r"recount: \d+ tokens counted again, \d+ reported", name)
        got = self.expect({"no_tokenize"}, {}, only=("vi_chat_stream", "messages_hanoi_stream"))
        for name in got:
            self.assertIn("token recount NOT done (no /tokenize (HTTP 404))", got[name][1], name)

    def test_the_one_word_answer_must_be_near_hanoi(self):
        for text in ("Hà Nội", "Hà Nội.", "**Hà Nội**", "HÀ NỘI", " hà nội\n"):
            self.assertTrue(functional_check.hanoi(text), text)
        for text in ("Hà", "HàHà Nội Nội", "Hà NộiNội", "Hà Nội Hà Nội", "Sài Gòn", "", None):
            self.assertFalse(functional_check.hanoi(text), text)

    def test_a_piece_of_the_one_word_answer_sent_twice_or_lost_fails(self):
        names = ("messages_hanoi_stream",)
        for fault in ("dup_piece", "lose_piece"):
            self.expect({fault}, {n: "expected Hà Nội" for n in names}, only=names)

    def test_a_lost_metrics_connection_fails_that_check_and_the_run_goes_on(self):
        seen = []
        names = ("models", "metrics", "disconnect_chat", "health", "auth")
        with Server(Smart({"metrics_dies"})) as s:
            rows = functional_check.run_checks(functional_check.Ctx(s.url, MODEL, SECRET, 1, long_tokens=LONG_TOKENS), names, seen.append)
        self.assertEqual([r[0] for r in rows], [c.__name__ for c in functional_check.CHECKS if c.__name__ in names])      # the run's own order
        self.assertEqual(seen, rows)                                # each row was handed over as soon as it was done
        self.assertEqual({r[0]: r[1] for r in rows}, {"models": "PASS", "metrics": "FAIL", "disconnect_chat": "FAIL", "health": "PASS", "auth": "PASS"})
        self.assertIn("no number from /metrics", dict((r[0], r[2]) for r in rows)["disconnect_chat"])

    def test_main_prints_each_line_as_it_finishes(self):
        with Server(Smart()) as s, contextlib.redirect_stdout(io.StringIO()) as out:
            functional_check.main(["--url", s.url, "--only", "models", "health"])
        self.assertRegex(out.getvalue(), r"PASS  models .*\nPASS  health ")

    def test_a_skipped_check_fails_the_run_unless_no_key(self):
        saved = os.environ.pop(client.KEY_ENV)
        try:
            with Server(Smart({"no_auth"})) as s, contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(functional_check.main(["--url", s.url, "--only", "auth"]), 1)
                self.assertIn("skipped", out.getvalue())
                self.assertEqual(functional_check.main(["--url", s.url, "--only", "auth", "--no-key"]), 0)
        finally:
            os.environ[client.KEY_ENV] = saved

    def test_only_with_an_unknown_check_is_an_error(self):
        with self.assertRaises(SystemExit) as caught:
            functional_check.main(["--url", "http://127.0.0.1:9", "--only", "vi_chatt"])
        self.assertIn("unknown check: vi_chatt", str(caught.exception))

    def test_a_key_at_the_edge_of_a_cut_is_scrubbed_first(self):
        with Server(Smart({"echo_key_edge"})) as s, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(functional_check.main(["--url", s.url, "--only", "models"]), 1)
        self.assertNotIn(SECRET[:6], out.getvalue())
        self.assertIn("x" * 195 + "***", out.getvalue())

    def test_key_is_scrubbed_and_main_exit_codes(self):
        with Server(Smart({"echo_key"})) as s, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(functional_check.main(["--url", s.url, "--only", "models"]), 1)
        self.assertNotIn(SECRET, out.getvalue())
        self.assertIn("***", out.getvalue())
        with Server(Smart()) as s, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(functional_check.main(["--url", s.url, "--only", "models", "health"]), 0)
            self.assertEqual(functional_check.main(["--list"] + ["--url", s.url]), 0)
        self.assertIn("0 failed", out.getvalue())


class ChamOnRecordedVllm(unittest.TestCase):
    """The one evidence that functional_check.py does not only agree with the fake written next to it: the bytes vLLM sent."""
    CHECKS = ("vi_chat", "vi_chat_off", "tool_chat", "tool_chat_stream", "messages_hanoi", "messages_hanoi_stream",
              "messages_x_api_key", "models", "health")

    def test_recorded_answers_pass(self):
        replies = load_replies()
        if not replies:
            self.skipTest("replies.json not found: pass --replies or set RLLM_REPLIES")

        def loose(body):                    # the checks ask for their own max_tokens; the recorded answers do not depend on it
            return canon({k: v for k, v in body.items() if k not in ("max_tokens", "temperature")}) if isinstance(body, dict) else None
        # without max_tokens the error case error_messages looks like messages: let the good answer win
        by_request = {(r["path"], loose(r["request"])): r for r in sorted(replies, key=lambda r: r["status"] == 200)
                      if r["request"] is None or isinstance(r["request"], dict)}

        def serve(method, path, headers, body):
            route = path.split("?")[0]
            ref = by_request.get((route, loose(json.loads(body)) if body else None))
            if route != "/health" and not authorized(headers):
                ref = next(r for r in replies if r["name"] == "error_key")
            if ref is None:
                return 404, "application/json", b"{}"
            return ref["status"], ref["content_type"], ref["body"].encode()
        with Server(serve) as s:
            got = {n: (state, detail) for n, state, detail, _ in functional_check.run_checks(functional_check.Ctx(s.url, MODEL, SECRET, 1), self.CHECKS)}
        self.assertEqual({n: v for n, v in got.items() if v[0] != "PASS"}, {})
        self.assertEqual(set(got), set(self.CHECKS))


class DoPhien(unittest.TestCase):
    def run_main(self, faults=(), tokens=("3000", "2500", "2000"), extra=()):
        path = Path(os.environ.get("TEMP", ".")) / f"measure_sessions_{secrets.token_hex(4)}.json"
        with Server(Smart(faults)) as s, contextlib.redirect_stdout(io.StringIO()) as out:
            code = measure_sessions.main(["--url", s.url, "--tokens", *tokens, "--gen", "60", "--json", str(path), *extra])
        try:
            result = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        finally:
            path.unlink(missing_ok=True)
        if result is None:      # without this a failing run leaves no trace of why
            print(f"measure_sessions wrote no JSON (exit code {code}); its output was:\n{out.getvalue()}", file=sys.stderr)
        return code, out.getvalue(), result

    def test_three_lengths_each_exact_and_not_above(self):
        code, text, result = self.run_main()
        self.assertEqual(code, 0, text)
        rows = result["sessions"]
        self.assertEqual([r["target"] for r in rows], [3000, 2500, 2000])
        for r in rows:
            self.assertLessEqual(r["prompt_tokens"], r["target"])
            self.assertGreaterEqual(r["prompt_tokens"], r["target"] - 100)
            self.assertEqual(r["prompt_tokens"], r["counted"])
            self.assertTrue(r["code_ok"])
            self.assertGreater(r["ttft"], 0)
            self.assertGreater(r["read_tps"], 0)
            self.assertGreater(r["gen_tps"], 0)
        self.assertGreater(rows[0]["prompt_tokens"], rows[2]["prompt_tokens"])
        self.assertGreater(result["totals"]["read_tps"], 0)
        self.assertGreater(result["totals"]["gen_tps_all"], 0)
        self.assertEqual(result["totals"]["preemptions"], 0)
        self.assertIn("read tok/s", text)
        self.assertIn("JSON written", text)
        self.assertNotIn(SECRET, text + json.dumps(result))

    def test_tight_slack_and_json_on_stdout(self):
        with Server(Smart()) as s, contextlib.redirect_stdout(io.StringIO()) as out:
            code = measure_sessions.main(["--url", s.url, "--tokens", "1000", "--gen", "30", "--slack", "25"])
        self.assertEqual(code, 0, out.getvalue())
        result = json.loads(out.getvalue()[out.getvalue().index("{\n"):out.getvalue().index("\n}") + 2])
        self.assertTrue(975 <= result["sessions"][0]["prompt_tokens"] <= 1000)

    def test_wrong_secret_code_is_caught(self):
        code, text, result = self.run_main({"wrong_code_s1"})
        self.assertEqual(code, 1)
        self.assertEqual(result["failures"], ["session 1: secret code 4717-XANH not in the answer"])
        self.assertEqual([r["code_ok"] for r in result["sessions"]], [True, False, True])

    def test_prompt_tokens_must_equal_the_count(self):
        code, _, result = self.run_main({"tok_plus"})
        self.assertEqual(code, 1)
        self.assertEqual(len(result["failures"]), 3)
        self.assertTrue(all("but the count was" in f for f in result["failures"]))

    def test_missing_usage_is_a_failure_not_a_crash(self):
        code, _, result = self.run_main({"no_usage"})
        self.assertEqual(code, 1)
        self.assertEqual([f.split(": ", 1)[1] for f in result["failures"]], ["no usage"] * 3)

    def test_a_dying_session_does_not_stop_the_others(self):
        code, _, result = self.run_main({"http_500_s1"})
        self.assertEqual(code, 1)
        self.assertEqual({f.split(":")[0] for f in result["failures"]}, {"session 1"})
        self.assertIn("HTTP 500", result["failures"][0])
        self.assertEqual([r["code_ok"] for r in result["sessions"]], [True, False, True])

    def test_ceiling_is_refused_before_any_call(self):
        with self.assertRaises(SystemExit) as caught:
            measure_sessions.main(["--url", "http://127.0.0.1:9", "--tokens", "262000", "--gen", "1000"])
        self.assertIn("262144", str(caught.exception))

    def test_unreachable_server_exits_1(self):
        with Server(Smart({"echo_key"})) as s, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(measure_sessions.main(["--url", s.url, "--tokens", "1000"]), 1)
        self.assertIn("cannot build the prompts", out.getvalue())
        self.assertNotIn(SECRET, out.getvalue())

    def test_the_key_cannot_be_given_on_the_command_line(self):
        for flag in ("--key", "--token", "--api-key"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                measure_sessions.main(["--url", "http://127.0.0.1:9", "--tokens", "1000", flag, "x"])

    # -- review: faults that used to be reported as PASS ------------------------------------------------------

    def quick(self):
        """The real pauses are for a real server: a second between gauge reads, seconds between retries."""
        return mock.patch.multiple(measure_sessions, GAUGE_EVERY=0.02, RETRY_PAUSE=0.01, MIN_SPAN=0.1, MIN_READS=2)

    def test_the_peak_of_running_requests_is_recorded(self):
        with self.quick():
            code, text, result = self.run_main()
        self.assertEqual(code, 0, text)
        self.assertEqual(result["totals"]["peak_running"], 3)
        self.assertIn("peak vllm:num_requests_running 3", text)

    def test_sessions_that_queue_fail_and_say_so(self):
        with self.quick():
            code, text, result = self.run_main({"serialize"})
        self.assertEqual(code, 1)
        self.assertEqual(len(result["failures"]), 1, result["failures"])
        self.assertIn("queued", result["failures"][0])
        self.assertIn("peak vllm:num_requests_running 1 for 3 sessions", result["failures"][0])
        self.assertNotIn("INCONCLUSIVE", text)

    def test_sessions_that_run_but_never_generate_together_are_not_concluded(self):
        with self.quick():
            code, text, result = self.run_main({"staggered"})
        self.assertEqual(code, 3, text)
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["totals"]["peak_running"], 3)
        self.assertIn("raise --gen", result["totals"]["inconclusive"])
        self.assertIn("INCONCLUSIVE (exit code 3)", text)
        self.assertNotIn("gen_tps_together", result["totals"])

    def test_a_gauge_is_not_judged_from_a_short_run_or_a_few_reads(self):
        code, text, _ = self.run_main({"gauge_flat"})                   # the real MIN_SPAN: this run lasts about a second
        self.assertEqual(code, 0, text)
        with mock.patch.multiple(measure_sessions, GAUGE_EVERY=0.02, MIN_SPAN=0.1, MIN_READS=10 ** 6):
            code, text, _ = self.run_main({"serialize"})                # the peak is 1 for 3 sessions, from too few reads to say
        self.assertEqual(code, 3, text)                                 # (the window is empty too: that is all it can say)

    def test_a_short_answer_in_one_piece_is_not_a_streaming_fault(self):
        code, text, result = self.run_main({"one_chunk"}, extra=("--gen", "30"))
        self.assertEqual(result["failures"], [], text)        # one chunk leaves no common window: exit 3, not a fault
        self.assertEqual([r["chunks"] for r in result["sessions"]], [1, 1, 1])
        self.assertTrue(all(r["completion_tokens"] < measure_sessions.MIN_TOKENS for r in result["sessions"]))

    def test_the_default_asks_for_a_long_answer(self):
        smart = Smart()
        with Server(smart) as s, contextlib.redirect_stdout(io.StringIO()):
            measure_sessions.main(["--url", s.url, "--lines", "30", "--json", os.devnull])
        sent = [q for route, q in smart.requests if route == "/v1/chat/completions" and q.get("stream")]
        self.assertEqual([q["max_tokens"] for q in sent], [4000])
        self.assertIn("ít nhất 5000 chữ", sent[0]["messages"][0]["content"])

    def test_usage_of_the_wrong_type_keeps_the_table(self):
        code, text, result = self.run_main({"usage_types"})
        self.assertEqual(code, 1)
        self.assertIn("read tok/s", text)
        self.assertEqual(len(result["sessions"]), 3)
        self.assertTrue(all(r["code_ok"] for r in result["sessions"]))
        words = " ".join(result["failures"])
        for part in ("prompt_tokens 'many' is not a count", "completion_tokens [", "is not a count", "no usage"):
            self.assertIn(part, words)
        rows, _, failures = measure_sessions.analyse({0: {"stamps": [(1.0, 3)], "text": "x", "usage": ["oops"], "finish": "stop", "error": None, "t0": 0.0}},
                                             [100], [100])
        self.assertEqual(rows[0]["prompt_tokens"], None)
        self.assertTrue(any("usage is not an object" in f for f in failures), failures)

    def test_an_answer_in_one_chunk_fails(self):
        with self.quick():
            code, _, result = self.run_main({"one_chunk"})
        self.assertEqual(code, 1)
        self.assertEqual(len(result["failures"]), 3)
        self.assertTrue(all("arrived in 1 chunk(s): the answer is not streamed" in f for f in result["failures"]), result["failures"])

    def test_a_gauge_that_stays_zero_fails(self):
        with self.quick():
            code, _, result = self.run_main({"gauge_flat"})
        self.assertEqual(code, 1)
        self.assertEqual(len(result["failures"]), 1)
        self.assertIn("stayed 0", result["failures"][0])

    def test_a_lost_metrics_connection_loses_no_result(self):
        with self.quick():
            code, text, result = self.run_main({"metrics_dies"})
        self.assertEqual(code, 0, text)
        self.assertEqual([r["code_ok"] for r in result["sessions"]], [True, True, True])
        self.assertIn("no number", text)
        self.assertNotIn("peak_running", result["totals"])
        self.assertNotIn("preemptions", result["totals"])

    def test_prompts_open_with_a_seeded_random_number(self):
        with self.quick():
            code, text, result = self.run_main(extra=("--seed", "7"))
        self.assertEqual(code, 0, text)
        self.assertIn("seed 7;", text)
        self.assertEqual(result["totals"]["seed"], 7)
        salts = [measure_sessions.salt_of(7, s) for s in range(3)]
        self.assertEqual(len(set(salts)), 3)
        self.assertEqual(salts, [measure_sessions.salt_of(7, s) for s in range(3)])
        self.assertNotEqual(salts, [measure_sessions.salt_of(8, s) for s in range(3)])
        smart = Smart()
        with Server(smart) as s, contextlib.redirect_stdout(io.StringIO()):
            measure_sessions.main(["--url", s.url, "--tokens", "1500", "--gen", "20", "--seed", "7", "--json", os.devnull])
        sent = [q["messages"][0]["content"] for route, q in smart.requests if route == "/v1/chat/completions" and q.get("stream")]
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0].startswith(f"Số phiên {salts[0]}.\n"))

    def test_a_prefix_cache_hit_fails_unless_allowed(self):
        def twice(allow):
            with Server(Smart({"prefix_cache"})) as s, contextlib.redirect_stdout(io.StringIO()) as out:
                argv = ["--url", s.url, "--lines", "40", "--gen", "20", "--seed", "3", "--json", os.devnull, *allow]
                first = measure_sessions.main(argv)
                return first, measure_sessions.main(argv), out.getvalue()
        first, second, text = twice([])
        self.assertEqual((first, second), (0, 1))       # the same seed gives the same prompt: the second run is a cache hit
        self.assertIn("prefix cache", text)
        self.assertEqual(twice(["--allow-cache"])[:2], (0, 0))

    def test_cached_tokens_are_shown(self):
        code, text, result = self.run_main()
        self.assertEqual(code, 0, text)
        self.assertEqual([r["cached_tokens"] for r in result["sessions"]], [0, 0, 0])
        self.assertIn("cached", text.splitlines()[1])

    def test_it_works_without_tokenize(self):
        for extra in (("--count", "usage"),):
            with self.quick():
                code, text, result = self.run_main({"no_tokenize"}, extra=extra)
            self.assertEqual(code, 0, text)
            for r in result["sessions"]:
                self.assertLessEqual(r["prompt_tokens"], r["target"])
                self.assertGreaterEqual(r["prompt_tokens"], r["target"] - 100)
                self.assertEqual(r["prompt_tokens"], r["counted"])

    def test_the_probe_does_not_warm_the_cache_for_the_run(self):
        with self.quick():
            code, text, result = self.run_main({"no_tokenize", "prefix_cache"}, tokens=("2000",), extra=("--count", "usage"))
        self.assertEqual(code, 0, text)
        self.assertEqual(result["sessions"][0]["cached_tokens"], 0)

    def test_explicit_line_counts(self):
        smart = Smart({"no_tokenize"})
        with Server(smart) as s, contextlib.redirect_stdout(io.StringIO()) as out:
            code = measure_sessions.main(["--url", s.url, "--lines", "30", "40", "--gen", "20", "--json", os.devnull])
        self.assertEqual(code, 0, out.getvalue())
        self.assertEqual(sorted(len(q["messages"][0]["content"].splitlines()) for route, q in smart.requests
                                if route == "/v1/chat/completions" and q.get("stream")), [30 + 3, 40 + 3])
        for argv in (["--tokens", "1000", "--lines", "10"], []):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                measure_sessions.main(["--url", "http://127.0.0.1:9", *argv])

    def test_no_probe_goes_above_the_model_length(self):
        smart = Smart({"no_tokenize"})
        with Server(smart) as s, contextlib.redirect_stdout(io.StringIO()) as out:
            code = measure_sessions.main(["--url", s.url, "--tokens", "3000", "--gen", "60", "--count", "usage", "--max-model-len", "3200",
                                  "--json", os.devnull])
        self.assertEqual(code, 0, out.getvalue())
        probes = [q for route, q in smart.requests if route == "/v1/chat/completions" and q.get("max_tokens") == 1]
        self.assertGreater(len(probes), 3)
        self.assertLessEqual(max(len(prompt_ids(q, thinking_on(q))) for q in probes), 3199)

    def test_a_dropped_connection_is_retried(self):
        with self.quick():
            code, text, result = self.run_main({"flaky_tokenize"})
        self.assertEqual(code, 0, text)
        self.assertEqual([r["code_ok"] for r in result["sessions"]], [True, True, True])


class Key(unittest.TestCase):
    """The key reaches the screen nowhere: not from a stray CR, not from a cut text, not from a traceback."""

    def setUp(self):
        self.saved = os.environ[client.KEY_ENV]
        self.addCleanup(os.environ.__setitem__, client.KEY_ENV, self.saved)

    def test_blanks_around_the_key_are_removed(self):
        os.environ[client.KEY_ENV] = f" {SECRET}\r\n"
        self.assertEqual(client.key(), SECRET)
        self.assertNotIn(" ", client.encode({"x": 1}).decode() and client.headers_for(client.key(), "bearer", None)["Authorization"][7:])
        os.environ[client.KEY_ENV] = "  \n"
        self.assertIsNone(client.key())

    def test_a_control_character_is_refused_without_showing_the_value(self):
        os.environ[client.KEY_ENV] = "abc\x01def-secret"
        with self.assertRaises(SystemExit) as caught:
            client.key()
        self.assertNotIn("def-secret", str(caught.exception))
        self.assertNotIn("abc", str(caught.exception))
        self.assertIn(client.KEY_ENV, str(caught.exception))

    def test_a_text_is_scrubbed_before_it_is_cut(self):
        text = "x" * 195 + SECRET + "tail"
        self.assertEqual(client.snip(text, 200), "x" * 195 + "***ta")
        self.assertNotIn(SECRET[:4], client.snip(text, 200))
        os.environ[client.KEY_ENV] = f"{SECRET}\r"                  # the shell added a CR: the text has the bare key
        self.assertNotIn(SECRET, client.scrub(f"a {SECRET} b"))

    def test_a_traceback_cannot_carry_the_key(self):
        def boom(argv=None):
            raise RuntimeError("failed with " + SECRET)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(client.guarded(boom), 1)
        self.assertNotIn(SECRET, err.getvalue())
        self.assertIn("RuntimeError", err.getvalue())

    def test_a_thread_that_dies_cannot_carry_the_key_either(self):
        err = io.StringIO()
        saved = threading.excepthook
        try:
            with contextlib.redirect_stderr(err):
                client.guarded(lambda argv=None: (lambda t: (t.start(), t.join()))(threading.Thread(
                    target=lambda: (_ for _ in ()).throw(ValueError("thread " + SECRET)))) and 0)
        finally:
            threading.excepthook = saved
        self.assertNotIn(SECRET, err.getvalue())
        self.assertIn("ValueError", err.getvalue())

    def test_every_line_the_tools_print_goes_through_one_function(self):
        for name in ("compare_replies.py", "functional_check.py", "measure_sessions.py", "greedy_answers.py"):
            source = (Path(__file__).resolve().parent / name).read_text(encoding="utf-8")
            self.assertEqual(re.findall(r"(?<![\w.])print\(", source), [], f"{name}: print( instead of client.say(")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            client.say("a", SECRET, f"x{SECRET}y", sep="|")
        self.assertEqual(out.getvalue(), "a|***|x***y\n")

    def test_an_error_body_with_the_key_in_it_is_scrubbed_before_it_is_cut(self):
        for body in ("x" * 195 + SECRET + "tail", "x" * 395 + SECRET, "y" * 100 + SECRET):
            def serve(method, path, headers, raw, body=body):
                return 500, "text/plain", body.encode()
            with Server(serve) as s, contextlib.redirect_stdout(io.StringIO()) as out:
                code = measure_sessions.main(["--url", s.url, "--lines", "30", "--gen", "20", "--json", os.devnull])
            self.assertEqual(code, 1)
            self.assertIn("HTTP 500", out.getvalue())
            self.assertNotIn(SECRET, out.getvalue())
            self.assertNotIn(SECRET[:6], out.getvalue())

    def test_metrics_return_none_on_a_network_error_and_numbers_otherwise(self):
        with Server(dies) as s:
            self.assertIsNone(client.metric(s.url, "vllm:num_requests_running"))
        with Server(Smart()) as s:
            self.assertEqual(client.metric(s.url, "vllm:num_requests_running"), 0)
            self.assertIsNone(client.metric(s.url, "vllm:nothing"))


class Keeper:
    """A server that keeps prefixes as rllm does. One word is one token."""

    def __init__(self, faults=(), keeps=True):
        self.faults, self.keeps, self.kept = set(faults), keeps, []

    @staticmethod
    def ids(messages):
        words = " ".join(f"<{m['role']}> {m['content']}" for m in messages).split() + ["<assistant>"]
        return [zlib.crc32(w.encode()) for w in words]

    def __call__(self, method, path, headers, raw):
        body, send = json.loads(raw), lambda obj: (200, "application/json", json.dumps(obj).encode())
        ids = self.ids(body["messages"])
        if path == "/tokenize":
            return send({"tokens": ids})
        last = (len(ids) - 1) // 2048 * 2048
        cached = max((len(k) for k in self.kept if k == ids[:len(k)] and len(k) <= last), default=0) if self.keeps else 0
        if "forgets" not in self.faults:
            self.kept.append(ids[:last])
        if "off_by_a_block" in self.faults:
            cached = max(0, cached - 2048)
        text = f"answer {zlib.crc32(str(ids).encode())} of the model" + (" now" if "drifts" in self.faults and len(self.kept) == 3 else "")
        n = 5
        if path == multi_turn.CHAT:
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "prompt_tokens_details": {"cached_tokens": cached}}
            if not body["stream"]:
                return send({"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": usage})
            events = [{"choices": [{"delta": {"content": p}}]} for p in (text[:7], text[7:])]
            events += [{"choices": [{"delta": {}, "finish_reason": "stop"}]}, {"choices": [], "usage": usage}]
        else:
            usage = {"input_tokens": len(ids) - cached, "cache_read_input_tokens": cached, "output_tokens": n}
            if "counts_twice" in self.faults:
                usage["input_tokens"] = len(ids)
            if not body["stream"]:
                return send({"content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "usage": usage})
            events = [{"type": "message_start", "message": {"usage": usage}},
                      {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}},
                      {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": usage}]
        return 200, "text/event-stream", "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()


class NhieuLuot(unittest.TestCase):
    def run_both(self, keeps=(), without=(), lines=300):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out:
            turns = str(Path(d) / "turns.json")
            codes = []
            for way, model in (("--record", Keeper(keeps)), ("--replay", Keeper(without, keeps="keeps" in without))):
                if not codes or os.path.exists(turns):
                    with Server(model) as s:
                        codes.append(multi_turn.main(["--url", s.url, way, turns, "--lines", str(lines)]))
        return codes, out.getvalue()

    def test_an_honest_server_passes_and_really_reuses(self):
        codes, out = self.run_both()
        self.assertEqual(codes, [0, 0], out)
        self.assertEqual(out.count("8 turns OK"), 2)
        self.assertRegex(out, r"turn 2 streamed: prompt \d+ cached [1-9]\d+ \(expected [1-9]\d+\)")

    def test_what_is_reused_must_be_right(self):
        for fault in ("forgets", "off_by_a_block"):
            codes, out = self.run_both(keeps={fault})
            self.assertEqual(codes, [1, 0], out)
            self.assertRegex(out, multi_turn.CHAT + " turn 2 streamed: cached (0|2048), expected 4096")
        codes, out = self.run_both(keeps={"counts_twice"})
        self.assertIn("/tokenize says", out)
        self.assertEqual(codes[0], 1)

    def test_the_other_server_must_answer_alike_and_keep_nothing(self):
        codes, out = self.run_both(without={"drifts"})
        self.assertEqual(codes, [0, 1], out)
        self.assertIn("turn 3: another text from character", out)
        codes, out = self.run_both(without={"keeps"})
        self.assertEqual(codes, [0, 1], out)
        self.assertIn("on a server that should keep nothing", out)


class KvPages(unittest.TestCase):
    BF16 = "KV: 3892 pages\nKV arrays, bytes of 2048 tokens: 10 x 131072, 20 x 2097152\nready on x\n"
    FP8 = "KV arrays, bytes of 2048 tokens: 10 x 16384, 10 x 131072, 20 x 1048576\n"

    def run_it(self, log, total, gen, *lengths):
        line = f'rllm:kv_pages_total{{engine="0"}} {total}\n' if total else "x 1\n"
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out, \
                Server(lambda *_: (200, "text/plain", line.encode())) as s:
            Path(d, "log").write_text(log, encoding="utf-8")
            code = kv_pages.main(["--url", s.url, "--log", str(Path(d, "log")), "--gen", str(gen), *map(str, lengths)])
        return code, out.getvalue()

    def test_pages_follow_the_format_the_server_names(self):
        need = lambda log, n: kv_pages.pages(kv_pages.arrays_of(log), n)
        # The full context, one token, and a page more at each edge: the numbers of KvLayout.
        self.assertEqual([need(self.BF16, n) for n in (1, 2048, 2049, 32768, 32769, 262144)], [30, 30, 50, 330, 360, 2640])
        self.assertEqual([need(self.FP8, n) for n in (1, 4096, 4097, 262144)], [40, 40, 60, 1370])
        # The loads that the main card has to hold.
        self.assertEqual([need(self.FP8, n) for n in (255000, 220000, 180000)], [1350, 1160, 950])

    def test_sessions_that_do_not_fit_are_named(self):
        four = (4000, 88000, 88000, 88000, 88000)
        self.assertEqual(self.run_it(self.BF16, 3892, *four)[0], 0)
        self.assertEqual(self.run_it(self.BF16, 3720, *four)[0], 0)
        code, out = self.run_it(self.BF16, 3719, *four)
        self.assertEqual(code, 1)
        self.assertIn("930 + 930 + 930 + 930 = 3720", out)
        self.assertIn("the server has 3719: 1 TOO FEW", out)
        self.assertEqual(self.run_it(self.FP8, 3719, *four)[0], 0)

    def test_a_server_that_does_not_say_is_not_enough(self):
        self.assertIn("cannot tell", self.run_it("ready\n", 3892, 1, 1)[1])
        code, out = self.run_it(self.BF16, None, 1, 1)
        self.assertEqual((code, "does not report" in out), (1, True))


class Greedy:
    """A chat server that answers each question with its id. It sleeps on the ids in slow, answers 500 once to those
    in flaky, 503 (with the key in the body) every time to those in broken, and an empty cut answer to those in cut.
    It keeps what it was sent, how often, and the order in which it answered."""

    def __init__(self, slow=(), flaky=(), broken=(), cut=()):
        self.slow, self.flaky, self.broken, self.cut = set(slow), set(flaky), set(broken), set(cut)
        self.ids = {text: pid for pid, text in greedy_answers.prompts()}
        self.lock = threading.Lock()
        self.tries, self.bodies, self.keys, self.done = {}, {}, {}, []

    def __call__(self, method, path, headers, raw):
        body = json.loads(raw)
        pid = self.ids[body["messages"][0]["content"]]
        with self.lock:
            self.tries[pid] = self.tries.get(pid, 0) + 1
            first = self.tries[pid] == 1
            self.bodies[pid], self.keys[pid] = body, headers.get("Authorization")
        if path != greedy_answers.CHAT:
            return 404, "application/json", b"{}"
        if pid in self.broken:
            return 503, "application/json", json.dumps({"error": "busy " + SECRET}).encode()
        if pid in self.flaky and first:
            return 500, "application/json", b'{"error": "try again"}'
        if pid in self.slow:
            time.sleep(0.5)
        with self.lock:
            self.done.append(pid)
        message = {"role": "assistant", "content": None if pid in self.cut else f"Câu trả lời cho {pid}.",
                   "reasoning": "suy nghĩ " * int(pid[1:3])}
        reply = {"choices": [{"index": 0, "message": message, "finish_reason": "length" if pid in self.cut else "stop"}],
                 "usage": {"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29}}
        return 200, "application/json", json.dumps(reply, ensure_ascii=False).encode()


class GreedyAnswers(unittest.TestCase):
    def run_it(self, server, *args):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out, \
                mock.patch.object(greedy_answers, "RETRY_PAUSE", 0), Server(server) as s:
            path = Path(d, "out.jsonl")
            code = greedy_answers.main(["run", "--url", s.url, "--out", str(path), *args])
            raw = path.read_bytes()
        return code, out.getvalue(), [json.loads(line) for line in raw.decode("utf-8").splitlines()], raw

    def test_the_questions_are_many_distinct_vietnamese_and_mixed(self):
        items = greedy_answers.prompts()
        self.assertGreaterEqual(len(items), 200)
        self.assertEqual(len({pid for pid, _ in items}), len(items))
        self.assertEqual(len({text for _, text in items}), len(items))
        self.assertEqual(items, greedy_answers.prompts())
        self.assertGreaterEqual(len(greedy_answers.KINDS), 5)
        for pid, text in items:
            self.assertRegex(pid, r"^t\d\d-k\d$")
            kind = greedy_answers.KINDS[int(pid[-1]) - 1]
            self.assertTrue(text.startswith(kind[:kind.index("{")]), (pid, text))      # the id names the kind it has
            self.assertGreaterEqual(len(functional_check.VIET.findall(text)), 5, text)
        kinds = lambda got: {pid.split("-")[1] for pid, _ in got}
        self.assertEqual(len(kinds(items)), len(greedy_answers.KINDS))
        self.assertEqual(kinds(greedy_answers.prompts(10)), kinds(items))
        self.assertEqual(len({pid.split("-")[0] for pid, _ in greedy_answers.prompts(10)}), 10)
        self.assertEqual(greedy_answers.prompts(10), items[:10])

    def test_run_asks_greedily_and_writes_in_the_order_of_the_questions(self):
        want = greedy_answers.prompts(10)
        server = Greedy(slow={pid for pid, _ in want[:2]})
        code, out, rows, raw = self.run_it(server, "--count", "10", "--parallel", "4", "--max-tokens", "123")
        self.assertEqual(code, 0, out)
        self.assertNotEqual(server.done, [pid for pid, _ in want])         # the server answered out of order
        self.assertEqual([(r["id"], r["prompt"]) for r in rows], want)
        self.assertEqual({r["id"].split("-")[1] for r in rows}, {f"k{k + 1}" for k in range(len(greedy_answers.KINDS))})
        for r in rows:
            self.assertEqual(set(r), {"id", "prompt", "content", "reasoning_chars", "finish", "usage"})
            self.assertEqual(r["content"], f"Câu trả lời cho {r['id']}.")         # each answer beside its own question
            self.assertEqual(r["reasoning_chars"], len("suy nghĩ ") * int(r["id"][1:3]))
            self.assertEqual((r["finish"], r["usage"]["completion_tokens"]), ("stop", 9))
        for pid, text in want:
            body = server.bodies[pid]
            self.assertEqual({k: body.get(k) for k in ("model", "temperature", "seed", "max_tokens", "reasoning_effort")},
                             {"model": MODEL, "temperature": 0, "seed": 1, "max_tokens": 123, "reasoning_effort": "high"})
            self.assertEqual(body["messages"], [{"role": "user", "content": text}])
            self.assertEqual(server.keys[pid], "Bearer " + SECRET)
        self.assertIn("Câu trả lời".encode(), raw)          # UTF-8 text, not \u escapes
        self.assertNotIn(b"\r", raw)
        self.assertRegex(out, r"\[1/10\] t01-k1 \d+\.\d s stop")
        self.assertIn("10 answers of 10, 0 errors, 0 empty, 0 did not end by themselves", out)

    def test_without_a_key_no_key_is_sent(self):
        saved = os.environ.pop(client.KEY_ENV)
        try:
            server = Greedy()
            code, out, rows, _ = self.run_it(server, "--count", "3")
        finally:
            os.environ[client.KEY_ENV] = saved
        self.assertEqual(code, 0, out)
        self.assertEqual(list(server.keys.values()), [None, None, None])

    def test_a_request_is_tried_twice_and_one_that_keeps_failing_is_an_error_row(self):
        ids = [pid for pid, _ in greedy_answers.prompts(6)]
        server = Greedy(flaky={ids[2]})
        code, out, rows, _ = self.run_it(server, "--count", "6", "--parallel", "3")
        self.assertEqual(code, 0, out)
        self.assertEqual(server.tries, {pid: 2 if pid == ids[2] else 1 for pid in ids})
        self.assertEqual(rows[2]["content"], f"Câu trả lời cho {ids[2]}.")
        server = Greedy(flaky={ids[2]}, broken={ids[4]})
        code, out, rows, _ = self.run_it(server, "--count", "6", "--parallel", "3")
        self.assertEqual(code, 1, out)
        self.assertEqual(server.tries, {pid: 2 if pid in (ids[2], ids[4]) else 1 for pid in ids})
        self.assertEqual([r["id"] for r in rows], ids)
        self.assertEqual(rows[4], {"id": ids[4], "prompt": greedy_answers.prompts(6)[4][1], "error": 'HTTP 503 {"error": "busy ***"}'})
        self.assertIn(f"[5/6] {ids[4]}", out)
        self.assertIn("6 answers of 6, 1 errors", out)
        self.assertNotIn(SECRET, out)
        with Server(dies) as s, tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out, \
                mock.patch.object(greedy_answers, "RETRY_PAUSE", 0):
            code = greedy_answers.main(["run", "--url", s.url, "--out", str(Path(d, "x.jsonl")), "--count", "2"])
            rows = [json.loads(line) for line in Path(d, "x.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(code, 1)
        self.assertEqual([("error" in r, "content" in r) for r in rows], [(True, False), (True, False)])

    def test_empty_and_cut_answers_do_not_fail_the_run(self):
        ids = [pid for pid, _ in greedy_answers.prompts(4)]
        code, out, rows, _ = self.run_it(Greedy(cut={ids[1]}), "--count", "4")
        self.assertEqual(code, 0, out)
        self.assertEqual((rows[1]["content"], rows[1]["finish"]), ("", "length"))
        self.assertIn("4 answers of 4, 0 errors, 1 empty, 1 did not end by themselves", out)

    def test_the_scripts_are_counted(self):
        self.assertEqual(greedy_answers.cjk_count("日本語 カナ 한국어 \uf900 Tiếng Việt"), 9)
        self.assertEqual(greedy_answers.other_count("Tiếng Việt có dấu: ỹ Đ ư ơ, số 3 và ký hiệu °C."), 0)
        for text in ("привет", "สวัสดี", "مرحبا", "αβγ"):
            self.assertGreater(greedy_answers.other_count(text), 0, text)
            self.assertEqual(greedy_answers.cjk_count(text), 0, text)
        text = "đầu " * 30 + "\n中文\n" + SECRET + " cuối" * 30
        piece = greedy_answers.around(text, greedy_answers.CJK)
        self.assertEqual(len(piece), 40)
        self.assertIn("đầu  中文 *** cuối", piece)            # each newline is a space, the key is hidden
        self.assertNotIn("\n", piece)

    def test_the_sign_test_is_exact(self):
        p = greedy_answers.sign_p
        self.assertEqual((p(5, 0), p(0, 5)), (2 * 0.5 ** 5, 2 * 0.5 ** 5))
        self.assertEqual(p(1, 4), 2 * (1 + 5) / 32)           # 0.375
        self.assertEqual(p(10, 2), 2 * (1 + 12 + 66) / 4096)
        self.assertEqual((p(2, 2), p(0, 0), p(1, 0)), (1.0, 1.0, 1.0))

    def compare_it(self, *files):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out:
            paths = []
            for name, rows in files:
                Path(d, name).write_text("".join((r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)) + "\n"
                                                 for r in rows), encoding="utf-8")
                paths.append(str(Path(d, name)))
            code = greedy_answers.main(["compare", *paths])
        return code, out.getvalue()

    @staticmethod
    def pair():
        """fp8 has CJK alone in x0..x4, and so has bf16 in x5, where its only one is a compatibility ideograph
        (U+F900). bf16 has Cyrillic alone in x6..x8. x9 is the same text twice; x10 failed on bf16, x11 is empty and
        cut on fp8: neither is in the pair counts."""
        def row(pid, content, finish="stop"):
            return {"id": pid, "prompt": f"Câu hỏi {pid}", "content": content, "reasoning_chars": 5, "finish": finish}
        plain = "Sơn chống thấm cần để nơi khô ráo."
        fp8 = [row(f"x{i}", "Sơn chống thấm 防水 cần để nơi khô ráo.") for i in range(5)] + [row("x5", "Kho 仓库 phải thoáng.")]
        bf16 = [row(f"x{i}", plain) for i in range(5)] + [row("x5", "Kho \uf900 phải thoáng.")]
        fp8 += [row(f"x{i}", "Xin chào quý khách.") for i in (6, 7, 8)] + [row("x9", "Cảm ơn bạn.")]
        bf16 += [row(f"x{i}", "Xin chào quý khách привет.") for i in (6, 7, 8)] + [row("x9", "Cảm ơn bạn.")]
        fp8 += [row("x10", plain), row("x11", "", "length")]
        bf16 += [{"id": "x10", "prompt": "Câu hỏi x10", "error": "HTTP 503"}, row("x11", plain)]
        return fp8, bf16

    def test_compare_counts_each_file_and_each_pair(self):
        fp8, bf16 = self.pair()
        code, out = self.compare_it(("fp8.jsonl", fp8), ("bf16.jsonl", bf16))
        self.assertEqual(code, 0, out)          # what the model wrote never fails compare
        # answers, errors, empty, cut, CJK answers, other-script answers, CJK characters, words
        self.assertRegex(out, r"fp8\.jsonl +12 +0 +1 +1 +6 +0 +12 +72\n")
        self.assertRegex(out, r"bf16\.jsonl +11 +1 +0 +0 +1 +3 +1 +70\n")
        self.assertIn("fp8.jsonl vs bf16.jsonl: 10 questions answered by both, 1 answers identical", out)
        self.assertIn("has CJK           : both 1, only fp8.jsonl 5, only bf16.jsonl 0, neither 4, sign test p = 0.0625", out)
        self.assertIn("has another script: both 0, only fp8.jsonl 0, only bf16.jsonl 3, neither 7, sign test p = 0.25", out)
        self.assertIn("CJK on one side only (5 of 5 listed)", out)
        for i in range(5):
            self.assertIn(f"x{i} only fp8.jsonl: 'Sơn chống thấm 防水 cần để nơi khô ráo.'", out)
        self.assertNotIn("x5 only", out)
        code, out = self.compare_it(("fp8.jsonl", fp8), ("bf16.jsonl", bf16), ("vllm.jsonl", fp8))
        self.assertEqual(code, 0, out)
        self.assertIn("fp8.jsonl vs vllm.jsonl: 11 questions answered by both, 11 answers identical", out)
        self.assertIn("has CJK           : both 1, only bf16.jsonl 0, only vllm.jsonl 5, neither 4, sign test p = 0.0625", out)

    def test_compare_refuses_files_that_do_not_hold_the_same_questions(self):
        fp8, bf16 = self.pair()
        other = [dict(r, prompt="Câu hỏi khác") if r["id"] == "x3" else r for r in bf16]
        code, out = self.compare_it(("fp8.jsonl", fp8), ("bf16.jsonl", other))
        self.assertEqual(code, 2)
        self.assertIn("FAIL x3: the prompt text differs between fp8.jsonl and bf16.jsonl", out)
        # A run that was cut off holds fewer questions. The others are still compared, and a line says so.
        code, out = self.compare_it(("fp8.jsonl", fp8), ("bf16.jsonl", bf16[:4]), ("vllm.jsonl", fp8))
        self.assertEqual(code, 0, out)
        self.assertIn("NOTE fp8.jsonl holds 12 questions and bf16.jsonl 4, 4 of them the same: only those are compared", out)
        self.assertIn("fp8.jsonl vs bf16.jsonl: 4 questions answered by both, 0 answers identical", out)
        self.assertIn("has CJK           : both 0, only fp8.jsonl 4, only bf16.jsonl 0, neither 0, sign test p = 0.125", out)
        self.assertIn("fp8.jsonl vs vllm.jsonl: 11 questions answered by both, 11 answers identical", out)
        self.assertEqual(out.count("NOTE "), 2)
        for broken in (bf16 + ["{not json"], bf16 + [dict(bf16[0], id=7)], bf16 + bf16[:1]):
            code, out = self.compare_it(("fp8.jsonl", fp8), ("bf16.jsonl", broken))
            self.assertEqual(code, 2, out)
            self.assertRegex(out, r"^FAIL .*bf16\.jsonl line 13: ")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(greedy_answers.main(["compare", str(Path(tempfile.gettempdir(), "no-such-file.jsonl"))]), 2)
        self.assertIn("cannot be read", out.getvalue())


class ChamVietnamese(unittest.TestCase):
    """A failed Vietnamese check shows enough of the answer to see what went wrong."""
    GOOD = "Sơn chống thấm cần được bảo quản nơi khô ráo, tránh ẩm và ánh nắng trực tiếp."

    def fails(self, text):
        with self.assertRaises(functional_check.Fail) as caught:
            functional_check.vietnamese(text)
        return str(caught.exception)

    def test_a_few_cjk_characters_are_let_through_and_said(self):
        self.assertEqual(functional_check.vietnamese(self.GOOD), "")
        self.assertEqual(functional_check.CJK_ALLOWED, 4)
        four = self.GOOD + "\nTránh để nước 渗入 vào thùng, và 存放 trên kệ."
        self.assertEqual(functional_check.vietnamese(four), "; 4 Chinese, Japanese or Korean characters let through, at "
                         "' Tránh để nước 渗入 vào thùng, v', ' vào thùng, và 存放 trên kệ.'")
        msg = self.fails(four + " Nhớ 查 hạn dùng.")
        self.assertIn(": 5 of them, 4 are let through, at ", msg)
        # An answer that left Vietnamese fails, however many Vietnamese words it still has.
        msg = self.fails(self.GOOD + " 防水涂料应存放在干燥的地方，避免潮湿。")
        self.assertIn(": 17 of them, 4 are let through, at ", msg)

    def test_cjk_characters_are_counted_and_shown(self):
        text = (self.GOOD + "\nThùng 防水 để trên kệ cao. Nhớ kiểm tra " + SECRET + " hạn dùng 每 tháng. " + "x" * 40
                + " 再 " + "y" * 40 + " 一 hết.")
        msg = self.fails(text)
        self.assertTrue(msg.startswith("the answer has Chinese, Japanese or Korean characters"), msg)
        self.assertIn(": 5 of them, 4 are let through, at ", msg)
        self.assertIn("tiếp. Thùng 防水 để", msg)            # the newline is shown as a space
        self.assertIn("*** hạn dùng 每 tháng", msg)
        self.assertIn(" 再 ", msg)
        self.assertNotIn("一", msg)                         # three places at most
        self.assertNotIn("\n", msg)
        self.assertNotIn(SECRET[:6], msg)

    def test_the_other_failures_show_how_the_answer_begins(self):
        text = "The paint must be kept dry\nand away from the sun. " * 3
        msg = self.fails(text)
        self.assertTrue(msg.startswith("the answer has no Vietnamese letters"), msg)
        self.assertTrue(msg.endswith("; it begins " + repr(text.replace("\n", " ")[:80])), msg)
        text = "Hôm nay trời đẹp, chúng tôi đi dạo quanh hồ và ăn phở bò rất ngon ở quán quen."
        msg = self.fails(text)
        self.assertTrue(msg.startswith("the answer is not about the question"), msg)
        self.assertIn("it begins 'Hôm nay trời đẹp", msg)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    argv = sys.argv[1:]
    if "--replies" in argv:
        i = argv.index("--replies")
        ARGS["replies"] = argv[i + 1]
        del argv[i:i + 2]
    unittest.main(argv=[sys.argv[0], *argv])
