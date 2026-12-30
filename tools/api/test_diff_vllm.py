"""Self-test of diff_vllm.py against two small fake servers on 127.0.0.1. Standard library only.

  python test_diff_vllm.py [-v]        RLLM_SERVER=<rllm-server> RLLM_TOKENIZER=<dir> also asks the real program with --fake

One fake answers as vLLM would. The other is the same but for one fault at a time, and the script must name that fault
and nothing else.
"""
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import client  # noqa: E402
import diff_vllm as script  # noqa: E402
from test_api import SECRET, Server, authorized, dump_sse  # noqa: E402

SECRET_TEXT = "a text of the model 7391"


def answer(method, path, headers, body):
    """What the fake vLLM says: (status, object or list of [event, data] or text). Enough of a server for every question."""
    error = lambda code, kind, param=None: (code, {"error": {"message": SECRET_TEXT, "type": kind, "param": param, "code": code}})
    if path in ("/health", "/ping"):
        return 200, ""
    if path == "/metrics":
        return 200, "# TYPE a gauge\nvllm:num_requests_running{engine=\"0\"} 0.0\nvllm:num_requests_waiting 0.0\npython_info 1\n"
    if method != "POST":
        return (200, {"object": "list", "data": [{"id": script.MODEL, "root": "/models"}]}) if path == "/v1/models" else error(405, "Method Not Allowed")
    if not authorized(headers):
        return 401, {"error": "Unauthorized"}
    try:
        ask = json.loads(body)
        assert isinstance(ask, dict)
    except (ValueError, AssertionError):
        return error(400, "Bad Request", "body")
    if ask.get("max_tokens") == 0:
        return error(400, "BadRequestError", "max_tokens")
    if path in (script.COUNT, script.TOKENIZE):
        return 200, {"count": 3, "tokens": [1, 2, 3]} if path == script.TOKENIZE else {"input_tokens": 32}
    if path == script.MESSAGES:
        return 200, {"id": "x", "type": "message", "content": [{"type": "text", "text": SECRET_TEXT}], "stop_reason": "max_tokens",
                     "usage": {"input_tokens": 20, "output_tokens": 8, "cache_read_input_tokens": 12, "cache_creation_input_tokens": 0}}
    if path == script.RESPONSES:
        whole = {"id": "x", "object": "response", "status": "completed", "kv_transfer_params": None, "tools": [{"type": "function", "strict": None}],
                 "output": [{"type": "message", "content": [{"type": "output_text", "text": SECRET_TEXT}]}],
                 "usage": {"input_tokens": 32, "output_tokens": 8, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}}}
        if not ask.get("stream"):
            return 200, whole
        event = lambda kind, **more: [kind, {"type": kind, **more}]
        return 200, [event("response.created", response={**whole, "status": "in_progress", "output": [], "usage": None}),
                     event("response.output_text.delta", delta=SECRET_TEXT), event("response.output_text.delta", delta="b"),
                     event("response.completed", response=whole)]
    usage = {"prompt_tokens": 32, "completion_tokens": 8, "prompt_tokens_details": {"cached_tokens": 0}}
    if ask.get("stream"):
        chunk = lambda delta, finish=None: [None, {"id": "x", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}]
        events = [chunk({"role": "assistant", "content": ""}), chunk({"content": SECRET_TEXT}), chunk({"content": "b"}),
                  chunk({"content": "c"}, "length")]
        if (ask.get("stream_options") or {}).get("include_usage"):
            events.append([None, {"id": "x", "choices": [], "usage": usage}])
        return 200, [*events, [None, "[DONE]"]]
    choice = {"index": 0, "finish_reason": "length", "stop_reason": None}
    choice.update({"text": SECRET_TEXT} if path == script.TEXT else {"message": {"role": "assistant", "content": SECRET_TEXT, "reasoning": None}})
    return 200, {"id": "x", "choices": [choice], "usage": usage}


def fake(change=None):
    """A server that answers as `answer`. change(name of the question, status, reply) -> (status, reply) makes it wrong."""
    names = {}
    for name, path, body, extra in script.questions():
        method = body if body in ("HEAD", "OPTIONS") else "GET" if body is None else "POST"
        text = b"" if method != "POST" else client.encode(body)
        names[(method, path, text, extra.get("Authorization"))] = name

    def serve(method, path, headers, body):
        status, reply = answer(method, path, headers, body)
        wrong = headers.get("Authorization") if not authorized(headers) else None
        name = names[(method, path, body, wrong)]
        if change:
            status, reply = change(name, status, reply)
        if isinstance(reply, str):
            return status, "text/plain", b"" if method == "HEAD" else reply.encode()
        if isinstance(reply, list):
            return status, "text/event-stream; charset=utf-8", dump_sse(reply).encode()
        return status, "application/json", b"" if method == "HEAD" else json.dumps(reply).encode()

    class Fake(Server):
        def __init__(self):
            super().__init__(serve)
            handler = self.http.RequestHandlerClass
            handler.do_HEAD = handler.do_OPTIONS = handler.handle_any
    return Fake()


def on(wanted, edit):
    """A change of one question: edit(status, reply) gets a copy."""
    return lambda name, status, reply: edit(status, json.loads(json.dumps(reply))) if name == wanted else (status, reply)


def edited(fn):
    def edit(status, reply):
        fn(reply)
        return status, reply
    return edit


class TwoServers(unittest.TestCase):
    def both(self, change=None, only=()):
        """(exit code, output) of `both` over the honest fake and one with a fault."""
        out = io.StringIO()
        with fake() as a, fake(change) as b, contextlib.redirect_stdout(out):
            code = script.main(["both", "--vllm", a.url, "--rllm", b.url, *(["--only", *only] if only else [])])
        return code, out.getvalue()

    def lines(self, out, label):
        return [line[11:].split(":")[0] for line in out.splitlines() if line.startswith(label)]

    def test_two_equal_servers_have_no_difference(self):
        code, out = self.both()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.lines(out, "DIFFERENT") + self.lines(out, "MISSING"), [])
        self.assertEqual(len(self.lines(out, "same ")), len(script.questions()))
        self.assertIn(f"known_but_same={len(script.KNOWN)}", out)

    def test_every_question_has_a_name_of_its_own_and_known_ones_exist(self):
        names = [name for name, *_ in script.questions()]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual((set(script.KNOWN) | set(script.OF_THE_SERVER)) - set(names), set())

    def test_the_questions_that_ask_for_too_much_follow_the_context_of_the_server(self):
        for context in (262144, 1048576):
            bodies = {name: body for name, _, body, _ in script.questions(context)}
            self.assertEqual(len(bodies["text_too_long"]["prompt"]), context)
            self.assertGreater(bodies["messages_max_too_long"]["max_tokens"], context)
            self.assertGreater(len(bodies["responses_too_long"]["input"].split()), context)
            say = edited(lambda r: r["data"][0].update(max_model_len=context))
            with fake(on("models", say)) as server:
                self.assertEqual(script.context_of(server.url, client.key()), context)
        self.assertEqual(script.questions(), script.questions(262144))
        self.assertEqual({n: b for n, _, b, _ in script.questions()}["messages_max_too_long"]["max_tokens"], 300000)
        # One that says nothing is asked as the service always was.
        with fake(on("models", lambda status, reply: (503, {}))) as server:
            self.assertEqual(script.context_of(server.url, client.key()), 262144)

    def test_one_fault_is_named_and_nothing_else(self):
        usage = lambda r: r[-2][1]["usage"]
        for name, edit, words in (
            ("chat_plain", lambda s, r: (400, {"error": {"type": "BadRequestError", "param": "temperature"}}), ("status: vLLM 200, rllm 400",)),
            ("chat_max_0", edited(lambda r: r["error"].update(param=None)), ('error_param: vLLM "max_tokens", rllm null',)),
            ("chat_max_0", lambda s, r: (s, {"type": "error", "error": {"type": "invalid_request_error"}}), ('error: vLLM "openai", rllm "anthropic"',)),
            ("key_wrong", lambda s, r: (403, r), ("status: vLLM 401, rllm 403",)),
            ("health", lambda s, r: (503, r), ("status: vLLM 200, rllm 503",)),
            ("chat_plain", edited(lambda r: r["choices"][0].pop("stop_reason")), ("fields: vLLM [\"choices[].stop_reason\"], rllm []",)),
            ("chat_plain", edited(lambda r: r["usage"].update(prompt_tokens=33)), ("prompt_tokens: vLLM 32, rllm 33",)),
            ("cache_chat_2", edited(lambda r: r["usage"]["prompt_tokens_details"].update(cached_tokens=6144)), ("cached: vLLM 0, rllm 6144",)),
            ("cache_messages", edited(lambda r: r["usage"].update(input_tokens=32)), ("prompt_tokens: vLLM 32, rllm 44",)),
            ("cache_stream", edited(lambda r: usage(r).update(prompt_tokens=1)), ("prompt_tokens: vLLM 32, rllm 1",)),
            ("stream_options_empty", edited(lambda r: r.insert(-1, [None, {"id": "x", "choices": [], "usage": {"prompt_tokens": 32}}])),
             ('usages: vLLM "none", rllm "one"',)),
            ("count_inline_system", edited(lambda r: r.update(input_tokens=30)), ("input_tokens: vLLM 32, rllm 30",)),
            ("responses", edited(lambda r: r["usage"].update(input_tokens=33)), ("prompt_tokens: vLLM 32, rllm 33",)),
            ("responses_stream", edited(lambda r: r[-1][1]["response"]["usage"]["input_tokens_details"].update(cached_tokens=9)), ("cached: vLLM 0, rllm 9",)),
            ("responses_stream", edited(lambda r: r[-1][1]["response"].pop("usage")), ('usages: vLLM "one", rllm "none"',)),
            ("responses_history", edited(lambda r: r["output"][0].pop("content")), ("fields: vLLM [\"output[].content\"",)),
            ("tokenize", edited(lambda r: r.pop("count")), ('count: vLLM 3, rllm "(missing)"',)),
        ):
            with self.subTest(name=name, words=words):
                code, out = self.both(on(name, edit))
                # The long prompt is asked twice with the same words, and the fake cannot tell which one it is.
                wrong = ["cache_chat_1", name] if name == "cache_chat_2" else [name]
                self.assertEqual((code, self.lines(out, "DIFFERENT")), (1, wrong), out)
                for word in words:
                    self.assertIn(word, out)

    def test_a_known_difference_does_not_fail_and_neither_does_what_the_model_says(self):
        refused = lambda s, r: (400, {"error": {"type": "BadRequestError", "param": "best_of"}})
        code, out = self.both(on("text_best_of_2", refused))
        self.assertEqual((code, self.lines(out, "known ")), (0, ["text_best_of_2"]), out)
        code, out = self.both(on("chat_plain", edited(lambda r: r["choices"][0].update(finish_reason="stop"))))
        self.assertEqual((code, self.lines(out, "the model?")), (0, ["chat_plain"]), out)
        self.assertIn("look by hand, the answers of the model differ: chat_plain", out)
        # More than the end differs: that is the server.
        both = lambda r: (r["choices"][0].update(finish_reason="stop"), r["usage"].update(prompt_tokens=1))
        code, out = self.both(on("chat_plain", edited(both)))
        self.assertEqual((code, self.lines(out, "DIFFERENT")), (1, ["chat_plain"]), out)

    def check(self, name, edit, label, words=()):
        code, out = self.both(on(name, edit))
        self.assertEqual((code, self.lines(out, label.ljust(11))), (int(label == "DIFFERENT"), [name]), out)
        for word in words:
            self.assertIn(word, out)
        return out

    def test_a_question_that_is_refused_on_purpose_still_shows_another_refusal(self):
        error = lambda code, kind, param: lambda s, r: (code, {"error": {"type": kind, "param": param}})
        self.check("text_echo", error(400, "BadRequestError", "echo"), "known")
        for other in (error(400, "BadRequestError", "prompt"), error(400, "Bad Request", "echo"), error(500, "BadRequestError", "echo"),
                      lambda s, r: (400, {"error": "echo"}), lambda s, r: (400, {"type": "error", "error": {"type": "BadRequestError", "param": "echo"}})):
            self.check("text_echo", other, "DIFFERENT")
        # It answers now, and the names of its answer are wrong.
        self.check("text_echo", edited(lambda r: r["choices"][0].pop("text")), "DIFFERENT", ['fields: vLLM ["choices[].text"], rllm []'])

    def test_another_name_beside_the_known_ones_is_a_difference(self):
        def without(*names):
            """vLLM has the known name, and rllm neither that nor `names`."""
            there = {"fields": ["output", "output[].content", "output[].phase"], "status": 200}
            ours = {**there, "fields": [x for x in there["fields"] if x not in ("output[].phase", *names)]}
            return self.compared("responses", there, ours)
        self.assertEqual(without()[0], [])
        new, out = without("output[].content")
        self.assertEqual((new, self.lines(out, "DIFFERENT")), (["responses"], ["responses"]), out)
        # And one that only rllm has.
        new, _ = self.compared("responses", {"fields": ["output[].phase"]}, {"fields": ["output[].what"]})
        self.assertEqual(new, ["responses"])
        # Of the metrics only those that nobody reads may be missing.
        names = sorted(script.READ)
        self.assertEqual(self.compared("metrics", {"names": [*names, "vllm:other"]}, {"names": names})[0], [])
        self.assertEqual(self.compared("metrics", {"names": [*names, "vllm:other"]}, {"names": names[1:]})[0], ["metrics"])

    def compared(self, name, theirs, ours):
        out = []
        return script.compare({name: theirs}, {name: ours}, out.append), "\n".join(out)

    def test_another_value_of_a_known_fact_is_a_difference(self):
        self.assertEqual(self.compared("cache_chat_2", {"cached": 6528}, {"cached": 6144})[0], [])
        self.assertEqual(self.compared("cache_chat_2", {"cached": 6528}, {"cached": 0})[0], ["cache_chat_2"])
        self.assertEqual(self.compared("chat_top_p_0", {"error_param": "top_p"}, {"error_param": "top_k"})[0], ["chat_top_p_0"])
        # What only one side has follows from the statuses that are known, and from no others.
        self.assertEqual(self.compared("health", {"status": 200, "body": "empty"}, {"status": 200, "body": "empty", "count": 1})[0], ["health"])

    def test_what_is_known_does_not_hide_what_the_model_says_nor_the_other_way_round(self):
        theirs, ours = {"fields": ["output[].phase"], "completion_tokens": 8}, {"fields": [], "completion_tokens": 7}
        new, out = self.compared("responses", theirs, ours)
        self.assertEqual((new, self.lines(out, "the model?")), ([], ["responses"]), out)
        self.assertIn('fields: vLLM ["output[].phase"], rllm [] (known)', out)
        new, out = self.compared("responses", {**theirs, "prompt_tokens": 24}, {**ours, "prompt_tokens": 25})
        self.assertEqual((new, self.lines(out, "DIFFERENT")), (["responses"], ["responses"]), out)

    def test_the_way_a_stream_ends_is_known_only_as_it_is(self):
        events = ["role", "content", "[DONE]"]
        self.assertEqual(self.lines(self.compared("stream_plain", {"events": events}, {"events": ["role", "content", "empty", "[DONE]"]})[1], "known "),
                         ["stream_plain"])
        out = self.compared("stream_plain", {"events": events}, {"events": ["role", "content", "empty"]})[1]
        self.assertEqual(self.lines(out, "the model?"), ["stream_plain"], out)

    def test_tokens_that_the_client_never_sees_are_of_the_server(self):
        self.assertEqual(self.compared("tools_one_call", {"completion_tokens": 37}, {"completion_tokens": 73})[0], ["tools_one_call"])
        self.assertEqual(self.compared("tools_one_call", {"completion_tokens": 37}, {"completion_tokens": 36})[0], [])
        self.assertEqual(self.compared("tools_required", {"completion_tokens": 37}, {"completion_tokens": 73})[0], [])

    def test_why_an_answer_is_cut_follows_from_its_end(self):
        cut, whole = {"finish": "incomplete", "fields": ["incomplete_details.reason", "id"]}, {"finish": "completed", "fields": ["id"]}
        new, out = self.compared("responses_penalties", cut, whole)
        self.assertEqual((new, self.lines(out, "the model?")), ([], ["responses_penalties"]), out)
        self.assertEqual(self.compared("responses_penalties", cut, {**whole, "finish": "incomplete"})[0], ["responses_penalties"])

    def test_a_known_fact_that_is_the_same_now_is_named(self):
        _, out = self.compared("responses_previous", {"status": 404, "error_type": "a", "error_param": "response_id"},
                               {"status": 400, "error_type": "a", "error_param": "previous_response_id"})
        self.assertIn("take these facts out of KNOWN: responses_previous: error_type", out)
        _, out = self.compared("responses_required", {"fields": ["output[].async", "output[].caller"]}, {"fields": []})
        self.assertIn("take these facts out of KNOWN: responses_required: fields output[].namespace", out)
        self.assertIn("known_but_same=0 known_facts_but_same=1", out)

    def test_what_only_one_side_has_in_an_answer_object_is_no_difference(self):
        code, out = self.both(on("responses", edited(lambda r: (r.pop("kv_transfer_params"), r["tools"][0].pop("strict"), r.update(store=False)))))
        self.assertEqual((code, self.lines(out, "DIFFERENT")), (0, []), out)

    def test_one_after_the_other_as_on_the_target(self):
        with tempfile.TemporaryDirectory(prefix="rllm-khac-") as d, contextlib.redirect_stdout(io.StringIO()) as out:
            a, b, cut = (Path(d) / name for name in ("vllm.json", "rllm.json", "cut.json"))
            for path in (a, b):
                with fake() as s:
                    self.assertEqual(script.main(["ask", "--url", s.url, "--out", str(path)]), 0)
            self.assertEqual(script.main(["compare", str(a), str(b)]), 0)
            kept = a.read_text(encoding="utf-8")
            self.assertNotIn(SECRET_TEXT, kept + out.getvalue())
            self.assertNotIn(SECRET, kept + out.getvalue())
            half = json.loads(kept)
            half.pop("chat_plain")
            cut.write_text(json.dumps(half), encoding="utf-8")
            self.assertEqual(script.main(["compare", str(a), str(cut)]), 1)
            self.assertIn("MISSING    chat_plain", out.getvalue())
            cut.write_text(kept[:-5], encoding="utf-8")
            self.assertEqual(script.main(["compare", str(a), str(cut)]), 2)
            self.assertEqual(script.main(["compare", str(a), str(Path(d) / "none.json")]), 2)

    def test_a_server_that_does_not_answer_is_not_compared(self):
        def dies(*_):
            raise ConnectionError("no answer")
        with tempfile.TemporaryDirectory(prefix="rllm-khac-") as d, contextlib.redirect_stdout(io.StringIO()):
            with Server(dies) as s:
                self.assertEqual(script.main(["ask", "--url", s.url, "--out", str(Path(d) / "a.json"), "--only", "health", "chat_plain"]), 2)

    @unittest.skipUnless(os.environ.get("RLLM_SERVER") and os.environ.get("RLLM_TOKENIZER"), "RLLM_SERVER and RLLM_TOKENIZER are not set")
    def test_the_real_program_answers_every_question(self):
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
            found = script.ask_all("http://" + at, say=lambda *_: None)
        finally:
            server.kill()
            server.wait()
        self.assertEqual({n: f for n, f in found.items() if not isinstance(f["status"], int) or f["status"] >= 500}, {})
        show = {n: (f["status"], f.get("error_param")) for n, f in found.items()}
        print(json.dumps(show, ensure_ascii=False))
        # What vLLM reads loosely and rllm now does too (H9, H14, and the empty model).
        for name in ("chat_plain", "messages_plain", "chat_no_model", "cache_messages", "text_no_max",
                     "responses", "responses_stream", "responses_thinking", "responses_tools", "responses_history", "responses_store",
                     "responses_lone_output", "responses_text_between", "responses_bare_tool",
                     "chat_empty_model", "chat_max_text", "chat_max_float", "chat_temperature_text", "stream_options_no_stream"):
            self.assertEqual(found[name]["status"], 200, name)
        # Answers in a form.
        for name in ("json_object", "json_schema", "text_json_object", "tools_required", "tools_named", "messages_tool_any",
                     "messages_tool_named", "json_schema_and_tools", "json_schema_and_forced_tool", "json_schema_overlapping_one_of"):
            self.assertEqual(found[name]["status"], 200, name)
        # The other fields.
        for name in ("n_2_drawn", "n_2_stream", "text_n_2", "logprobs", "logprobs_20", "logprobs_drawn_only", "logprobs_stream",
                     "logprobs_thinking", "logprobs_tools", "text_logprobs", "text_logprobs_0", "text_logprobs_false", "presence_penalty", "frequency_penalty",
                     "repetition_penalty", "thinking_budget", "thinking_budget_0", "messages_budget", "messages_budget_over_max",
                     "messages_budget_missing", "responses_required", "responses_json", "responses_schema", "responses_named",
                     "responses_logprobs", "responses_logprobs_stream", "responses_penalties", "responses_budget"):
            self.assertEqual(found[name]["status"], 200, name)
        self.assertEqual((found["n_2_drawn"]["choices"], found["n_2_stream"]["usages"]), (2, "one"))
        # Refused, and the field is named: by `param`, or by the message alone where vLLM leaves `param` null.
        for name, field in (("n_2", None), ("n_0", None), ("n_5", None), ("presence_penalty_3", None), ("repetition_penalty_0", None),
                            ("json_schema_multiple_of", "response_format"), ("json_schema_bad_ref", "response_format"),
                            ("tools_required_without", "tool_choice"), ("chat_stop_5", "body.stop"), ("tools_named_unknown", "tool_choice"), ("logprobs_21", "logprobs"),
                            ("top_logprobs_alone", "top_logprobs"), ("text_best_of_2", "best_of"), ("messages_budget_small", "body.thinking.budget_tokens"),
                            ("hide_reasoning", "include_reasoning"), ("thinking_budget_minus_2", "thinking_token_budget"),
                            ("responses_top_logprobs_alone", "top_logprobs"),
                            ("responses_previous", "previous_response_id"), ("responses_background", "background"),
                            ("responses_custom_tool", "tools.0"), ("responses_file_search", "tools.0"),
                            ("responses_foreign_reasoning", "input.1.encrypted_content"), ("responses_effort_medium", None),
                            ("responses_unfinished", "input.1")):
            self.assertEqual(show[name], (400, field), name)


if __name__ == "__main__":
    client.utf8_stdout()
    unittest.main()
