"""Self-test of responses_check.py: the readers must take the recorded stream and refuse every fault put into it, and the
checks must fail on a server that answers wrongly. Standard library only; no real server.

  python test_responses_check.py [-v]

The recorded stream is that of crates/rllm-server/tests/golden, which the tests of the server hold to the byte.
"""
import copy
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import responses_check as script  # noqa: E402

GOLDEN = HERE.parents[1] / "crates/rllm-server/tests/golden/responses-stream.jsonl"
EVENTS = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]


def blocks(events):
    return [(event["type"], json.dumps(event, ensure_ascii=False)) for event in events]


def at(events, kind, nth=0):
    return [n for n, event in enumerate(events) if event["type"] == kind][nth]


def numbered(events):
    for n, event in enumerate(events):
        event["sequence_number"] = n
    return events


class Readers(unittest.TestCase):
    def test_the_recorded_stream_is_right(self):
        whole = script.read_strictly(blocks(EVENTS))
        self.assertEqual([item["type"] for item in whole["output"]], ["reasoning", "message", "function_call", "function_call"])
        items, usage = script.codex_reads(blocks(EVENTS))
        self.assertEqual(items, whole["output"])
        self.assertEqual(usage["input_tokens_details"]["cached_tokens"], 7)
        kept = script.codex_keeps(items[0])
        self.assertEqual(kept["content"], [{"type": "reasoning_text", "text": "I look."}])
        self.assertNotIn("status", kept)

    def test_the_recorded_streams_that_end_early_are_right_and_no_use_to_codex(self):
        for name, status in (("incomplete", "incomplete"), ("failed", "failed")):
            lines = GOLDEN.with_name(f"responses-{name}.jsonl").read_text(encoding="utf-8").splitlines()
            events = [json.loads(line) for line in lines]
            self.assertEqual(script.read_strictly(blocks(events))["status"], status)
            with self.assertRaises(script.Wrong):
                script.codex_reads(blocks(events))

    def test_every_fault_in_a_stream_is_found(self):
        def fault(change, events=None):
            events = copy.deepcopy(EVENTS if events is None else events)
            return change(events) or events

        def put(kind, name, value, nth=0):
            def change(events):
                events[at(events, kind, nth)][name] = value
            return change

        def drop(kind, nth=0):
            def change(events):
                del events[at(events, kind, nth)]
                return numbered(events)
            return change

        def last(name, value):
            def change(events):
                events[-1]["response"][name] = value
            return change

        faults = {
            "a wrong number": put("response.output_text.delta", "sequence_number", 99),
            "a wrong output_index": put("response.output_text.delta", "output_index", 0),
            "a wrong item_id": put("response.output_text.done", "item_id", "msg_9"),
            "a text that is not its deltas": put("response.output_text.done", "text", "Off it."),
            "reasoning that is not its deltas": put("response.reasoning_text.done", "text", "I"),
            "arguments that are not their deltas": put("response.function_call_arguments.done", "arguments", "{}"),
            "a lost delta": drop("response.reasoning_text.delta"),
            "a lost part": drop("response.content_part.added"),
            "a part never done": drop("response.content_part.done"),
            "an item never done": drop("response.output_item.done", 1),
            "an item never added": drop("response.output_item.added", 2),
            "no in_progress": drop("response.in_progress"),
            "no created": drop("response.created"),
            "no end": drop("response.completed"),
            "a wrong status": last("status", "incomplete"),
            "an item missing at the end": last("output", EVENTS[-1]["response"]["output"][:-1]),
            "two ends": lambda events: numbered([*events, copy.deepcopy(events[-1])]),
            "an unknown event": put("response.output_text.delta", "type", "response.output_text.piece"),
        }
        for name, change in faults.items():
            with self.subTest(name), self.assertRaises((script.Wrong, KeyError, TypeError)):
                script.read_strictly(blocks(fault(change)))
        with self.assertRaises(script.Wrong):
            named = blocks(EVENTS)
            script.read_strictly([(None, named[0][1]), *named[1:]])

    def test_what_codex_would_drop_is_found(self):
        def item(n, **more):
            events = copy.deepcopy(EVENTS)
            done = events[at(events, "response.output_item.done", n)]["item"]
            for name, value in more.items():
                done[name] = value
                if value is None:
                    del done[name]
            return events

        def end(kind, **more):
            events = copy.deepcopy(EVENTS)
            events[-1]["type"] = kind
            events[-1]["response"].update(more)
            return events

        def usage(name):
            events = copy.deepcopy(EVENTS)
            del events[-1]["response"]["usage"][name]
            return events

        for name, events in {
            "reasoning without a summary": item(0, summary=None), "a message without a role": item(1, role=None),
            "a call without its call_id": item(2, call_id=None), "arguments as an object": item(2, arguments={}),
            "an id without a prefix": item(1, id="abc"), "an unknown item": item(1, type="note"),
            "no end": copy.deepcopy(EVENTS)[:-1], "no created": copy.deepcopy(EVENTS)[1:],
            "a failure": end("response.failed", error={"code": "server_error", "message": "a"}),
            "an incomplete answer": end("response.incomplete", incomplete_details={"reason": "max_output_tokens"}),
            "no input_tokens_details": usage("input_tokens_details"), "no total_tokens": usage("total_tokens"),
        }.items():
            with self.subTest(name), self.assertRaises((script.Wrong, KeyError)):
                script.codex_reads(blocks(events))


class Replies(script.Check):
    """A check whose server is a function from the body to (status, media type, text)."""

    def __init__(self, answer, scripted=True):
        self.url, self.model, self.scripted, self.token, self.notes, self.answer = "", "m", scripted, None, [], answer

    def post(self, body):
        status, kind, text = self.answer(body)
        return script.client.Reply(status, kind, text.encode(), 0)


def stream(events):
    return 200, "text/event-stream; charset=utf-8", "".join(f"event: {n}\ndata: {d}\n\n" for n, d in blocks(events))


def run(check, *names):
    said = []
    return script.run(check, names, say=said.append), "\n".join(said)


class Checks(unittest.TestCase):
    def test_a_right_server_passes_and_a_wrong_one_does_not(self):
        self.assertEqual(run(Replies(lambda body: stream(EVENTS)), "order", "tools")[0], [])
        # The same answers do not pass where the model is judged: it never says what the tools said.
        failed, said = run(Replies(lambda body: stream(EVENTS), scripted=False), "order", "tools")
        self.assertEqual(failed, ["order", "tools"], said)
        for name, reply in {"a 404": (404, "application/json", "{}"), "another type": (200, "application/json", "{}"),
                            "no text": (200, "text/event-stream", "")}.items():
            with self.subTest(name):
                self.assertEqual(run(Replies(lambda body: reply), "order")[0], ["order"])

    def test_a_field_that_is_taken_and_not_done_is_found(self):
        def refuse(body):
            known = {"previous_response_id": "previous_response_id", "tool_choice": "tool_choice", "background": "background", "text": "text.format",
                     "tools": "tools.0"}
            name = next((name for name in known if name in body), None)
            param = known.get(name)
            if isinstance(body["input"], int):
                param = "body.input"
            elif isinstance(body["input"], list):
                param = "input.0"
            effort = (body.get("reasoning") or {}).get("effort")
            if effort:
                param = "body.reasoning.effort" if effort == "extreme" else None
            error = {"error": {"message": f"unsupported value: '{effort}'", "param": param, "code": 400}}
            return 400, "application/json", json.dumps(error)

        self.assertEqual(run(Replies(refuse), "refusals")[0], [])
        for ignored in ("previous_response_id", "tool_choice", "text", "background", "tools", "reasoning"):
            with self.subTest(ignored):
                answer = lambda body: (200, "application/json", "{}") if ignored in body else refuse(body)
                self.assertEqual(run(Replies(answer), "refusals")[0], ["refusals"])

    def test_a_field_that_steers_and_is_ignored_is_found(self):
        """A server that does what is asked passes, and one that takes a field and ignores it does not."""
        def answer(ignores):
            def reply(body):
                body = {k: v for k, v in body.items() if k not in ignores}
                whole = {"id": "resp_1", "status": "in_progress", "output": []}
                events = [{"type": "response.created", "response": dict(whole)}, {"type": "response.in_progress", "response": dict(whole)}]
                whole.update({k: v for k, v in body.items() if k in ("text", "top_logprobs", "presence_penalty", "frequency_penalty")})
                spent = min(body.get("thinking_token_budget", 9), 9)
                whole["usage"] = {"output_tokens_details": {"reasoning_tokens": spent}}
                if body.get("tool_choice"):
                    item = {"id": "fc_1", "type": "function_call", "call_id": "call_1", "name": "count", "namespace": "mcp__stock"}
                    events += [{"type": "response.output_item.added", "item": {**item, "arguments": ""}},
                               {"type": "response.function_call_arguments.delta", "delta": "{}"},
                               {"type": "response.function_call_arguments.done", "arguments": "{}"},
                               {"type": "response.output_item.done", "item": {**item, "arguments": "{}"}}]
                    done = {**item, "arguments": "{}"}
                else:
                    text = '{"article": "ABC-200", "pieces": 417}' if "text" in body else "Hello"
                    bare = {"token": text, "logprob": -0.5}
                    of = lambda one: [{**one, "top_logprobs": [one] * body.get("top_logprobs", 0)}] if body.get("include") else []
                    item = {"id": "msg_1", "type": "message"}
                    part = {"type": "output_text", "text": text, "logprobs": of({**bare, "bytes": list(text.encode())})}
                    done = {**item, "content": [part]}
                    events += [{"type": "response.output_item.added", "item": {**item, "content": []}},
                               {"type": "response.content_part.added", "content_index": 0, "part": {**part, "text": "", "logprobs": []}},
                               {"type": "response.output_text.delta", "delta": text, "logprobs": of(bare)},
                               {"type": "response.output_text.done", "text": text},
                               {"type": "response.content_part.done", "part": part},
                               {"type": "response.output_item.done", "item": done}]
                for event in events[2:]:
                    event.update(output_index=0, item_id=item["id"])
                events.append({"type": "response.completed", "response": {**whole, "status": "completed", "output": [done]}})
                return stream(numbered(events))
            return reply

        for scripted in (True, False):
            failed, said = run(Replies(answer(()), scripted), "steered")
            self.assertEqual(failed, [], said)
        for ignored in ("text", "tool_choice", "include", "top_logprobs", "thinking_token_budget", "presence_penalty", "frequency_penalty"):
            with self.subTest(ignored):
                self.assertEqual(run(Replies(answer((ignored,))), "steered")[0], ["steered"])

    def test_reasoning_that_is_lost_is_found(self):
        def answer(keeps):
            def reply(body):
                if body["stream"]:
                    return stream(EVENTS)
                thought = [item for item in body["input"] if item["type"] == "reasoning"]
                count = 100 + sum(5 for item in thought if item.get("content") and keeps)
                return 200, "application/json", json.dumps({"usage": {"input_tokens": count}})
            return reply
        self.assertEqual(run(Replies(answer(True)), "replay")[0], [])
        self.assertEqual(run(Replies(answer(False)), "replay")[0], ["replay"])

    def test_a_prompt_that_is_too_long_needs_the_code(self):
        for code, failed in (("context_length_exceeded", []), (400, ["too_long"])):
            error = json.dumps({"error": {"message": "a", "param": "input", "code": code}})
            self.assertEqual(run(Replies(lambda body: (400, "application/json", error)), "too_long")[0], failed)


if __name__ == "__main__":
    unittest.main()
