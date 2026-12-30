"""Ask /v1/responses what the Codex CLI asks, and read the answers as Codex and the SDK of OpenAI do.

  NINFER_KEY=... python responses_check.py --url http://127.0.0.1:18082 --model my-model [--image] [--sdk] [--only NAME ...]

Standard library only; --sdk also needs the package `openai`, and reads the same streams with it. Codex itself is not
run. The bodies are those of `build_responses_request` in codex-rs/core/src/client.rs, and the reader follows
`process_responses_event` in codex-rs/codex-api/src/sse/responses.rs, both of rust-v0.180.0, for a model that Codex
does not know. The commands that the model calls for are not run: `made_up` answers them.

--scripted is for the server of the tests, whose answers are fixed: nothing is asked of what they say.
Exit code: 0 all passed, 1 a check failed, 2 the server cannot be reached.

To try Codex itself, in config.toml (the key stays in the environment variable):

  model = "my-model"                    # the --model of the server
  model_provider = "rllm"
  model_context_window = 262144         # Codex takes 272000 for a model it does not know, more than there is
  model_reasoning_effort = "high"       # none, low, high or xhigh; the server refuses medium, minimal and max
  plan_mode_reasoning_effort = "high"   # else the mode Plan asks for medium, whatever the line above says
  web_search = "disabled"               # else it is offered, and the server leaves it out
  show_raw_agent_reasoning = true       # only to see the reasoning, which has no summary here

  [model_providers.rllm]
  name = "rllm"
  base_url = "http://HOST:8082/v1"
  env_key = "NINFER_KEY"
  wire_api = "responses"
"""
import argparse
import base64
import http.client
import json
import struct
import sys
import time
import zlib

import client

PATH = "/v1/responses"
WORD = "kumquat-4417"
# As long as the instructions of Codex (20 kB), so that a kept start of the prompt is worth something.
INSTRUCTIONS = ("You are a coding agent in a terminal. You solve the task with the tools, and you never guess what a file holds.\n"
                + "".join(f"Rule {i}: keep answer number {i} short, and name the file it comes from.\n" for i in range(1, 280)))
EXEC = {"type": "function", "name": "exec_command", "strict": False,
        "description": "Runs a command in a PTY, returning output or a session ID for ongoing interaction.",
        "parameters": {"type": "object", "properties": {
            "cmd": {"type": "string", "description": "Shell command to execute."},
            "workdir": {"type": "string", "description": "Working directory for the command. Defaults to the turn cwd."},
            "yield_time_ms": {"type": "number", "description": "Wait before yielding output."}},
            "required": ["cmd"], "additionalProperties": False}}
STOCK = {"type": "namespace", "name": "mcp__stock", "description": "Tools in the mcp__stock namespace.", "tools": [
    {"type": "function", "name": "count", "strict": False, "description": "Tells how many pieces of an article are in stock.",
     "parameters": {"type": "object", "properties": {"article": {"type": "string"}}, "required": ["article"]}}]}
SEARCH = {"type": "web_search", "external_web_access": False}


class Wrong(Exception):
    """What the server said is not what a client can use."""


def need(right, what):
    if not right:
        raise Wrong(what)


def message(role, text):
    return {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}


def codex_body(model, items, **more):
    """What Codex sends, field for field, when no effort is configured."""
    return {"model": model, "stream": True, "input": [message("developer", INSTRUCTIONS), *items],
            "tools": [EXEC, STOCK, SEARCH], "tool_choice": "auto", "parallel_tool_calls": True,
            "reasoning": {"summary": "auto"}, "store": False, "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": "0199-check", "client_metadata": {"x-codex-installation-id": "check"}, **more}


# Readers

TEXTS = {"reasoning": "response.reasoning_text.", "message": "response.output_text.", "function_call": "response.function_call_arguments."}


def bare(logprobs):
    """The logprobs of an item as the events of its text have them: without the bytes."""
    strip = lambda one: {"token": one["token"], "logprob": one["logprob"]}
    return [{**strip(one), "top_logprobs": [strip(top) for top in one["top_logprobs"]]} for one in logprobs]


def read_strictly(blocks):
    """Reads the (event, data) pairs of a stream as the API reference has them: every event in its place, numbered,
    and the deltas, the `done` events and the last answer object saying the same. Returns that object."""
    need(blocks, "an empty stream")
    events = []
    for n, (name, data) in enumerate(blocks):
        event = json.loads(data)
        need(event.get("type") == name, f"event {n}: named {name}, of the type {event.get('type')}")
        need(event.get("sequence_number") == n, f"event {n}: sequence_number {event.get('sequence_number')}")
        events.append(event)
    need([e["type"] for e in events[:2]] == ["response.created", "response.in_progress"], "it does not begin with created, in_progress")
    last = events[-1]
    ends = [e["type"] for e in events if e["type"] in ("response.completed", "response.incomplete", "response.failed")]
    need(len(ends) == 1 and ends[0] == last["type"], f"it must end with one last event, not with {ends}")
    output, item, part = [], None, None
    for event in events[1:-1]:
        kind = event["type"]
        if kind == "response.in_progress":
            continue
        need(event.get("output_index") == len(output), f"{kind}: output_index {event.get('output_index')}, not {len(output)}")
        if kind == "response.output_item.added":
            need(item is None, "an item is added while another is open")
            item = dict(event["item"])
            need(item["type"] in TEXTS, f"an item of the type {item['type']}")
            continue
        need(item is not None, f"{kind} without an open item")
        if kind == "response.output_item.done":
            need(part is None, "an item is done before its part")
            done = event["item"]
            for name in ("id", "type", "content", "arguments", "name", "call_id", "namespace"):
                need(done.get(name) == item.get(name), f"the {name} of a done item is not that of its events")
            output.append(done)
            item = None
            continue
        need(event.get("item_id") == item["id"], f"{kind}: the item_id of another item")
        if kind == "response.content_part.added":
            need(part is None and event["content_index"] == 0, "a second part")
            part = dict(event["part"])
        elif kind == "response.content_part.done":
            done = event["part"]
            need(part == ({**done, "logprobs": bare(done["logprobs"])} if done.get("logprobs") else done), "a done part is not what its deltas say")
            item["content"], part = [done], None
        elif kind == TEXTS[item["type"]] + "delta":
            if item["type"] == "function_call":
                item["arguments"] += event["delta"]
            else:
                need(part is not None, "a delta before its part")
                part["text"] += event["delta"]
                if event.get("logprobs"):
                    part["logprobs"] = [*part["logprobs"], *event["logprobs"]]
        elif kind == TEXTS[item["type"]] + "done":
            said = event["arguments"] if item["type"] == "function_call" else event["text"]
            need(said == (item["arguments"] if item["type"] == "function_call" else part["text"]), f"{kind} is not what its deltas say")
        else:
            raise Wrong(f"{kind} in an item of the type {item['type']}")
    whole = last["response"]
    need(whole["status"] == last["type"].split(".")[1], f"{last['type']} with the status {whole['status']}")
    need(item is None or whole["status"] == "failed", "the last item is never done")
    need(whole["output"] == output, "the last answer object has other items than the stream")
    return whole


def codex_reads(blocks):
    """What Codex takes from a stream: (items, tokens). Raises where it would drop an item or give up."""
    created, items = False, []
    for _, data in blocks:
        event = json.loads(data)
        kind, item = event["type"], event.get("item")
        if kind == "response.created":
            created = True
        elif kind == "response.output_item.done":
            fields = {"reasoning": {"summary": list}, "message": {"role": str, "content": list},
                      "function_call": {"name": str, "arguments": str, "call_id": str}}.get(item["type"])
            need(fields is not None, f"Codex has no use for an item of the type {item['type']}")
            for name, of in fields.items():
                need(isinstance(item.get(name), of), f"Codex drops a {item['type']} whose {name} is no {of.__name__}")
            head, _, tail = (item.get("id") or "").partition("_")
            need(head and tail, "Codex does not give back an id without a prefix")
            items.append(item)
        elif kind == "response.failed":
            raise Wrong(f"Codex asks again after: {(event['response'].get('error') or {}).get('message')}")
        elif kind == "response.incomplete":
            raise Wrong(f"Codex stops after an incomplete answer: {event['response']['incomplete_details']}")
        elif kind == "response.completed":
            usage = event["response"]["usage"]
            numbers = [event["response"]["id"], usage["input_tokens"], usage["output_tokens"], usage["total_tokens"],
                       usage["input_tokens_details"]["cached_tokens"], usage["output_tokens_details"]["reasoning_tokens"]]
            need(isinstance(numbers[0], str) and all(type(n) is int for n in numbers[1:]), "Codex cannot read the usage")
            need(created, "Codex was never told of the answer")
            return items, usage
    raise Wrong("Codex: stream closed before response.completed")


def codex_keeps(item):
    """An item as Codex gives it back: the fields of its `ResponseItem` (protocol/src/models.rs), so reasoning without its status."""
    return {k: v for k, v in item.items() if (item["type"], k) != ("reasoning", "status")}


# Checks

class Check:
    def __init__(self, url, model, scripted=False):
        self.url, self.model, self.scripted, self.token = url, model, scripted, client.key()
        self.notes = []

    def post(self, body):
        return client.request(self.url, PATH, body, token=self.token)

    def stream(self, body):
        reply = self.post(body)
        need(reply.status == 200, f"HTTP {reply.status}: {client.snip(reply.text, 300)}")
        need(client.media(reply.kind) == "text/event-stream", f"a stream of the type {reply.kind}")
        return client.sse_blocks(reply.text)

    def ask(self, **more):
        return {"model": self.model, "input": "Say hello.", **more}

    # Every check is a method that takes nothing. Its first line says what passes.

    def order(self):
        """a stream has every event of the API reference in its place, and Codex can read it"""
        blocks = self.stream(codex_body(self.model, [message("user", "Say hello in one short sentence.")]))
        whole = read_strictly(blocks)
        items, usage = codex_reads(blocks)
        kinds = [item["type"] for item in items]
        need(kinds and kinds[0] == "reasoning", f"no reasoning first: {kinds}")
        need(items[0].get("content"), "reasoning without its text, so nothing to give back")
        need(usage["output_tokens_details"]["reasoning_tokens"] > 0, "no reasoning tokens")
        need("web_search" not in json.dumps(whole["tools"]), "the answer lists the web search, which is not there")
        need(whole["store"] is False, "the answer says it is stored")
        if not self.scripted:
            need(kinds == ["reasoning", "message"], f"other items than reasoning and a message: {kinds}")

    def whole(self):
        """an answer in one piece has the same form"""
        reply = self.post(self.ask(reasoning={"effort": "none"}))
        need(reply.status == 200, f"HTTP {reply.status}: {client.snip(reply.text, 300)}")
        whole = reply.json()
        need((whole["object"], whole["status"], whole["error"]) == ("response", "completed", None), "not a completed answer")
        need(any(item["type"] == "message" for item in whole["output"]), "no message")
        need(self.scripted or whole["usage"]["output_tokens_details"]["reasoning_tokens"] == 0, "it thinks with the effort none")

    def tools(self):
        """the model calls a tool, reads its result and answers with what stands there; later turns reuse the prompt"""
        def made_up(call):
            if (call["name"], call.get("namespace")) == ("count", "mcp__stock"):
                return "417 pieces"
            need((call["name"], call.get("namespace")) == ("exec_command", None) or self.scripted, f"a call of {call['name']}")
            return f"Exit code: 0\nOutput:\nnotes.txt: the password is {WORD}\n"

        items = [message("user", "The file notes.txt holds a password. Read it with a command. Then ask the stock tool how many "
                                 "pieces of the article ABC-200 there are. Then tell me both.")]
        used, turns = set(), 0
        while True:
            turns += 1
            need(turns <= 8, "no answer after 8 turns")
            blocks = self.stream(codex_body(self.model, items))
            read_strictly(blocks)
            made, usage = codex_reads(blocks)
            cached, total = usage["input_tokens_details"]["cached_tokens"], usage["input_tokens"]
            self.notes.append(f"turn {turns}: {total} tokens read, {cached} of them cached, {usage['output_tokens']} written")
            items += [codex_keeps(item) for item in made]
            calls = [item for item in made if item["type"] == "function_call"]
            for call in calls:
                need(isinstance(json.loads(call["arguments"]), dict), "arguments that are no object")
                used.add(call["name"])
                items.append({"type": "function_call_output", "call_id": call["call_id"], "output": made_up(call)})
            if not calls or (self.scripted and turns == 2):
                break
        if self.scripted:
            return
        text = "".join(part["text"] for item in made if item["type"] == "message" for part in item["content"])
        need(used == {"exec_command", "count"}, f"tools used: {sorted(used)}")
        need(WORD in text and "417" in text, "the last answer lacks what the tools said")

    def replay(self):
        """reasoning given back as Codex does counts in the prompt"""
        ask = [message("user", "Which is larger, 9.11 or 9.9? Think, then answer.")]
        made, _ = codex_reads(self.stream(codex_body(self.model, ask)))
        thought = next(item for item in made if item["type"] == "reasoning")
        rest = [item for item in made if item["type"] == "message"][:1]
        need(rest, "no message")

        def tokens(*reasoning):
            body = codex_body(self.model, [*ask, *reasoning, *rest, message("user", "Thanks.")], stream=False,
                              reasoning={"effort": "none"}, max_output_tokens=1)
            reply = self.post(body)
            need(reply.status == 200, f"HTTP {reply.status}: {client.snip(reply.text, 300)}")
            return reply.json()["usage"]["input_tokens"]

        kept, none = tokens(codex_keeps(thought)), tokens()
        need(kept > none, f"tokens of the prompt: {kept} with the reasoning, {none} without")

    def limit(self):
        """an answer that reaches max_output_tokens is incomplete, and says so"""
        whole = read_strictly(self.stream(self.ask(stream=True, max_output_tokens=5)))
        need(whole["status"] == "incomplete" and whole["incomplete_details"] == {"reason": "max_output_tokens"}, f"status {whole['status']}")
        need(whole["usage"]["output_tokens"] == 5, f"{whole['usage']['output_tokens']} tokens")

    def steered(self):
        """JSON, calls that are asked for, logprobs, penalties and a limit of the reasoning (not with --no-constrain or --no-extras)"""
        def said(**more):
            whole = read_strictly(self.stream(self.ask(stream=True, **more)))
            need(whole["status"] == "completed", f"{sorted(more)}: {whole['status']}")
            return whole, [item for item in whole["output"] if item["type"] != "reasoning"]

        format = {"type": "json_schema", "name": "stock", "strict": True, "schema": {
            "type": "object", "properties": {"article": {"enum": ["ABC-200", "ABC-300"]}, "pieces": {"type": "integer"}},
            "required": ["article", "pieces"], "additionalProperties": False}}
        whole, items = said(input="There are 417 pieces of the article ABC-200 in stock.", text={"format": format})
        need([item["type"] for item in items] == ["message"] and whole["text"]["format"] == format, "text.format: no message, or another format")
        value = json.loads(items[0]["content"][0]["text"])
        need(set(value) == {"article", "pieces"} and value["article"] in ("ABC-200", "ABC-300"), f"text.format: {value}")
        need(self.scripted or value == {"article": "ABC-200", "pieces": 417}, f"text.format: {value}")

        # Of a tool of a namespace its own name is enough.
        for choice, allowed in (("required", {("exec_command", None), ("count", "mcp__stock")}), ({"type": "function", "name": "count"}, {("count", "mcp__stock")})):
            _, items = said(tools=[EXEC, STOCK], tool_choice=choice, parallel_tool_calls=False)
            need([item["type"] for item in items] == ["function_call"], f"tool_choice {choice}: {[item['type'] for item in items]}")
            need((items[0]["name"], items[0].get("namespace")) in allowed, f"tool_choice {choice}: a call of {items[0]['name']}")
            need(isinstance(json.loads(items[0]["arguments"]), dict), "arguments that are no object")

        whole, items = said(include=["message.output_text.logprobs"], top_logprobs=3)
        part = items[0]["content"][0]
        need(whole.get("top_logprobs") == 3 and part["logprobs"], "logprobs: none came")
        need("".join(one["token"] for one in part["logprobs"]).strip() == part["text"].strip(), "logprobs: their tokens are not the text")
        need(all(len(one["top_logprobs"]) == 3 and one["logprob"] <= 0 for one in part["logprobs"]), "logprobs: not three for each token")

        whole, _ = said(thinking_token_budget=4)
        spent = whole["usage"]["output_tokens_details"]["reasoning_tokens"]
        need(spent <= 4, f"thinking_token_budget: {spent} tokens of reasoning, 4 allowed")
        whole, _ = said(presence_penalty=0.5, frequency_penalty=0.25)
        need((whole.get("presence_penalty"), whole.get("frequency_penalty")) == (0.5, 0.25), "penalties: the answer does not repeat them")

    def refusals(self):
        """what is not supported is a 400 that names the field"""
        for param, more in [("previous_response_id", {"previous_response_id": "resp_1"}), ("tool_choice", {"tool_choice": "required"}),
                            ("text.format", {"text": {"format": {"type": "grammar"}}}), ("background", {"background": True}),
                            ("tools.0", {"tools": [{"type": "custom", "name": "apply_patch"}]}),
                            ("input.0", {"input": [{"type": "item_reference", "id": "msg_1"}]}),
                            ("body.input", {"input": 5}), ("body.reasoning.effort", {"reasoning": {"effort": "extreme"}})]:
            reply = self.post(self.ask(**more))
            error = reply.json().get("error") or {}
            need(reply.status == 400 and error.get("param") == param, f"{param}: HTTP {reply.status}, param {error.get('param')}")
        for effort in ("minimal", "medium", "max"):
            reply = self.post(self.ask(reasoning={"effort": effort}))
            need(reply.status == 400 and effort in reply.json()["error"]["message"], f"effort {effort}: HTTP {reply.status}")

    def too_long(self):
        """a prompt longer than the context has the code by which Codex knows it"""
        reply = self.post(self.ask(input="7 " * 600_000, stream=True))
        code = (reply.json().get("error") or {}).get("code") if reply.status == 400 else None
        need(code == "context_length_exceeded", f"HTTP {reply.status}, code {code}")

    def leave(self):
        """a client that leaves cancels its request"""
        name = "rllm:requests_cancelled_total"
        before = client.metric(self.url, name)
        need(before is not None, f"/metrics has no {name}")
        body = self.ask(stream=True, input="Count from 1 to 5000, one number a line.", ignore_eos=True, max_output_tokens=20000)
        conn, response = client.open_stream(self.url, PATH, body, token=self.token)
        while b".delta" not in (line := response.readline()):
            need(line, "the stream ended before its first text")
        response.close()
        conn.close()
        until = time.time() + 20
        while (client.metric(self.url, name) or 0) <= before:
            need(time.time() < until, "the request still runs after 20 s")
            time.sleep(0.2)

    def image(self):
        """an image of one colour is read, in a message and in the result of a tool"""
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        size, rows = 256, (b"\0" + bytes((220, 20, 20)) * 256) * 256
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
        part = {"type": "input_image", "detail": "high", "image_url": "data:image/png;base64," + base64.b64encode(png).decode()}
        ask = "Which colour is this image? Answer with one English word."
        call = {"type": "function_call", "call_id": "call_1", "name": "view_image", "arguments": "{\"path\": \"a.png\"}"}
        for items in ([{"type": "message", "role": "user", "content": [part, {"type": "input_text", "text": ask}]}],
                      [message("user", "Look at a.png. " + ask), call, {"type": "function_call_output", "call_id": "call_1", "output": [part]}]):
            made, _ = codex_reads(self.stream(codex_body(self.model, items)))
            text = json.dumps([item for item in made if item["type"] == "message"]).lower()
            need(self.scripted or "red" in text, "it does not see red")

    def sdk(self):
        """the package `openai` reads streams and whole answers, and each fits its types"""
        import openai
        from openai.types.responses import Response, ResponseStreamEvent
        from pydantic import TypeAdapter
        self.notes.append(f"openai {openai.__version__}")
        types, whole = TypeAdapter(ResponseStreamEvent), TypeAdapter(Response)
        ours = openai.OpenAI(base_url=self.url + "/v1", api_key=self.token or "none", max_retries=0,
                             http_client=openai.DefaultHttpxClient(trust_env=False))
        body = codex_body(self.model, [message("user", "Use a command to list the files here.")])
        if not hasattr(openai.types.responses, "NamespaceTool"):
            # An older package (1.109.1) has no type for a namespace of tools, which the answer repeats.
            body["tools"] = [EXEC, SEARCH]
            self.notes.append("without a namespace of tools, which this version does not know")
        # The bytes of the server against the types, without the leniency of the client.
        for _, data in self.stream(body):
            types.validate_python(json.loads(data))
        with_calls = {k: v for k, v in body.items() if k not in ("stream", "client_metadata")}
        whole.validate_python(self.post({**with_calls, "stream": False}).json())
        # The fields that steer an answer, which it repeats, and its logprobs.
        steered = self.ask(include=["message.output_text.logprobs"], top_logprobs=2, presence_penalty=0.5,
                           text={"format": {"type": "json_schema", "name": "a", "strict": True, "schema": {
                               "type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}})
        for _, data in self.stream({**steered, "stream": True}):
            types.validate_python(json.loads(data))
        whole.validate_python(self.post(steered).json())
        whole.validate_python(self.post(self.ask(tools=[EXEC], tool_choice={"type": "function", "name": "exec_command"})).json())
        # The client: the events by hand, then its helper, which puts the answer together itself.
        kinds = [event.type for event in ours.responses.create(**with_calls, stream=True)]
        need(kinds[0] == "response.created" and kinds[-1] == "response.completed", f"it reads {kinds[:1]} to {kinds[-1:]}")
        with ours.responses.stream(**with_calls) as stream:
            said = "".join(event.delta for event in stream if event.type == "response.output_text.delta")
            last = stream.get_final_response()
        need(last.output_text == said, "the deltas are not the text of the answer")
        # What it gives back is what a second request takes.
        items = [*with_calls["input"], *(item.to_dict() for item in last.output)]
        items += [{"type": "function_call_output", "call_id": item.call_id, "output": "a.txt"} for item in last.output if item.type == "function_call"]
        again = ours.responses.create(**{**with_calls, "input": items})
        need(again.status == "completed", f"the second answer is {again.status}")
        limited = list(ours.responses.create(model=self.model, input="Say hello.", max_output_tokens=5, stream=True))
        need(limited[-1].type == "response.incomplete", f"the limit ends with {limited[-1].type}")
        try:
            ours.responses.create(model=self.model, input="hi", previous_response_id="resp_1")
        except openai.BadRequestError as e:
            need(e.param == "previous_response_id", f"param {e.param}")
        else:
            raise Wrong("previous_response_id was taken")


ALWAYS = ["order", "whole", "tools", "replay", "limit", "steered", "refusals", "too_long", "leave"]


def run(check, names, say=client.say):
    """Runs the checks by name. Returns the names of those that failed."""
    failed = []
    for name in names:
        check.notes = []
        test = getattr(check, name)
        began = time.time()
        try:
            test()
            said = f"PASS {name}: {test.__doc__}"
        except (Wrong, ValueError, KeyError, TypeError, AttributeError, StopIteration) as e:
            failed.append(name)
            said = f"FAIL {name}: {client.snip(f'{type(e).__name__}: {e}', 600)}"
        say(f"{said} ({time.time() - began:.1f} s)")
        for note in check.notes:
            say(f"     {note}")
    say(f"SUMMARY checks={len(names)} failed={len(failed)}" + (": " + ", ".join(failed) if failed else ""))
    return failed


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--image", action="store_true", help="also send images: the server must have its encoder")
    ap.add_argument("--sdk", action="store_true", help="also read with the package openai")
    ap.add_argument("--scripted", action="store_true", help="the answers are fixed: judge only their form")
    ap.add_argument("--only", nargs="*", default=[], choices=[*ALWAYS, "image", "sdk"])
    a = ap.parse_args(argv)
    names = a.only or [*ALWAYS, *(["image"] if a.image else []), *(["sdk"] if a.sdk else [])]
    try:
        return 1 if run(Check(a.url.rstrip("/"), a.model, a.scripted), names) else 0
    except (OSError, http.client.HTTPException) as e:
        client.say(f"the server cannot be asked: {client.snip(f'{type(e).__name__}: {e}', 300)}")
        return 2


if __name__ == "__main__":
    sys.exit(client.guarded(main))
