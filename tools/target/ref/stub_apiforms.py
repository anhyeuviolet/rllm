"""The API forms of the stand-in servers, for the tests of the soak: no model. It reads the note in the prompt and gives it back in the
form that the body asks for, as rllm-server does. It reads the body alone, never a kind of apiforms.py, and refuses a field that it
does not know, so that a body with a wrong field does not pass here. `how` makes it wrong in one way:

    right     as the server should be
    json      an answer in JSON is cut off in its middle, and says that it ended by itself
    field     an answer lacks the last field of its schema
    calls     a second call
    one       one answer where two are asked for
    taken     a schema that is not supported is answered with 200
    broken    the same with 500
    last      a stream of /v1/responses without its last event
    order     the same with two events in the wrong order
    budget    reasoning without a limit
    scores    no logprobs
    value     another article than that of the note, in every second answer
    fails     HTTP 500 for every request, with the header of the key in the error
"""
import json
import re
import threading

CHAT, RESPONSES = "/v1/chat/completions", "/v1/responses"
TAKEN = {CHAT: {"model", "messages", "temperature", "max_tokens", "reasoning_effort", "response_format", "tools", "tool_choice",
                "parallel_tool_calls", "seed", "n", "logprobs", "top_logprobs", "presence_penalty", "frequency_penalty", "repetition_penalty",
                "thinking_token_budget", "stream"},
         RESPONSES: {"model", "input", "temperature", "max_output_tokens", "reasoning", "store", "stream", "text", "tools", "tool_choice",
                     "parallel_tool_calls"}}
PROMPT = 60
MANY = 150


def is_form(path, body):
    """Whether a request is one of these: the pictures have a list in their message, the other streams an array of tokens."""
    return path == RESPONSES or path == CHAT and isinstance(body["messages"][0]["content"], str)


def unsupported(schema):
    return "multipleOf" in json.dumps(schema)


class Forms:
    def __init__(self, how="right"):
        self.how, self.lock = how, threading.Lock()
        self.counts = dict(formed=0, extras=0, cancelled=0, answers=0)

    def value(self, schema, note):
        """What the note says in the shape of a schema, by the names of its fields."""
        if "numbers" in schema.get("properties", {}):
            return dict(numbers=list(range(1, MANY + 1)))
        names = list(schema.get("properties") or ("article", "pieces", "shelf"))
        if self.how == "field":
            names = names[:-1]
        return {name: note[name] for name in names}

    def reply(self, path, body, headers=None):
        """(status, media type, the pieces of the body as they are sent)."""
        def refuse(status, message):
            return status, "application/json", [json.dumps({"error": {"message": message, "type": "x", "param": None, "code": status}}).encode()]
        chat = path == CHAT
        if self.how == "fails":
            return refuse(500, f"it failed for {dict(headers or {})}")
        if set(body) - TAKEN[path]:
            return refuse(400, f"unknown fields {sorted(set(body) - TAKEN[path])}")
        said = body["messages"][0]["content"] if chat else body["input"]
        found = re.search(r"article (\S+), (\d+) pieces, shelf (\w+)\.", said)
        note = dict(article=found[1], pieces=int(found[2]), shelf=found[3]) if found else {}
        effort = body["reasoning_effort"] if chat else body["reasoning"]["effort"]
        if effort not in ("none", "low", "high"):
            return refuse(400, f"no effort {effort}")
        given = body.get("response_format") if chat else (body.get("text") or {}).get("format")
        schema = None
        if given:
            schema = {"type": "object"} if given["type"] == "json_object" else given["json_schema"]["schema"] if chat else given["schema"]
        if schema and unsupported(schema) and self.how != "taken":
            return refuse(500 if self.how == "broken" else 400, "`response_format` is not supported: at #/properties/pieces: `multipleOf` is not supported")
        count, extras = body.get("n", 1), {"logprobs", "presence_penalty", "thinking_token_budget"} & set(body)
        if count > 1 and not body["temperature"]:
            return refuse(400, "n must be 1 when using greedy sampling")
        with self.lock:
            self.counts["answers"] += count
            self.counts["formed"] += count * bool(schema or body.get("tool_choice"))
            self.counts["extras"] += count * bool(extras)
            if self.how == "value" and note and self.counts["answers"] % 2:
                note["article"] = "XXX-0000"
        thought = "" if effort == "none" else "The note says it. " * 8
        spent = len(thought.split())
        budget = body.get("thinking_token_budget")
        if budget is not None and self.how != "budget":
            spent = min(spent, budget)
            thought = " ".join(thought.split()[:spent])
        calls, text = [], ""
        if body.get("tool_choice"):
            tools = {t["name"]: t["parameters"] for t in (one["function"] if chat else one for one in body["tools"])}
            choice = body["tool_choice"]
            name = next(iter(tools)) if choice == "required" else choice["function"]["name"] if chat else choice["name"]
            arguments = json.dumps(self.value(tools[name], note))
            calls = [(name, arguments[:-3] if self.how == "json" else arguments)] * (2 if self.how == "calls" else 1)
        elif schema:
            text = json.dumps(self.value(schema, note))
            text = text[:-3] if self.how == "json" else text
        else:
            text = f"It is {note['article']}." if note else "One sentence, as was asked for."
        tokens = spent + 8
        if not chat:
            pieces = list(self.events(thought, text, calls, tokens, spent))
            if body.get("stream"):
                pieces = pieces[:-1] if self.how == "last" else pieces
                if self.how == "order":
                    pieces[3], pieces[4] = pieces[4], pieces[3]
                return 200, "text/event-stream", [f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in pieces]
            return 200, "application/json", [json.dumps(pieces[-1]["response"]).encode()]
        if body.get("stream"):
            def chunk(delta, finish=None):
                return b"data: " + json.dumps(dict(choices=[dict(index=0, delta=delta, finish_reason=finish)])).encode() + b"\n\n"
            words = re.findall(r"\S+\s*", text)
            return 200, "text/event-stream", [b": keep-alive\n\n", chunk(dict(role="assistant", content="")), *(chunk(dict(content=w)) for w in words),
                                              chunk({}, "stop"), b"data: [DONE]\n\n"]
        finish = "tool_calls" if body.get("tool_choice") == "required" else "stop"
        one = dict(token="a", logprob=-.5, bytes=[97], top_logprobs=[dict(token=c, logprob=-.5 - i, bytes=[97 + i]) for i, c in enumerate(
            "abcdefgh"[:body.get("top_logprobs", 0)])])
        scores = dict(content=[one] * tokens) if body.get("logprobs") and self.how != "scores" else None
        message = dict(role="assistant", content=text or ("" if calls else None), reasoning=thought or None)
        if calls:
            message["tool_calls"] = [dict(id=f"call_{i}", type="function", function=dict(name=n, arguments=a)) for i, (n, a) in enumerate(calls)]
        choices = [dict(index=i, message=message, logprobs=scores, finish_reason=finish) for i in range(1 if self.how == "one" else count)]
        usage = dict(prompt_tokens=PROMPT, completion_tokens=tokens * len(choices), prompt_tokens_details=dict(cached_tokens=0),
                     completion_tokens_details=dict(reasoning_tokens=spent * len(choices)))
        return 200, "application/json", [json.dumps(dict(object="chat.completion", choices=choices, usage=usage)).encode()]

    @staticmethod
    def events(thought, text, calls, tokens, spent):
        """The events of an answer of /v1/responses, the last one with the whole of it."""
        number, output = [-1], []

        def event(kind, **more):
            number[0] += 1
            return dict(type=kind, sequence_number=number[0], **json.loads(json.dumps(more)))
        whole = dict(id="resp_1", object="response", status="in_progress", error=None, incomplete_details=None, output=output, usage=None)
        yield event("response.created", response=whole)
        yield event("response.in_progress", response=whole)
        yield event("response.in_progress", response=whole)
        for kind, said, names in ([("reasoning", thought, ("reasoning_text", "reasoning_text"))] if thought else []) + (
                [("message", text, ("output_text", "output_text"))] if text else []):
            at = dict(output_index=len(output), item_id=f"{kind}_{len(output)}")
            item = dict(id=at["item_id"], type=kind, status="in_progress", content=[])
            yield event("response.output_item.added", output_index=len(output), item=item)
            yield event("response.content_part.added", **at, content_index=0, part=dict(type=names[0], text=""))
            for word in re.findall(r"\S+\s*", said):
                yield event(f"response.{names[1]}.delta", **at, content_index=0, delta=word)
            yield event(f"response.{names[1]}.done", **at, content_index=0, text=said)
            part = dict(type=names[0], text=said)
            yield event("response.content_part.done", **at, content_index=0, part=part)
            item = dict(item, status="completed", content=[part])
            yield event("response.output_item.done", output_index=len(output), item=item)
            output.append(item)
        for name, arguments in calls:
            at = dict(output_index=len(output), item_id=f"fc_{len(output)}")
            item = dict(id=at["item_id"], type="function_call", status="in_progress", name=name, call_id="call_1", arguments="")
            yield event("response.output_item.added", output_index=len(output), item=item)
            yield event("response.function_call_arguments.delta", **at, delta=arguments)
            yield event("response.function_call_arguments.done", **at, name=name, arguments=arguments)
            item = dict(item, status="completed", arguments=arguments)
            yield event("response.output_item.done", output_index=len(output), item=item)
            output.append(item)
        whole.update(status="completed", usage=dict(input_tokens=PROMPT, input_tokens_details=dict(cached_tokens=0), output_tokens=tokens,
                                                    output_tokens_details=dict(reasoning_tokens=spent), total_tokens=PROMPT + tokens))
        yield event("response.completed", response=whole)

    def serve(self, handler, path, body):
        """Answers one request through a handler of http.server. A client that left is counted, as the server does."""
        status, media, pieces = self.reply(path, body, handler.headers)
        handler.send_response(status)
        handler.send_header("Content-Type", media)
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.close_connection = True
        try:
            for piece in pieces:
                handler.wfile.write(piece)
        except ConnectionError:
            with self.lock:
                self.counts["cancelled"] += 1

    def metrics(self, labels='engine="0",model_name="m"'):
        """The lines that the server adds from the first such request on."""
        with self.lock:
            counts = dict(self.counts)
        return [f"rllm:{name}_requests_total{{{labels}}} {counts[name]}" for name in ("formed", "extras") if counts[name]]
