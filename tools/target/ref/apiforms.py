"""The API forms of the soak: requests that ask for a form of the answer, how they are asked and judged. Answers forced into JSON, forced calls, /v1/responses, logprobs, penalties, several answers, a limit of the
reasoning. Standard library only, so that soak.py can use it on the target and in the
reference image.

One request at a time, the kinds of KINDS in turn. Most of them say in their prompt how many pieces of an article there are,
with a code made up for that request, and ask for it back in the form. What is judged of every answer (`fault`) is the form,
which the server holds whatever the model is: the status, how the answer ended, the JSON against its schema, one call of the
right tool, two answers, scores for every token, the reasoning within its limit, the events of a stream. Whether the values
are those of the prompt is the work of the model, which may slip: `right` says so of each answer, and rule 12 asks a share.

An answer that ran into its limit of tokens says so (`length`, `incomplete`): that is no fault, and it is not counted as
answered in full either, so a kind that never gets to its end is seen by its count.

The prompts are far below a block of the store (2,048 tokens): they restore nothing, leave no block, and never go through the
second card.
"""
import http.client
import json
import math
import time
import urllib.parse

import speed

CHAT, RESPONSES = "/v1/chat/completions", "/v1/responses"
KINDS = ("responses-text", "responses-schema", "chat-schema", "chat-schema-thinking", "chat-object", "chat-named", "chat-required",
         "responses-tool", "chat-several", "chat-penalties", "chat-budget", "chat-leaves", "chat-refused")
# The kinds that a form holds (rllm:formed_requests_total), and those with a field beside it (rllm:extras_requests_total). The
# server counts both by the answer.
FORMED = ("responses-schema", "chat-schema", "chat-schema-thinking", "chat-object", "chat-named", "chat-required", "responses-tool",
          "chat-leaves")
EXTRAS = ("chat-several", "chat-penalties", "chat-budget")
THINKING = ("responses-text", "chat-schema-thinking", "chat-budget")
STREAMED = ("responses-text", "responses-tool", "chat-leaves")
MOST_TOKENS = 400                       # no answer that is asked for here is half as long
MOST_THINKING = 2000                    # reasoning with the effort low, and the answer
ANSWERS = 2                             # `n`
TOP = 3                                 # `top_logprobs`
BUDGET = 16                             # `thinking_token_budget`
SLACK = 1e-3                            # a score above 0 by no more than this is rounding (tools/api/sampling_check.py)
LEAVE_AFTER = 16                        # events with text before the client leaves
SHELVES = ("north", "south", "east", "west")

STOCK = {"type": "object", "properties": {"article": {"type": "string"}, "pieces": {"type": "integer"}, "shelf": {"enum": list(SHELVES)}},
         "required": ["article", "pieces", "shelf"], "additionalProperties": False}
BOOK = {"type": "object", "properties": {"article": {"type": "string"}, "pieces": {"type": "integer"}},
        "required": ["article", "pieces"], "additionalProperties": False}
CLEAR = {"type": "object", "properties": {"shelf": {"enum": list(SHELVES)}}, "required": ["shelf"], "additionalProperties": False}
TOOLS = {"book_article": ("Books pieces of an article into the stock.", BOOK), "clear_shelf": ("Takes everything off a shelf.", CLEAR)}
# At least 200 tokens: a client that leaves after LEAVE_AFTER of them leaves in the middle.
NUMBERS = {"type": "object", "properties": {"numbers": {"type": "array", "items": {"type": "integer"}, "minItems": 100, "maxItems": 200}},
           "required": ["numbers"], "additionalProperties": False}
# Not supported (crates/rllm-server/tests/constrain.rs asks the same): a 400 that names it.
REFUSED_NAME = "multipleOf"
REFUSED = {"type": "object", "properties": {"pieces": {"type": "integer", REFUSED_NAME: 5}}}


def fact(rng):
    """What a request is about: an article with a code of its own, its pieces and its shelf."""
    code = "".join(rng.choice("BCDFGHJKLMNPRSTVWXZ") for _ in range(3)) + f"-{rng.randrange(1000, 10_000)}"
    return dict(article=code, pieces=rng.randrange(11, 990), shelf=rng.choice(SHELVES))


def body_of(kind, about, seed):
    """(path, body) of a request. Its fields are those that tools/api/constrain_check.py, sampling_check.py and
    responses_check.py ask of a live server."""
    says = f"Stock note: article {about['article']}, {about['pieces']} pieces, shelf {about['shelf']}."
    fill = says + " Give the article, the pieces and the shelf of the note."
    book = says + " Book these pieces of the article with the tool."
    think = kind in THINKING
    most, effort = (MOST_THINKING, "low") if think else (MOST_TOKENS, "none")
    named = dict(type="function", name="book_article")
    if kind.startswith("responses-"):
        body = dict(model=speed.model_name(), temperature=0, store=False, max_output_tokens=most, reasoning={"effort": effort}, stream=kind in STREAMED)
        if kind == "responses-text":
            body["input"] = says + " Which article is it? Answer with its code and nothing else."
        elif kind == "responses-schema":
            body.update(input=fill, text={"format": dict(type="json_schema", name="stock", strict=True, schema=STOCK)})
        elif kind == "responses-tool":
            tools = [dict(type="function", name=name, description=what, parameters=p) for name, (what, p) in TOOLS.items()]
            body.update(input=book, tools=tools, tool_choice=named, parallel_tool_calls=False)
        else:
            raise ValueError(f"no such kind: {kind}")
        return RESPONSES, body

    def form(schema):
        return {"type": "json_schema", "json_schema": dict(name="answer", strict=True, schema=schema)}
    body, text = dict(model=speed.model_name(), temperature=0, max_tokens=most, reasoning_effort=effort), fill
    if kind in ("chat-schema", "chat-schema-thinking"):
        body["response_format"] = form(STOCK)
    elif kind == "chat-object":
        text = fill + " Answer with one JSON object with the keys article, pieces and shelf."
        body["response_format"] = {"type": "json_object"}
    elif kind in ("chat-named", "chat-required"):
        text = book
        body["tools"] = [dict(type="function", function=dict(name=name, description=what, parameters=p)) for name, (what, p) in TOOLS.items()]
        body.update(tool_choice={"type": "function", "function": {"name": named["name"]}} if kind == "chat-named" else "required",
                    parallel_tool_calls=False)
    elif kind == "chat-several":
        text = f"Write one short sentence that tells a customer that article {about['article']} is in stock."
        body.update(temperature=1, seed=seed, n=ANSWERS, logprobs=True, top_logprobs=TOP)
    elif kind == "chat-penalties":
        text = f"Write about 60 words on how to paint a wall that faces {about['shelf']}."
        body.update(presence_penalty=0.5, frequency_penalty=0.5, repetition_penalty=1.1)
    elif kind == "chat-budget":
        text = f"Is {about['pieces']} a prime number? Think, then answer in one short sentence."
        body.update(reasoning_effort="high", thinking_token_budget=BUDGET)
    elif kind == "chat-leaves":
        text = "Give the whole numbers from 1 to 150 in order."
        body.update(max_tokens=MOST_THINKING, response_format=form(NUMBERS), stream=True)
    elif kind == "chat-refused":
        body["response_format"] = form(REFUSED)
    else:
        raise ValueError(f"no such kind: {kind}")
    return CHAT, dict(body, messages=[{"role": "user", "content": text}])


# ---- What came back. Both readers give the same: `choices` and the numbers of the usage.


def fine(score):
    return isinstance(score, (int, float)) and math.isfinite(score) and score <= SLACK


def scores_of(content):
    """Of the `logprobs.content` of a chat: how many tokens, the fewest of the likeliest beside one of them, and how many tokens
    have a score that is none."""
    return dict(tokens=len(content), fewest=min((len(one["top_logprobs"]) for one in content), default=0),
                wrong=sum(not all(fine(x["logprob"]) for x in (one, *one["top_logprobs"])) for one in content))


def read_chat(reply):
    usage, choices = reply.get("usage") or {}, []
    for one in reply["choices"]:
        message, scores = one["message"], one.get("logprobs")
        choices.append(dict(index=one["index"], finish=one["finish_reason"], text=message.get("content") or "",
                            thought=len(message.get("reasoning") or ""),
                            calls=[[c["function"]["name"], c["function"]["arguments"]] for c in message.get("tool_calls") or []],
                            scores=scores_of(scores["content"]) if scores else None))
    return dict(choices=choices, reported=usage.get("prompt_tokens"), tokens=usage.get("completion_tokens"),
                cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                reasoning=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"))


def read_response(whole):
    """An answer object of /v1/responses. `finish` is its status, `why` what made it incomplete."""
    usage, items = whole.get("usage") or {}, whole["output"]

    def text(kind):
        return "".join(part.get("text", "") for item in items if item["type"] == kind for part in item.get("content") or [])
    return dict(choices=[dict(index=0, finish=whole["status"], text=text("message"), thought=len(text("reasoning")),
                              calls=[[item["name"], item["arguments"]] for item in items if item["type"] == "function_call"], scores=None)],
                why=(whole.get("incomplete_details") or {}).get("reason"), reported=usage.get("input_tokens"),
                tokens=usage.get("output_tokens"), cached=(usage.get("input_tokens_details") or {}).get("cached_tokens") or 0,
                reasoning=(usage.get("output_tokens_details") or {}).get("reasoning_tokens"))


ENDS = ("response.completed", "response.incomplete", "response.failed")
TEXTS = {"reasoning": "response.reasoning_text.", "message": "response.output_text.", "function_call": "response.function_call_arguments."}
PARTS = ("response.content_part.added", "response.content_part.done")


def disorder(events):
    """What is out of order in the events of a Responses stream, [(name, data)], or None: each numbered and in its place, the
    deltas saying what their item says at its end, and the last answer object with the same items (after read_strictly of
    tools/api/responses_check.py)."""
    kinds = [data.get("type") for _, data in events]
    for n, (name, data) in enumerate(events):
        if name != data.get("type"):
            return f"event {n} is named {name} and of the type {data.get('type')}"
        if data.get("sequence_number") != n:
            return f"event {n} has the number {data.get('sequence_number')}"
    if kinds[:2] != ["response.created", "response.in_progress"]:
        return f"it begins with {kinds[:2]}"
    ends = [k for k in kinds if k in ENDS]
    if len(ends) != 1 or kinds[-1] != ends[0]:
        return f"it has {len(ends)} last events and ends with {kinds[-1]}"
    items, item, said = [], None, ""
    for kind, (_, data) in zip(kinds[2:-1], events[2:-1]):
        if kind == "response.in_progress":
            # What the server says while nothing else comes, as in the queue (Writer::alive of openai/responses/events.rs).
            continue
        if data.get("output_index") != len(items):
            return f"{kind} of item {data.get('output_index')}, not {len(items)}"
        if kind == "response.output_item.added":
            if item is not None:
                return "an item begins inside another"
            item, said = data["item"], ""
            if item["type"] not in TEXTS:
                return f"an item of the type {item['type']}"
        elif item is None:
            return f"{kind} outside an item"
        elif kind == TEXTS[item["type"]] + "delta":
            said += data["delta"]
        elif kind == TEXTS[item["type"]] + "done":
            if data["arguments" if item["type"] == "function_call" else "text"] != said:
                return f"{kind} is not what its deltas say"
        elif kind == "response.output_item.done":
            whole = data["item"]
            text = whole["arguments"] if whole["type"] == "function_call" else "".join(part["text"] for part in whole["content"])
            if (whole["id"], whole["type"], text) != (item["id"], item["type"], said):
                return "an item that is done is not that of its events"
            items.append(whole)
            item = None
        elif kind not in PARTS:
            return f"{kind} in an item of the type {item['type']}"
    last = events[-1][1]["response"]
    if kinds[-1] != f"response.{last['status']}":
        return f"{kinds[-1]} with the status {last['status']}"
    if last["status"] != "failed" and (item is not None or last["output"] != items):
        return "the last answer object has other items than the stream"
    return None


def blocks(response):
    """(name or None, data) of every event of a stream, as they come. A comment (keep-alive) is none."""
    name, data = None, []
    while line := response.readline():
        line = line.rstrip(b"\r\n")
        if line.startswith(b"event:"):
            name = line[6:].strip().decode()
        elif line.startswith(b"data:"):
            data.append(line[5:].strip())
        elif not line:
            if data:
                yield name, b"\n".join(data)
            name, data = None, []


def read_and_leave(response, out):
    """A stream of a chat until LEAVE_AFTER of its events had text: `ask` then closes the connection. An answer that ends before
    is a whole one."""
    text, finish = "", None
    for _, data in blocks(response):
        if data == b"[DONE]":
            out["done"] = True
            break
        event = json.loads(data)
        if event.get("error") is not None:
            out["error"] = f"stream error: {event['error']}"
            break
        for choice in event.get("choices") or []:
            piece = choice["delta"].get("content") or ""
            out["events"] += bool(piece)
            text, finish = text + piece, choice.get("finish_reason") or finish
        if out["events"] >= LEAVE_AFTER:
            out["cut_at"] = time.time()
            break
    if not out["done"] and out["cut_at"] is None and not out["error"]:
        out["error"] = f"the stream ended after {out['events']} events without [DONE]"
    out["choices"] = [dict(index=0, finish=finish, text=text, thought=0, calls=[], scores=None)]


def ask(url, kind, about, seed, headers, timeout=900):
    """One request. A dict: t, t_end, status, error (None when an answer came), done (a whole one), cut_at (when the client
    left), order (what `disorder` says of a stream of /v1/responses), events (of a stream), and what the readers give."""
    out = dict(t=time.time(), status=None, error=None, done=False, cut_at=None, order=None, events=0, choices=[], why=None,
               reported=None, cached=None, tokens=None, reasoning=None)
    path, body = body_of(kind, about, seed)
    u = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    response = None
    try:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **headers})
        response = conn.getresponse()
        out["status"] = response.status
        if response.status != 200:
            out["error"] = response.read()[:2000].decode(errors="replace")
        elif not body.get("stream"):
            out.update((read_chat if path == CHAT else read_response)(json.loads(response.read())), done=True)
        elif path == CHAT:
            read_and_leave(response, out)
        else:
            events = [(name, json.loads(data)) for name, data in blocks(response)]
            out["events"] = len(events)
            last = events[-1][1] if events else {}
            if last.get("type") in ENDS:
                out.update(read_response(last["response"]), done=True, order=disorder(events))
            else:
                out["error"] = f"the stream ended after {len(events)} events without its last one, with {last.get('type')}"
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        if response is not None:
            response.close()
        conn.close()
    out["t_end"] = time.time()
    return out


# ---- The judgement, from a row of requests.jsonl: what was asked and what came, never a verdict in the row.


def misfit(schema, value, at="the answer"):
    """Where a value does not fit a schema of this file, or None. It knows the keywords that are used here and no others."""
    kind = schema.get("type")
    if kind and (isinstance(value, bool) or not isinstance(value, {"object": dict, "array": list, "string": str, "integer": int}[kind])):
        return f"{at} is no {kind}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{at} is none of {', '.join(schema['enum'])}"
    if kind == "object":
        listed = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in value:
                return f"{at} lacks {name}"
        for name, inner in value.items():
            if name in listed:
                if why := misfit(listed[name], inner, name):
                    return why
            elif schema.get("additionalProperties") is False:
                return f"{at} has {name[:40]!r}, which the schema has not"
    if kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf):
            return f"{at} has {len(value)} items"
        return next((why for one in value if (why := misfit(schema["items"], one, f"an item of {at}"))), None)
    return None


def misfit_text(schema, text, at):
    """The same of a JSON text."""
    try:
        value = json.loads(text)
    except ValueError:
        return f"{at}: no JSON: {text[:60]!r}"
    return misfit(schema, value, at)


FORMS = {"responses-schema": STOCK, "chat-schema": STOCK, "chat-schema-thinking": STOCK, "chat-object": {"type": "object"}, "chat-leaves": NUMBERS}
CALLS = {"chat-named": ("book_article",), "responses-tool": ("book_article",), "chat-required": tuple(TOOLS)}
CUT = ("length", "incomplete")


def cut(row):
    """Whether an answer of the row says that it ran into its limit of tokens."""
    return any(choice["finish"] in CUT for choice in row["choices"])


def fault(row):
    """What is wrong with the form of an answer (a row of requests.jsonl), or None."""
    kind, error = row["kind"], row["error"] or ""
    if kind == "chat-refused":
        if row["status"] != 400:
            return f"HTTP {row['status']} for a schema that has to be refused with a 400"
        return None if REFUSED_NAME in error else f"a 400 that does not name {REFUSED_NAME}: {error[:160]}"
    if row["status"] != 200 or error:
        return f"HTTP {row['status']}, {error[:160] or 'no answer'}"
    if kind == "chat-leaves" and row["cut_at"] is not None:
        text = row["choices"][0]["text"].lstrip()
        return None if text.startswith("{") else f"an answer that has to be a JSON object begins with {text[:40]!r}"
    if not row["done"]:
        return "no whole answer"
    if row["order"]:
        return f"the events of the stream: {row['order']}"
    wanted = ANSWERS if kind == "chat-several" else 1
    if [choice["index"] for choice in row["choices"]] != list(range(wanted)):
        return f"{len(row['choices'])} answers, {wanted} asked for"
    if kind != "chat-leaves" and not (isinstance(row["reported"], int) and row["reported"] > 0 and isinstance(row["tokens"], int)):
        return f"a usage of {row['reported']} and {row['tokens']} tokens"
    if kind == "chat-budget" and (row["reasoning"] is None or row["reasoning"] > BUDGET + 1):
        # The token after the last one that is allowed ends the reasoning, and may be counted with it.
        return f"{row['reasoning']} tokens of reasoning, {BUDGET} allowed"
    if kind not in THINKING and (row["reasoning"] or any(choice["thought"] for choice in row["choices"])):
        return f"{row['reasoning']} tokens of reasoning, none asked for"
    if kind == "chat-several":
        scores = [choice["scores"] or dict(tokens=0, fewest=0, wrong=0) for choice in row["choices"]]
        if not all(s["tokens"] for s in scores) or sum(s["tokens"] for s in scores) != row["tokens"]:
            return f"scores for {[s['tokens'] for s in scores]} tokens, the answers have {row['tokens']}"
        if any(s["wrong"] or s["fewest"] < TOP for s in scores):
            return f"scores that are none, or fewer than {TOP} of the likeliest: {scores}"
    return next((why for choice in row["choices"] if (why := fault_of(row, kind, choice))), None)


def fault_of(row, kind, choice):
    finish, calls, text = choice["finish"], choice["calls"], choice["text"]
    if finish in CUT:
        return f"an incomplete answer because of {row['why']!r}" if finish == "incomplete" and row["why"] != "max_output_tokens" else None
    # As OpenAI and vLLM: `stop` for a tool that the request names.
    wanted = "completed" if kind.startswith("responses-") else "tool_calls" if kind == "chat-required" else "stop"
    if finish != wanted:
        return f"the answer ended with {finish!r}, not {wanted!r}"
    if kind in CALLS:
        if len(calls) != 1 or text:
            return f"{len(calls)} calls and {len(text)} characters of text, one call asked for"
        name, arguments = calls[0]
        return misfit_text(TOOLS[name][1], arguments, "the arguments") if name in CALLS[kind] else f"a call of {name[:40]!r}"
    if calls:
        return f"{len(calls)} calls, no tool was given"
    return misfit_text(FORMS[kind], text, "the answer") if kind in FORMS else None


def full(row):
    """Whether a row without a fault shows what its kind is there for: a refusal, a client that left, or a whole answer, with
    reasoning where it was asked for."""
    if row["kind"] == "chat-refused":
        return True
    if row["kind"] == "chat-leaves":
        return row["cut_at"] is not None
    return not cut(row) and (row["kind"] not in THINKING or any(choice["thought"] for choice in row["choices"]))


def right(row):
    """Whether the model did what the prompt says, of a row without a fault: the values of the note, or any words at all where
    none are asked for. None: nothing to tell."""
    kind, about = row["kind"], row["about"]
    if kind in ("chat-refused", "chat-leaves") or cut(row):
        return None
    if kind == "responses-text":
        return about["article"] in row["choices"][0]["text"]
    if kind in CALLS:
        said, keys = json.loads(row["choices"][0]["calls"][0][1]), ("article", "pieces")
    elif kind in FORMS:
        said, keys = json.loads(row["choices"][0]["text"]), ("article", "pieces", "shelf")
    else:
        return all(choice["text"].strip() for choice in row["choices"])
    # A json_object has no schema: 23 and "23" are the same value there.
    return all(str(said.get(key)) == str(about[key]) for key in keys)
