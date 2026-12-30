"""Hold a live server to answers in a form. Standard library only.

  NINFER_KEY=... python constrain_check.py --url http://127.0.0.1:18082 [--count 200] [--parallel 3]
                                           [--only object schema tools refused hostile speed] [--out FILE] [--show]

What it asks, half of it with thinking:
  object    `response_format` json_object: every answer is read by json.loads and is an object
  schema    json_schema over the schemas below: every answer fits its schema, by the check in this file
  tools     `tool_choice` required and by name, and `any` and `tool` of /v1/messages: every answer is a call of the
            right tool with arguments that fit its parameters
  refused   schemas that are not supported: HTTP 400 that names the part
  hostile   schemas made to take long, while another answer streams: its longest pause beside them, against its longest
            pause without them
  speed     tokens a second of the same question free, free without drafts, and with a schema

An answer that ran into max_tokens is counted apart and is no failure, but more than one in ten is. The answers go
nowhere: --show prints the first 300 characters of those that are wrong. Exit code: 0 all right, 1 something is wrong,
2 the server cannot be asked.
"""
import argparse
import concurrent.futures
import http.client
import json
import re
import sys
import time
from pathlib import Path

import client

MODEL = "qwen4-35b-a3b"
CHAT, TEXT, MESSAGES = "/v1/chat/completions", "/v1/completions", "/v1/messages"
PARTS = ("object", "schema", "tools", "refused", "hostile", "speed")
PAUSE = 0.050                           # seconds that a schema may hold the others up
CUT = 0.10                              # the share of answers that may end at max_tokens

TEXTS = {"type": "array", "items": {"type": "string"}}
PERSON = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0, "maximum": 150},
          "email": {"type": ["string", "null"]}}, "required": ["name", "age", "email"], "additionalProperties": False}
# (name, schema, question)
SCHEMAS = [
    ("person", PERSON, "Tạo hồ sơ của một nhân viên kho sơn tên Trần Thị Bích, 34 tuổi, chưa có email."),
    ("people", {"type": "array", "items": PERSON, "minItems": 2, "maxItems": 4}, "Bịa hồ sơ của ba nhân viên bán sơn."),
    ("color", {"type": "object", "properties": {"color": {"enum": ["đỏ", "xanh", "vàng"]}, "why": {"type": "string", "maxLength": 200}},
               "required": ["color", "why"]}, "Chọn một màu sơn cho phòng ngủ và nói vì sao."),
    ("score", {"type": "object", "properties": {"score": {"type": "number", "minimum": 0, "maximum": 1}, "label": {"type": "string",
               "minLength": 3, "maxLength": 40}}, "required": ["score", "label"]},
     "Câu này khen hay chê, chấm từ 0 đến 1: 'Sơn lên màu đẹp nhưng giao hàng quá chậm.'"),
    ("tree", {"$defs": {"node": {"type": "object", "properties": {"name": {"type": "string"}, "children": {"type": "array",
              "items": {"$ref": "#/$defs/node"}}}, "required": ["name", "children"]}}, "$ref": "#/$defs/node"},
     "Vẽ cây thư mục của một dự án web nhỏ, sâu ba tầng."),
    ("step", {"type": "object", "properties": {"steps": {"type": "array", "minItems": 1, "maxItems": 6, "items": {"anyOf": [
              {"type": "object", "properties": {"say": {"type": "string"}}, "required": ["say"]},
              {"type": "object", "properties": {"wait_seconds": {"type": "integer", "minimum": 1}}, "required": ["wait_seconds"]}]}}},
              "required": ["steps"]}, "Kịch bản ngắn cho tổng đài: chào khách, chờ 5 giây, rồi xin lỗi vì máy bận."),
    ("counts", {"type": "object", "additionalProperties": {"type": "integer"}}, "Đếm số lần mỗi chữ cái xuất hiện trong từ 'chong tham'."),
    ("code", {"type": "object", "properties": {"code": {"type": "string", "pattern": "^[A-Z]{3}-[0-9]{2,4}$"}, "day": {"type": "string",
              "format": "date"}}, "required": ["code", "day"]}, "Mã hàng là ABC-200, nhập kho ngày 3 tháng 5 năm 2026."),
    ("pair", {"type": "array", "prefixItems": [{"type": "string"}, {"type": "number"}], "minItems": 2, "items": False},
     "Trả về tên thủ đô Việt Nam và dân số tính bằng triệu người."),
    ("nested", {"type": "object", "properties": {"order": {"type": "object", "properties": {"lines": {"type": "array", "minItems": 1,
                "items": {"type": "object", "properties": {"sku": {"type": "string"}, "quantity": {"type": "integer", "minimum": 1}},
                          "required": ["sku", "quantity"], "additionalProperties": False}}, "paid": {"type": "boolean"}},
                "required": ["lines", "paid"]}}, "required": ["order"]},
     "Đơn hàng: 12 thùng ABC-200 và 3 thùng ABC-310, đã thanh toán."),
    ("choice", {"type": "object", "properties": {"kind": {"oneOf": [{"const": "phone"}, {"type": "null"}]}, "value": {}},
                "required": ["kind", "value"]}, "Cách liên lạc là điện thoại, số 0901234567."),
    ("number", {"type": "integer", "exclusiveMinimum": 10}, "17 nhân 23 bằng bao nhiêu? Chỉ trả về số."),
]
RANGE = {"type": "object", "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}}, "required": ["from", "to"]}
# (name, parameters, question)
TOOLS = [
    ("write_file", {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"enum": ["w", "a"]}},
                    "required": ["path", "content"], "additionalProperties": False},
     "Ghi vào /tmp/index.html một trang HTML nhỏ có thẻ <p> và dòng chữ \"Xin chào\"."),
    ("search_stock", {"$defs": {"range": RANGE}, "type": "object", "properties": {"query": {"anyOf": [{"type": "string"}, TEXTS]},
                      "price": {"$ref": "#/$defs/range"}, "limit": {"type": ["integer", "null"]}}, "required": ["query", "price"]},
     "Tìm sơn ABC-200 và ABC-310 giá từ 100000 đến 500000."),
    ("today", {"type": "object", "properties": {}}, "Hôm nay là ngày mấy?"),
]
# (what the message has to name, schema)
REFUSED = [
    ("multipleOf", {"type": "object", "properties": {"a": {"type": "integer", "multipleOf": 5}}}),
    ("not", {"type": "object", "properties": {"a": {"not": {"type": "string"}}}}),
    ("uniqueItems", {**TEXTS, "uniqueItems": True}),
    ("patternProperties", {"type": "object", "patternProperties": {"^a": {}}}),
    ("look ahead", {"type": "string", "pattern": "^(?=a)b"}),
    ("$ref", {"$ref": "https://example.com/schema.json"}),
    ("$ref", {"$ref": "#"}),
    ("never ends", {"type": "object", "properties": {"a": {"$ref": "#"}}, "required": ["a"]}),
]
HOSTILE = [
    {"anyOf": [{"type": "string", "pattern": f"^.*x{i}$"} for i in range(500)]},
    {"anyOf": [{"type": "string", "pattern": f"^[^{i}]*[^a]b{{{i + 1}}}$"} for i in range(60)]},
    {"type": "object", "properties": {f"field_{i}": {"type": "string", "pattern": "a.*b"} for i in range(500)}},
    {"type": "string", "pattern": "(a|b)*a(a|b){18}"},
    {"enum": [f"word {i}" for i in range(100_000)]},
    {"type": "array", "items": {"anyOf": [{"$ref": "#"}] * 8}},
    {"$ref": "#"},
]


def kind_fits(name, value):
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return {"null": value is None, "boolean": isinstance(value, bool), "integer": number and value == int(value), "number": number,
            "string": isinstance(value, str), "array": isinstance(value, list), "object": isinstance(value, dict)}[name]


def same(a, b):
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def misfit(root, schema, value):
    """Where `value` does not fit `schema`, or None. Only the keywords of this file: another one is a mistake here."""
    if schema is True or schema is False:
        return None if schema else "nothing fits false"
    for key, rule in schema.items():
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        fine = True
        if key in ("$defs", "description"):
            pass
        elif key == "$ref":
            target = root
            for step in rule.lstrip("#").split("/")[1:]:
                target = target[step]
            inner = misfit(root, target, value)
            if inner:
                return inner
        elif key == "type":
            fine = any(kind_fits(name, value) for name in (rule if isinstance(rule, list) else [rule]))
        elif key == "enum":
            fine = any(same(one, value) for one in rule)
        elif key == "const":
            fine = same(rule, value)
        elif key == "minimum":
            fine = not number or value >= rule
        elif key == "maximum":
            fine = not number or value <= rule
        elif key == "exclusiveMinimum":
            fine = not number or value > rule
        elif key == "minLength":
            fine = not isinstance(value, str) or len(value) >= rule
        elif key == "maxLength":
            fine = not isinstance(value, str) or len(value) <= rule
        elif key == "pattern":
            fine = not isinstance(value, str) or re.search(rule.replace("$", r"\Z"), value) is not None
        elif key == "format":
            assert rule == "date"
            try:
                time.strptime(value, "%Y-%m-%d")
            except (TypeError, ValueError):
                fine = not isinstance(value, str)
        elif key == "minItems":
            fine = not isinstance(value, list) or len(value) >= rule
        elif key == "maxItems":
            fine = not isinstance(value, list) or len(value) <= rule
        elif key in ("prefixItems", "items"):
            first = schema.get("prefixItems", [])
            pairs = zip(first, value) if key == "prefixItems" else ((rule, v) for v in value[len(first):])
            inner = next((bad for s, v in pairs if (bad := misfit(root, s, v))), None) if isinstance(value, list) else None
            if inner:
                return inner
        elif key == "required":
            fine = not isinstance(value, dict) or all(name in value for name in rule)
        elif key in ("properties", "additionalProperties"):
            listed = schema.get("properties", {})
            for name, v in value.items() if isinstance(value, dict) else ():
                if (name in listed) == (key == "properties"):
                    inner = misfit(root, listed[name] if key == "properties" else rule, v)
                    if inner:
                        return f"{name}: {inner}"
        elif key in ("anyOf", "oneOf"):
            count = sum(misfit(root, one, value) is None for one in rule)
            fine = count == 1 if key == "oneOf" else count > 0
        else:
            raise AssertionError(f"this file does not know {key}")
        if not fine:
            return f"{key} {json.dumps(rule, ensure_ascii=False)[:80]}"
    return None


def user(text):
    return [{"role": "user", "content": text}]


def form(schema):
    return {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}


class Asked:
    """What came of one question: `fine`, `cut` at max_tokens, or `wrong` with why."""

    def __init__(self, name, state, why="", text=""):
        self.name, self.state, self.why, self.text = name, state, why, text


class Server:
    def __init__(self, base, model, token, max_tokens):
        self.base, self.model, self.token, self.max_tokens = base, model, token, max_tokens

    def post(self, path, body, **headers):
        extra = {k.replace("_", "-"): v for k, v in headers.items()}
        return client.request(self.base, path, {"model": self.model, "max_tokens": self.max_tokens, **body}, token=self.token, extra=extra)

    def choice(self, name, path, body):
        """(choice, None) of a whole answer, or (None, Asked) where there is none to judge."""
        reply = self.post(path, body)
        if reply.status != 200:
            return None, Asked(name, "wrong", f"HTTP {reply.status}", reply.text)
        choice = reply.json()["choices"][0]
        if choice["finish_reason"] == "length":
            return None, Asked(name, "cut")
        return choice, None


def effort(i):
    return "low" if i % 2 else "none"


def json_answer(name, text, reason, schema):
    try:
        value = json.loads(text)
    except (TypeError, ValueError) as e:
        return Asked(name, "wrong", f"no JSON: {type(e).__name__}", text or "")
    why = misfit(schema, schema, value)
    if why:
        return Asked(name, "wrong", why, text)
    return Asked(name, "fine") if reason == "stop" else Asked(name, "wrong", f"finish_reason {reason}", text)


def ask_object(server, i):
    question = SCHEMAS[i % len(SCHEMAS)][2] + " Trả lời bằng một đối tượng JSON."
    body = {"response_format": {"type": "json_object"}, "seed": i}
    if i % 8 == 7:
        name, path = "text", TEXT
        body["prompt"] = question + "\n"
    else:
        name, path = "chat " + effort(i), CHAT
        body |= {"messages": user(question), "reasoning_effort": effort(i)}
    choice, other = server.choice(name, path, body)
    if other:
        return other
    text = choice["text"] if path == TEXT else choice["message"]["content"]
    return json_answer(name, text, choice["finish_reason"], {"type": "object"})


def ask_schema(server, i):
    name, schema, question = SCHEMAS[i % len(SCHEMAS)]
    # Another half of each schema in every round of them.
    think = effort(i // len(SCHEMAS) + i)
    choice, other = server.choice(f"{name} {think}", CHAT, {"messages": user(question), "response_format": form(schema), "seed": i,
                                                           "reasoning_effort": think})
    return other or json_answer(f"{name} {think}", choice["message"]["content"], choice["finish_reason"], schema)


def judge_calls(label, calls, wanted):
    """`calls`: (name, arguments). `wanted`: the one tool that may be called, or None for any."""
    if not calls:
        return Asked(label, "wrong", "no call")
    for name, arguments in calls:
        parameters = next((t[1] for t in TOOLS if t[0] == name), None)
        if parameters is None or wanted not in (None, name):
            return Asked(label, "wrong", f"called {name!r}")
        why = misfit(parameters, parameters, arguments)
        if why:
            return Asked(label, "wrong", f"{name}: {why}", json.dumps(arguments, ensure_ascii=False))
    return Asked(label, "fine")


def ask_tools(server, i):
    name, _, question = TOOLS[i % len(TOOLS)]
    think, named, anthropic = effort(i // 12), i // 3 % 2 == 1, i // 6 % 2 == 1
    label = f"{'messages' if anthropic else 'chat'} {'named' if named else 'any'} {think}"
    if anthropic:
        choice = {"type": "tool", "name": name} if named else {"type": "any"}
        body = {"messages": user(question), "tools": [{"name": n, "input_schema": p} for n, p, _ in TOOLS], "tool_choice": choice, "seed": i}
        body |= {"thinking": {"type": "disabled"}} if think == "none" else {"output_config": {"effort": think}}
        reply = server.post(MESSAGES, body)
        if reply.status != 200:
            return Asked(label, "wrong", f"HTTP {reply.status}", reply.text)
        answer = reply.json()
        if answer["stop_reason"] == "max_tokens":
            return Asked(label, "cut")
        if answer["stop_reason"] != "tool_use":
            return Asked(label, "wrong", f"stop_reason {answer['stop_reason']}")
        calls = [(b["name"], b["input"]) for b in answer["content"] if b["type"] == "tool_use"]
    else:
        choice = {"type": "function", "function": {"name": name}} if named else "required"
        tools = [{"type": "function", "function": {"name": n, "parameters": p}} for n, p, _ in TOOLS]
        found, other = server.choice(label, CHAT, {"messages": user(question), "tools": tools, "tool_choice": choice, "seed": i,
                                                   "reasoning_effort": think})
        if other:
            return other
        # vLLM and OpenAI say `stop` for a tool that the request names.
        if found["finish_reason"] != ("stop" if named else "tool_calls"):
            return Asked(label, "wrong", f"finish_reason {found['finish_reason']}")
        try:
            calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in found["message"].get("tool_calls") or []]
        except ValueError:
            return Asked(label, "wrong", "arguments that are no JSON")
    if named and len(calls) > 1:
        return Asked(label, "wrong", f"{len(calls)} calls")
    return judge_calls(label, calls, name if named else None)


def ask_refused(server, i):
    name, schema = REFUSED[i]
    reply = server.post(CHAT, {"messages": user("a"), "response_format": form(schema)})
    if reply.status != 400:
        return Asked(name, "wrong", f"HTTP {reply.status}")
    message = reply.json()["error"]["message"]
    return Asked(name, "fine") if name in message else Asked(name, "wrong", "the message does not name it", message)


def pauses(server, seconds):
    """Seconds between the events of a free answer that streams for at least `seconds`, or [] if it ended before."""
    # Its own end is far away: `ignore_eos` would go on with tokens that have no text, and so no events.
    body = {"model": server.model, "messages": user("Đếm từ 1 đến 20000, mỗi số một dòng, không bỏ số nào, không viết gì khác."),
            "stream": True, "max_tokens": 100_000, "reasoning_effort": "none"}
    conn, response = client.open_stream(server.base, CHAT, body, token=server.token, timeout=60)
    found, last, begun, whole = [], None, None, False
    try:
        if response.status != 200:
            raise OSError(f"HTTP {response.status}")
        while not whole:
            line = response.readline()
            if not line or b"[DONE]" in line:
                break
            if line.startswith(b"data: "):
                now = time.perf_counter()
                begun = begun or now
                found += [now - last] if last else []
                last = now
                whole = now - begun >= seconds
    finally:
        # Both, or the server goes on: the answer holds the connection too.
        response.close()
        conn.close()
    return sorted(found) if whole else []


def hostile(server, say, at_once=2):
    """True if nobody waited much longer beside the hostile schemas than without them."""
    quiet = pauses(server, 15)
    if len(quiet) < 100:
        say("  the stream ended too soon or had too few events to say anything")
        return False
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        beside = pool.submit(pauses, server, 25)
        time.sleep(2)
        begun = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(at_once) as others:
            while time.perf_counter() - begun < 20:
                for schema in HOSTILE:
                    # As many at once as fit beside the stream: what they cost adds up in a step.
                    body = {"messages": user("a"), "response_format": form(schema), "max_tokens": 40, "reasoning_effort": "none"}
                    replies = [others.submit(server.post, CHAT, body) for _ in range(at_once)]
                    bad = [r.status for r in (f.result() for f in replies) if r.status not in (200, 400)]
                    if bad:
                        say(f"  HTTP {bad[0]}")
                        return False
        beside = beside.result()
    if not beside:
        say("  the stream beside the hostile schemas ended too soon")
        return False
    at = lambda times, share: times[int((len(times) - 1) * share)] * 1e3
    for name, times in (("without", quiet), ("beside", beside)):
        say(f"  pauses {name:<8} n={len(times)} median={at(times, .5):.1f} ms p99={at(times, .99):.1f} ms longest={times[-1] * 1e3:.1f} ms")
    # Reading the prompt of each hostile request costs the others a chunk as any prompt does.
    grown = beside[-1] - quiet[-1]
    say(f"  the longest grew by {grown * 1e3:.1f} ms, the limit is {PAUSE * 1e3:.0f}")
    return grown <= PAUSE


def speed(server, say):
    schema = {"type": "object", "properties": {"paragraphs": {**TEXTS, "minItems": 6, "maxItems": 6}}, "required": ["paragraphs"]}
    question = user("Viết sáu đoạn văn về nghề sơn nhà, mỗi đoạn khoảng 80 chữ.")
    plain = {"messages": question, "temperature": 0, "reasoning_effort": "none", "max_tokens": 700}
    server.post(CHAT, {**plain, "max_tokens": 1})
    rates = {}
    for name, more, headers in (("free", {}, {}), ("no drafts", {}, {"x_rllm_mtp": "off"}), ("schema", {"response_format": form(schema)}, {})):
        rate = []
        for _ in range(3):
            reply = server.post(CHAT, {**plain, **more}, **headers)
            if reply.status != 200:
                say(f"  {name}: HTTP {reply.status}")
                return False
            rate.append(reply.json()["usage"]["completion_tokens"] / reply.seconds)
        rates[name] = sorted(rate)[1]
        say(f"  {name:<10} {rates[name]:.1f} tokens/s")
    say(f"  a schema takes {rates['schema'] / rates['no drafts']:.3f} of the speed without drafts")
    return True


def many(ask, server, count, parallel):
    def one(i):
        try:
            return ask(server, i)
        except (OSError, http.client.HTTPException) as e:
            return Asked("?", "wrong", f"{type(e).__name__}: {client.snip(str(e), 200)}")
        except (KeyError, IndexError, TypeError, ValueError) as e:
            return Asked("?", "wrong", f"an answer of another shape: {type(e).__name__}")
    with concurrent.futures.ThreadPoolExecutor(parallel) as pool:
        return list(pool.map(one, range(count)))


def report(part, asked, show, say):
    states = {state: sum(a.state == state for a in asked) for state in ("fine", "cut", "wrong")}
    by_name = {}
    for a in asked:
        by_name.setdefault(a.name, []).append(a.state)
    for name, found in sorted(by_name.items()):
        say(f"  {name:<24} " + " ".join(f"{state}={found.count(state)}" for state in ("fine", "cut", "wrong")))
    for a in [a for a in asked if a.state == "wrong"][:10]:
        say(f"  WRONG {a.name}: {a.why}" + (f" | {client.snip(a.text, 300)!r}" if show and a.text else ""))
    good = states["wrong"] == 0 and states["fine"] > 0 and states["cut"] <= CUT * len(asked)
    say(f"{'OK  ' if good else 'FAIL'} {part}: asked={len(asked)} " + " ".join(f"{k}={v}" for k, v in states.items()))
    return good, {"asked": len(asked), **states, "ok": good}


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default=None, help="the name to ask for; default: the first one of /v1/models")
    ap.add_argument("--count", type=int, default=200, help="questions of each of object, schema and tools")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--only", nargs="*", choices=PARTS, default=list(PARTS))
    ap.add_argument("--out", type=Path, help="keep the numbers, no text of an answer, in this file")
    ap.add_argument("--show", action="store_true", help="print the start of answers that are wrong")
    a = ap.parse_args(argv)
    base, token = a.url.rstrip("/"), client.key()
    say = client.say
    try:
        models = client.request(base, "/v1/models", token=token, timeout=30)
        model = a.model or models.json()["data"][0]["id"]
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError) as e:
        say(f"cannot ask {base}: {type(e).__name__}", file=sys.stderr)
        return 2
    server = Server(base, model, token, a.max_tokens)
    results = {}
    for part, ask in (("object", ask_object), ("schema", ask_schema), ("tools", ask_tools), ("refused", ask_refused)):
        if part in a.only:
            say(f"{part}:")
            count = len(REFUSED) if part == "refused" else a.count
            results[part] = report(part, many(ask, server, count, a.parallel), a.show, say)[1]
    for part, run in (("hostile", hostile), ("speed", speed)):
        if part in a.only:
            say(f"{part}:")
            try:
                good = run(server, say)
            except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
                say(f"  {type(e).__name__}: {client.snip(str(e), 200)}")
                good = False
            say(f"{'OK  ' if good else 'FAIL'} {part}")
            results[part] = {"ok": good}
    good = all(r["ok"] for r in results.values())
    if a.out:
        a.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    say("CONSTRAIN " + ("OK" if good else "FAIL") + " " + " ".join(f"{k}={'ok' if v['ok'] else 'FAIL'}" for k, v in results.items()))
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(client.guarded(main))
