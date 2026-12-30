"""Functional checks of a running rllm (or vLLM) server: does it answer, and is the answer right?

  NINFER_KEY=... python functional_check.py --url http://127.0.0.1:8082 [--only NAME ...] [--list] [--model M]

Standard library only. Needs a real model behind the server (the checks read the answers: Vietnamese text,
the ABC-200 tool call, the capital of Vietnam, a number returned by a tool). Without NINFER_KEY the auth
checks are skipped and the run fails, unless --no-key says that this server has none. Exit code 1 when a check
fails or is skipped. Every line is printed as soon as its check ends, so a lost connection keeps what was measured.

The disconnect checks drop a stream with a reset and wait for vllm:num_requests_running to fall to 0. That gauge
falling does NOT prove that the KV pages were given back: where /metrics has vllm:kv_cache_usage_perc it has to rise
before the cut and to be back, within the same --cancel-wait, after it, and a long-prompt case (--long-tokens, default 88000) is cut before the first event, while the
server is still reading the prompt (its prompt is new each run, and the check fails when an event had already come
back before the cut: raise --long-tokens). The texts the model wrote are counted again with /tokenize and must match
completion_tokens within a few tokens (a piece sent twice or lost fails); without /tokenize the report says
"token recount NOT done".
"""
import argparse
import difflib
import itertools
import random
import select
import http.client
import json
import re
import socket
import struct
import sys
import time
import unicodedata
from pathlib import Path

import client
import measure_sessions
import compare_replies

MODEL = "qwen4-35b-a3b"
FRANCE = [760, 6511, 314, 9338, 369]       # "The capital of France is" with the Qwen4 tokenizer
BAD_TEXT = ("\ufffd", "<|")                # a broken UTF-8 piece, or a special token that leaked into the text
# The share of KV pages in use, under the name that the vLLM in service gives. rllm has it too. Optional.
KV_GAUGE = "vllm:kv_cache_usage_perc"
KV_SAME = 0.001                            # shares this close are the same. One page is less, the least of a session is more
SAMPLES = Path(__file__).resolve().parent.parent / "capture" / "samples"
ASK = [{"role": "user", "content": "Giải thích ngắn gọn (5 câu, tiếng Việt) vì sao sơn chống thấm cần bảo quản nơi khô ráo."}]
STOCK = [{"role": "user", "content": "Kho HN còn bao nhiêu thùng sơn mã ABC-200?"}]
ONE_WORD = [{"role": "user", "content": "Trả lời một từ: thủ đô Việt Nam?"}]
LONG = [{"role": "user", "content": "Viết một bài khoảng 1500 chữ tiếng Việt về cách bảo quản sơn chống thấm trong kho."}]
SCHEMA = {"type": "object", "properties": {"ma_hang": {"type": "string"}, "kho": {"type": "string"}}, "required": ["ma_hang"]}
ABOUT = {"name": "tra_ton_kho", "description": "Tra số lượng tồn kho của một mã hàng"}
TOOLS = [{"type": "function", "function": {**ABOUT, "parameters": SCHEMA}}]
VIET = re.compile("[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)
CJK = re.compile("[぀-ヿ㐀-鿿가-힯]")
CJK_RUN = re.compile(CJK.pattern + "+")    # characters side by side are shown once
# So many of them a Vietnamese answer may hold. At temperature 0 the model puts a Chinese word of one or two
# characters into about one Vietnamese answer in ten, in rllm with either KV format and in vLLM alike (17, 16 and
# 23 of 200 answers): a matter of the model more than of the engine. More than this is an answer that left Vietnamese.
CJK_ALLOWED = 4
SYSTEM = ["x-anthropic-billing-header: cc_version=2.1.351.abc; cc_entrypoint=sdk-cli;",
          "You are a Claude agent, built on Anthropic's Claude Agent SDK.", "CWD: /work\nDate: 2026-12-17"]
ASK_FILE = "Đọc tệp /work/hello.txt bằng công cụ Read rồi cho biết số thùng sơn còn trong kho."
FILE_TEXT = "Kho HN: sơn mã ABC-200 còn 120 thùng."


class Fail(Exception):
    pass


def need(ok, text):
    if not ok:
        raise Fail(text)


def norm(text):
    return unicodedata.normalize("NFC", text or "").lower()


def clean(text, what):
    """No U+FFFD (a UTF-8 piece cut in the middle) and no special token in a text that people read."""
    for bad in BAD_TEXT:
        need(bad not in (text or ""), f"{what} contains {bad!r}")
    return text


class Ctx:
    def __init__(self, base, model, token, wait, max_model_len=262144, long_tokens=88000, rise_wait=30, cut_after=0):
        self.base, self.model, self.token, self.wait = base, model, token, wait
        self.max_model_len, self.long_tokens, self.rise_wait, self.cut_after = max_model_len, long_tokens, rise_wait, cut_after

    def call(self, path, body=None, style="bearer", token="default", extra=None, timeout=600):
        try:
            return client.request(self.base, path, body, self.token if token == "default" else token, style, extra, timeout)
        except (OSError, http.client.HTTPException) as e:
            raise Fail(f"no reply from {path}: {type(e).__name__}")

    def json(self, path, body=None, **kw):
        r = self.call(path, body, **kw)
        need(r.status == 200, f"{path}: HTTP {r.status} {client.snip(r.text, 200)}")
        try:
            return r.json()
        except ValueError:
            raise Fail(f"{path}: the body is not JSON")

    def chat(self, **body):
        return self.json("/v1/chat/completions", {"model": self.model, "temperature": 0, "seed": 1, **body})


def hanoi(text):
    """The one-word answer, near-equal to Hà Nội (punctuation and case aside). 'Hà' alone and 'Hà Nội Nội' are not it."""
    plain = norm(re.sub(r"[^\w\s]", "", text or "")).strip()
    return difflib.SequenceMatcher(None, plain, "hà nội").ratio() >= 0.85


def recounted(ctx, written, completion):
    """What the server wrote, counted again by its own /tokenize, must be about what it charged for. A chunk that
    was sent twice or lost on the way changes the text and not the count. Returns the note for the report."""
    ok, line = client.recount(ctx.base, ctx.token, ctx.model, written, completion)
    need(ok is not False, "the text does not match completion_tokens: " + line)
    return f"; recount: {line}" if ok else f"; token recount NOT done ({line})"


def usage_ok(u, thinking=None, written=""):
    """written: the text (answer and reasoning) the usage is about; the count must be about as long as it."""
    need(isinstance(u, dict), "no usage")
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        need(type(u.get(k)) is int and u[k] >= 0, f"usage.{k} is not a count")
    need(u["prompt_tokens"] > 0 and u["completion_tokens"] > 0, "usage counts are zero")
    need(u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"], "usage.total_tokens is not prompt + completion")
    words = len(written.split())
    need(u["completion_tokens"] >= words // 2, f"completion_tokens {u['completion_tokens']} for {words} words written: the count is too small")
    need(u["completion_tokens"] <= 4 * len(written) + 8, f"completion_tokens {u['completion_tokens']} for {len(written)} characters: the count is too large")
    reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if type(reasoning) is int:
        need(reasoning <= u["completion_tokens"], "reasoning_tokens exceed completion_tokens")
    if thinking is True:
        need(type(reasoning) is int and reasoning > 0, "thinking is on but reasoning_tokens is not above 0")
    if thinking is False:
        need(reasoning in (0, None), "thinking is off but reasoning_tokens is above 0")


def openai_stream(ctx, path, body):
    """Read one whole stream and fold it: text, reasoning, tool calls by index, finish, usage."""
    r = ctx.call(path, {**body, "stream": True, "stream_options": {"include_usage": True}})
    need(r.status == 200, f"stream HTTP {r.status} {client.snip(r.text, 200)}")
    need(client.media(r.kind) == "text/event-stream", f"stream media type {r.kind}")
    try:
        chunks = [c if c == "[DONE]" else json.loads(c) for _, c in client.sse_blocks(r.text)]
    except ValueError:
        raise Fail("a stream chunk is not JSON")
    problems = compare_replies.wellformed_openai(chunks)
    need(not problems, "; ".join(problems[:3]))
    need(len(chunks) >= 3, "the stream has no content")
    out = {"content": "", "reasoning": "", "calls": {}, "finish": None, "usage": None}
    for c in chunks[:-1]:
        for ch in c.get("choices", []):
            d = ch.get("delta") or {}
            out["content"] += d.get("content") or ""
            out["reasoning"] += d.get("reasoning") or ""
            need("reasoning_content" not in d, "the stream sends reasoning_content; vLLM sends reasoning")
            for call in d.get("tool_calls") or []:
                slot = out["calls"].setdefault(call.get("index", 0), {"id": None, "name": None, "arguments": "", "type": None})
                slot["id"] = call.get("id") or slot["id"]
                slot["type"] = call.get("type") or slot["type"]
                f = call.get("function") or {}
                slot["name"] = f.get("name") or slot["name"]
                slot["arguments"] += f.get("arguments") or ""
            out["finish"] = ch.get("finish_reason") or out["finish"]
        out["usage"] = c.get("usage") or out["usage"]
    need(chunks[-2].get("choices") == [] and chunks[-2].get("usage"), "include_usage: the chunk before [DONE] must have choices [] and usage")
    return out


def anthropic_stream(ctx, body, extra=None):
    """Read one whole /v1/messages stream and fold it into blocks, like Claude Code does."""
    r = ctx.call("/v1/messages?beta=true", {"temperature": 0, **body, "stream": True}, extra=extra)
    need(r.status == 200, f"stream HTTP {r.status} {client.snip(r.text, 200)}")
    need(client.media(r.kind) == "text/event-stream", f"stream media type {r.kind}")
    try:
        blocks = [(e, json.loads(d)) for e, d in client.sse_blocks(r.text)]
    except ValueError:
        raise Fail("a stream event is not JSON")
    problems = compare_replies.wellformed_anthropic(blocks)
    need(not problems, "; ".join(problems[:3]))
    out = {"blocks": [], "stop": None, "usage": {}, "start": None}
    for _, d in blocks:
        t = d.get("type")
        if t == "message_start":
            out["start"] = d["message"]
        elif t == "content_block_start":
            out["blocks"].append({**d["content_block"], "_json": ""})
        elif t == "content_block_delta":
            b, delta = out["blocks"][d["index"]], d["delta"]
            if delta["type"] == "thinking_delta":
                b["thinking"] += delta["thinking"]
            elif delta["type"] == "signature_delta":
                b["signature"] = delta["signature"]
            elif delta["type"] == "text_delta":
                b["text"] += delta["text"]
            elif delta["type"] == "input_json_delta":
                b["_json"] += delta["partial_json"]
        elif t == "message_delta":
            out["stop"] = d["delta"].get("stop_reason")
            out["usage"] = d.get("usage") or {}
    for b in out["blocks"]:
        if b["type"] == "tool_use":
            try:
                b["input"] = json.loads(b["_json"] or "{}")
            except ValueError:
                raise Fail(f"tool_use {b.get('name')}: the input_json_delta pieces do not join into JSON: {client.snip(b['_json'], 60)!r}")
            need(isinstance(b["input"], dict), "tool_use input is not an object")
            need(isinstance(b.get("id"), str) and b["id"], "tool_use has no id")
    return out


def text_of(message):
    return "".join(b.get("text", "") for b in message["content"] if b.get("type") == "text")


# ---- the checks ---------------------------------------------------------------------------------------

def vi_chat(ctx):
    j = ctx.chat(messages=ASK, reasoning_effort="high", max_tokens=4000)
    ch = j["choices"][0]
    m = ch["message"]
    text = m.get("content") or ""
    need(text.strip(), "the answer (content) is empty")
    let = vietnamese(text)
    need(ch["finish_reason"] == "stop", f"finish_reason {ch['finish_reason']!r}, expected 'stop'")
    need(isinstance(m.get("reasoning"), str) and m["reasoning"].strip(), "effort high but message.reasoning is empty")
    clean(m["reasoning"], "the reasoning")
    need("reasoning_content" not in m, "the reply has reasoning_content; vLLM sends reasoning")
    usage_ok(j.get("usage"), thinking=True, written=text + m["reasoning"])
    note = recounted(ctx, m["reasoning"] + text, j["usage"]["completion_tokens"])
    return f"{len(text)} chars, {j['usage']['completion_tokens']} tokens{note}{let}"


def flat(text):
    """The key hidden, then every newline shown as a space. Pieces are cut from this, so no cut can split a key."""
    return re.sub(r"\r\n|[\r\n\t]", " ", client.scrub(text or ""))


def spots(text, pattern, size=30, most=3):
    """About size characters around each of the first matches of pattern, for a failure message."""
    plain = flat(text)
    return [client.snip(plain[max(0, m.start() - size // 2):], size) for m in itertools.islice(pattern.finditer(plain), most)]


def vietnamese(text):
    """The answer to ASK: Vietnamese, about paint storage, no stray tokens, at most CJK_ALLOWED characters of
    Chinese, Japanese or Korean. A failure shows the text. Returns a note on the characters let through, or ""."""
    clean(text, "the answer")
    opening = f"; it begins {client.snip(flat(text), 80)!r}"
    marks = len(VIET.findall(text))
    need(marks >= 10, f"the answer has no Vietnamese letters ({marks} marked letters, 10 needed){opening}")
    found = CJK.findall(text)
    where = ", ".join(repr(s) for s in spots(text, CJK_RUN))
    need(len(found) <= CJK_ALLOWED, f"the answer has Chinese, Japanese or Korean characters: {len(found)} of them, "
         f"{CJK_ALLOWED} are let through, at {where}")
    need(any(w in norm(text) for w in ("ẩm", "khô", "sơn")), "the answer is not about the question" + opening)
    return f"; {len(found)} Chinese, Japanese or Korean characters let through, at {where}" if found else ""


def vi_chat_stream(ctx):
    s = openai_stream(ctx, "/v1/chat/completions", {"model": ctx.model, "temperature": 0, "seed": 1, "messages": ASK,
                                                    "reasoning_effort": "high", "max_tokens": 4000})
    need(s["content"].strip(), "the streamed answer (content) is empty")
    let = vietnamese(s["content"])
    need(s["reasoning"].strip(), "effort high but the stream has no reasoning")
    clean(s["reasoning"], "the reasoning")
    need(s["finish"] == "stop", f"finish_reason {s['finish']!r}, expected 'stop'")
    usage_ok(s["usage"], thinking=True, written=s["content"] + s["reasoning"])
    note = recounted(ctx, s["reasoning"] + s["content"], s["usage"]["completion_tokens"])     # a piece sent twice or lost shows here
    return f"{len(s['content'])} chars, {s['usage']['completion_tokens']} tokens{note}{let}"


def vi_chat_off(ctx):
    j = ctx.chat(messages=ONE_WORD, reasoning_effort="none", max_tokens=200)
    m = j["choices"][0]["message"]
    need(hanoi(m.get("content")), f"expected Hà Nội, got {client.snip(m.get('content') or '', 40)!r}")
    clean(m["content"], "the answer")
    need(not m.get("reasoning"), "reasoning_effort none but message.reasoning is set")
    usage_ok(j.get("usage"), thinking=False, written=m["content"])
    return repr(m["content"]) + recounted(ctx, m["content"], j["usage"]["completion_tokens"])


def tool_checks(name, args, finish):
    need(finish == "tool_calls", f"finish_reason {finish!r}, expected 'tool_calls'")
    need(name == "tra_ton_kho", f"tool name {name!r}")
    try:
        parsed = json.loads(args)
    except (TypeError, ValueError):
        raise Fail(f"arguments do not parse as JSON: {client.snip(str(args), 60)!r}")
    need(isinstance(parsed, dict), "arguments are not a JSON object")
    need(parsed.get("ma_hang") == "ABC-200", f"ma_hang {parsed.get('ma_hang')!r}, expected 'ABC-200'")
    need(set(parsed) <= {"ma_hang", "kho"}, f"arguments have a field outside the schema: {sorted(parsed)}")
    return parsed


def tool_chat(ctx):
    j = ctx.chat(messages=STOCK, tools=TOOLS, reasoning_effort="high", max_tokens=2000)
    ch = j["choices"][0]
    calls = ch["message"].get("tool_calls")
    need(calls, "no tool_calls")
    once = {(c["function"]["name"], c["function"]["arguments"]) for c in calls}
    need(len(once) == len(calls), f"the same tool call {len(calls)} times")
    call = calls[0]
    clean(ch["message"].get("reasoning"), "the reasoning")
    clean(ch["message"].get("content"), "the text before the call")
    need(call.get("type") == "function" and isinstance(call.get("id"), str) and call["id"], "the tool call has no id or type")
    need(isinstance(call["function"].get("arguments"), str), "arguments must be a JSON string, not an object")
    args = tool_checks(call["function"]["name"], call["function"]["arguments"], ch["finish_reason"])
    usage_ok(j.get("usage"), written=(ch["message"].get("reasoning") or "") + call["function"]["arguments"])
    return json.dumps(args, ensure_ascii=False)


def tool_chat_stream(ctx):
    s = openai_stream(ctx, "/v1/chat/completions", {"model": ctx.model, "temperature": 0, "seed": 1, "messages": STOCK,
                                                    "tools": TOOLS, "reasoning_effort": "high", "max_tokens": 2000})
    need(s["calls"], "no tool call in the stream")
    once = {(c["name"], c["arguments"]) for c in s["calls"].values()}
    need(len(once) == len(s["calls"]), f"the same tool call {len(s['calls'])} times")
    clean(s["reasoning"], "the reasoning")
    clean(s["content"], "the text before the call")
    call = s["calls"][0]
    need(call["id"] and call["type"] == "function", "the first tool delta has no id or type")
    args = tool_checks(call["name"], call["arguments"], s["finish"])
    usage_ok(s["usage"], written=s["reasoning"] + call["arguments"])
    return json.dumps(args, ensure_ascii=False)


def messages_hanoi(ctx, both_keys=False):
    extra = {"x-api-key": ctx.token} if both_keys and ctx.token else None
    j = ctx.json("/v1/messages", {"model": ctx.model, "max_tokens": 2000, "temperature": 0, "messages": ONE_WORD}, extra=extra)
    need(j.get("type") == "message" and j.get("role") == "assistant", "not a message object")
    need(hanoi(text_of(j)), f"expected Hà Nội, got {client.snip(text_of(j), 40)!r}")
    clean(text_of(j), "the answer")
    need(j.get("stop_reason") == "end_turn", f"stop_reason {j.get('stop_reason')!r}")
    u = j.get("usage") or {}
    need(type(u.get("input_tokens")) is int and u["input_tokens"] > 0 and type(u.get("output_tokens")) is int and u["output_tokens"] > 0, "usage input/output tokens")
    thought = "".join(b.get("thinking", "") for b in j["content"] if b.get("type") == "thinking")
    need(u["output_tokens"] >= len((text_of(j) + thought).split()) // 2, f"output_tokens {u['output_tokens']} is too small for the text written")
    return repr(text_of(j)) + recounted(ctx, thought + text_of(j), u["output_tokens"])


def messages_x_api_key(ctx):
    """Bearer and x-api-key together, as some clients send them: the extra header must not hurt."""
    return messages_hanoi(ctx, both_keys=True)


def messages_hanoi_stream(ctx):
    s = anthropic_stream(ctx, {"model": ctx.model, "max_tokens": 2000, "messages": ONE_WORD})
    text = "".join(b.get("text", "") for b in s["blocks"] if b["type"] == "text")
    need(hanoi(text), f"expected Hà Nội, got {client.snip(text, 40)!r}")
    clean(text, "the answer")
    need(s["stop"] == "end_turn", f"stop_reason {s['stop']!r}")
    need(s["start"]["usage"]["input_tokens"] > 0, "message_start has no input_tokens")
    need(s["usage"].get("output_tokens", 0) > 0, "message_delta has no output_tokens")
    thought = "".join(b.get("thinking", "") for b in s["blocks"] if b["type"] == "thinking")
    need(s["usage"]["output_tokens"] >= len((text + thought).split()) // 2, f"output_tokens {s['usage']['output_tokens']} is too small for the text written")
    return repr(text) + recounted(ctx, thought + text, s["usage"]["output_tokens"])


def sample_request(turn_name):
    """A request body shaped like the one Claude Code sent (tools/capture/samples), placeholders filled in."""
    path = SAMPLES / f"{turn_name}.json"
    need(path.is_file(), f"sample {path.name} not found")
    sample = json.loads(path.read_text(encoding="utf-8"))

    def fill(x, key=""):
        if isinstance(x, dict):
            return {k: fill(v, k) for k, v in x.items()}
        if isinstance(x, list):
            return [fill(v, key) for v in x]
        return "Công cụ thử nghiệm." if isinstance(x, str) and re.fullmatch(r"<.*>", x) else x
    keep = ("anthropic-beta", "anthropic-version", "anthropic-dangerous-direct-browser-access", "x-app", "User-Agent")
    return fill(sample["body"]), {k: v for k, v in sample["headers"].items() if k in keep}


def tool_loop(ctx):
    """Two turns the way Claude Code runs them: tool_use, then tool_result and thinking sent back."""
    body, head = sample_request("req-ro-turn1")
    body["model"] = ctx.model
    body["system"] = [{**blk, "text": text} for blk, text in zip(body["system"], SYSTEM)]
    first = {"role": "user", "content": [{"type": "text", "text": ASK_FILE, "cache_control": {"type": "ephemeral"}}]}
    one = anthropic_stream(ctx, {**body, "messages": [first]}, extra=head)
    need(one["stop"] == "tool_use", f"turn 1 stop_reason {one['stop']!r}, expected 'tool_use'")
    uses = [b for b in one["blocks"] if b["type"] == "tool_use"]
    need(uses, "turn 1 has no tool_use block")
    need(uses[0]["name"] in {t["name"] for t in body["tools"]}, f"tool {uses[0]['name']!r} is not one of the tools sent")
    need(len({(b["name"], json.dumps(b["input"], sort_keys=True)) for b in uses}) == len(uses), f"the same tool call {len(uses)} times")
    need(len({b["id"] for b in uses}) == len(uses), "two tool_use blocks share one id")
    # turn 2: the assistant message as Claude Code sends it back, then the result of each call
    assistant = []
    for b in one["blocks"]:
        if b["type"] == "thinking":
            assistant.append({"type": "thinking", "thinking": b["thinking"], "signature": b.get("signature", "")})
        elif b["type"] == "text":
            assistant.append({"type": "text", "text": b["text"]})
        elif b["type"] == "tool_use":
            assistant.append({"type": "tool_use", "id": b["id"], "name": b["name"], "input": b["input"]})
    results = [{"tool_use_id": b["id"], "type": "tool_result", "content": FILE_TEXT} for b in uses]
    results[-1]["cache_control"] = {"type": "ephemeral"}
    messages = [{"role": "user", "content": ASK_FILE}, {"role": "assistant", "content": assistant}, {"role": "user", "content": results}]
    two = anthropic_stream(ctx, {**body, "messages": messages}, extra=head)
    text = "".join(b.get("text", "") for b in two["blocks"] if b["type"] == "text")
    need(two["stop"] == "end_turn", f"turn 2 stop_reason {two['stop']!r}, expected 'end_turn'")
    need("120" in text, f"the answer does not use the tool result (120 thùng): {client.snip(text, 80)!r}")
    clean(text, "the answer")
    return f"{uses[0]['name']} then {client.snip(text, 50)!r}"


def prompt_of(u):
    return sum(u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))


def count_tokens(ctx):
    body, _ = sample_request("req-ro-turn1")
    system = [{**blk, "text": text} for blk, text in zip(body["system"], SYSTEM)]
    plain = {"model": ctx.model, "messages": ONE_WORD}
    cases = {"plain": plain,
             "system": {**plain, "system": system[1:]},
             "billing": {**plain, "system": system},               # the same system with the x-anthropic-billing-header block in front
             "tools": {**plain, "tools": body["tools"]},
             "rich": {"model": ctx.model, "system": system, "tools": body["tools"], "messages": [{"role": "user", "content": ASK_FILE}]}}
    seen = {}
    for label, req in cases.items():
        counted = ctx.json("/v1/messages/count_tokens", req)
        need(type(counted.get("input_tokens")) is int and counted["input_tokens"] > 0, f"{label}: input_tokens is not a count")
        seen[label] = counted["input_tokens"]
        if label in ("plain", "rich"):      # the number must be the one a real call is charged
            sent = ctx.json("/v1/messages", {**req, "max_tokens": 1, "temperature": 0})
            need(seen[label] == prompt_of(sent["usage"]), f"{label}: count_tokens says {seen[label]}, /v1/messages used {prompt_of(sent['usage'])}")
    need(seen["system"] > seen["plain"], f"a system prompt does not raise the count ({seen['plain']} -> {seen['system']})")
    need(seen["tools"] > seen["plain"], f"tools do not raise the count ({seen['plain']} -> {seen['tools']})")
    need(seen["billing"] == seen["system"], f"the x-anthropic-billing-header block counts {seen['billing'] - seen['system']} token(s); it is removed before the model sees it")
    return ", ".join(f"{k} {v}" for k, v in seen.items()) + " tokens"


def tokenize(ctx):
    text = "The capital of France is"
    t = ctx.json("/tokenize", {"model": ctx.model, "prompt": text, "add_special_tokens": False})
    ids = t.get("tokens")
    need(isinstance(ids, list) and all(type(i) is int for i in ids), f"tokens {client.snip(str(ids), 60)}")
    need(ids == FRANCE, f"{text!r} gives {ids[:12]}, the Qwen4 tokenizer gives {FRANCE}")
    need(t.get("count", len(ids)) == len(ids), f"count {t.get('count')} but {len(ids)} tokens")
    used = ctx.json("/v1/completions", {"model": ctx.model, "prompt": ids, "max_tokens": 1, "temperature": 0})["usage"]["prompt_tokens"]
    need(used == len(ids), f"/tokenize gives {len(ids)} tokens, /v1/completions counts {used} for the same IDs")
    kwargs = {"enable_thinking": False}
    c = ctx.json("/tokenize", {"model": ctx.model, "messages": ONE_WORD, "add_generation_prompt": True, "chat_template_kwargs": kwargs})
    chat_ids = c.get("tokens")
    need(isinstance(chat_ids, list) and chat_ids and all(type(i) is int for i in chat_ids), "the chat form gave no token list")
    used = ctx.chat(messages=ONE_WORD, max_tokens=1, chat_template_kwargs=kwargs)["usage"]["prompt_tokens"]
    need(used == len(chat_ids), f"/tokenize chat form gives {len(chat_ids)} tokens, the chat call counts {used}")
    return f"text {len(ids)}, chat {len(chat_ids)} tokens"


def models(ctx):
    j = ctx.json("/v1/models")
    need(j.get("object") == "list" and j.get("data"), "not a model list")
    m = j["data"][0]
    need(m.get("id") == ctx.model, f"model id {m.get('id')!r}, expected {ctx.model!r}")
    need(type(m.get("max_model_len")) is int, "max_model_len is not a number")
    need(m["max_model_len"] == ctx.max_model_len, f"max_model_len {m['max_model_len']}, expected {ctx.max_model_len} (--max-model-len)")
    return f"max_model_len {m['max_model_len']}"


def health(ctx):
    r = ctx.call("/health", token=None, timeout=3)
    need(r.status == 200, f"/health HTTP {r.status} (only 200 counts as ready)")
    return f"{r.seconds * 1000:.0f} ms, no key sent"


def metrics(ctx):
    r = ctx.call("/metrics", token=None, timeout=10)
    need(r.status == 200, f"/metrics HTTP {r.status}")
    found = client.metrics(ctx.base)
    need(found is not None, "/metrics cannot be read as Prometheus text")
    values = {}
    for name in ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:num_preemptions_total"):
        values[name] = found.get(name)
        need(values[name] is not None, f"/metrics has no {name} (a script that waits for an idle server needs it)")
    return ", ".join(f"{k.split(':')[1]} {v:g}" for k, v in values.items())


def auth(ctx):
    need(ctx.token, "skipped: no NINFER_KEY, a server without a key accepts everything")
    probes = [("/v1/chat/completions", {"model": ctx.model, "messages": ONE_WORD, "max_tokens": 1}),
              ("/v1/completions", {"model": ctx.model, "prompt": "Hi", "max_tokens": 1}),
              ("/v1/messages", {"model": ctx.model, "max_tokens": 1, "messages": ONE_WORD}),
              ("/v1/messages/count_tokens", {"model": ctx.model, "messages": ONE_WORD}), ("/v1/models", None)]
    for path, body in probes:
        for label, token, style in (("wrong key", "wrong-" + ctx.token, "bearer"), ("wrong x-api-key", "wrong-" + ctx.token, "x-api-key"),
                                    ("no key", None, "bearer")):
            r = ctx.call(path, body, token=token, style=style)
            need(r.status == 401, f"{path} with {label}: HTTP {r.status}, expected 401")
    # /tokenize lies outside /v1 and vLLM does not guard it, so it is reported but never fails the check
    r = ctx.call("/tokenize", {"model": ctx.model, "prompt": "Hi"}, token="wrong-" + ctx.token)
    return f"{len(probes) * 3} probes answered 401; /tokenize with a wrong key: HTTP {r.status} (not required)"


def messages_errors(ctx):
    """An error that the handler raises on /v1/messages has the Anthropic shape, as vLLM's translate_error_response
    makes it: {"type": "error", "error": {"type": ..., "message": ...}}, the type taken from the HTTP status.
    vLLM was recorded to answer so (messages_error_model). The recorded error_messages (no max_tokens) is a
    validation error and has the OpenAI shape, so it is not tested here (compare_replies.py demands that shape)."""
    cases = [("unknown model", {"model": "no-such-model", "max_tokens": 5, "temperature": 0, "messages": ONE_WORD}, 404, "not_found_error")]
    for label, body, status, kind in cases:
        r = ctx.call("/v1/messages", body)
        need(r.status == status, f"{label}: HTTP {r.status}, expected {status}")
        need(client.media(r.kind) == "application/json", f"{label}: media type {r.kind}")
        try:
            j = r.json()
        except ValueError:
            raise Fail(f"{label}: the body is not JSON")
        err = j.get("error") if isinstance(j, dict) else None
        need(isinstance(j, dict) and j.get("type") == "error" and isinstance(err, dict),
             f"{label}: not the Anthropic error shape {{type: error, error: {{type, message}}}}: {client.snip(json.dumps(j), 100)}")
        need(err.get("type") == kind and isinstance(err.get("message"), str) and err["message"], f"{label}: error.type {err.get('type')!r}, expected {kind!r}, with a message")
    return "unknown model: 404 not_found_error in the Anthropic shape"


def running(ctx):
    v = client.metric(ctx.base, "vllm:num_requests_running")
    need(v is not None, "no number from /metrics for vllm:num_requests_running (unreachable, or the metric is missing)")
    return v


def wait_idle(ctx, seconds):
    began = time.perf_counter()
    while True:
        v = running(ctx)
        if v == 0:
            return time.perf_counter() - began
        if time.perf_counter() - began > seconds:
            raise Fail(f"vllm:num_requests_running is {v:g} and does not return to 0 within {seconds:g} s")
        time.sleep(0.05)


def kv_now(ctx):
    return client.metric(ctx.base, KV_GAUGE)


def settle(ctx, seen, kv_before):
    """After the reset: the running gauge must fall to 0 within ctx.wait, and the share of KV pages in use, when the
    server tells it, must be back to what it was. Returns the line to print, with the real times."""
    began = time.perf_counter()
    took = wait_idle(ctx, ctx.wait)
    note = f"gauge {seen:g} -> 0 in {took:.2f} s"
    if kv_before is None:
        return note + f"; no {KV_GAUGE} in /metrics, so the pages are NOT checked"
    while True:
        kv = kv_now(ctx)
        if kv is not None and kv <= kv_before + KV_SAME:
            return note + f"; {KV_GAUGE} {kv_before:.3f} -> {kv:.3f} in {time.perf_counter() - began:.2f} s"
        need(time.perf_counter() - began <= ctx.wait, f"{KV_GAUGE} is {kv} after the cancel, it was {kv_before:.3f} before: the KV pages were not given back")
        time.sleep(0.05)


def kv_risen(ctx, kv_before):
    """Waits until the request holds KV pages. Without that their return would prove nothing."""
    began = time.perf_counter()
    while kv_before is not None:
        kv = kv_now(ctx)
        if kv is not None and kv > kv_before + KV_SAME:
            return
        need(time.perf_counter() - began < ctx.rise_wait, f"{KV_GAUGE} never rose above {kv_before:.3f} in {ctx.rise_wait:g} s while a request ran")
        time.sleep(0.02)


def hard_close(sock):
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))   # a reset, not a polite close


def disconnect(ctx, path, body):
    """Open a long stream, read some of it, drop the connection hard, and wait for the running gauge to fall to 0."""
    wait_idle(ctx, ctx.wait)        # a server still busy with the previous check cannot be measured
    kv_before = kv_now(ctx)
    try:
        conn, resp = client.open_stream(ctx.base, path, {**body, "stream": True}, ctx.token, timeout=120)
    except (OSError, http.client.HTTPException) as e:
        raise Fail(f"no reply: {type(e).__name__}")
    try:
        need(resp.status == 200, f"stream HTTP {resp.status}")
        pieces, began = 0, time.perf_counter()
        while pieces < 5:
            line = resp.readline()
            need(line, "the stream ended before 5 events: the answer is too short to cut")
            pieces += line.startswith(b"data:")
            need(time.perf_counter() - began < 120, "no stream data within 120 s")
        seen = running(ctx)
        need(seen >= 1, f"vllm:num_requests_running is {seen:g} while a stream is open (the gauge cannot show a cancel)")
        kv_risen(ctx, kv_before)
        hard_close(conn.stream_sock)
    finally:
        resp.close()                # the response holds the last reference to the socket
        conn.stream_sock.close()
        conn.close()
    return settle(ctx, seen, kv_before)


def fresh_salt():
    """A number nobody has sent before (the system's own generator, not a seed): the prompt is read, not found in the cache."""
    return "".join(random.SystemRandom().choice("0123456789") for _ in range(measure_sessions.SALT_DIGITS))


def event_arrived(sock):
    """Look at what the server has sent so far without taking it: headers alone are fine, an event is not."""
    try:
        if not select.select([sock], [], [], 0)[0]:
            return False
        seen = sock.recv(1 << 16, socket.MSG_PEEK)
    except OSError:
        return False
    return b"data:" in seen or b"event:" in seen


def disconnect_prefill(ctx):
    """A prompt of ctx.long_tokens (about 36 tokens a line): send it, wait until the gauge says it is running, and
    reset the connection before ANY event came back, while the server is still reading the prompt."""
    need(0 < ctx.long_tokens < ctx.max_model_len - 5000, f"--long-tokens {ctx.long_tokens} must be between 1 and {ctx.max_model_len - 5000}")
    wait_idle(ctx, ctx.wait)
    kv_before = kv_now(ctx)
    body = {"model": ctx.model, "temperature": 0, "stream": True, "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": measure_sessions.prompt(0, ctx.long_tokens // 36, fresh_salt())}]}   # no cache hit: it would skip the prefill
    try:
        conn, prefix = client.connect(ctx.base, 120)
        conn.request("POST", prefix + "/v1/chat/completions", client.encode(body), client.headers_for(ctx.token, "bearer", None))
    except (OSError, http.client.HTTPException) as e:
        raise Fail(f"no reply: {type(e).__name__}")
    sock = conn.sock
    try:
        began = time.perf_counter()
        while True:
            seen = running(ctx)
            if seen >= 1:
                break
            need(time.perf_counter() - began < ctx.rise_wait, f"vllm:num_requests_running never rose above 0 in {ctx.rise_wait:g} s after the long prompt was sent")
            time.sleep(0.05)
        kv_risen(ctx, kv_before)
        time.sleep(ctx.cut_after)
        need(not event_arrived(sock), "an event had already come back before the cut, so the prefill was over: "
             f"the prompt is too short for this server, raise --long-tokens (now {ctx.long_tokens})")
        hard_close(sock)
    finally:
        sock.close()
        conn.close()
    return f"{ctx.long_tokens} tokens cut before the first event: " + settle(ctx, seen, kv_before)


def disconnect_chat(ctx):
    return disconnect(ctx, "/v1/chat/completions", {"model": ctx.model, "temperature": 0, "messages": LONG, "max_tokens": 4000,
                                                    "chat_template_kwargs": {"enable_thinking": False}})


def disconnect_messages(ctx):
    return disconnect(ctx, "/v1/messages", {"model": ctx.model, "messages": LONG, "max_tokens": 4000, "temperature": 0})


CHECKS = [vi_chat, vi_chat_stream, vi_chat_off, tool_chat, tool_chat_stream, messages_hanoi, messages_hanoi_stream,
          messages_x_api_key, tool_loop, count_tokens, tokenize, models, health, metrics, messages_errors, auth,
          disconnect_chat, disconnect_messages, disconnect_prefill]


def run_checks(ctx, only=(), on_row=None):
    """Run the checks one by one. Returns [(name, PASS | FAIL | SKIP, detail, seconds)]; on_row(row) is called
    as soon as each check ends, so nothing measured is lost when a later one dies."""
    rows = []
    for check in CHECKS:
        if only and check.__name__ not in only:
            continue
        began = time.perf_counter()
        try:
            detail, state = check(ctx), "PASS"
        except Fail as e:
            detail, state = str(e), "SKIP" if str(e).startswith("skipped:") else "FAIL"
        except Exception as e:      # whatever a broken server provokes: that check fails, the others still run
            detail, state = f"unexpected reply ({type(e).__name__}: {e})", "FAIL"
        rows.append((check.__name__, state, client.scrub(detail), time.perf_counter() - began))
        if on_row:
            on_row(rows[-1])
    return rows


def show(row):
    name, state, detail, seconds = row
    client.say(f"{state:<5} {name:<22} {seconds:6.1f} s  {detail}", flush=True)


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True, help="base address of the server, e.g. http://127.0.0.1:8082")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-key", action="store_true", help="this server has no key: the auth check is skipped without failing the run")
    ap.add_argument("--max-model-len", type=int, default=262144, help="the max_model_len that /v1/models must report")
    ap.add_argument("--long-tokens", type=int, default=88000, help="prompt length of the cut-during-prefill check (0: leave that check out)")
    ap.add_argument("--cut-after", type=float, default=0, help="seconds the long prompt is read before it is cut")
    ap.add_argument("--cancel-wait", type=float, default=2, help="seconds the running gauge may take to fall to 0 after a disconnect")
    a = ap.parse_args(argv)
    if a.list:
        client.say("\n".join(f.__name__ for f in CHECKS))
        return 0
    known = {f.__name__ for f in CHECKS}
    if set(a.only) - known:
        raise SystemExit("unknown check: " + ", ".join(sorted(set(a.only) - known)))
    only = a.only or [n for n in known if a.long_tokens or n != "disconnect_prefill"]
    ctx = Ctx(a.url.rstrip("/"), a.model, None if a.no_key else client.key(), a.cancel_wait, a.max_model_len, a.long_tokens,
              cut_after=a.cut_after)
    rows = run_checks(ctx, only, show)
    failed = [r[0] for r in rows if r[1] == "FAIL"]
    skipped = [r[0] for r in rows if r[1] == "SKIP"]
    client.say(f"\n{len(failed)} failed, {len(skipped)} skipped")
    if skipped and not a.no_key:       # a skipped check is not a pass: only --no-key says there is no key
        failed += [f"{n} (skipped: set NINFER_KEY, or pass --no-key when the server has none)" for n in skipped]
    if failed:
        client.say("FAILED:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(client.guarded(main))
