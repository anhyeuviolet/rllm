"""Record what the running vLLM service says, before the main card is released again.

  witness_api.py <dir with template.json and long_prompts.json> <out dir>

Standard library only. Writes
  tokenize.json   the IDs vLLM gives each conversation, compared with the checkpoint's tokenizer
  long.json       64 greedy tokens after each long prompt
  replies.json    raw status and body of the calls that rllm-server has to imitate
The service key is sent but never stored.
"""
import base64
import json
import struct
import sys
import urllib.error
import urllib.request
import zlib
from pathlib import Path

from witness import BASE, MODEL, key, post

ASK = [{"role": "user", "content": "Giải thích ngắn gọn (5 câu, tiếng Việt) vì sao sơn chống thấm cần bảo quản nơi khô ráo."}]
STOCK = [{"role": "user", "content": "Kho HN còn bao nhiêu thùng sơn mã ABC-200?"}]
SCHEMA = {"type": "object", "properties": {"ma_hang": {"type": "string"}, "kho": {"type": "string"}}, "required": ["ma_hang"]}
ABOUT = {"name": "tra_ton_kho", "description": "Tra số lượng tồn kho của một mã hàng"}
TOOLS = [{"type": "function", "function": {**ABOUT, "parameters": SCHEMA}}]
ONE_WORD = [{"role": "user", "content": "Trả lời một từ: thủ đô Việt Nam?"}]
CAPITAL = [760, 6511, 314, 9338, 369]


def as_openai(case):
    """The same conversation in the only form the API accepts. It ignores reasoning_content in
    a request and reads reasoning; tool arguments must be a JSON string and calls need an id."""
    messages = json.loads(json.dumps(case["messages"]))
    for m in messages:
        if "reasoning_content" in m:
            m["reasoning"] = m.pop("reasoning_content")
        for i, c in enumerate(m.get("tool_calls", [])):
            arguments = c["function"]["arguments"]
            c.setdefault("id", f"made-{i}")
            c["function"]["arguments"] = arguments if arguments and isinstance(arguments, str) else json.dumps(arguments or {})
        if m["role"] == "tool":
            m.setdefault("tool_call_id", "unknown")
    tools = [t if "function" in t else {"function": t} for t in case["tools"] or []]
    return messages, [{"type": "function", **t} for t in tools]


def png():
    """A 64 x 64 image, left half red and right half blue."""
    row = b"\0" + b"\xff\0\0" * 32 + b"\0\0\xff" * 32

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * 64)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(data).decode()


def calls():
    chat, text, messages = "/v1/chat/completions", "/v1/completions", "/v1/messages"
    fixed = {"model": MODEL, "max_tokens": 2000, "temperature": 0, "seed": 1}
    usage = {"stream": True, "stream_options": {"include_usage": True}}
    image = [{"role": "user", "content": [{"type": "text", "text": "Ảnh có những màu nào?"}, {"type": "image_url", "image_url": {"url": png()}}]}]
    anthropic_tools = [{**ABOUT, "input_schema": SCHEMA}]
    return [
        ("health", "/health", None), ("models", "/v1/models", None),
        ("chat_high", chat, {**fixed, "messages": ASK, "reasoning_effort": "high"}),
        ("chat_off", chat, {**fixed, "messages": ONE_WORD, "reasoning_effort": "none"}),
        ("chat_thinking_false", chat, {**fixed, "messages": ONE_WORD, "chat_template_kwargs": {"enable_thinking": False}}),
        ("chat_stream", chat, {**fixed, **usage, "messages": ONE_WORD, "reasoning_effort": "low"}),
        ("chat_length", chat, {**fixed, "messages": ASK, "max_tokens": 5}),
        ("chat_stop", chat, {**fixed, "messages": ONE_WORD, "reasoning_effort": "none", "stop": ["Nội"]}),
        ("chat_logprobs", chat, {**fixed, "messages": ONE_WORD, "reasoning_effort": "none", "logprobs": True, "top_logprobs": 2}),
        ("tool_call", chat, {**fixed, "messages": STOCK, "tools": TOOLS, "reasoning_effort": "high"}),
        ("tool_call_stream", chat, {**fixed, **usage, "messages": STOCK, "tools": TOOLS, "reasoning_effort": "high"}),
        ("image", chat, {**fixed, "messages": image, "reasoning_effort": "low"}),
        ("completion_ids", text, {**fixed, "prompt": CAPITAL, "max_tokens": 4, "logprobs": 2}),
        ("completion_stream", text, {**fixed, **usage, "prompt": "The capital of France is", "max_tokens": 4}),
        ("messages", messages, {"model": MODEL, "max_tokens": 2000, "messages": ONE_WORD}),
        ("messages_stream", messages, {"model": MODEL, "max_tokens": 2000, "messages": ONE_WORD, "stream": True}),
        ("messages_tool", messages, {"model": MODEL, "max_tokens": 2000, "messages": STOCK, "tools": anthropic_tools}),
        ("messages_tool_stream", messages, {"model": MODEL, "max_tokens": 2000, "messages": STOCK, "tools": anthropic_tools, "stream": True}),
        ("count_tokens", messages + "/count_tokens", {"model": MODEL, "messages": ONE_WORD}),
        ("error_effort_off", chat, {**fixed, "messages": ONE_WORD, "reasoning_effort": "off"}),
        ("error_effort_medium", chat, {**fixed, "messages": ONE_WORD, "reasoning_effort": "medium"}),
        ("error_model", chat, {**fixed, "model": "other", "messages": ONE_WORD}),
        ("error_no_messages", chat, fixed),
        ("error_json", chat, b"{\"model\":"),
        ("error_too_long", text, {**fixed, "prompt": CAPITAL, "max_tokens": 300000}),
        ("error_messages", messages, {"model": MODEL, "messages": ONE_WORD}),
        ("error_key", chat, {**fixed, "messages": ONE_WORD}),
    ]


def raw(name, path, body):
    secret = "wrong" if name == "error_key" else key()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + secret, "anthropic-version": "2023-06-01"}
    data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(BASE + path, data, headers), timeout=600) as r:
            status, kind, text = r.status, r.headers.get("Content-Type"), r.read().decode()
    except urllib.error.HTTPError as e:
        status, kind, text = e.code, e.headers.get("Content-Type"), e.read().decode()
    assert key() not in text
    shown = body.decode() if isinstance(body, bytes) else body
    return {"name": name, "path": path, "request": shown, "status": status, "content_type": kind, "body": text}


def main(source, out):
    cases = json.loads((source / "template.json").read_text(encoding="utf-8"))["conversations"]
    tokenized, different = [], []
    for case in cases:
        options = dict(case["options"])
        messages, tools = as_openai(case)
        body = {"model": MODEL, "messages": messages, "add_generation_prompt": options.pop("add_generation_prompt", True),
                "chat_template_kwargs": options, **({"tools": tools} if tools else {})}
        try:
            ids = post("/tokenize", body)["tokens"]
        except urllib.error.HTTPError as e:
            ids = {"status": e.code, "body": e.read().decode()[:2000]}
        tokenized.append({"name": case["name"], "ids": ids})
        if ids != case["ids"]:
            different.append(case["name"])
    (out / "tokenize.json").write_text(json.dumps(tokenized))
    print("templates equal", len(cases) - len(different), "different", different, flush=True)
    same_templates = not different

    long = {}
    for prompt in json.loads((source / "long_prompts.json").read_text()):
        reply = post("/v1/completions", {
            "model": MODEL, "prompt": prompt["ids"], "max_tokens": 64, "temperature": 0, "min_p": 0, "top_p": 1, "top_k": 0,
            "ignore_eos": True, "logprobs": 1, "return_tokens_as_token_ids": True, "add_special_tokens": False})
        assert reply["usage"]["prompt_tokens"] == len(prompt["ids"])
        choice = reply["choices"][0]
        long[prompt["name"]] = {"ids": [int(t.split(":")[1]) for t in choice["logprobs"]["tokens"]], "text": choice["text"]}
        print(prompt["name"], len(prompt["ids"]), repr(choice["text"][:60]), flush=True)
    (out / "long.json").write_text(json.dumps(long, ensure_ascii=False), encoding="utf-8")

    replies = [raw(*c) for c in calls()]
    (out / "replies.json").write_text(json.dumps(replies, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in replies:
        print(r["name"], r["status"], r["content_type"], len(r["body"]))
    print("WITNESS_DONE")
    return 0 if same_templates else 1


if __name__ == "__main__":
    sys.exit(main(*map(Path, sys.argv[1:])))
