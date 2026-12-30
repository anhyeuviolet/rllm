"""Replay the requests that witness_api.py (27) and witness_more.py (20) sent to vLLM and compare the answers with
replies.json and, when they lie beside it, replies-more.json and the text/plain case of load.json.

  NINFER_KEY=... python compare_replies.py --url http://127.0.0.1:8082 [--replies PATH] [--only NAME ...] [--strict] [--images on]

Standard library only. What is compared, case by case: HTTP status, media type, field names and types
(deep, over the union of all stream chunks), fixed words (object, role, type), the order of stream
events with repeated deltas collapsed, finish_reason / stop_reason, the shape of errors and the prompt
token count. What is ignored: random ids, times, signatures, every text, the number of generated tokens
and of delta chunks, except one count: the text of a reply (reasoning and answer, from the stream or the body) is
counted again with the server's own /tokenize and must match completion_tokens within a few tokens, so that a chunk
sent twice or lost fails; a server without /tokenize is told "token recount NOT done" and is not failed. Exit code 1
when a case fails.

Where the server differs from vLLM on purpose (see EXPECT_400) it must answer 400 and name the field: the case `image`,
unless `--images on` says that the server reads images. The two with logprobs may be a 400, as a server with --no-extras
does; one that answers them is held to the reply of vLLM.
completion_sum_too_long has no temperature and no limit but the context: it ends when the model ends it (728 tokens
in the recording).
Fields that vLLM sends as null and this server leaves out are listed apart (--strict-null turns them
into failures); fields only this server sends are listed apart too (--strict does the same).
"""
import argparse
import http.client
import json
import sys
from pathlib import Path

import client

MODEL = "qwen4-35b-a3b"
HERE = Path(__file__).resolve().parent
KNOWN_PLACES = ("crates/rllm-server/tests/data/replies.json",)

# Where the server may differ from vLLM on purpose. An image is refused by a server without an image encoder
# (--no-vision, or one card). Expected: 400, the OpenAI error object, and one of these words in message or param.
EXPECT_400 = {"image": ("image",), "chat_logprobs": ("logprobs",), "completion_ids": ("logprobs",)}
# Of these, those that are a 400 only with --no-extras. Any other answer has to be the one of vLLM.
MAY_400 = {"chat_logprobs", "completion_ids"}


def expected_400(images=False):
    """EXPECT_400 of a server that reads images, or of one that does not."""
    return {name: words for name, words in EXPECT_400.items() if not (images and name == "image")}


# Errors must also say which field is wrong (any of the words, lower case, in message or param).
MUST_NAME = {
    "error_effort_off": ("reasoning_effort",), "error_effort_medium": ("reasoning_effort",),
    "error_model": ("model",), "error_no_messages": ("messages",),
    "error_too_long": ("max_tokens",), "error_messages": ("max_tokens",),
    "messages_error_model": ("model",), "text_plain": ("application/json",),
    **{f"{route}_effort_{level}": ("effort",) for route in ("chat", "messages") for level in ("minimal", "medium", "max")},
}
# Allowed finish_reason (chat, completions) or stop_reason (messages). One word means the request itself
# decides it. A set means the model is free: only completions may end early on their own end token.
FINISH = {
    "chat_high": {"stop"}, "chat_off": {"stop"}, "chat_thinking_false": {"stop"}, "chat_stream": {"stop"},
    "chat_length": {"length"},                        # max_tokens 5 is spent inside the thinking
    "chat_stop": {"stop"},                            # a stop string and an end token both give "stop"
    "tool_call": {"tool_calls"}, "tool_call_stream": {"tool_calls"},   # the case asks for a call
    "completion_stream": {"length", "stop"},          # 4 tokens: the model may end earlier on its own
    "messages": {"end_turn"}, "messages_stream": {"end_turn"},
    "messages_tool": {"tool_use"}, "messages_tool_stream": {"tool_use"},
    "image": {"stop"},                                # only with --images on: it is refused otherwise
    "chat_no_max": {"stop"}, "chat_sum_too_long": {"stop"}, "messages_sum_too_long": {"end_turn"},
    "completion_sum_too_long": {"stop", "length"},
    "messages_no_thinking": {"end_turn"}, "messages_adaptive": {"end_turn"},
    **{f"chat_effort_{level}": {"stop"} for level in ("low", "high", "xhigh")},
    **{f"messages_effort_{level}": {"end_turn"} for level in ("low", "high", "xhigh")},
}
# In these cases the model may write a sentence before the call: ignore content / text blocks. Thinking and the
# call itself are still compared.
TOOL_CASES = {"tool_call", "tool_call_stream", "messages_tool", "messages_tool_stream"}
EXACT_COMPLETION = {"chat_length": 5}                 # generated tokens that are fixed by max_tokens

ANSWER_WAIT = 600                   # seconds
# Has no seed and may write until the context is full, so now and then the model goes on for longer than anyone
# waits. Such a run says nothing about the server: it is asked once more, and the report says so.
ASK_AGAIN = {"completion_sum_too_long"}

OPAQUE = {"input"}                  # tool input of an Anthropic tool_use: its keys come from the model
FREE = {"stop_reason", "param"}     # vLLM: null, the stop string or a token id / null or the field name
ENUMS = {"object", "role", "type"}  # fixed words, compared as values (not inside "error")
TOLERATED = {"permission"}          # legacy OpenAI model field; no client reads it
# Fields that exist because of vLLM's own code; a missing one is listed, never a failure.
LISTED = {"system_fingerprint", "created_cache_tokens", "context_management", "original_input_tokens", "root"}
FORBIDDEN = {"reasoning_content"}   # vLLM never sends it; clients that see both read the wrong one
# The stop string of chat_stop: vLLM answers stop_reason "Nội" and the text before it, without it.
STOP_STRINGS = {"chat_stop": "Nội"}


def find_replies():
    for rel in KNOWN_PLACES:
        for parent in [HERE, *HERE.parents]:
            if (parent / rel).is_file():
                return parent / rel
    return None


def load(path):
    """The cases of replies.json and those that witness_more.py recorded later, when their files lie beside it."""
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    cases, more, other = read(path), path.with_name("replies-more.json"), path.with_name("load.json")
    if more.is_file():
        cases += read(more)
    plain = read(other).get("text_plain", {}) if other.is_file() else {}
    if "body" in plain:         # only its status and body were kept; the request is that of text_plain() there
        cases.append({"name": "text_plain", "path": "/v1/chat/completions", "sent_as": "text/plain", "content_type": "application/json",
                      "request": {"model": MODEL, "messages": [{"role": "user", "content": "Trả lời một từ: thủ đô Việt Nam?"}], "max_tokens": 5},
                      **plain})
    return cases


# ---- shapes -------------------------------------------------------------------------------------------

def node(value, name="", in_error=False):
    """Shape of a JSON value: type names, keys, element shape and fixed words."""
    if value is None:
        return {"t": {"null"}}
    if isinstance(value, bool):
        return {"t": {"bool"}}
    if isinstance(value, int):
        return {"t": {"int"}}
    if isinstance(value, float):
        return {"t": {"float"}}
    if isinstance(value, str):
        out = {"t": {"str"}}
        if name in ENUMS and not in_error:
            out["v"] = {value}
        return out
    if isinstance(value, list):
        out = {"t": {"array"}}
        for item in value:
            out["e"] = merge(out.get("e"), node(item, name, in_error))
        return out
    # `top_logprobs` of a completion: its keys are the texts of tokens. In a chat each entry is an object with a token.
    texts = name == "top_logprobs" and "token" not in value
    keys = {} if name in OPAQUE or texts else {k: node(v, k, in_error or k == "error") for k, v in value.items()}
    return {"t": {"object"}, "k": keys}


def merge(a, b):
    if a is None:
        return b
    out = {"t": a["t"] | b["t"]}
    if "v" in a or "v" in b:
        out["v"] = a.get("v", set()) | b.get("v", set())
    if "k" in a or "k" in b:
        ka, kb = a.get("k", {}), b.get("k", {})
        out["k"] = {k: merge(ka.get(k), kb.get(k)) if k in ka and k in kb else ka.get(k) or kb.get(k) for k in {*ka, *kb}}
    if "e" in a or "e" in b:
        out["e"] = merge(a.get("e"), b.get("e")) if "e" in a and "e" in b else a.get("e") or b.get("e")
    return out


class Issues:
    def __init__(self):
        self.fail, self.null, self.extra, self.listed = [], [], [], []


def compare(r, g, path, out):
    if path.rsplit(".", 1)[-1] in FREE:
        return
    rt, gt = r["t"] - {"null"}, g["t"] - {"null"}
    if "null" in g["t"] and "null" not in r["t"]:
        out.fail.append(f"{path}: null here, vLLM never sends null")
    if "int" in gt and "float" in rt and "int" not in rt:
        gt = (gt - {"int"}) | {"float"}       # 0 for 0.0 is fine
    if rt != gt:
        out.fail.append(f"{path}: type {sorted(r['t'])} in vLLM, {sorted(g['t'])} here")
        return
    if r.get("v", set()) != g.get("v", set()):
        out.fail.append(f"{path}: words {sorted(r.get('v', ()))} in vLLM, {sorted(g.get('v', ()))} here")
    for k, rk in r.get("k", {}).items():
        gk = g.get("k", {}).get(k)
        here = f"{path}.{k}" if path else k
        if gk is not None:
            compare(rk, gk, here, out)
        elif k in TOLERATED:
            pass
        elif k in LISTED:
            out.listed.append(here)
        elif rk["t"] == {"null"}:
            out.null.append(here)
        else:
            out.fail.append(f"missing field {here}")
    for k in g.get("k", {}):
        if k not in r.get("k", {}):
            (out.fail if k in FORBIDDEN else out.extra).append(f"{path}.{k}" if path else k)
    if "array" in rt and "e" in r:
        if "e" in g:
            compare(r["e"], g["e"], path + "[]", out)
        else:
            out.fail.append(f"{path}: empty list, vLLM sends elements")


# ---- reading one reply --------------------------------------------------------------------------------

def collapse(items):
    out = []
    for item in items:
        if not out or out[-1] != item:
            out.append(item)
    return out


def openai_events(chunks, name):
    """One word per thing a chunk carries, in order. `finish` is its own word, wherever it is carried."""
    out, free = [], name in TOOL_CASES
    for c in chunks:
        if c == "[DONE]":
            out.append("DONE")
            continue
        if not c.get("choices"):
            out.append("usage" if c.get("usage") else "empty")
            continue
        for choice in c["choices"]:
            d = choice.get("delta") or {}
            out += ["role"] * bool(d.get("role")) + ["reasoning"] * bool(d.get("reasoning"))
            if d.get("content") and not free:
                out.append("content")
            if choice.get("text"):
                out.append("text")
            for call in d.get("tool_calls") or []:
                f = call.get("function") or {}
                out += ["tool_start"] * bool(call.get("id") or f.get("name")) + ["tool_args"] * bool(f.get("arguments"))
            if choice.get("finish_reason"):
                out.append("finish:" + choice["finish_reason"])
        if c.get("usage"):
            out.append("usage")
    calls, i = [], 0            # one word per tool call, however many calls and pieces there are
    while i < len(out):
        if out[i] == "tool_start":
            j = i + 1
            while j < len(out) and out[j] == "tool_args":
                j += 1
            calls.append("tool_call" if j > i + 1 else "tool_call:no_args")
            i = j
        else:
            calls.append(out[i])
            i += 1
    return collapse(calls)


def anthropic_events(blocks, name):
    """One label per event; ping is ignored. Text blocks are dropped in tool cases. A tool_use block is one
    label, so that several calls in one answer read the same as one."""
    out, kinds, json_pieces = [], {}, {}
    for _, d in blocks:
        t = d.get("type")
        if t == "ping":
            continue
        index = d.get("index")
        if t == "content_block_start":
            kinds[index] = d["content_block"].get("type")
            label = f"{t}:{kinds[index]}"
        elif t == "content_block_delta":
            label = f"{t}:{(d.get('delta') or {}).get('type')}"
        else:
            label = t
        if kinds.get(index) == "text" and name in TOOL_CASES:
            continue
        if kinds.get(index) == "tool_use":
            json_pieces[index] = json_pieces.get(index, False) or label.endswith("input_json_delta")
            if t == "content_block_stop":
                out.append("tool_use_block" if json_pieces[index] else "tool_use_block:no_input_json")
            continue
        out.append(label)
    return collapse(out)


def describe_error(error):
    """The message of an error object (OpenAI or Anthropic shape) or the text itself, cut short."""
    text = error.get("message") if isinstance(error, dict) else error
    return client.snip(str(text), 200)


def wellformed_openai(chunks):
    problems = []
    if not chunks or chunks[-1] != "[DONE]":
        problems.append("the stream does not end with [DONE]")
    real = [c for c in chunks if c != "[DONE]"]
    for c in real:
        if "error" in c:
            problems.append("the server sent an error in the stream: " + describe_error(c["error"]))
    if len({c.get("id") for c in real}) > 1:
        problems.append("the id changes between chunks")
    if any(not c.get("object") for c in real):
        problems.append("a chunk has no object")
    return problems


def wellformed_anthropic(blocks):
    """Event name = data type; message_start first, message_stop last; blocks open, fill and close in order."""
    problems, open_at, nxt, kinds, deltas = [], None, 0, {}, 0
    types = [d.get("type") for _, d in blocks if d.get("type") != "ping"]
    if types[:1] != ["message_start"] or types[-1:] != ["message_stop"]:
        problems.append("the stream does not run from message_start to message_stop")
    for event, d in blocks:
        t = d.get("type")
        if event != t:
            problems.append(f"event line {event!r} but data type {t!r}")
        if t == "error":
            problems.append("the server sent an error event in the stream: " + describe_error(d.get("error")))
        if t == "content_block_start":
            if open_at is not None or d.get("index") != nxt:
                problems.append(f"content_block_start index {d.get('index')}, expected {nxt} with no block open")
            open_at, kinds[nxt], nxt = nxt, d["content_block"].get("type"), nxt + 1
        elif t == "content_block_delta":
            want = {"thinking": ("thinking_delta", "signature_delta"), "text": ("text_delta",),
                    "tool_use": ("input_json_delta",)}.get(kinds.get(d.get("index")), ())
            if d.get("index") != open_at or (d.get("delta") or {}).get("type") not in want:
                problems.append(f"delta {(d.get('delta') or {}).get('type')} on block {d.get('index')}")
        elif t == "content_block_stop":
            if d.get("index") != open_at:
                problems.append(f"content_block_stop {d.get('index')} but block {open_at} is open")
            open_at = None
        elif t == "message_delta":
            deltas += 1
    if open_at is not None:
        problems.append("a content block is never closed")
    if deltas != 1:
        problems.append(f"{deltas} message_delta events, expected 1")
    return problems


def drop_content(chunk):
    """A copy of a stream chunk without delta.content (tool cases: free text before the call)."""
    out = dict(chunk)
    out["choices"] = [{**ch, "delta": {k: x for k, x in ch["delta"].items() if k != "content"}} if "delta" in ch else ch
                      for ch in chunk.get("choices", [])]
    return out


def tool_arguments(obj, chunks):
    """Every tool call must carry arguments that parse to a JSON object."""
    calls = {}
    for choice in (obj or {}).get("choices", []):
        for i, call in enumerate((choice.get("message") or {}).get("tool_calls") or []):
            calls[i] = call["function"].get("arguments")
    for c in chunks or []:
        for choice in c.get("choices", []):
            for call in (choice.get("delta") or {}).get("tool_calls") or []:
                i = call.get("index", 0)
                calls[i] = (calls.get(i) or "") + ((call.get("function") or {}).get("arguments") or "")
    bad = []
    for i, text in calls.items():
        try:
            ok = isinstance(json.loads(text), dict)
        except (TypeError, ValueError):
            ok = False
        if not ok:
            bad.append(f"tool call {i}: arguments {client.snip(str(text), 40)!r} are not a JSON object")
    return bad


def prompt_of(usage):
    """Anthropic usage: the prompt is what was read new, read from the cache and written to it."""
    return sum(usage.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))


def spec(objs):
    """Keys that every one of these dicts has, and below them the keys every nested dict (or list element) has.
    Keys that vLLM always sends as null and vLLM-only keys are left out: they are listed apart."""
    out = {}
    for k in set.intersection(*(set(o) for o in objs)):
        vals = [o[k] for o in objs]
        if k in OPAQUE or k in LISTED or any(x is None for x in vals):
            continue        # null in vLLM is not a promise to send the key (that is the null list's business)
        dicts = [x for x in vals if isinstance(x, dict)]
        elems = [e for x in vals if isinstance(x, list) for e in x if isinstance(e, dict)]
        out[k] = spec(dicts) if len(dicts) == len(vals) and dicts else spec(elems) if elems else None
    return out


def chunk_kind(c):
    """What an OpenAI stream chunk carries: its delta keys differ by kind, so each kind is checked on its own."""
    if not c.get("choices"):
        return "chunk:usage" if c.get("usage") else "chunk:empty"
    words = set()
    for ch in c["choices"]:
        d = ch.get("delta") or {}
        words |= {w for w, on in (("role", d.get("role")), ("reasoning", d.get("reasoning")), ("content", d.get("content")),
                                  ("text", ch.get("text")), ("tool", d.get("tool_calls")), ("finish", ch.get("finish_reason"))) if on}
    return "chunk:" + "+".join(sorted(words))


def always(items):
    """{kind: spec} over the stream items of each kind."""
    kinds = {}
    for kind, obj in items:
        kinds.setdefault(kind, []).append(obj)
    return {kind: spec(objs) for kind, objs in kinds.items()}


def lacking(sp, obj, path=""):
    """Paths in sp that obj does not have."""
    missing = []
    for k, sub in (sp or {}).items():
        here = f"{path}.{k}" if path else k
        if not isinstance(obj, dict) or k not in obj:
            missing.append(here)
        elif sub and isinstance(obj[k], dict):
            missing += lacking(sub, obj[k], here)
        elif sub and isinstance(obj[k], list):
            for e in obj[k]:
                missing += lacking(sub, e, here + "[]")
    return missing


def written_of(part):
    """The words of a message or a delta: reasoning, answer, or the text of a plain completion."""
    return "".join(x for k in ("reasoning", "reasoning_content", "content", "text") if isinstance(x := part.get(k), str))


def written_all(obj):
    """The same for a whole reply (OpenAI choices, or Anthropic content blocks); a shape that is not one gives ''."""
    choices, blocks = obj.get("choices"), obj.get("content")
    out = "".join(written_of(ch.get("message") or ch) for ch in choices if isinstance(ch, dict)) if isinstance(choices, list) else ""
    if isinstance(blocks, list):
        out += "".join(b.get("thinking") or b.get("text") or "" for b in blocks if isinstance(b, dict))
    return out


def view(name, path, status, kind, text):
    """Everything the comparison needs from one reply, built the same way for vLLM and for this server."""
    path = path.split("?")[0]
    v = {"status": status, "media": client.media(kind), "problems": [], "events": None, "kinds": None, "finish": None,
         "usage": None, "node": None, "models": set(), "items": [], "stop_reason": None, "content": None, "written": ""}
    if path == "/health":
        return v
    stream = v["media"] == "text/event-stream"
    anthropic = path.startswith("/v1/messages") and not path.endswith("count_tokens")
    free = name in TOOL_CASES
    try:
        if stream and anthropic:
            blocks = [(e, json.loads(d)) for e, d in client.sse_blocks(text)]
            data = [d for _, d in blocks]
            root, kinds_at = None, {}
            for _, d in blocks:
                label = d.get("type")
                if label == "ping":
                    continue
                if label == "content_block_start":
                    kinds_at[d.get("index")] = d["content_block"]["type"]
                    label += ":" + d["content_block"]["type"]
                elif label == "content_block_delta":
                    label += ":" + d["delta"]["type"]
                if free and kinds_at.get(d.get("index")) == "text":
                    continue
                v["items"].append((label, d))
                root = merge(root, {"t": {"object"}, "k": {label: node(d)}})
            v["node"] = root
            v["events"] = anthropic_events(blocks, name)
            v["problems"] += wellformed_anthropic(blocks)
            start = next((d["message"] for d in data if d.get("type") == "message_start"), {})
            last = next((d for d in reversed(data) if d.get("type") == "message_delta"), {})
            v["finish"] = (last.get("delta") or {}).get("stop_reason")
            u, w = start.get("usage") or {}, last.get("usage") or {}
            v["usage"] = {"prompt": prompt_of(u), "completion": w.get("output_tokens")}
            v["models"] = {start.get("model")}
            v["written"] = "".join((d.get("delta") or {}).get("thinking") or (d.get("delta") or {}).get("text") or ""
                                   for d in data if d.get("type") == "content_block_delta")
        elif stream:
            chunks = [c if c == "[DONE]" else json.loads(c) for _, c in client.sse_blocks(text)]
            real = [c for c in chunks if c != "[DONE]"]
            if free:
                real = [drop_content(c) for c in real]
            for c in real:
                v["node"] = merge(v["node"], node(c))
                v["items"].append((chunk_kind(c), c))
            v["events"] = openai_events(chunks, name)
            v["problems"] += wellformed_openai(chunks) + tool_arguments(None, real)
            fins = [ch["finish_reason"] for c in real for ch in c.get("choices", []) if ch.get("finish_reason")]
            v["finish"] = fins[-1] if fins else None
            use = next((c["usage"] for c in reversed(real) if c.get("usage")), None)
            v["usage"] = use and {"prompt": use.get("prompt_tokens"), "completion": use.get("completion_tokens"),
                                  "total": use.get("total_tokens"),
                                  "reasoning": (use.get("completion_tokens_details") or {}).get("reasoning_tokens")}
            v["models"] = {c.get("model") for c in real}
            v["written"] = "".join(written_of(ch.get("delta") or ch) for c in real for ch in c.get("choices", []))
        else:
            obj = json.loads(text)
            if free and isinstance(obj, dict):
                for choice in obj.get("choices", []):
                    (choice.get("message") or {}).pop("content", None)
                if path.startswith("/v1/messages"):
                    obj["content"] = [b for b in obj.get("content", []) if b.get("type") != "text"]
            v["node"] = node(obj)
            if isinstance(obj, dict):
                v["models"] = {obj.get("model")}
                v["written"] = written_all(obj)
                if "choices" in obj and obj["choices"]:
                    choice = obj["choices"][0]
                    msg = choice.get("message") or {}
                    v["kinds"] = [k for k in ("reasoning", "content", "tool_calls") if msg.get(k)]
                    v["finish"] = choice.get("finish_reason")
                    v["stop_reason"], v["content"] = choice.get("stop_reason"), msg.get("content")
                    v["problems"] += tool_arguments(obj, None)
                if obj.get("type") == "message":
                    v["kinds"] = collapse([b.get("type") for b in obj.get("content", [])])
                    v["finish"] = obj.get("stop_reason")
                use = obj.get("usage")
                if isinstance(use, dict) and "prompt_tokens" in use:
                    v["usage"] = {"prompt": use["prompt_tokens"], "completion": use.get("completion_tokens"),
                                  "total": use.get("total_tokens"),
                                  "reasoning": (use.get("completion_tokens_details") or {}).get("reasoning_tokens")}
                elif isinstance(use, dict):
                    v["usage"] = {"prompt": prompt_of(use), "completion": use.get("output_tokens")}
                elif "input_tokens" in obj:
                    v["usage"] = {"prompt": obj["input_tokens"]}
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        v["problems"].append(f"cannot read the reply ({type(e).__name__}: {client.snip(str(e), 80)})")
    v["body"] = text
    return v


# ---- one case -----------------------------------------------------------------------------------------

def error_words(v):
    try:
        e = json.loads(v["body"])["error"]
        return (str(e.get("message")) + " " + str(e.get("param"))).lower() if isinstance(e, dict) else str(e).lower()
    except (ValueError, KeyError, TypeError, AttributeError):
        return ""


def expects_400(name, status, images=False):
    """Whether a case that got this status is held to the 400 of EXPECT_400 and not to what vLLM said."""
    return name in expected_400(images) and (name not in MAY_400 or status == 400)


def judge(name, ref, got, model=MODEL, error_shape=None, images=False):
    """Return Issues for one case. ref and got are view() results; error_shape is the view of any vLLM error
    reply, the shape that the EXPECT_400 cases must have. `images`: the server reads images."""
    out = Issues()
    refused = expects_400(name, got["status"], images)
    want = 400 if refused else ref["status"]
    if got["status"] != want:
        out.fail.append(f"HTTP status {got['status']}, expected {want}" + (" (expected difference from vLLM)" if refused else ""))
        return out
    if name == "health":
        return out
    out.fail += got["problems"]
    want_media = "application/json" if refused else ref["media"]
    if got["media"] != want_media:
        out.fail.append(f"media type {got['media']}, expected {want_media}")
        return out
    if got["node"] is None:
        out.fail.append("status 200 but nothing in the reply (no chunk, no JSON body)")
        return out
    if want >= 400:
        try:
            error = json.loads(got["body"])["error"]
        except (ValueError, KeyError, TypeError):
            out.fail.append("an error needs a JSON body with an error field")
            return out
        if name == "error_key":      # vLLM's gateway sends {"error": "Unauthorized"}; the OpenAI error object is as good
            return out
        if not isinstance(error, dict):
            out.fail.append("error must be an object with message, type, param and code")
            return out
        shape = error_shape if refused else ref
        if shape:
            compare(shape["node"], got["node"], "", out)
        theirs = json.loads(ref["body"])
        if theirs.get("type") == "error":       # the Anthropic shape has no code, and clients go by the type
            if error.get("type") != theirs["error"]["type"]:
                out.fail.append(f"error.type {error.get('type')!r}, vLLM says {theirs['error']['type']!r}")
        elif error.get("code") != got["status"]:
            out.fail.append(f"error.code {error.get('code')!r} is not the HTTP status {got['status']}")
        words = MUST_NAME.get(name) or EXPECT_400.get(name)
        if words and not any(w in error_words(got) for w in words):
            out.fail.append(f"the message does not name the field (any of {', '.join(words)})")
        return out
    compare(ref["node"], got["node"], "", out)
    seen = got["items"]
    if ref["items"] and not seen:
        out.fail.append("a stream without any chunk or event")
    specs = always(ref["items"])
    # a chunk of a kind that vLLM never sent (the end in its own chunk, say) still owes the keys that every one of
    # vLLM's chunks with choices carries
    withs = [o for k, o in ref["items"] if k.startswith("chunk:") and o.get("choices")]
    fallback = spec(withs) if withs else None
    missing = {}
    for k, o in seen:
        sp = specs[k] if k in specs else fallback if k.startswith("chunk:") and o.get("choices") else None
        for p in lacking(sp, o):
            missing.setdefault(k if k in specs else k + " (a kind vLLM never sent)", set()).add(p)
    for kind, bad in missing.items():
        out.fail.append(f"{kind}: not in every chunk here, but vLLM always sends: {', '.join(sorted(bad))}")
    word = STOP_STRINGS.get(name)
    if word and got["finish"] == "stop":
        if got["stop_reason"] != word:
            out.fail.append(f"stop_reason {got['stop_reason']!r}, vLLM reports the stop string {word!r}")
        if word in (got["content"] or ""):
            out.fail.append(f"the text contains the stop string {word!r}; it must end before it")
    free_end = len(FINISH.get(name, ())) > 1        # the model may stop early or run to the limit: both end words are fine
    shown = lambda events: [("finish" if free_end and e.startswith("finish:") else e) for e in events or []]
    if shown(ref["events"]) != shown(got["events"]):
        out.fail.append(f"stream events differ:\n        vLLM: {' '.join(ref['events'])}\n        here: {' '.join(got['events'] or ['(none)'])}")
    if ref["kinds"] != got["kinds"]:
        out.fail.append(f"message parts {got['kinds']}, vLLM {ref['kinds']}")
    if name in FINISH and got["finish"] not in FINISH[name]:
        out.fail.append(f"finish {got['finish']!r}, allowed {sorted(FINISH[name])}")
    if {m for m in got["models"] if m and m != model}:
        out.fail.append(f"model {sorted(m for m in got['models'] if m)} is not the requested {model}")
    ru, gu = ref["usage"], got["usage"]
    if ru and not gu:
        out.fail.append("no usage")
    elif ru and gu:
        if gu["prompt"] != ru["prompt"]:
            out.fail.append(f"prompt tokens {gu['prompt']}, vLLM counted {ru['prompt']} (same template, same count)")
        prompt, done = gu["prompt"], gu.get("completion", 0)
        whole = all(type(x) is int for x in (prompt, done, gu.get("total", 0)))
        if whole and "total" in gu and gu["total"] != prompt + done:
            out.fail.append(f"total_tokens {gu['total']} is not prompt + completion")
        if whole and type(gu.get("reasoning")) is int and gu["reasoning"] > done:
            out.fail.append("reasoning_tokens exceed completion_tokens")
        fixed = EXACT_COMPLETION.get(name, 4 if name == "completion_stream" and got["finish"] == "length" else None)
        if fixed is not None and done != fixed:
            out.fail.append(f"completion tokens {done}, max_tokens fixes it at {fixed}")
        if name == "completion_stream" and got["finish"] == "stop" and whole and done >= 4:
            out.fail.append(f"finish 'stop' but {done} tokens: with max_tokens 4 an early end means fewer than 4")
    return out


def run(url, replies, only=(), model=MODEL, images=False):
    """Replay every case. Returns a list of dicts: name, state (pass | fail | skip), issues, seconds."""
    token, results = client.key(), []
    sample = next((r for r in replies if r["name"] == "error_no_messages"), None)
    error_shape = sample and view(sample["name"], sample["path"], sample["status"], sample["content_type"], sample["body"])
    for ref in replies:
        name = ref["name"]
        if only and name not in only:
            continue
        if name == "error_key" and not token:
            results.append({"name": name, "state": "skip", "issues": Issues(), "seconds": 0, "why": "no NINFER_KEY: a server without a key accepts everything"})
            continue
        body = ref["request"]
        if isinstance(body, dict) and body.get("model") == MODEL:
            body = {**body, "model": model}
        elif isinstance(body, str):
            body = body.encode()
        ask = lambda: client.request(url, ref["path"], body, token="wrong" if name == "error_key" else token, timeout=ANSWER_WAIT,
                                     extra={"Content-Type": ref["sent_as"]} if "sent_as" in ref else None)
        again = None
        try:
            try:
                got = ask()
            except TimeoutError:
                if name not in ASK_AGAIN:
                    raise
                again = f"ASKED AGAIN: no answer in {ANSWER_WAIT:g} s the first time"
                got = ask()
        except (OSError, http.client.HTTPException) as e:
            results.append({"name": name, "state": "fail", "issues": _fail(f"no reply: {type(e).__name__}"), "seconds": 0, "note": again})
            continue
        seen = view(name, ref["path"], got.status, got.kind, got.text)
        found = judge(name, view(name, ref["path"], ref["status"], ref["content_type"], ref["body"]), seen, model, error_shape, images)
        note = None
        if got.status == 200 and seen["usage"] and "completion" in seen["usage"] and name not in TOOL_CASES and not expects_400(name, got.status, images):
            # what the stream carried, counted again by the server's own /tokenize: a chunk sent twice or lost shows here
            ok, line = client.recount(url, token, model, seen["written"], seen["usage"]["completion"])
            if ok is False:
                found.fail.append("the text does not match completion_tokens: " + line)
            note = line if ok else f"token recount NOT done ({line})"
        if again:
            note = f"{again}; {note}" if note else again
        results.append({"name": name, "state": "fail" if found.fail else "pass", "issues": found, "seconds": got.seconds, "note": note,
                        "refused": expects_400(name, got.status, images)})
    return results


def _fail(text):
    out = Issues()
    out.fail.append(text)
    return out


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True, help="base address of the server, e.g. http://127.0.0.1:8082")
    ap.add_argument("--replies", type=Path, help="the replies.json that tools/target/ref/run-second.sh writes (default: crates/rllm-server/tests/data/replies.json, if you put it there)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--images", choices=("on", "off"), default="off",
                    help="on: the server reads images, so the case image is held to the reply of vLLM; off (default): it has to be a 400")
    ap.add_argument("--no-key", action="store_true", help="this server has no key: the wrong-key case is skipped without failing the run")
    ap.add_argument("--strict", action="store_true", help="fields only this server sends are failures")
    ap.add_argument("--strict-null", action="store_true", help="fields vLLM sends as null and this server omits are failures")
    a = ap.parse_args(argv)
    path = a.replies or find_replies()
    if not path or not path.is_file():
        client.say("replies.json not found (looked for " + " and ".join(KNOWN_PLACES) + " upwards from this script); tools/target/ref/run-second.sh writes it, pass it as --replies")
        return 2
    replies = load(path)
    unknown = [n for n in a.only if n not in {r["name"] for r in replies}]
    if unknown:
        client.say("no such case: " + ", ".join(unknown) + "\nknown: " + ", ".join(r["name"] for r in replies))
        return 2
    images = a.images == "on"
    results = run(a.url.rstrip("/"), replies, a.only, a.model, images)
    nulls, extras, listed = {}, {}, {}
    for r in results:
        found = r["issues"]
        for p in found.listed:
            listed.setdefault(p, []).append(r["name"])
        for p in found.null:
            nulls.setdefault(p, []).append(r["name"])
        for p in found.extra:
            extras.setdefault(p, []).append(r["name"])
        if r["state"] == "pass" and ((a.strict and found.extra) or (a.strict_null and found.null)):
            r["state"] = "fail"
            found.fail += [f"extra field {p}" for p in found.extra if a.strict] + [f"omitted null field {p}" for p in found.null if a.strict_null]
        label = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP"}[r["state"]]
        if r.get("refused") and r["state"] == "pass":
            label = "PASS (expected 400)"
        client.say(f"{label:<20} {r['name']:<22} {r['seconds'] * 1000:7.0f} ms" + (f"  {r['why']}" if r.get("why") else "") + (f"  [{r['note']}]" if r.get("note") else ""))
        for text in found.fail:
            client.say("      - " + client.scrub(text))
    failed = [r["name"] for r in results if r["state"] == "fail"]
    skipped = [r["name"] for r in results if r["state"] == "skip"]
    client.say(f"\n{len(results)} cases: {len(results) - len(failed) - len(skipped)} pass, {len(failed)} fail, {len(skipped)} skipped")
    if skipped and not a.no_key:       # a skipped case is not a pass: only --no-key says there is no key
        failed += [f"{n} (skipped: set NINFER_KEY, or pass --no-key when the server has none)" for n in skipped]
    if listed:
        client.say("vLLM-only fields, absent here (listed, not failures):", ", ".join(sorted(listed)))
    if nulls:
        client.say("vLLM sends null, absent here (open decision):", ", ".join(sorted(nulls)))
    if extras:
        client.say("only here (not in vLLM):", ", ".join(sorted(extras)))
    if failed:
        client.say("FAILED:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(client.guarded(main))
