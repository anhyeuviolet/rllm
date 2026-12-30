"""A conversation of several turns, to see what a server reuses of the turns before: are `cached` and the answers right?

  NINFER_KEY=... python multi_turn.py --url http://127.0.0.1:8082 --record turns.json     # a server that keeps prefixes
  python multi_turn.py --url http://127.0.0.1:8082 --replay turns.json                     # the same, with --no-prefix-cache

Standard library only. The server must have nothing else to do: the answers are compared letter by letter, and a step
shared with another request may round differently.

--record talks for some turns on each interface, whole and streamed by turns, with a fixed seed. rllm keeps blocks of
2,048 tokens and the state at the last block boundary below the length of a prompt. So turn n must report exactly the
tokens up to that boundary in the prompt of turn n-1. That only holds when both prompts are alike up to there, which is
checked first with /tokenize. --replay sends the recorded requests again, word for word, to a server without kept
prefixes: no token may be cached, and every answer must be the same. Exit code 1 when anything differs.
"""
import argparse
import json
import sys
import time

import client
import measure_sessions

MODEL = "qwen4-35b-a3b"
BLOCK = 2048
MARGIN = 150        # tokens between the last boundary and the end of a prompt, where the next turn may differ
CHAT, ANTHROPIC = "/v1/chat/completions", "/v1/messages"
ASKS = ["Mật mã két sắt trong tài liệu trên là gì? Trả lời một câu.",
        "Viết một đoạn khoảng 100 chữ tiếng Việt về cách bảo quản sơn trong kho.",
        "Tóm tắt lại hai câu trả lời trên trong ba gạch đầu dòng.",
        "Dịch phần tóm tắt đó sang tiếng Anh."]


class Wrong(Exception):
    pass


def tokens_of(url, token, model, messages):
    r = client.request(url, "/tokenize", {"model": model, "messages": messages, "add_generation_prompt": True,
                                          "chat_template_kwargs": {"enable_thinking": False}}, token)
    if r.status != 200:
        raise Wrong(f"/tokenize: HTTP {r.status} {client.snip(r.text, 200)}")
    return r.json()["tokens"]


def boundary(length):
    """The last block boundary that leaves a token to read: where the state of a prompt is kept."""
    return (length - 1) // BLOCK * BLOCK


def common(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return n


def body_of(path, model, messages, count, seed, stream):
    body = {"model": model, "messages": messages, "max_tokens": count, "seed": seed, "stream": stream}
    if path == CHAT:
        body["chat_template_kwargs"] = {"enable_thinking": False}
        if stream:
            body["stream_options"] = {"include_usage": True}
    else:
        body["thinking"] = {"type": "disabled"}
        del body["seed"]                    # not a field of this interface: the answer is drawn greedily instead
        body["temperature"] = 0
    return body


def ask(url, token, path, body):
    """{text, finish, prompt, cached, output, seconds} of one request."""
    began = time.perf_counter()
    r = client.request(url, path, body, token)
    if r.status != 200:
        raise Wrong(f"{path}: HTTP {r.status} {client.snip(r.text, 200)}")
    if path == CHAT:
        if body["stream"]:
            chunks = [json.loads(d) for _, d in client.sse_blocks(r.text) if d != "[DONE]"]
            choices = [c for chunk in chunks for c in chunk.get("choices") or []]
            text = "".join((c.get("delta") or {}).get("content") or "" for c in choices)
            finish = next((c["finish_reason"] for c in choices if c.get("finish_reason")), None)
            usage = next((c["usage"] for c in reversed(chunks) if c.get("usage")), None)
        else:
            whole = r.json()
            text, finish = whole["choices"][0]["message"]["content"], whole["choices"][0]["finish_reason"]
            usage = whole["usage"]
        prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    else:
        if body["stream"]:
            events = [json.loads(d) for _, d in client.sse_blocks(r.text)]
            text = "".join(e["delta"].get("text", "") for e in events if e["type"] == "content_block_delta")
            last = next(e for e in events if e["type"] == "message_delta")
            first = next(e for e in events if e["type"] == "message_start")["message"]["usage"]
            finish, usage = last["delta"]["stop_reason"], last["usage"]
            for k in ("input_tokens", "cache_read_input_tokens"):
                if first.get(k) != usage.get(k):
                    raise Wrong(f"message_start says {k} {first.get(k)}, message_delta {usage.get(k)}")
        else:
            whole = r.json()
            text = "".join(b.get("text", "") for b in whole["content"])
            finish, usage = whole["stop_reason"], whole["usage"]
        cached, output = usage.get("cache_read_input_tokens"), usage["output_tokens"]
        prompt = usage["input_tokens"] + (cached or 0)
    return {"text": text, "finish": finish, "prompt": prompt, "cached": cached, "output": output,
            "seconds": round(time.perf_counter() - began, 2)}


def record(url, token, model, lines, count, seed, salt):
    """Every turn with its request and its answer, and what was wrong."""
    turns, wrong = [], []
    for path in (CHAT, ANTHROPIC):
        messages, before = [], None
        text = measure_sessions.doc(len(turns), lines, f"{path} {salt}")
        for i, question in enumerate(ASKS):
            # The third turn brings another document, so that the fourth can reuse more than the others.
            more = {0: text, 2: measure_sessions.doc(9, lines // 5, salt)}.get(i)
            content = f"{more}\n\n{question}" if more else question
            ids = tokens_of(url, token, model, messages + [{"role": "user", "content": content}])
            # Keeps the boundary away from the end, where the next turn says something else.
            while (len(ids) - 1) % BLOCK < MARGIN:
                content = f"Ghi chú {len(ids)}: kho mở cửa lúc bảy giờ sáng.\n{content}" if i else f"Ghi chú {len(ids)}.\n{content}"
                ids = tokens_of(url, token, model, messages + [{"role": "user", "content": content}])
            messages = messages + [{"role": "user", "content": content}]
            want = boundary(len(before)) if before else 0
            if before and common(before, ids) < want:
                raise Wrong(f"{path} turn {i + 1}: the prompts part at token {common(before, ids)}, before the boundary {want}: this test cannot tell")
            body = body_of(path, model, messages, count, seed + i, i % 2 == 1)
            got = ask(url, token, path, body)
            name = f"{path} turn {i + 1}{' streamed' if body['stream'] else ''}"
            ok = got["cached"] == want and got["prompt"] == len(ids)
            client.say(f"{'OK' if ok else 'WRONG':<6}{name}: prompt {got['prompt']} cached {got['cached']} (expected {want}), "
                       f"{got['output']} tokens, {got['finish']}, {got['seconds']} s")
            if got["cached"] != want:
                wrong.append(f"{name}: cached {got['cached']}, expected {want}")
            if got["prompt"] != len(ids):
                wrong.append(f"{name}: a prompt of {got['prompt']} tokens, /tokenize says {len(ids)}")
            if not (got["text"] or "").strip():
                raise Wrong(f"{name}: an empty answer")
            turns.append({"name": name, "path": path, "body": body, "got": got})
            messages = messages + [{"role": "assistant", "content": got["text"]}]
            before = ids
    return turns, wrong


def replay(url, token, turns):
    wrong = []
    for turn in turns:
        got, was = ask(url, token, turn["path"], turn["body"]), turn["got"]
        found = [f"{k} {got[k]!r}, was {was[k]!r}" for k in ("prompt", "output", "finish") if got[k] != was[k]]
        if got["cached"]:
            found.append(f"cached {got['cached']} on a server that should keep nothing")
        if got["text"] != was["text"]:
            at = common(got["text"], was["text"])
            found.append(f"another text from character {at}: {client.snip(got['text'][at:], 40)!r}, was {client.snip(was['text'][at:], 40)!r}")
        client.say(f"{'WRONG' if found else 'OK':<6}{turn['name']}: {got['output']} tokens, {got['seconds']} s, was {was['seconds']} s"
                   f" with {was['cached']} cached")
        wrong += [f"{turn['name']}: {f}" for f in found]
    return wrong


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True, help="base address of the server, e.g. http://127.0.0.1:8082")
    way = ap.add_mutually_exclusive_group(required=True)
    way.add_argument("--record", help="talk to a server that keeps prefixes and write the turns here")
    way.add_argument("--replay", help="send the turns of this file to a server that keeps none")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--lines", type=int, default=600, help="lines of the document that opens a conversation, about 36 tokens each")
    ap.add_argument("--gen", type=int, default=200, help="the longest answer")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args(argv)
    url, token = a.url.rstrip("/"), client.key()
    try:
        if a.record:
            turns, wrong = record(url, token, a.model, a.lines, a.gen, a.seed, time.time_ns())
            with open(a.record, "w", encoding="utf-8") as f:
                f.write(client.scrub(json.dumps(turns, ensure_ascii=False, indent=1)))
        else:
            with open(a.replay, encoding="utf-8") as f:
                turns = json.load(f)
            wrong = replay(url, token, turns) if turns else ["no turns in the file"]
    except Wrong as e:
        wrong = [str(e)]
    if wrong:
        client.say("FAILED:\n  " + "\n  ".join(wrong))
        return 1
    client.say(f"{len(turns)} turns OK")
    return 0


if __name__ == "__main__":
    sys.exit(client.guarded(main))
