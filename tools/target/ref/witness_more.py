"""Record the answers of the running vLLM service that witness_api.py did not ask for.

  witness_more.py <out dir>

Standard library only, the service as it runs in production. Writes
  replies-more.json   raw status and body: no max_tokens, prompt and output over the context,
                      the effort levels, the errors of /v1/messages, a body that is not JSON
  load.json           how long a completion without max_tokens goes on, how fast a dropped
                      connection frees its place, and what six requests at once look like
                      (status, first token, end, the running and waiting gauges)
A case that fails is recorded and the next one runs. The service key is sent but never stored.
"""
import http.client
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import witness_api
from witness_api import CAPITAL, MODEL, ONE_WORD, raw

CHAT, TEXT, MESSAGES = "/v1/chat/completions", "/v1/completions", "/v1/messages"
CONTEXT = 262144
STORY = [{"role": "user", "content": "Kể một câu chuyện dài về người thợ làm đèn lồng ở Hội An."}]


def calls():
    fixed = {"model": MODEL, "temperature": 0, "seed": 1, "messages": ONE_WORD}
    claude = {"model": MODEL, "max_tokens": 2000, "messages": ONE_WORD}
    cases = [
        ("chat_no_max", CHAT, {**fixed, "reasoning_effort": "none"}),
        # Each part fits the context, the sum does not.
        ("chat_sum_too_long", CHAT, {**fixed, "max_tokens": CONTEXT - 1}),
        ("completion_sum_too_long", TEXT, {"model": MODEL, "prompt": CAPITAL, "max_tokens": CONTEXT - 1}),
        ("messages_sum_too_long", MESSAGES, {**claude, "max_tokens": CONTEXT - 1}),
        ("messages_no_thinking", MESSAGES, {**claude, "thinking": {"type": "disabled"}}),
        ("messages_adaptive", MESSAGES, {**claude, "thinking": {"type": "adaptive", "display": "omitted"}}),
        ("messages_error_model", MESSAGES, {**claude, "model": "other"}),
    ]
    for effort in ("minimal", "low", "medium", "high", "xhigh", "max"):
        cases.append((f"chat_effort_{effort}", CHAT, {**fixed, "max_tokens": 2000, "reasoning_effort": effort}))
        cases.append((f"messages_effort_{effort}", MESSAGES, {**claude, "output_config": {"effort": effort}}))
    return cases


def gauges():
    with urllib.request.urlopen(witness_api.BASE + "/metrics", timeout=10) as reply:
        lines = reply.read().decode().splitlines()
    return {name: sum(float(x.split()[-1]) for x in lines if x.startswith(f"vllm:num_requests_{name}{{"))
            for name in ("running", "waiting")}


def send(path, body, kind="application/json"):
    """The connection and its reply, of which nothing is read yet."""
    connection = http.client.HTTPConnection(witness_api.BASE.split("//")[1], timeout=600)
    connection.request("POST", path, json.dumps({"model": MODEL, **body}), {
        "Content-Type": kind, "Authorization": "Bearer " + witness_api.key()})
    return connection, connection.getresponse()


def story(max_tokens):
    return send(CHAT, {"messages": STORY, "max_tokens": max_tokens, "ignore_eos": True, "stream": True})


def idle(limit=60):
    """Waits until the service has nothing to do. The seconds that took, and the last gauges."""
    start = time.monotonic()
    while (now := gauges())["running"] + now["waiting"] and time.monotonic() - start < limit:
        time.sleep(0.02)
    return round(time.monotonic() - start, 3), now


def text_plain():
    connection, reply = send(CHAT, {"messages": ONE_WORD, "max_tokens": 5}, "text/plain")
    body = reply.read().decode()
    connection.close()
    return {"status": reply.status, "body": body}


def no_limit(most=2000):
    """A completion without max_tokens, given up after `most` events."""
    connection, reply = send(TEXT, {"prompt": CAPITAL, "temperature": 0, "stream": True})
    events, finish = 0, None
    for line in reply:
        if line.startswith(b"data: {"):
            events += 1
            for choice in json.loads(line[6:]).get("choices", []):
                finish = choice.get("finish_reason") or finish
        if events == most:
            break
    reply.close()
    connection.close()
    return {"status": reply.status, "events": events, "finish": finish}


def disconnect():
    idle()
    connection, reply = story(20000)
    for _ in range(20):
        reply.readline()
    before = gauges()
    reply.close()
    connection.close()
    seconds, after = idle()
    # Without a request that was seen to run, the time says nothing.
    return {"status": reply.status, "valid": before["running"] > 0, "before": before, "after": after, "seconds": seconds}


def together(n=6):
    """n equal requests at once. The gauges are read while they run."""
    idle()
    start, rows, seen, done = time.monotonic(), [{"error": "no answer"}] * n, [], threading.Event()

    def one(i):
        connection, reply = story(400)
        first, events = None, 0
        for line in reply:
            if line.startswith(b"data: {"):
                events += 1
                # The first event only names the role.
                if events == 2:
                    first = round(time.monotonic() - start, 3)
        connection.close()
        rows[i] = {"status": reply.status, "first": first, "end": round(time.monotonic() - start, 3), "events": events}

    def watch():
        while not done.is_set():
            try:
                seen.append({"at": round(time.monotonic() - start, 2), **gauges()})
            except OSError:
                pass
            time.sleep(0.1)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    watcher = threading.Thread(target=watch)
    for t in [*threads, watcher]:
        t.start()
    for t in threads:
        t.join()
    done.set()
    watcher.join()
    peak = {k: max((s[k] for s in seen), default=None) for k in ("running", "waiting")}
    return {"valid": all("status" in r for r in rows), "requests": rows, "peak": peak, "gauges": seen}


def attempt(what, *args):
    try:
        return what(*args)
    except Exception as e:  # The time of the card is spent already, and the other cases count.
        # Only the kind: the text of an error could hold the header with the key.
        return {"valid": False, "error": type(e).__name__}


def main(out):
    replies, load, failed = [], {}, 0
    for case in calls():
        reply = {"name": case[0], "path": case[1], "request": case[2], **attempt(raw, *case)}
        failed += "error" in reply
        replies.append(reply)
        # As it goes, so that a later failure loses nothing.
        (out / "replies-more.json").write_text(json.dumps(replies, ensure_ascii=False, indent=1), encoding="utf-8")
        print(case[0], reply.get("status"), str(reply.get("body", reply))[:200].replace("\n", " "), flush=True)
    for what in (text_plain, no_limit, disconnect, together):
        load[what.__name__] = result = attempt(what)
        failed += not result.get("valid", True)
        (out / "load.json").write_text(json.dumps(load, ensure_ascii=False, indent=1), encoding="utf-8")
        print(what.__name__, {k: v for k, v in result.items() if k != "gauges"}, flush=True)
    print("WITNESS_MORE_DONE", len(replies), "failed", failed)
    sys.exit(failed > 0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
