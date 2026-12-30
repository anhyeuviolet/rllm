"""Hold a live server to `logprobs`, the penalties, `n` and the limit of the reasoning.
Standard library only.

  NINFER_KEY=... python3 sampling_check.py --url http://127.0.0.1:18082 [--only logprobs penalties n thinking refused speed]
                                           [--save FILE] [--against FILE] [--replies replies.json] [--out FILE]

What it asks:
  logprobs   every token has its score, the drawn one is among the likeliest of a greedy answer, the chances sum to no more
             than one, a stream says the same as a whole answer; in chat, with thinking, in /v1/completions
  penalties  the scores are those before the penalties, so from them and the tokens so far this script says which token has
             to come next. `repetition_penalty` works on the logits themselves and is only checked to change the answer
  n          each answer of `n` is the one of a request of its own with the next seed; the usage; the indexes of a stream
  thinking   the reasoning ends at the limit, is the same as without one up to there, and an answer follows
  refused    values that vLLM refuses: HTTP 400
  speed      tokens a second of one question free, without drafts, with each of these, and with a limit that is not reached

`--save` keeps the tokens and scores of a few greedy questions. `--against` compares with such a file, of vLLM or of another
run, up to the first token where the two answers part. `--replies` does so with the two recorded answers of vLLM. A score may
differ by 0.02. Where the two likeliest tokens are closer than 0.1 the answers may part, else that is wrong.

Numbers only are printed and kept with --out; the file of --save has the tokens of the questions below and nothing else.
Exit code: 0 all right, 1 something is wrong, 2 the server cannot be asked.
"""
import argparse
import http.client
import json
import math
import sys
from pathlib import Path

import client

CHAT, TEXT, MESSAGES = "/v1/chat/completions", "/v1/completions", "/v1/messages"
PARTS = ("logprobs", "penalties", "n", "thinking", "refused", "speed")
APART = 0.02                            # what a score may differ from that of vLLM
NEAR = 0.1                              # closer than this the two likeliest tokens may change places
SLACK = 1e-3                            # rounding of the scores of one server

QUESTIONS = [
    ("short", "Trả lời một từ: thủ đô Việt Nam?", "none"),
    ("list", "Kể tên mười loại rau, mỗi loại một dòng, không viết gì khác.", "none"),
    ("prose", "Viết một đoạn khoảng 100 chữ về nghề sơn nhà.", "none"),
    ("code", "Write a Python function that reverses a linked list. Code only.", "none"),
    ("sum", "17 nhân 23 bằng bao nhiêu?", "low"),
]
LONG = "Chứng minh rằng có vô số số nguyên tố, rồi tìm mọi số nguyên tố nhỏ hơn 100 có tổng hai chữ số bằng 10."


def user(text):
    return [{"role": "user", "content": text}]


class Wrong(Exception):
    """Something the server said is wrong."""


def want(fine, why):
    if not fine:
        raise Wrong(why)


class Server:
    def __init__(self, base, model, token):
        self.base, self.model, self.token = base, model, token

    def post(self, path, body, **headers):
        extra = {k.replace("_", "-"): v for k, v in headers.items()}
        return client.request(self.base, path, {"model": self.model, **body}, token=self.token, extra=extra)

    def ask(self, path, body, **headers):
        reply = self.post(path, body, **headers)
        want(reply.status == 200, f"HTTP {reply.status} for {sorted(k for k in body if k not in ('messages', 'prompt'))}")
        return reply.json()

    def events(self, path, body):
        reply = self.post(path, {**body, "stream": True})
        want(reply.status == 200, f"HTTP {reply.status} for a stream")
        blocks = [data for _, data in client.sse_blocks(reply.text)]
        want(blocks and blocks[-1] == "[DONE]", "a stream without its end")
        return [json.loads(data) for data in blocks[:-1]]


def tokens_of(content):
    """[(bytes, score, [(bytes, score)])] of `logprobs.content` of a chat."""
    same = lambda one: (tuple(one["bytes"]) or one["token"], one["logprob"])
    return [(*same(one), [same(top) for top in one["top_logprobs"]]) for one in content]


def tokens_of_lists(lists):
    """The same of `logprobs` of a completion, which has texts and no bytes."""
    return [(token, score, sorted(top.items(), key=lambda t: -t[1]))
            for token, score, top in zip(lists["tokens"], lists["token_logprobs"], lists["top_logprobs"])]


def check_scores(tokens, top, greedy):
    """What holds of any list of scores with `top` of the likeliest."""
    want(tokens, "no scores")
    for at, (token, score, best) in enumerate(tokens):
        want(math.isfinite(score) and score <= SLACK, f"score {score} at {at}")
        want(top <= len(best) <= top + 1 or not top, f"{len(best)} of {top} likeliest at {at}")
        if not best:
            continue
        want((token, score) in best, f"the drawn token is not in the list at {at}")
        chances = sum(math.exp(s) for _, s in best)
        want(chances <= 1 + SLACK, f"chances that sum to {chances} at {at}")
        if greedy:
            want(score >= max(s for _, s in best) - SLACK, f"a greedy token that is not the likeliest at {at}")


def compare(ours, theirs):
    """(tokens compared, largest difference, places that differ by more than may be, where the answers part or None,
    whether they part for a reason: two tokens that are nearly as likely)."""
    largest, over = 0.0, 0
    for at, (a, b) in enumerate(zip(ours, theirs)):
        if a[0] != b[0]:
            gap = min(abs(x[2][0][1] - x[2][1][1]) if len(x[2]) > 1 else math.inf for x in (a, b))
            # By score: the drawn token stands first and may be the second likeliest.
            return at, largest, over, at, gap <= NEAR
        apart = abs(a[1] - b[1])
        largest, over = max(largest, apart), over + (apart > APART)
    count = min(len(ours), len(theirs))
    return count, largest, over, None if len(ours) == len(theirs) else count, len(ours) == len(theirs)


def body_of(question, effort, **more):
    return {"messages": user(question), "reasoning_effort": effort, "temperature": 0, "max_tokens": 300, **more}


def scored(server, name):
    _, question, effort = next(q for q in QUESTIONS if q[0] == name)
    whole = server.ask(CHAT, body_of(question, effort, logprobs=True, top_logprobs=5))
    choice = whole["choices"][0]
    return whole, choice, tokens_of(choice["logprobs"]["content"])


def logprobs(server, say):
    for name, question, effort in QUESTIONS:
        whole, choice, tokens = scored(server, name)
        check_scores(tokens, 5, True)
        want(len(tokens) == whole["usage"]["completion_tokens"], f"{name}: {len(tokens)} scores, usage says otherwise")
        said = "".join(one["token"] for one in choice["logprobs"]["content"])
        for part in ("reasoning", "content"):
            want((choice["message"].get(part) or "").strip() in said, f"{name}: the tokens do not say the {part}")
        events = server.events(CHAT, body_of(question, effort, logprobs=True, top_logprobs=5))
        parts = [e["choices"][0]["logprobs"]["content"] for e in events if e["choices"] and e["choices"][0].get("logprobs")]
        streamed = tokens_of([one for part in parts for one in part])
        count, largest, over, parted, _ = compare(streamed, tokens)
        want(parted is None and not over, f"{name}: the stream is another answer at {parted}, difference {largest:.4f}")
        # Without scores the answer is the same: they change no draw.
        plain = server.ask(CHAT, body_of(question, effort))["choices"][0]["message"]
        want(plain["content"] == choice["message"]["content"], f"{name}: another answer without scores")
        say(f"  {name:<8} tokens={count} stream differs by {largest:.6f}")
    body = {"prompt": "The capital of France is", "max_tokens": 30, "temperature": 0, "logprobs": 3}
    lists = server.ask(TEXT, body)["choices"][0]["logprobs"]
    want(len({len(lists[k]) for k in ("tokens", "token_logprobs", "top_logprobs", "text_offset")}) == 1, "lists of different lengths")
    check_scores(tokens_of_lists(lists), 0, True)
    say(f"  text     tokens={len(lists['tokens'])}")


def next_token(tokens, at, presence, frequency):
    """The token that these two penalties make the likeliest at `at`, and how far the next one is behind."""
    before = [t for t, *_ in tokens[:at]]
    after = lambda t, s: s - frequency * before.count(t) - presence * (t in before)
    order = sorted(((after(t, s), t) for t, s in dict(tokens[at][2]).items()), key=lambda x: -x[0])
    return order[0][1], order[0][0] - order[1][0]


def penalties(server, say):
    # Free prose: on the real model a word asked for twenty times stays the likeliest by more than any of these penalties take.
    question = "Viết một đoạn khoảng 100 chữ về nghề sơn nhà."
    plain = server.ask(CHAT, body_of(question, "none", max_tokens=150, logprobs=True, top_logprobs=20))["choices"][0]
    plain, free = plain["message"]["content"], tokens_of(plain["logprobs"]["content"])
    for name, presence, frequency in (("presence", 1.5, 0), ("frequency", 0, 0.8), ("both", 0.7, 0.4), ("below", -0.5, -0.5)):
        body = body_of(question, "none", max_tokens=150, presence_penalty=presence, frequency_penalty=frequency, logprobs=True, top_logprobs=20)
        choice = server.ask(CHAT, body)["choices"][0]
        tokens = tokens_of(choice["logprobs"]["content"])
        moved = 0
        for at, (token, _, best) in enumerate(tokens):
            wanted, ahead = next_token(tokens, at, presence, frequency)
            # Tokens beyond the 20 likeliest are not known here. They could only win where all of these fell far.
            known = len(best) == 20
            want(token == wanted or ahead < SLACK or not known, f"{name}: another token than the penalties ask for at {at}")
            moved += token != max(best, key=lambda t: t[1])[0]
        want(moved or presence < 0, f"{name}: the penalties changed nothing")
        # Up to where the answer leaves the one without penalties, and there too, the scores are the same.
        _, _, over, parted, _ = compare(tokens, free)
        if parted is not None and parted < min(len(tokens), len(free)):
            ours, theirs = dict(tokens[parted][2]), dict(free[parted][2])
            over += any(abs(ours[t] - theirs[t]) > APART for t in ours.keys() & theirs.keys())
        want(not over, f"{name}: the scores are not those before the penalties")
        say(f"  {name:<10} tokens={len(tokens)} drawn against the likeliest={moved}")
    other = server.ask(CHAT, body_of(question, "none", max_tokens=150, repetition_penalty=1.3))["choices"][0]["message"]["content"]
    want(other != plain, "repetition: the penalty changed nothing")
    say("  repetition changed the answer")


def several(server, say):
    question = "Viết một câu quảng cáo sơn nhà."
    base = {"messages": user(question), "reasoning_effort": "none", "max_tokens": 80, "temperature": 1}
    whole = server.ask(CHAT, {**base, "n": 3, "seed": 100})
    choices = whole["choices"]
    want([c["index"] for c in choices] == [0, 1, 2], "indexes")
    count = 0
    for i, choice in enumerate(choices):
        one = server.ask(CHAT, {**base, "seed": 100 + i})
        want(one["choices"][0]["message"]["content"] == choice["message"]["content"], f"answer {i} is not that of seed {100 + i}")
        count += one["usage"]["completion_tokens"]
        want(one["usage"]["prompt_tokens"] == whole["usage"]["prompt_tokens"], "the prompt is not counted once")
    want(count == whole["usage"]["completion_tokens"], "the usage is not the sum of the answers")
    want(len({c["message"]["content"] for c in choices}) > 1, "all answers are the same")
    texts, ends = ["", "", ""], [0, 0, 0]
    for event in server.events(CHAT, {**base, "n": 3, "seed": 100}):
        for choice in event["choices"]:
            want(not ends[choice["index"]], "an answer goes on after its end")
            texts[choice["index"]] += choice["delta"].get("content") or ""
            ends[choice["index"]] += choice["finish_reason"] is not None
    want(ends == [1, 1, 1] and texts == [c["message"]["content"] for c in choices], "the stream says something else")
    say(f"  3 answers are those of 3 seeds, {count} tokens")


def thinking(server, say):
    base = {"messages": user(LONG), "reasoning_effort": "high", "temperature": 0, "max_tokens": 6000}
    free = server.ask(CHAT, base)
    reasoning = lambda reply: reply["choices"][0]["message"].get("reasoning") or ""
    spent = lambda reply: reply["usage"]["completion_tokens_details"]["reasoning_tokens"]
    say(f"  without a limit {spent(free)} tokens of reasoning")
    for limit in (0, 1, 100, 500):
        reply = server.ask(CHAT, {**base, "thinking_token_budget": limit})
        choice = reply["choices"][0]
        want(spent(reply) <= limit + 1, f"{spent(reply)} tokens of reasoning with a limit of {limit}")
        want(reasoning(free).startswith(reasoning(reply).rstrip("\ufffd")), f"the reasoning before the limit of {limit} is another one")
        want(choice["message"]["content"] or choice["finish_reason"] == "length", f"no answer after a limit of {limit}")
        say(f"  limit {limit:<6} reasoning={spent(reply)} finish={choice['finish_reason']}")
    unreached = server.ask(CHAT, {**base, "thinking_token_budget": 100_000})
    want(unreached["choices"][0]["message"] == free["choices"][0]["message"], "a limit that is not reached changes the answer")
    body = {"messages": user(LONG), "max_tokens": 6000, "temperature": 0, "thinking": {"type": "enabled", "budget_tokens": 1024}}
    reply = server.ask(MESSAGES, body)
    text = "".join(b["thinking"] for b in reply["content"] if b["type"] == "thinking")
    counted = server.ask("/tokenize", {"prompt": text, "add_special_tokens": False})["count"]
    want(counted <= 1024 + 24, f"/v1/messages: {counted} tokens of reasoning with a limit of 1024")
    want(any(b["type"] == "text" and b["text"] for b in reply["content"]), "/v1/messages: no answer after the limit")
    say(f"  /v1/messages limit 1024, reasoning={counted} counted again, stop_reason={reply['stop_reason']}")


REFUSED = [
    (CHAT, {"top_logprobs": 2}), (CHAT, {"logprobs": True, "top_logprobs": 21}), (CHAT, {"logprobs": True, "top_logprobs": -2}),
    (CHAT, {"presence_penalty": 2.5}), (CHAT, {"frequency_penalty": -2.5}), (CHAT, {"repetition_penalty": 0}), (CHAT, {"n": 0}),
    (CHAT, {"n": 2, "temperature": 0}), (CHAT, {"thinking_token_budget": -2}), (CHAT, {"thinking_token_budget": "x"}),
    (MESSAGES, {"thinking": {"type": "enabled", "budget_tokens": 1023}}),
]


def refused(server, say):
    for path, more in REFUSED:
        reply = server.post(path, {"messages": user("a"), "max_tokens": 5, **more})
        want(reply.status == 400, f"HTTP {reply.status} for {more}")
        want(reply.json()["error"]["message"], f"no message for {more}")
    say(f"  {len(REFUSED)} requests")


def speed(server, say):
    plain = body_of("Viết sáu đoạn văn về nghề sơn nhà, mỗi đoạn khoảng 80 chữ.", "none", max_tokens=600)
    server.ask(CHAT, {**plain, "max_tokens": 1})
    rates = {}
    for name, more, headers in (
            ("free", {}, {}), ("limit not reached", {"reasoning_effort": "low", "thinking_token_budget": 100_000}, {}),
            ("free, thinking", {"reasoning_effort": "low"}, {}), ("no drafts", {}, {"x_rllm_mtp": "off"}),
            ("logprobs", {"logprobs": True}, {}), ("logprobs 20", {"logprobs": True, "top_logprobs": 20}, {}),
            ("penalties", {"presence_penalty": 0.01}, {})):
        rate = []
        for _ in range(3):
            reply = server.post(CHAT, {**plain, **more}, **headers)
            want(reply.status == 200, f"HTTP {reply.status}")
            rate.append(reply.json()["usage"]["completion_tokens"] / reply.seconds)
        rates[name] = sorted(rate)[1]
        say(f"  {name:<18} {rates[name]:.1f} tokens/s")
    return rates


def save(server, path):
    kept = {name: scored(server, name)[2] for name, *_ in QUESTIONS}
    path.write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")


def tupled(value):
    """What `tokens_of` gives, read back from a file."""
    key = lambda token: tuple(token) if isinstance(token, list) else token
    return [(key(token), score, [(key(t), s) for t, s in best]) for token, score, best in value]


def against(pairs, say):
    """`pairs`: (name, ours, theirs). True if every difference is one that may be."""
    good, total, worst = True, 0, 0.0
    for name, ours, theirs in pairs:
        count, largest, over, parted, near = compare(ours, theirs)
        fine = not over and (parted is None or near)
        good, total, worst = good and fine, total + count, max(worst, largest)
        end = "to the end" if parted is None else f"they part at {parted}, " + ("a near tie" if near else "NO near tie")
        say(f"  {name:<14} {'ok  ' if fine else 'FAIL'} tokens={count} largest difference={largest:.4f} over {APART}: {over}; {end}")
    say(f"  tokens={total} largest difference={worst:.4f}")
    return good and total > 0


def recorded(server, path):
    """The two answers of vLLM with scores that replies.json has, asked again."""
    for case in json.loads(path.read_text(encoding="utf-8")):
        if case["name"] in ("chat_logprobs", "completion_ids"):
            read = lambda body: (tokens_of(body["choices"][0]["logprobs"]["content"]) if case["path"] == CHAT
                                 else tokens_of_lists(body["choices"][0]["logprobs"]))
            yield case["name"], read(server.ask(case["path"], {**case["request"], "model": server.model})), read(json.loads(case["body"]))


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default=None, help="the name to ask for; default: the first one of /v1/models")
    ap.add_argument("--only", nargs="*", choices=PARTS, default=list(PARTS))
    ap.add_argument("--save", type=Path, help="keep the tokens and scores of the questions here")
    ap.add_argument("--against", type=Path, help="compare with a file of --save")
    ap.add_argument("--replies", type=Path, help="compare with the recorded answers of vLLM in this replies.json")
    ap.add_argument("--out", type=Path, help="keep the results here, no text")
    a = ap.parse_args(argv)
    base, token, say = a.url.rstrip("/"), client.key(), client.say
    try:
        models = client.request(base, "/v1/models", token=token, timeout=30)
        model = a.model or models.json()["data"][0]["id"]
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError) as e:
        say(f"cannot ask {base}: {type(e).__name__}", file=sys.stderr)
        return 2
    server, results, numbers = Server(base, model, token), {}, {}

    def run(name, part):
        say(f"{name}:")
        try:
            found = part()
            results[name] = found is not False
            numbers.update({name: found} if isinstance(found, dict) else {})
        except Wrong as e:
            say(f"  WRONG {e}")
            results[name] = False
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError) as e:
            say(f"  WRONG an answer of another shape, or none: {type(e).__name__}")
            results[name] = False
        say(f"{'OK  ' if results[name] else 'FAIL'} {name}")

    parts = {"logprobs": logprobs, "penalties": penalties, "n": several, "thinking": thinking, "refused": refused, "speed": speed}
    for name in PARTS:
        if name in a.only:
            run(name, lambda part=parts[name]: part(server, say))
    if a.save:
        run("save", lambda: save(server, a.save))
    if a.against:
        kept = json.loads(a.against.read_text(encoding="utf-8"))
        run("against", lambda: against(((n, scored(server, n)[2], tupled(v)) for n, v in kept.items()), say))
    if a.replies:
        run("replies", lambda: against(recorded(server, a.replies), say))
    if a.out:
        a.out.write_text(json.dumps({"ok": results, "numbers": numbers}, indent=1), encoding="utf-8")
    good = bool(results) and all(results.values())
    say("SAMPLING " + ("OK" if good else "FAIL") + " " + " ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in results.items()))
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(client.guarded(main))
