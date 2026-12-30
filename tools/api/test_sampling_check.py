"""Self-test of sampling_check.py against a small server with a model of 40 letters, that is right or wrong in one way.
Standard library only.

  python test_sampling_check.py [-v]     RLLM_SERVER=<rllm-server> RLLM_TOKENIZER=<dir> also asks the real program with --fake
"""
import contextlib
import io
import json
import math
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import client  # noqa: E402
import sampling_check as script  # noqa: E402
from test_api import SECRET, Server, dump_sse  # noqa: E402

LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMN"
THOUGHTS, END = 700, "<end>"


def logits(prompt, said):
    """Of every letter after `said`: the same for the same last three letters, which makes texts that repeat."""
    draw = random.Random(prompt + "".join(said[-3:]))
    return {letter: draw.uniform(0, 6) for letter in LETTERS}


def generate(body, seed, fault):
    """([(letter, score, [(letter, score)])], letters of reasoning) as a server that heeds `body` says them."""
    text = body.get("prompt") or body["messages"][-1]["content"]
    thinks = body.get("reasoning_effort", "none") != "none" or (body.get("thinking") or {}).get("type") == "enabled"
    limit = body.get("thinking_token_budget", (body.get("thinking") or {}).get("budget_tokens"))
    if fault == "the limit is ignored":
        limit = None
    thoughts = 0 if not thinks else 1500 if "budget_tokens" in (body.get("thinking") or {}) else THOUGHTS
    if limit is not None:
        thoughts = min(thoughts, limit)
    if fault == "the limit changes the start" and limit is not None:
        text += "!"
    draw, said, out = random.Random(seed), [], []
    presence, frequency, repetition = (body.get(k, d) for k, d in (("presence_penalty", 0), ("frequency_penalty", 0), ("repetition_penalty", 1)))
    if fault == "penalties do nothing":
        presence = frequency = 0
    if fault == "the other penalty":
        presence, frequency = frequency, presence
    for at in range(thoughts + min(body["max_tokens"], 60)):
        row = logits(text + ("think" if at < thoughts else ""), said)
        if fault == "penalties in the scores":
            row = {t: x - presence * (t in said) - frequency * said.count(t) for t, x in row.items()}
        total = math.log(sum(math.exp(x) for x in row.values()))
        scores = {t: x - total for t, x in row.items()}
        after = {t: (x / repetition if t in said else x) - presence * (t in said) - frequency * said.count(t) for t, x in row.items()}
        if body.get("temperature") == 0:
            drawn = max(after, key=after.get)
        else:
            drawn = draw.choices(list(after), [math.exp(x) for x in after.values()])[0]
        top = body.get("top_logprobs") or (body["logprobs"] if type(body.get("logprobs")) is int else 0)
        best = sorted(scores.items(), key=lambda t: -t[1])[:top]
        if drawn not in dict(best):
            best = [(drawn, scores[drawn]), *best[:top - 1]] if top else []
        said.append(drawn)
        out.append((drawn, scores[drawn] + (0.05 if fault == "scores are off" and at == 7 else 0), best))
    return out, thoughts


def refuses(path, body):
    top, budget = body.get("top_logprobs", 0), body.get("thinking_token_budget", 0)
    return (top and not body.get("logprobs") or not 0 <= top <= 20 or abs(body.get("presence_penalty", 0)) > 2
            or abs(body.get("frequency_penalty", 0)) > 2 or body.get("repetition_penalty", 1) <= 0 or body.get("n", 1) < 1
            or body.get("n", 1) > 1 and body.get("temperature") == 0 or not isinstance(budget, int) or budget < 0
            or (body.get("thinking") or {}).get("budget_tokens", 1024) < 1024)


def serve(fault=None):
    def answer(method, path, headers, raw):
        reply = lambda status, body: (status, "application/json", json.dumps(body).encode())
        if path == "/v1/models":
            return reply(200, {"data": [{"id": "toy"}]})
        body = json.loads(raw)
        if path == "/tokenize":
            return reply(200, {"count": len(body["prompt"])})
        if refuses(path, body) and fault != "nothing is refused":
            return reply(400, {"error": {"message": "no"}})
        one = lambda t, s: {"token": t, "logprob": s, "bytes": list(t.encode())}
        content = lambda tokens: [{**one(t, s), "top_logprobs": [one(*b) for b in best]} for t, s, best in tokens]
        choices, count, reasoned = [], 0, 0
        for i in range(body.get("n", 1)):
            seed = body.get("seed", 0) + (0 if fault == "the same seed" else i)
            tokens, thoughts = generate(body, seed, fault)
            count, reasoned = count + len(tokens), reasoned + thoughts
            letters = "".join(t for t, *_ in tokens)
            choice = {"index": i, "finish_reason": "stop"}
            if path == script.TEXT:
                choice |= {"text": letters, "logprobs": {"tokens": [t for t, *_ in tokens], "token_logprobs": [s for _, s, _ in tokens],
                                                         "top_logprobs": [dict(b) for *_, b in tokens], "text_offset": list(range(len(tokens)))}}
            else:
                choice["message"] = {"reasoning": letters[:thoughts] or None, "content": letters[thoughts:]}
                choice["logprobs"] = {"content": content(tokens)} if body.get("logprobs") else None
            choices.append(choice)
        if path == script.MESSAGES:
            message = choices[0]["message"]
            return reply(200, {"content": [{"type": "thinking", "thinking": message["reasoning"]}, {"type": "text", "text": message["content"]}],
                               "stop_reason": "end_turn"})
        if fault == "the prompt is counted for each":
            count += 1
        if body.get("stream"):
            events = []
            for choice in reversed(choices):
                scores = choice["logprobs"]
                if fault == "a stream loses scores" and scores:
                    scores = {"content": scores["content"][1:]}
                events.append([None, {"choices": [{"index": choice["index"], "delta": {"content": choice["message"]["content"]}, "logprobs": scores,
                                                   "finish_reason": None}]}])
                events.append([None, {"choices": [{"index": choice["index"], "delta": {}, "finish_reason": "stop"}]}])
            return 200, "text/event-stream", dump_sse([*events, [None, "[DONE]"]]).encode()
        return reply(200, {"choices": choices, "usage": {"prompt_tokens": 9, "completion_tokens": count,
                                                         "completion_tokens_details": {"reasoning_tokens": reasoned}}})
    return Server(answer)


def run(url, *more):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = script.main(["--url", url, *more])
    return code, out.getvalue()


class Toy(unittest.TestCase):
    def test_a_right_server_passes_and_a_wrong_one_fails_in_its_part(self):
        parts = ["logprobs", "penalties", "n", "thinking", "refused"]
        with serve() as s:
            code, out = run(s.url, "--only", *parts, "speed")
            self.assertEqual(code, 0, out)
        for fault, part in (("scores are off", "logprobs"), ("a stream loses scores", "logprobs"), ("penalties do nothing", "penalties"),
                            ("the other penalty", "penalties"), ("penalties in the scores", "penalties"), ("the same seed", "n"),
                            ("the prompt is counted for each", "n"), ("the limit is ignored", "thinking"),
                            ("the limit changes the start", "thinking"), ("nothing is refused", "refused")):
            with self.subTest(fault), serve(fault) as s:
                code, out = run(s.url, "--only", part)
                self.assertEqual(code, 1, out)
                self.assertIn(f"{part}=FAIL", out)
                self.assertNotIn("another shape", out)

    def test_a_file_of_another_run_is_compared(self):
        with tempfile.TemporaryDirectory(prefix="rllm-sampling-") as d, serve() as s:
            kept = Path(d) / "a.json"
            self.assertEqual(run(s.url, "--only", "refused", "--save", str(kept))[0], 0)
            code, out = run(s.url, "--only", "refused", "--against", str(kept))
            self.assertEqual(code, 0, out)
            self.assertIn("largest difference=0.0000", out)
            for size, wanted in ((0.01, 0), (0.05, 1)):
                other = json.loads(kept.read_text(encoding="utf-8"))
                other["list"][5][1] += size
                changed = Path(d) / "b.json"
                changed.write_text(json.dumps(other), encoding="utf-8")
                self.assertEqual(run(s.url, "--only", "refused", "--against", str(changed))[0], wanted)

    def test_a_server_that_is_not_there(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(script.main(["--url", f"http://127.0.0.1:{port}"]), 2)


class Parts(unittest.TestCase):
    def test_answers_may_part_only_at_a_near_tie(self):
        token = lambda t, s, *best: (t, s, [(t, s), *best])
        same = [token("a", -0.1, ("b", -3.0))]
        self.assertEqual(script.compare(same, same)[3:], (None, True))
        near = script.compare([*same, token("a", -0.70, ("b", -0.72))], [*same, token("b", -0.70, ("a", -0.71))])
        self.assertEqual((near[0], near[3], near[4]), (1, 1, True))
        far = script.compare([*same, token("a", -0.1, ("b", -3.0))], [*same, token("b", -0.1, ("a", -3.0))])
        self.assertEqual((far[3], far[4]), (1, False))
        # One that ends early without a reason in the scores.
        self.assertEqual(script.compare(same, same * 2)[3:], (1, False))

    def test_the_penalties_are_those_of_the_answer_so_far(self):
        tokens = [("a", -0.5, [("a", -0.5), ("b", -1.2)]), ("a", -0.5, [("a", -0.5), ("b", -1.2)]), ("b", -1.2, [("a", -0.5), ("b", -1.2)])]
        self.assertEqual([script.next_token(tokens, at, 0, 0.4)[0] for at in range(3)], ["a", "a", "b"])
        self.assertEqual([script.next_token(tokens, at, 1, 0)[0] for at in range(3)], ["a", "b", "b"])

    def test_the_recorded_answers_of_vllm_are_read(self):
        if not os.environ.get("RLLM_REPLIES"):
            self.skipTest("RLLM_REPLIES names no replies.json")
        path = Path(os.environ["RLLM_REPLIES"])
        cases = {c["name"]: c for c in json.loads(path.read_text(encoding="utf-8"))}

        class Again:
            model = "m"

            def ask(self, path, body):
                return json.loads(next(c for c in cases.values() if c["path"] == path and "logprobs" in (c["request"] or {}))["body"])
        pairs = list(script.recorded(Again(), path))
        self.assertEqual([name for name, *_ in pairs], ["chat_logprobs", "completion_ids"])
        for _, ours, _ in pairs:
            script.check_scores(ours, 2, True)
        self.assertTrue(script.against(pairs, lambda *_: None))


class Real(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("RLLM_SERVER") and os.environ.get("RLLM_TOKENIZER"), "RLLM_SERVER and RLLM_TOKENIZER are not set")
    def test_the_real_program_passes_where_a_fixed_text_can(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            at = f"127.0.0.1:{s.getsockname()[1]}"
        server = subprocess.Popen([os.environ["RLLM_SERVER"], os.environ["RLLM_TOKENIZER"], "--fake", "--listen", at],
                                  env={**os.environ, client.KEY_ENV: SECRET}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(300):
                with contextlib.suppress(OSError):
                    if client.request("http://" + at, "/health", timeout=5).status == 200:
                        break
                time.sleep(0.1)
            code, out = run("http://" + at, "--only", "logprobs", "refused", "speed")
            # It says the same with every seed, so its answers cannot be told apart: a FAIL.
            same, _ = run("http://" + at, "--only", "n")
        finally:
            server.kill()
            server.wait()
        self.assertEqual((code, same), (0, 1), out)


if __name__ == "__main__":
    os.environ[client.KEY_ENV] = SECRET
    unittest.main()
