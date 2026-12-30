"""CPU checks for the verdict on looping answers. No card, no vLLM."""
import contextlib
import http.server
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path

import story_check
from story_check import fisher, foreign, judge, text_loop

PROMPT, LOOP = 44, 374


def side(p, rank=1):
    return {"not_finite": 0, "p": p, "rank": rank, "top": [[7, .9, 3.], [8, .1, 1.]], "kept": [[7, .9], [8, .1]]}


def check():
    """An answer that loops, on which every path agrees."""
    text = list(range(PROMPT)) + [1000 + i for i in range(LOOP - PROMPT)] + [5, 6] * 200
    rows = [{"at": p, "token": text[p], "decode": side(.3), "prefill": side(.29), "whole": side(.31),
             "rel": [.02, .02], "distance": [.02, .02]} for p in range(PROMPT + 1, LOOP + 49)]
    layer = {"00.delta": .01, "00.conv": .01, "03.keys": .01, "03.values": .01, "03.index": .01, "03.tail": 0.,
             "ple.history": 0.}
    states = [{"at": p, "not_finite": [0, 0], "decode": dict(layer), "split": dict(layer)} for p in (64, 96, 422)]
    return {"seed": 0, "prompt": PROMPT, "text": text, "loop": LOOP, "last": LOOP + 48, "first_other": None,
            "sampler_differs": [], "positions": rows, "states": states,
            "keys_by_token": {"decode": [.01] * 422, "split": [.01] * 422}}


def vllm(p, **change):
    rows = {str(at): {"p": p, "rank": 2, "top": [[7, .9]]} for at in range(PROMPT + 1, LOOP + 49)}
    rows.update({at[1:]: {"p": q, "rank": 30, "top": [[7, .9]]} for at, q in change.items()})
    return rows


def row(c, at):
    return next(r for r in c["positions"] if r["at"] == at)


REPEATS = [{"name": "again", "first_other": None, "state": "aa"}, {"name": "zeroed", "first_other": None, "state": "aa"}]


class Verdict(unittest.TestCase):
    def test_all_agree_means_the_model(self):
        self.assertEqual(judge(check(), REPEATS, vllm(.2))[0], "a")
        # Nobody but rllm: no verdict, because both of its paths may share the fault.
        self.assertIsNone(judge(check(), REPEATS, None)[0])

    def test_a_token_that_only_decoding_wants_means_the_decode_path(self):
        c = check()
        row(c, LOOP - 3)["prefill"] = side(1e-6, 900)
        # One way to read the text supports it, so rounding explains it.
        self.assertEqual(judge(c, REPEATS, vllm(.2))[0], "a")
        row(c, LOOP - 3)["whole"] = side(2e-6, 700)
        verdict, why = judge(c, REPEATS, vllm(.2))
        self.assertEqual(verdict, "b")
        self.assertTrue(any(f"[{LOOP - 3}]" in line for line in why), why)

    def test_any_fault_of_the_decode_path_itself_is_enough(self):
        for change in (dict(first_other=80), dict(sampler_differs=[90])):
            self.assertEqual(judge(dict(check(), **change), REPEATS, vllm(.2))[0], "b")
        c = check()
        c["states"][1]["not_finite"] = [3, 0]
        self.assertEqual(judge(c, REPEATS, vllm(.2))[0], "b")
        c = check()
        row(c, 100)["decode"] = {"not_finite": 4}
        self.assertEqual(judge(c, REPEATS, vllm(.2))[0], "b")
        for change in (dict(first_other=200), dict(state="bb")):
            self.assertEqual(judge(check(), [REPEATS[0], dict(REPEATS[1], **change)], vllm(.2))[0], "b")

    def test_both_paths_of_rllm_against_the_others(self):
        self.assertEqual(judge(check(), REPEATS, vllm(1e-5))[0], "c")
        self.assertEqual(judge(check(), REPEATS, vllm(.2, _370=1e-5, _373=1e-5))[0], "c")
        # One token alone is a note.
        verdict, why = judge(check(), REPEATS, vllm(.2, _370=1e-5))
        self.assertEqual(verdict, "a")
        self.assertIn("vllm is far below both paths of rllm at [370]", why)
        # So are two on different sides.
        c = check()
        row(c, 373).update(decode=side(.001), prefill=side(.001), whole=side(.001))
        self.assertEqual(judge(c, REPEATS, vllm(.2, _370=1e-5))[0], "a")
        row(c, 372).update(decode=side(.001), prefill=side(.001), whole=side(.001))
        self.assertEqual(judge(c, REPEATS, vllm(.2))[0], "c")

    def test_the_run_of_2026_12_17_is_the_model(self):
        """`cht` at 376 differs between the two paths of rllm, and vLLM sides with prefill."""
        c = check()
        c["loop"] = 377
        row(c, 374).update(decode=side(.029, 6), prefill=side(.017, 9), whole=side(.02, 8))
        # `whole` was not noted. It supported the token, or the verdict had been (b).
        row(c, 376).update(decode=side(.0075, 20), prefill=side(.0006, 90), whole=side(.0009, 80))
        verdict, why = judge(c, REPEATS, vllm(.2, _374=.025, _376=.0003))
        self.assertEqual(verdict, "a")
        self.assertIn("vllm rejects 1 of 15 tokens that lead into the loop [376]", why)
        self.assertIn("at 376: decode 0.0075 #20, prefill 0.0006 #90, vllm 0.0003 #30", why)
        self.assertFalse(any("both paths" in line for line in why), why)
        # More such tokens are no fault that both paths share, but they do not clear decoding either.
        row(c, 375).update(decode=side(.0075, 20), prefill=side(.0006, 90), whole=side(.0009, 80))
        self.assertIsNone(judge(c, REPEATS, vllm(.2, _375=.0003, _376=.0003))[0])

    def test_an_answer_without_a_loop_proves_nothing(self):
        self.assertIsNone(judge(dict(check(), loop=None), REPEATS, vllm(.2))[0])


class Texts(unittest.TestCase):
    def test_loops_of_text(self):
        start = "nước dùng ngọt từ xương heo hầm cả đêm, rồi bà cười."
        self.assertEqual(text_loop(start + "addAction" * 200), len(start))
        self.assertIsNone(text_loop(start * 2))
        self.assertIsNone(text_loop(start + "!!!!!!"))
        self.assertIsNone(text_loop(""))

    def test_foreign_letters(self):
        self.assertTrue(foreign("lá到哪"))
        self.assertFalse(foreign("Buổi sáng ở chợ quê, “đẹp” – 400 chữ"))

    def test_fisher(self):
        self.assertAlmostEqual(fisher(3, 4, 1, 4), .4857, places=4)
        self.assertEqual(fisher(0, 100, 0, 100), 1)
        self.assertLess(fisher(10, 100, 0, 100), .01)


class Server(http.server.BaseHTTPRequestHandler):
    """Answers like vLLM. With `old` it knows nothing of prompt_logprobs."""
    old = False

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["prompt"]
        choice = {"text": "addAction" * 30, "finish_reason": "length"}
        if "prompt_logprobs" in body and not self.old:
            # The token itself comes with its rank, also when it is far behind.
            choice["prompt_logprobs"] = [None] + [
                {"7": {"logprob": -.1, "rank": 1}, str(i): {"logprob": -3., "rank": 33}} for i in prompt[1:]]
        if "logprobs" in body:
            choice["logprobs"] = {"top_logprobs": [{"token_id:7": -.1, "token_id:8": -2.}]}
        reply = json.dumps({"choices": [choice], "usage": {"prompt_tokens": len(prompt), "completion_tokens": 1500}})
        self.send_response(200)
        self.end_headers()
        self.wfile.write(reply.encode())


class Files(unittest.TestCase):
    def run_all(self, old):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), type("S", (Server,), {"old": old}))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as text:
                out = Path(folder)
                story_check.write(out / "check-0.json", check())
                story_check.write(out / "cases.json", [{"name": "story", "prompt": [1, 2], "max_tokens": 1500}])
                story_check.write(out / "repeats.json", REPEATS)
                # The report works from part of the files.
                self.assertEqual(story_check.report(out), [(0, None)])
                story_check.vllm(out, f"http://127.0.0.1:{server.server_port}", 6)
                answers = [{"seed": s, "tokens": 400, "finish": "stop", "ids": [s], "text": "xin chào"} for s in range(6)]
                story_check.write(out / "answers.json", answers)
                found = story_check.read(out / "vllm-0.json")
                story_check.report(out, around=300)
                return found, story_check.report(out), text.getvalue()
        finally:
            server.shutdown()
            server.server_close()

    def test_one_request_gives_every_position(self):
        found, verdicts, text = self.run_all(old=False)
        self.assertEqual(set(found), {str(p) for p in range(PROMPT + 1, LOOP + 49)})
        self.assertEqual(found[str(LOOP)]["rank"], 33)
        self.assertAlmostEqual(found[str(LOOP)]["p"], .0498, places=4)
        self.assertEqual(verdicts, [(0, "a")])
        self.assertIn("loops: 0/6 against 6/6, p=0.002, below 0.05", text)
        self.assertIn("not corrected", text)

    def test_one_request_per_position_when_vllm_cannot(self):
        found, _, _ = self.run_all(old=True)
        low, high = story_check.window(check())
        self.assertEqual(set(found), {str(p) for p in range(low, high + 1)})
        self.assertIsNone(found[str(LOOP)]["p"])
        self.assertAlmostEqual(found[str(LOOP)]["below"], .1353, places=4)


if __name__ == "__main__":
    unittest.main()
