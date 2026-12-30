"""score_places.py on made-up servers and files: python3 -B tools/api/test_score_places.py"""
import contextlib
import http.server
import io
import json
import random
import tempfile
import threading
import unittest
from pathlib import Path

import score_places


def scores(noise, seed, shift=0.0):
    draw, base = random.Random(seed), random.Random(0)
    out = {}
    for i in range(300):
        best = {f"t{j}": -0.1 - 1.5 * j - base.random() for j in range(5)}
        out[f"prose {i}"] = {"token": "t0", "next": i, "best": {t: s + draw.gauss(0, noise) + shift * (t == "t0") for t, s in best.items()}}
    return out


class Report(unittest.TestCase):
    def judge(self, ours, theirs, yard):
        with tempfile.TemporaryDirectory() as made:
            paths = []
            for name, data in (("ours", ours), ("theirs", theirs), ("yard", yard)):
                paths += [f"--{name}", str(Path(made) / f"{name}.json")]
                Path(paths[-1]).write_text(json.dumps(data), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as said:
                return score_places.main(["report", *paths]), said.getvalue()

    def test_nearer_than_the_yard_is_right(self):
        self.assertEqual(self.judge(scores(0.02, 1), scores(0, 2), scores(0.1, 3))[0], 0)

    def test_farther_than_the_yard_is_not(self):
        self.assertEqual(self.judge(scores(0.2, 1), scores(0, 2), scores(0.05, 3))[0], 1)

    def test_scores_that_are_all_a_little_off(self):
        """What a wrong sum over the vocabulary would look like: every place off by the same amount."""
        self.assertEqual(self.judge(scores(0.01, 1, shift=0.2), scores(0, 2), scores(0.1, 3))[0], 1)

    def test_other_places_are_not_compared(self):
        other = scores(0, 1)
        other["prose 5"]["next"] = 999
        self.assertEqual(self.judge(other, scores(0, 2), scores(0.1, 3))[0], 2)


def wide_scores(noise, seed, shift=0.0, swaps=0.0):
    """2,400 places of forty pieces. shift: surer of its likeliest; swaps: share of places with another likeliest."""
    draw, base, out = random.Random(seed), random.Random(0), {}
    for i in range(2400):
        best = {f"t{j}": -0.1 - 1.5 * j - base.random() for j in range(5)}
        best = {t: s + draw.gauss(0, noise) + shift * (t == "t0") for t, s in best.items()}
        if draw.random() < swaps:
            best["t0"], best["t1"] = best["t1"], best["t0"]
        out[f"docs/a b.md#{i // 60} {i}"] = {"token": "t0", "next": i, "best": best}
    return out


class Wide(unittest.TestCase):
    def judge(self, ours, theirs=None, yard=None):
        with tempfile.TemporaryDirectory() as made:
            paths = []
            for name, data in (("ours", ours), ("theirs", theirs or wide_scores(0, 2)), ("yard", yard or wide_scores(0.1, 3))):
                paths += [f"--{name}", str(Path(made) / f"{name}.json")]
                Path(paths[-1]).write_text(json.dumps(data), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as said:
                return score_places.main(["wide", *paths]), said.getvalue()

    def test_moved_as_the_yard_is_right(self):
        code, said = self.judge(wide_scores(0.1, 1))
        self.assertEqual(code, 0, said)
        self.assertIn("WIDE SCORES RIGHT places=2400 pieces=40", said)

    def test_each_fault_is_named(self):
        for ours, line in ((wide_scores(0.15, 1), "moved"), (wide_scores(0.05, 1, shift=0.08), "surer"), (wide_scores(0.02, 1, swaps=0.08), "other")):
            code, said = self.judge(ours)
            self.assertEqual(code, 1, said)
            self.assertRegex(said, rf"(?m)^{line} .*: NOT RIGHT$")

    def test_at_the_limit_nothing_is_decided(self):
        code, said = self.judge(wide_scores(0.05, 1, shift=0.03))
        self.assertEqual((code, "WIDE SCORES NOT DECIDED" in said), (2, True), said)

    def test_too_few_places_are_not_judged(self):
        few = lambda one: dict(list(one.items())[:900])
        self.assertEqual(self.judge(few(wide_scores(0.1, 1)), few(wide_scores(0, 2)), few(wide_scores(0.1, 3)))[0], 2)

    def test_the_pieces_of_this_tree(self):
        made = score_places.pieces(Path(__file__).resolve().parents[2])
        self.assertEqual((len(made), sum(far for *_, far in made), len({name for name, *_ in made})), (40, 8, 40))
        self.assertEqual(len({text for _, text, _ in made}), 40)
        self.assertTrue(all(len(text) >= 5 * score_places.PIECE for _, text, _ in made))


class Server(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply({"data": [{"id": "m"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self.reply({"tokens": [len(w) for w in body["prompt"].split()]})
        assert body["max_tokens"] == 1 and body["logprobs"] == 5
        best = {f"t{j}": -float(j) - 0.1 for j in range(5)}
        self.reply({"choices": [{"logprobs": {"tokens": ["t0"], "token_logprobs": [-0.1], "top_logprobs": [best]}}]})


class Ask(unittest.TestCase):
    def test_every_place_is_asked(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as made, contextlib.redirect_stdout(io.StringIO()):
                out = Path(made) / "a.json"
                code = score_places.main(["ask", "--url", f"http://127.0.0.1:{server.server_port}", "--out", str(out)])
                got = json.loads(out.read_text(encoding="utf-8"))
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(code, 0)
        words = {name: len(text.split()) for name, text in score_places.TEXTS.items()}
        self.assertEqual(len(got), sum(n - score_places.FIRST for n in words.values()) + score_places.FAR)


if __name__ == "__main__":
    unittest.main()
