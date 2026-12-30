"""long_make.py, qwen_tokens.py and long_ask.py with made-up sources and made-up servers. No GPU, no model. python test_long.py

The tokenizer here has a token for every byte, so 300K, 600K and 1M tokens are short texts, and token 262,144 is the real one. With a copy
of the real tokenizer (RLLM_TOKENIZER is its folder) its tokens are checked too.
"""
import base64
import contextlib
import copy
import io
import json
import os
import random
import re
import tempfile
import unittest
from pathlib import Path

import ask
import long_ask
import long_fake
import long_make
from qwen_tokens import HEAD, Tokenizer

REAL = Path(os.environ.get("RLLM_TOKENIZER") or "no-tokenizer")


def words(r, count):
    return ["".join(r.choice("bcdfghjklmnprstvwz") + r.choice("aeiou") for _ in range(r.randrange(2, 5))) for _ in range(count)]


def source(r, lang, size):
    out = []
    while sum(map(len, out)) < size:
        a, b, c, d, e = words(r, 5)
        if lang == "rs":
            out.append(f"/// {' '.join(words(r, 6))}\npub fn {a}_{b}({c}: u32) -> u32 {{\n    let {d} = {c} * {r.randrange(9)};\n    {d} + {e}_{a}({c})\n}}\n")
        else:
            out.append(f"def {a}_{b}({c}):\n    \"\"\"{' '.join(words(r, 6))}\"\"\"\n    {d} = {c} * {r.randrange(9)}\n    return {d} + {e}_{a}({c})\n")
    return "\n".join(out)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if hasattr(Base, "dir"):
            return
        Base.folder = tempfile.TemporaryDirectory()
        Base.dir = Path(Base.folder.name)
        (Base.dir / "tokenizer").mkdir()
        (Base.dir / "tokenizer/tiktoken.model").write_bytes(b"".join(base64.b64encode(bytes([i])) + f" {i}\n".encode() for i in range(256)))
        Base.tokenizer = Tokenizer(Base.dir / "tokenizer")
        r = random.Random(5)
        Base.pool = []
        for n in range(170):
            lang = "rs" if n % 3 else "py"
            pieces = long_make.cut_up(f"made-1.0.0/src/file{n}.{lang}", source(r, lang, 18_000))
            Base.pool.append((f"made-1.0.0/src/file{n}.{lang}", lang, [(p, Base.tokenizer.count(p)) for p in pieces]))
        Base.contexts = [long_make.context(Base.pool, Base.tokenizer, 1, nominal, n) for n in (1, 2) for nominal in long_make.LENGTHS]
        Base.set = Base.dir / "set"
        Base.set.mkdir()
        entries = [long_make.entry(c) for c in Base.contexts]
        for c in Base.contexts:
            long_make.write(Base.set / f"{c['id']}.json", c)
        long_make.write(Base.set / "index.json", dict(hash=long_make.index_hash(entries), contexts=entries))
        Base.edits = [long_make.context(Base.pool, Base.tokenizer, 1, nominal, n, edits=True) for n in (1, 2) for nominal in long_make.LENGTHS]
        Base.edits_set = Base.dir / "set-edits"
        Base.edits_set.mkdir()
        entries = [long_make.entry(c) for c in Base.edits]
        for c in Base.edits:
            long_make.write(Base.edits_set / f"{c['id']}.json", c)
        long_make.write(Base.edits_set / "index.json", dict(of="edits", hash=long_make.index_hash(entries), contexts=entries))


def tearDownModule():
    if hasattr(Base, "folder"):
        Base.folder.cleanup()


class Set(Base):
    def test_two_variants_differ_in_the_signs_of_the_flips_and_nowhere_else(self):
        for c in self.contexts:
            b = long_make.apply(c["text"], c["edits"])
            flips = [q for q in c["questions"] if q["kind"] == "flip"]
            self.assertEqual((len(flips), len(c["edits"])), (10, 10))
            x, y = c["text"].split("\n"), b.split("\n")
            self.assertEqual(len(x), len(y))
            changed = [i for i, (p, q) in enumerate(zip(x, y)) if p != q]
            self.assertEqual(len(changed), 10)
            # Each changed line is of the function that a question asks about.
            asked = {re.search(r"`(\w+)\(", q["ask"])[1] for q in flips}
            self.assertEqual({re.search(r"(?:fn|def) (\w+)\(", x[i] + x[i - 1])[1] for i in changed}, asked)

    def test_every_flip_has_a_neighbour_of_either_sign_in_both_variants(self):
        # The fault of the old set: a neighbour that had the other sign in one variant only.
        for c in self.contexts:
            texts = dict(zip("ab", (c["text"], long_make.apply(c["text"], c["edits"]))))
            for q in (q for q in c["questions"] if q["kind"] == "flip"):
                name, call = re.search(r"`(\w+)(\(.*\))`", q["ask"]).groups()
                begin = "_".join(name.split("_")[:2])
                for v, answer in zip("ab", q["answers"]):
                    others = [m for m in re.findall(rf"^(?:pub fn|def) ({begin}_\w+)\(", texts[v], re.M) if m != name]
                    # Their files may be of the other language, so true and false are asked in theirs.
                    said = sorted(long_fake.solve(texts[v], f"What does `{o}{call}` return?") for o in others)
                    self.assertEqual(said, sorted(q["answers"]), (c["id"], v, name))
                    self.assertEqual(long_fake.solve(texts[v], q["ask"]), answer)

    def test_places(self):
        far = long_make.FAR
        for c in self.contexts:
            self.assertLessEqual(max(max(q["prompts"]) for q in c["questions"]) + long_make.ANSWER, c["tokens"])
            self.assertGreater(c["end"], c["tokens"] - long_make.LEAVE - 2_048)
            self.assertEqual({q["eighth"] for q in c["questions"]}, set(range(1, 9)))
            self.assertEqual({q["eighth"] for q in c["questions"] if q["kind"] == "copy"}, set(range(1, 9)))
            needs = [(n, q["kind"]) for q in c["questions"] for n in q["needs"]]
            self.assertGreaterEqual(sum(n > c["end"] - 4_096 for n, _ in needs), 4)
            for kind in ("flip", "copy") if c["id"].endswith("-1") else ("copy",):
                self.assertTrue(any(far - 2_048 < n <= far for n, k in needs if k == kind), (c["id"], kind))
                self.assertTrue(any(far < n <= far + 2_048 for n, k in needs if k == kind), (c["id"], kind))
            for kind in ("flip", "copy", "hop"):
                self.assertGreaterEqual(sum(q["far"] for q in c["questions"] if q["kind"] == kind), 2)

    def test_the_tokens_said_are_those_of_the_text(self):
        lead = self.tokenizer.around(HEAD)
        for c in self.contexts[:3]:
            whole = long_make.PREFACE + c["text"]
            self.assertEqual(lead + self.tokenizer.count(whole), c["end"])
            for q in c["questions"]:
                name = re.search(r"`(\w+)", q["ask"])[1]
                before = whole[:self.tokenizer.spot(whole, q["needs"][-1 if q["kind"] != "hop" else 0] - lead)].rstrip().split("\n")
                if q["kind"] != "hop":
                    self.assertIn(name, "\n".join(before[-3:]), q)
                self.assertEqual(q["prompts"][0], self.tokenizer.prompt(whole + "\n\n" + q["ask"]))
            other = long_make.PREFACE + long_make.apply(c["text"], c["edits"])
            self.assertEqual(q["prompts"][1], self.tokenizer.prompt(other + "\n\n" + q["ask"]))
            self.assertEqual(lead + self.tokenizer.count(long_make.PREFACE + c["text"][:c["opening"]["at"]]), c["opening"]["tokens"])
            self.assertLessEqual(c["opening"]["at"], c["edits"][0][0])

    def test_answers_take_several_tokens_and_the_first_one_tells_nothing(self):
        tokenizers = [self.tokenizer] + ([Tokenizer(REAL)] if REAL.exists() else [])
        for c in self.contexts:
            for q in c["questions"]:
                self.assertNotIn(q["answers"][0], q["ask"])
                for t in tokenizers:
                    ids = [t.encode(a) for a in q["answers"]]
                    self.assertGreaterEqual(min(map(len, ids)), 3)
                    if q["kind"] == "flip":
                        self.assertEqual(ids[0][0], ids[1][0])
                        self.assertNotEqual(ids[0], ids[1])

    def test_the_same_seed_gives_the_same_and_no_file_is_used_twice(self):
        again = long_make.context(self.pool, self.tokenizer, 1, 300_000, 1)
        self.assertEqual(again, self.contexts[0])
        self.assertNotEqual(long_make.context(self.pool, self.tokenizer, 2, 300_000, 1)["text"], again["text"])
        for c in self.contexts:
            self.assertEqual(len(c["files"]), len(set(c["files"])))
            self.assertEqual(c["files"], re.findall(r"^(?://|#) file: (\S+)$", c["text"], re.M))

    def test_what_repeats_is_counted(self):
        r = random.Random(3)
        ids = [r.randrange(200_000) for _ in range(1_000)]
        self.assertEqual(long_make.repeated(ids), 0)
        self.assertAlmostEqual(long_make.repeated(ids + ids[100:200]), 100 / 1_100)
        self.assertEqual(long_make.repeated(ids + ids[100:131]), 0)
        self.assertAlmostEqual(long_make.repeated(ids + ids), .5)


class Edits(Base):
    def stand(self, c, q):
        """[(token behind it, the edit)] of a question, read from the text alone: its file, its declaration and its value."""
        called = q["ask"].split("`")[1]
        name, whole, lead = called.removesuffix("()"), long_make.PREFACE + c["text"], self.tokenizer.around(HEAD)
        what = rf"(?:// edit of (?P<rs>\S+)\n(?:pub fn {name}\(\) -> u32 \{{\n    (?P<a>\d+)\n\}}|pub const {name}: (?:u32 = (?P<b>\d+)|&str = \"(?P<c>[a-z]+-\d+)\");)|# edit of (?P<py>\S+)\n(?:def {name}\(\):\n    return (?P<d>\d+)|{name} = (?:(?P<e>\d+)|\"(?P<f>[a-z]+-\d+)\")))\n\n"
        found = [m.groupdict() | dict(end=m.end()) for m in re.finditer(what, whole)]
        # Nothing else names it: neither another form nor a mention.
        self.assertEqual(len(re.findall(rf"\b{name}\b", whole)), len(found), called)
        self.assertEqual(len({m["rs"] or m["py"] for m in found}), 1)
        out, last = [], 0
        for m in found:
            lead += self.tokenizer.count(whole[last:m["end"]])
            last = m["end"]
            out.append((lead, next(m[k] for k in "abcdef" if m[k])))
        return out

    def test_the_answer_is_the_last_edit_and_the_older_ones_are_told_in_their_order(self):
        for c in self.edits:
            self.assertEqual([q["count"] for q in c["questions"]], [8] * 6 + [16] * 6 + [32] * 6)
            self.assertEqual({q["kind"] for q in c["questions"]}, {"edits"})
            self.assertEqual((c["edits"], c["opening"]), ([], dict(at=0, tokens=0)))
            for q in c["questions"][::1 if c["id"].endswith("-1") else 7]:
                stand = self.stand(c, q)
                self.assertEqual([v for _, v in stand], [*q["older"], *q["answers"]])
                self.assertEqual([t for t, _ in stand], q["needs"])
                self.assertEqual(long_fake.solve(c["text"], q["ask"]), q["answers"][0])
                self.assertNotIn(q["answers"][0], q["ask"])
                self.assertIn("further down in the text is the later edit", q["ask"])

    def test_every_value_of_a_context_stands_once_and_the_first_token_tells_nothing(self):
        tokenizers = [self.tokenizer] + ([Tokenizer(REAL)] if REAL.exists() else [])
        for c in self.edits:
            values = [v for q in c["questions"] for v in (*q["older"], *q["answers"])]
            self.assertEqual((len(values), len(set(values))), (336, 336))
            for q in c["questions"]:
                for t in tokenizers:
                    ids = [t.encode(v) for v in (*q["older"], *q["answers"])]
                    self.assertEqual(len({i[0] for i in ids}), 1)
                    self.assertGreaterEqual(min(map(len, ids)), 3)

    def test_the_order_cannot_be_guessed_from_the_values(self):
        # Where the last value ranks among those of its question: anywhere. Plans alone, for many contexts.
        ranks, rises, steps = [], 0, 0
        for n in range(60):
            items, questions = long_make.plan_edits(random.Random(n), 1_040_384, n)
            for q in questions:
                mine = sorted((i for i in items if i[1]["q"] is q), key=lambda i: i[0]["at"])
                values = [int(i[1]["value"].split("-")[-1]) for i in mine]
                ranks.append(sorted(values).index(values[-1]) / (len(values) - 1))
                rises, steps = rises + sum(a < b for a, b in zip(values, values[1:])), steps + len(values) - 1
        self.assertAlmostEqual(sum(ranks) / len(ranks), .5, delta=.04)
        self.assertAlmostEqual(sum(r in (0, 1) for r in ranks) / len(ranks), (2 / 8 + 2 / 16 + 2 / 32) / 3, delta=.04)
        self.assertAlmostEqual(rises / steps, .5, delta=.02)

    def test_places(self):
        far, near = long_make.FAR, long_make.NEAR
        for c in self.edits:
            lasts = {q["id"]: q["needs"][-1] for q in c["questions"]}
            self.assertTrue(any(n > c["end"] - long_make.LAST for n in lasts.values()))
            self.assertTrue(any(far - near < n <= far for n in lasts.values()))
            # Whoever loses what stands behind token 262,144 gives the edit before.
            self.assertTrue(any(far < q["needs"][-1] <= far + near and q["needs"][-2] <= far for q in c["questions"]))
            for q in c["questions"]:
                self.assertEqual(q["needs"], sorted(q["needs"]))
                self.assertEqual((q["far"], q["eighth"]), (q["needs"][-1] > far, min(8, 1 + 8 * q["needs"][-1] // c["end"])))
                self.assertLess(q["needs"][0], q["needs"][-1] / 5)
                self.assertLessEqual(max(q["prompts"]) + long_make.ANSWER, c["tokens"])
                # No block of a server ends within the question.
                self.assertEqual({(c["end"] - 1) // b for b in long_make.BLOCKS}, {(q["prompts"][0] - 1) // b for b in long_make.BLOCKS})
            # The edits of all of them lie between each other: hardly ever two of one question in a row.
            order = [i for _, i in sorted((n, q["id"]) for q in c["questions"] for n in q["needs"])]
            self.assertLess(sum(a == b for a, b in zip(order, order[1:])), .15 * len(order))
        # Each count comes to each of the hard places, one after the other.
        self.assertEqual({next(q["count"] for q in self.edits[3 * n]["questions"] if far < q["needs"][-1] <= far + near and q["needs"][-2] <= far) for n in (0, 1)}, {16, 8})

    def test_the_two_sets_do_not_come_to_lie_on_each_other(self):
        self.assertNotEqual(long_make.context(self.pool, self.tokenizer, 1, 300_000, 1)["files"], self.edits[0]["files"])
        self.assertEqual(long_make.context(self.pool, self.tokenizer, 1, 300_000, 1, edits=True), self.edits[0])
        for folder, more, word in ((self.set, ["--edits"], "the first one"), (self.edits_set, [], "edits")):
            with self.assertRaisesRegex(SystemExit, f"index.json is of the other set, {word}"):
                long_make.main(["make", str(folder), "--tokenizer", str(self.dir / "tokenizer"), "--manifest", str(self.dir / "none.json"), *more])
        with self.assertRaisesRegex(SystemExit, "long-manifest.json is of the other set"):
            long_make.main(["make", str(self.dir / "new"), "--edits", "--new", "--tokenizer", str(self.dir / "tokenizer"), "--manifest", str(long_make.MANIFEST)])
        self.assertFalse((self.dir / "new").exists())
        first, second = (json.loads(p.read_text(encoding="utf-8")) for p in (long_make.MANIFEST, long_make.MANIFEST_EDITS))
        self.assertEqual((first.get("of"), second["of"]), (None, "edits"))
        self.assertEqual((first["sources"], first["barred"]), (second["sources"], second["barred"]))
        self.assertFalse({e["a"] for e in first["contexts"]} & {e["a"] for e in second["contexts"]})
        self.assertEqual({(e["questions"], e["a"] == e["b"]) for e in second["contexts"]}, {(18, True)})
        # verify finds the manifest by the index, and this set is not in it.
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            self.assertEqual(long_make.main(["verify", str(self.edits_set)]), 1)
        self.assertIn("LONG SET DIFFERS", text.getvalue())


class Sources(Base):
    def test_copies_old_versions_tables_and_closed_licences_stay_out(self):
        r = random.Random(9)
        with tempfile.TemporaryDirectory() as d:
            def crate(name, files, licence="MIT OR Apache-2.0"):
                for path, text in {"Cargo.toml": f'[package]\nlicense = "{licence}"\n', **files}.items():
                    file = Path(d, name, path)
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_text(text, encoding="utf-8")
            good = source(r, "rs", 9_000)
            crate("one-1.10.0", {"src/lib.rs": good, "src/bindings/x.rs": source(r, "rs", 9_000), "src/made.rs": "// @generated\n" + source(r, "rs", 9_000),
                                 "src/numbers.rs": "".join(f"    {r.random()}, {r.random()},\n" for _ in range(300)), "src/long.rs": source(r, "rs", 9_000).replace("\n", " "),
                                 "src/accent.rs": source(r, "rs", 9_000) + "// é\n", "src/twice.rs": (one := source(r, "rs", 4_000)) + one})
            crate("one-1.9.0", {"src/lib.rs": source(r, "rs", 9_000)})
            crate("copy-1.0.0", {"src/vendored.rs": good})
            crate("shut-1.0.0", {"src/lib.rs": source(r, "rs", 9_000)}, "GPL-3.0-only")
            crate("half-1.0.0", {"src/lib.rs": source(r, "rs", 9_000)}, "MIT AND SomethingElse")
            crate("windows-sys-0.1.0", {"src/lib.rs": source(r, "rs", 9_000)})
            say = []
            # 32 letters stand twice by chance where 32 tokens do not.
            kept, long_make.WINDOW = long_make.WINDOW, 100
            try:
                pool, used = long_make.gather(self.tokenizer, Path(d), None, say=say.append)
            finally:
                long_make.WINDOW = kept
        # The first of two equal files by the name of the crate, whichever it is.
        self.assertEqual([p for p, _, _ in pool], ["copy-1.0.0/src/vendored.rs"])
        self.assertEqual([u[:3] for u in used], [["copy-1.0.0", "MIT OR Apache-2.0", 1]])
        self.assertIn("2 files left out", say[0])

    def test_every_side_of_an_and_is_needed(self):
        for terms, fine in (("MIT OR GPL-3.0", 1), ("(MIT OR Apache-2.0) AND OFL-1.1 AND Ubuntu-font-1.0", 0), ("MIT AND (OFL-1.1 OR ISC)", 1), ("MIT/Apache-2.0", 1), ("Apache-2.0 WITH LLVM-exception", 1),
                            ("GPL-2.0 WITH LLVM-exception", 0), ("(MIT", 0), ("MIT)", 0), ("MIT AND", 0), ("", 0)):
            self.assertEqual(long_make.allowed(terms), bool(fine), terms)
        known = json.loads(long_make.MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual([s[0] for s in known["sources"] if s[1] != "PSF-2.0" and not long_make.allowed(s[1])], known["barred"])

    def test_a_source_that_goes_changes_only_the_contexts_that_met_it(self):
        gone, others = self.pool[7][0], [c for c in self.contexts[:3]]
        pool = [(path.replace("made-1.0.0", "gone-1.0.0") if path == gone else path, lang, pieces) for path, lang, pieces in self.pool]
        changed = 0
        for c in others:
            again = long_make.context(pool, self.tokenizer, 1, c["tokens"], 1, ["gone-1.0.0"])
            self.assertFalse(any(f.startswith("gone") for f in again["files"]))
            if gone not in c["files"] and c["tries"] == 1:
                self.assertEqual(again, c)
            changed += again != c
        self.assertLess(changed, 3)

    def test_pieces_begin_at_the_top_level(self):
        text = 'def a():\n    return 1\n\n\ndef b():\n    """\n    x\n\ndef c():\n    """\n    return 2\n\n\n@x\ndef d():\n    pass\n'
        pieces = long_make.cut_up("p/x.py", text)
        self.assertEqual("".join(pieces), "# file: p/x.py\n" + text + "\n")
        self.assertEqual([p.split("\n")[0] for p in pieces], ["# file: p/x.py", "def b():", "@x"])


class Tokens(unittest.TestCase):
    @unittest.skipUnless(REAL.exists(), "no copy of the tokenizer")
    def test_the_real_tokenizer(self):
        t = Tokenizer(REAL)
        self.assertEqual(t.count("4711"), 4)
        self.assertEqual(t.count(""), 0)
        for text in ("fn a() {\n    x\n}\n\npub fn b(x: u32) {}\n", "don't  stop\r\n\r\n\tdéjà vu 你好  \n"):
            for cut in [m.end() for m in re.finditer(r"\n(?=\S)", text)]:
                self.assertEqual(t.count(text[:cut]) + t.count(text[cut:]), t.count(text))
            for more in ("\n\nWhat?", " x"):
                self.assertEqual(t.behind(text, more), t.count(text + more) - t.count(text))


class Servers(Base):
    def setUp(self):
        kept, long_ask.HEALTH_WAIT = long_ask.HEALTH_WAIT, 0
        self.addCleanup(setattr, long_ask, "HEALTH_WAIT", kept)

    def ask(self, kind, *more, name=None, after=0, out=None, expect=0, lose=None, mode="run", folder=None):
        fake = long_fake.Fake(self.tokenizer, kind, after, lose)
        server = long_fake.serve(fake)
        out = out or self.dir / f"{name or kind}-{random.random()}.jsonl"
        text = io.StringIO()
        try:
            with contextlib.redirect_stdout(text):
                code = long_ask.main([mode, str(folder or self.set), str(out), "--url", f"http://127.0.0.1:{server.server_port}", "--arm", name or kind, *more])
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(code, expect, text.getvalue())
        return out, text.getvalue(), fake

    def tell(self, mode, a, b, expect=None, folder=None):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = long_ask.main([mode, str(folder or self.set), str(a), str(b)])
        if expect is not None:
            self.assertEqual(code, expect, text.getvalue())
        return text.getvalue()

    def right(self, ways="think"):
        kept = Base.__dict__.get("answers", {})
        if ways not in kept:
            kept[ways] = self.ask("right", "--ways", ways)
            Base.answers = kept
        return kept[ways]

    def test_a_right_server_gets_everything_and_the_code_is_read_as_planned(self):
        out, said, fake = self.right()
        _, rows = long_ask.load_run(out)
        # 32 questions and 10 more for b, the same without the code, and the opening.
        self.assertEqual(len(rows), 6 * (32 + 10 + 32 + 1))
        reads = [float(x) for x in re.findall(r"= ([\d.]+) times the context", said)]
        self.assertEqual(len(reads), 6)
        for c, got in zip(self.contexts, reads):
            self.assertAlmostEqual(got, 2 - c["opening"]["tokens"] / c["end"], delta=.35 if c["tokens"] == 300_000 else .2)
        other, _, _ = self.ask("right", name="other")
        text = self.tell("report", out, other, 0)
        self.assertIn("| all | 192 | 192, 0, 0 | 192, 0, 0 | +0.0 | -1.9 to +1.9 |", text)
        self.assertTrue(text.splitlines()[-1].startswith("LONG VERDICT HOLDS: other against right"), text)

    def test_the_fault_behind_token_262144_is_caught(self):
        # With thinking and without: there the first token of every answer is right.
        out, _, _ = self.right("think,greedy")
        far, _, _ = self.ask("far", "--ways", "think,greedy")
        text = self.tell("report", out, far, 1)
        self.assertTrue(text.splitlines()[-1].startswith("LONG VERDICT WORSE"), text)
        behind, before = (sum(q["far"] == f for c in self.contexts for q in c["questions"]) for f in (True, False))
        for way in text.split("\n## ")[1:]:
            self.assertRegex(way, rf"\| behind token 262,144 \| {behind} \| {behind}, 0, 0 \| 0, {behind}, 0 \| -100\.0 ")
            self.assertRegex(way, rf"\| before token 262,144 \| {before} \| {before}, 0, 0 \| {before}, 0, 0 \| \+0\.0 ")
        _, a = long_ask.load_run(out)
        _, b = long_ask.load_run(far)
        for c in self.contexts:
            for q in c["questions"]:
                if q["far"]:
                    self.assertEqual(a[f"{q['id']}|a|greedy"]["reply"][0], b[f"{q['id']}|a|greedy"]["reply"][0])

    def test_a_loss_of_one_kind_is_caught(self):
        # One hop in every context: 10 points of the hops, 3 of the sum, which alone says nothing for sure.
        out, _, _ = self.right()
        first = {next(q["id"] for q in c["questions"] if q["kind"] == "hop") + "|a|think" for c in self.contexts}
        lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
        changed = [x for x in lines if x.get("key") in first]
        self.assertEqual(len(changed), 6)
        for x in changed:
            x["reply"] = "nothing"
        next(x for x in lines if "set" in x)["arm"] = "one kind"
        worse = self.dir / "one-kind.jsonl"
        worse.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        text = self.tell("report", out, worse, 1)
        self.assertRegex(text, r"\| hop \| 60 \| 60, 0, 0 \| 54, 6, 0 \| -10\.0 ")
        self.assertRegex(text.splitlines()[-1], r"^LONG VERDICT WORSE: .*lost for sure: hop$")

    def edits_table(self, text):
        """{(edits, server): [of, right, last but one, older, first, another name, something else, cut, distances]}"""
        rows = [[x.strip() for x in line.strip("|").split("|")] for line in text.split("| Edits | Server |")[1].splitlines()[2:8]]
        return {(int(r[0]), r[1]): [*map(int, r[2:10]), r[10]] for r in rows}

    def test_the_set_of_edits_and_what_a_wrong_answer_gave_back(self):
        out, said, fake = self.ask("right", folder=self.edits_set)
        # 18 questions and the same without the code; read once, for there is no variant b.
        self.assertEqual(len(long_ask.load_run(out)[1]), 6 * 36)
        reads = [float(x) for x in re.findall(r"= ([\d.]+) times the context", said)]
        self.assertEqual(len(reads), 6)
        for got, length in zip(reads, [e["tokens"] for e in self.edits]):
            self.assertTrue(1 <= got < (1.25 if length == 300_000 else 1.12), reads)
        other, _, _ = self.ask("right", name="other", folder=self.edits_set)
        text = self.tell("report", out, other, 1, self.edits_set)
        self.assertIn("right without the code on either side and left out: 0", text)
        self.assertIn("| edits | 108 | 108, 0, 0 | 108, 0, 0 | +0.0 |", text)
        self.assertNotIn("| flip |", text)
        # 108 questions cannot rule out a loss of 3, whatever the answers are: 3.7 / 108.
        self.assertRegex(text.splitlines()[-1], r"^LONG VERDICT OPEN: .* -3\.4 to \+3\.4, a loss of 3 is not out: too few questions$")
        self.assertEqual(self.edits_table(text)[32, "other"], [36, 36, 0, 0, 0, 0, 0, 0, "-"])
        # The first edit, the last but one: worse for sure, and the table says which.
        for kind, at in (("first", 4), ("before", 2)):
            bad, _, _ = self.ask(kind, folder=self.edits_set)
            text = self.tell("report", out, bad, 1, self.edits_set)
            self.assertRegex(text.splitlines()[-1], r"^LONG VERDICT WORSE: .*lost for sure: all, 300K, 600K, 1048K, before token 262,144, behind token 262,144, edits, 8 edits, 16 edits, 32 edits$")
            self.assertRegex(text, rf"(?m)^the set of edits: {kind} against right: 6 contexts")
            table = self.edits_table(text)
            for count in long_make.COUNTS:
                self.assertRegex(text, rf"\| {count} edits \| 36 \| 36, 0, 0 \| 0, 36, 0 \| -100\.0 ")
                want = [36, *[0] * 7, "-"]
                self.assertEqual(table[count, "right"], [36, 36, *[0] * 6, "-"])
                want[at] = 36
                self.assertEqual(table[count, kind], want)
            # As the base it is no measure.
            self.assertIn("LONG VERDICT OPEN", self.tell("report", bad, out, 1, self.edits_set))
        # What does not see beyond token 262,144 gives an older one wherever the last stands behind it, and is right before.
        far, _, _ = self.ask("far", folder=self.edits_set)
        text = self.tell("report", out, far, 1, self.edits_set)
        table = self.edits_table(text)
        behind = sum(q["far"] for c in self.edits for q in c["questions"])
        self.assertEqual(sum(sum(table[n, "far"][2:5]) for n in long_make.COUNTS), behind)
        self.assertEqual(sum(table[n, "far"][1] for n in long_make.COUNTS), 108 - behind)
        self.assertGreaterEqual(sum(table[n, "far"][2] for n in long_make.COUNTS), 6)
        self.assertRegex(table[32, "far"][8], r"^\d+: \d+, \d+: \d+")

    def test_which_edit_an_answer_gave_back(self):
        q = dict(answers=["amber-1234"], older=["amber-1111", "amber-2222", "amber-3333"])
        for reply, want in (("amber-1234", ("old", 0)), ("`Amber-3333`.", ("old", 1)), ("amber-1111", ("old", 3)), ("ivory-9", ("other", None)), ("amber-3334", ("else", None)), ("", ("else", None)),
                            ("AMBER_2222", ("old", 2)), ("ivory 9", ("other", None)), ("amber_1234", ("else", 0))):
            self.assertEqual(long_ask.edit_of(dict(reply=reply), q, ["ivory-9"]), want, reply)
        q = dict(answers=["35660"], older=["35127", "35000"])
        for reply, want in (("35,127", ("old", 2)), ("35127u32", ("old", 2)), ("35_127_u32", ("old", 2)), ("35.000", ("old", 1)), ("35127.0", ("old", 2)), ("35,660", ("else", 0)), ("351270", ("else", None)), ("35", ("else", None))):
            self.assertEqual(long_ask.edit_of(dict(reply=reply), q, []), want, reply)

    def made_up(self, wrong):
        """The report on made-up answers to 30 contexts of the set of edits, 540 questions, and its last line. `wrong` has, for a server, what it said
        instead of the right answer: {(number of the context from 0 to 29, edits, which question of the six): a word, or the older edit by its index}."""
        folder = Path(tempfile.mkdtemp(dir=self.dir))
        entries, contexts = [], []
        for n in range(30):
            c, e = self.edits[n % 3], long_make.entry(self.edits[n % 3])
            name = f"{c['id'].split('-')[0]}-{n // 3 + 1}"
            questions = [dict(q, id=f"{name}.{k}") for k, q in enumerate(c["questions"], 1)]
            (folder / f"{name}.json").write_text(json.dumps(dict(questions=questions)), encoding="utf-8")
            entries.append(dict(e, id=name))
            contexts.append(questions)
        index = dict(of="edits", hash=long_make.index_hash(entries), contexts=entries)
        (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")
        for arm in ("base", "arm"):
            rows = [dict(long_ask.settings(index, ["think"]), arm=arm, note="")]
            for n, questions in enumerate(contexts):
                for k, q in enumerate(questions):
                    said = wrong.get(arm, {}).get((n, q["count"], k % 6), q["answers"][0])
                    row = dict(context=entries[n]["id"], status=200, sent="x", finish="stop", prompt=q["prompts"][0])
                    rows += [dict(row, key=f"{q['id']}|a|think", reply=q["older"][said] if isinstance(said, int) else said), dict(row, key=f"{q['id']}|a|blind", reply="not there")]
            (folder / f"{arm}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        text = self.tell("report", folder / "base.jsonl", folder / "arm.jsonl", None, folder)
        return text, text.splitlines()[-1]

    def test_the_set_of_edits_holds_when_there_are_enough_contexts(self):
        text, last = self.made_up({})
        self.assertIn("30 contexts, 540 questions", text)
        self.assertRegex(last, r"^LONG VERDICT HOLDS: arm against base, think, \+0\.0 points, -0\.7 to \+0\.7, a loss of 3 is out, and no length has one$")

    def test_a_loss_at_32_edits_that_the_sum_hides_is_worse(self):
        # 11 of 180 at 32 edits; at 8 the arm has three that the base has not. In all -1.5 points, for sure above -3, and no length below it.
        lost, won = {(n, 32, 0): "nothing" for n in range(11)}, {(n, 8, 0): "nothing" for n in range(12, 15)}
        text, last = self.made_up(dict(arm=lost, base=won))
        said = {label: (float(loss), float(low), float(high)) for label, loss, low, high in re.findall(r"^\| ([^|]+) \| \d+ \| [^|]+ \| [^|]+ \| (\S+) \| (\S+) to (\S+) \|", text, re.M)}
        self.assertGreater(said["all"][1], -3)
        self.assertGreater(min(said[n][0] for n in ("300K", "600K", "1048K")), -3)
        self.assertEqual(said["edits"], said["all"])
        self.assertEqual(said["32 edits"][0], -6.1)
        self.assertLess(said["32 edits"][2], -3)
        self.assertRegex(last, r"^LONG VERDICT WORSE: .*more than 3 points lost for sure: 32 edits$")

    def test_a_count_that_is_low_but_not_for_sure_stands_beside_the_verdict(self):
        text, last = self.made_up(dict(arm={(n, 16, 0): "nothing" for n in range(6)}))
        self.assertRegex(last, r"^LONG VERDICT HOLDS: .*no length has one; below -3 but not for sure: 16 edits -3\.3 \(-\d\.\d to -0\.\d\)$")

    def test_how_many_edits_behind_and_other_spellings(self):
        # Of 8 edits the older ones are 0 to 6, and the last is the 8th: 6 is one behind it, 5 two, 1 six, 0 the first.
        older, answers = self.edits[0]["questions"][0]["older"], self.edits[0]["questions"][0]["answers"]
        spelt = lambda v: v.replace("-", "_") if "-" in v else f"{v[:2]},{v[2:]}"  # noqa: E731
        text, _ = self.made_up(dict(arm={(0, 8, 1): 6, (0, 8, 2): 5, (3, 8, 2): 5, (0, 8, 3): 1, (0, 8, 4): 0, (0, 8, 0): spelt(older[4]), (3, 8, 0): spelt(answers[0]), (0, 32, 0): 30, (0, 32, 1): 29, (0, 32, 2): 1}))
        table = self.edits_table(text)
        self.assertEqual(table[8, "arm"], [180, 173, 1, 4, 1, 0, 1, 0, "the last, spelt otherwise: 1, 2: 2, 3: 1, 6: 1"])
        self.assertEqual(table[32, "arm"], [180, 177, 1, 2, 0, 0, 0, 0, "2: 1, 30: 1"])
        # Right in the table is right in the verdict, whatever the spelling.
        self.assertIn("| 8 edits | 180 | 180, 0, 0 | 173, 7, 0 |", text)

    def test_an_edits_question_that_is_right_without_the_code_is_left_out(self):
        out, _, _ = self.ask("right", folder=self.edits_set)
        rows, q = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()], self.edits[0]["questions"][13]
        rows[0]["arm"] = "guesses"
        for r in rows[1:]:
            if r["key"] == f"{q['id']}|a|blind":
                r["reply"] = q["answers"][0]
            if r["key"] == f"{self.edits[1]['questions'][0]['id']}|a|think":
                r["finish"] = "length"
        file = self.dir / "edits-guesses.jsonl"
        file.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        text = self.tell("report", out, file, None, self.edits_set)
        self.assertIn(f"left out: 1 ['{q['id']}']", text)
        self.assertIn("| all | 107 |", text)
        table = self.edits_table(text)
        self.assertEqual((table[32, "right"][0], table[8, "guesses"][:2], table[8, "guesses"][7]), (35, [36, 35], 1))

    def test_the_trial_the_forecast_and_the_estimate_of_the_set_of_edits(self):
        paths = []
        for arm in ("vllm-x", "rllm-x"):
            path, said, fake = self.ask("right", name=arm, out=self.dir / f"trial-edits-{arm}.json", mode="trial", folder=self.edits_set)
            self.assertRegex(said, rf"TRIAL OK {arm}: 1048k-\d, .* a context is kept for the next question, there is no variant b")
            self.assertEqual(fake.seen, 4)
            got = json.loads(path.read_text(encoding="utf-8"))
            path.write_text(json.dumps(dict(got, slower=1, speed=60, again=2, answer=300)), encoding="utf-8")
            paths.append(str(path))
        # One question of each count, for a longer list may take longer thoughts.
        asked = []
        self.ask("right", out=self.dir / "trial-edits-asked.json", mode="trial", folder=self.edits_set, lose=lambda n, body: asked.append(body["messages"][0]["content"]))
        counts = {q["ask"]: q["count"] for c in self.edits for q in c["questions"]}
        self.assertEqual([counts[x.rpartition("\n\n")[2]] for x in asked[1:]], [8, 16, 32])
        # Two answers of three that are cut end it; one is told, and told again with the forecast.
        two = self.dir / "trial-edits-two.json"
        self.assertIn("TRIAL FAILED cuts16: 2 of 3 answers were cut by max_tokens: a again, a at last", self.ask("cuts16", out=two, mode="trial", folder=self.edits_set, expect=1)[1])
        self.assertFalse(two.exists())
        one, said, _ = self.ask("cuts32", out=self.dir / "trial-edits-one.json", mode="trial", folder=self.edits_set)
        warning = "WARNING cuts32: a trial answer was cut by max_tokens (a at last)"
        self.assertIn(warning, said)
        self.assertIn("TRIAL OK cuts32", said)
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            long_ask.main(["forecast", str(self.edits_set), str(self.dir / "nothing.jsonl"), paths[0], str(self.dir / "nothing.jsonl"), str(one), "--hours", "8"])
        self.assertEqual(text.getvalue().count("WARNING"), 1)
        self.assertRegex(text.getvalue(), rf"{re.escape(warning)}.*\nFORECAST fit=")
        self.assertIn("NOT KEPT", self.ask("forgets", out=self.dir / "trial-edits-forgets.json", mode="trial", folder=self.edits_set, expect=4)[1])
        none, text = str(self.dir / "nothing.jsonl"), io.StringIO()
        with contextlib.redirect_stdout(text):
            self.assertEqual(long_ask.main(["forecast", str(self.edits_set), none, paths[0], none, paths[1], "--hours", "8"]), 0)
            self.assertEqual(long_ask.main(["estimate", str(self.edits_set)]), 0)
        self.assertIn("FORECAST fit=6 of=6", text.getvalue())
        self.assertIn("| 1,048,576 | 1.00 | 73 s", text.getvalue())
        self.assertIn("18 questions each", text.getvalue())
        # One read, 18 answers of 300 tokens, 2 s before each, and those without the code.
        e = next(e for e in long_ask.load_set(self.edits_set)[1] if e["id"] == "1048k-1")
        got = json.loads(Path(paths[1]).read_text(encoding="utf-8"))
        self.assertAlmostEqual(long_ask.context_seconds(e, 18, "rllm-x", got), long_ask.reading(e["end"])[0] + 18 * (2 * e["end"] / got["end"] + 5) + 18 * .3, delta=.01)

    def test_cut_answers_are_counted_apart(self):
        out, _, _ = self.right()
        cuts, _, _ = self.ask("cuts")
        text = self.tell("report", out, cuts, 1)
        line = next(x for x in text.splitlines() if x.startswith("| all |")).split("|")
        right, wrong, cut = map(int, line[4].split(","))
        self.assertEqual((right + cut, wrong), (192, 0))
        self.assertGreater(cut, 30)
        self.assertIn(f"+0.0 (-{370 / right:.1f} to +{370 / right:.1f}), {right}", line[7])

    def test_a_server_that_dies_is_gone_and_the_rest_is_asked_later(self):
        out, _, _ = self.right()
        dead, said, _ = self.ask("dies", name="again", after=100, expect=3)
        self.assertIn("SERVER GONE again", said)
        text = self.tell("report", out, dead, 1)
        self.assertTrue(text.splitlines()[-1].startswith("LONG VERDICT REFUSED"), text)
        self.assertIn("requests are answered", self.tell("check", out, dead, 1))
        # A line that was being written.
        with dead.open("a", encoding="utf-8") as f:
            f.write('{"key": "300k-1.')
        _, said, fake = self.ask("right", name="again", out=dead)
        # The opening of the context that was cut goes out once more, and what was answered does not.
        self.assertIn(fake.seen, range(450 - 100, 450 - 100 + 3))
        self.assertIn("CHECK OK", self.tell("check", out, dead, 0))
        self.assertIn("LONG VERDICT HOLDS", self.tell("report", out, dead, 0))
        _, said, fake = self.ask("right", name="again", out=dead)
        self.assertEqual(fake.seen, 0)

    def test_a_server_that_keeps_nothing_is_stopped_before_it_costs_hours(self):
        _, said, fake = self.ask("forgets", expect=4)
        self.assertIn("NOT KEPT", said)
        self.assertLess(fake.seen, 6)
        out, _, fake = self.ask("forgets", "--allow-rereads", "--only", "300k", "--each", "1")
        self.assertEqual(fake.seen, 75)

    def test_other_sets_prompts_and_settings_are_refused(self):
        out, _, _ = self.right()
        lines = out.read_text(encoding="utf-8").splitlines()

        def changed(what, line=0, **to):
            rows = [json.loads(x) for x in lines]
            rows[0]["arm"] = "changed"
            rows[line].update(to)
            file = self.dir / f"changed-{what}.jsonl"
            file.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            return file
        at = next(i for i, x in enumerate(lines) if '"key": "600k-1.3|a|think"' in x)
        # The same said before a service is stopped: another arm, another build of the server.
        self.assertIn("with another arm", self.stops("left", str(out), "--arm", "other"))
        self.assertIn("with another note", self.stops("left", str(out), "--note", "image of another commit"))
        for what, reason, line, to in (("set", "set differs", 0, dict(set="0" * 64)), ("limits", "limits differs", 0, dict(limits=dict(think=9000))), ("arm", "both are of", 0, dict(arm="right")),
                                       ("prompt", "1 prompts differ, first 600k-1.3|a|think", at, dict(sent="x")), ("count", "tokens as the servers counted", at, dict(prompt=7)),
                                       ("lost", "449 of 450", at, dict(status=500))):
            file = changed(what, line, **to)
            if what == "lost":
                reason = "74 of 75 requests are answered"
            self.assertIn(reason, self.tell("check", out, file, 1))
            self.assertIn("LONG VERDICT REFUSED", self.tell("report", out, file, 1).splitlines()[-1])
        self.assertIn("CHECK OK", self.tell("check", out, changed("name"), 0))
        # Fewer contexts on one side; on both sides it is a smaller run, and needs no file of the others.
        few, _, _ = self.ask("right", "--each", "1", name="few")
        self.assertIn("CHECK REFUSED", self.tell("check", out, few, 1))
        with tempfile.TemporaryDirectory() as d:
            for name in ("index", "300k-1", "600k-1", "1048k-1"):
                Path(d, f"{name}.json").write_bytes((self.set / f"{name}.json").read_bytes())
            twin = self.dir / "twin.jsonl"
            twin.write_text(few.read_text(encoding="utf-8").replace('"arm": "few"', '"arm": "twin"'), encoding="utf-8")
            self.assertIn("CHECK OK few and twin: 3 contexts", self.tell("check", few, twin, 0, Path(d)))
        # Going on with other settings.
        said = self.stops("run", str(few), "--url", "http://127.0.0.1:1", "--arm", "few", "--ways", "think,service")
        self.assertIn("with another ways: move it away", said)

    def test_a_budget_ends_between_contexts_and_the_other_server_gets_the_same(self):
        out, said, _ = self.ask("right", "--budget", "200", name="short", expect=5)
        self.assertIn("BUDGET short", said)
        done = {k.split(".")[0] for k in long_ask.load_run(out)[1] if "blind" in k}
        self.assertTrue(done and len(done) < 6, done)
        other, _, _ = self.ask("right", "--same-as", str(out), name="other")
        text = self.tell("report", out, other)
        self.assertIn(f"{len(done)} contexts", text)
        self.assertNotIn("REFUSED", text)

    def stops(self, mode, *args):
        text = io.StringIO()
        with contextlib.redirect_stdout(text), self.assertRaises(SystemExit) as end:
            long_ask.main([mode, str(self.set), *args])
        self.assertEqual(end.exception.code, 2)
        return text.getvalue()

    def test_an_answer_that_explains_itself_is_right_and_thoughts_without_a_tag_are_found(self):
        out, _, _ = self.right()
        more, _, _ = self.ask("explains")
        self.assertRegex(self.tell("report", out, more, 0).splitlines()[-1], r"^LONG VERDICT HOLDS: explains against right, think, \+0\.0 points")
        self.assertIn("LONG VERDICT HOLDS", self.tell("report", more, out, 0))
        self.ask("explains", mode="trial")
        bad, _, _ = self.ask("mutters")
        for pair in ((out, bad), (bad, out)):
            self.assertRegex(self.tell("report", *pair, 1).splitlines()[-1], r"^LONG VERDICT ERROR: .*mutters, think, 300,000 tokens: \d+ of \d+ answers have words before their value")
        self.assertIn("its thoughts stand in the answers", self.ask("mutters", mode="trial", expect=1)[1])

    def test_two_broken_servers_get_no_verdict_that_holds(self):
        one, _, _ = self.ask("broken", name="one")
        two, _, _ = self.ask("broken", name="two")
        text = self.tell("report", one, two, 1)
        self.assertRegex(text.splitlines()[-1], r"^LONG VERDICT OPEN: .*the base has too few right: all 0.0 % of 80, 300K 0.0 % of 70, 600K 0.0 % of 70, 1048K 0.0 % of 70")
        out, _, _ = self.right()
        # A base that is right, and an arm that is not: that is a loss.
        self.assertIn("LONG VERDICT WORSE", self.tell("report", out, two, 1))
        for kind, why in (("empty", "no answer at all"), ("thinks", "its thoughts stand in the answers")):
            bad, _, _ = self.ask(kind, "--each", "1")
            few = self.dir / f"few-{kind}.jsonl"
            few.write_text("".join(x for x in out.read_text(encoding="utf-8").splitlines(True) if '"set"' in x or '"context": "300k-1"' in x or '"context": "600k-1"' in x or '"context": "1048k-1"' in x), encoding="utf-8")
            for pair in ((few, bad), (bad, few)):
                self.assertRegex(self.tell("report", *pair, 1).splitlines()[-1], f"^LONG VERDICT ERROR: .*{kind}, think, 300,000 tokens: {why}")

    def test_a_cut_answer_that_says_the_right_thing_is_not_right(self):
        out, _, _ = self.right()
        rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
        rows[0]["arm"] = "cut"
        copy_ = next(q["id"] for q in self.contexts[0]["questions"] if q["kind"] == "copy")
        next(r for r in rows[1:] if r["key"] == f"{copy_}|a|think")["finish"] = "length"
        file = self.dir / "cut-right.jsonl"
        file.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        self.assertIn("| all | 192 | 192, 0, 0 | 191, 0, 1 |", self.tell("report", out, file))

    def test_a_lost_request_is_asked_again_before_the_next_context(self):
        # Every 40th fails once.
        out, said, fake = self.ask("right", name="shaky", lose=lambda n, body: n % 40 == 0)
        self.assertIn("without an answer are asked again", said)
        self.assertIn(", 0 without an answer", said)
        base, _, _ = self.right()
        self.assertIn("CHECK OK", self.tell("check", base, out, 0))

    def test_one_question_that_never_gets_an_answer_ends_nothing(self):
        q = self.contexts[0]["questions"][12]
        never = lambda n, body: q["ask"] in body["messages"][0]["content"] and "\n\n" in body["messages"][0]["content"]  # noqa: E731
        out, said, fake = self.ask("right", name="first", lose=never, expect=1)
        self.assertEqual(said.count(f"{q['id']}|a|think: 500"), 3)
        self.assertIn("1 WITHOUT AN ANSWER", said)
        self.assertEqual(len({r["context"] for r in long_ask.load_run(out)[1].values()}), 6)
        # The other server gets that context as well, and one more run of the first makes both whole.
        other, _, _ = self.ask("right", "--same-as", str(out), name="second")
        self.assertIn("LONG VERDICT REFUSED", self.tell("report", out, other, 1))
        _, _, fake = self.ask("right", "--begun", name="first", out=out)
        self.assertLessEqual(fake.seen, 2)
        self.assertIn("LONG VERDICT HOLDS", self.tell("report", out, other, 0))

    def test_a_budget_that_ends_with_something_lost_says_both(self):
        q = self.contexts[0]["questions"][12]
        never = lambda n, body: q["ask"] in body["messages"][0]["content"] and "\n\n" in body["messages"][0]["content"]  # noqa: E731
        out, said, _ = self.ask("right", "--budget", "200", name="short", lose=never, expect=6)
        begun = {r["context"] for r in long_ask.load_run(out)[1].values()}
        self.assertTrue(0 < len(begun) < 6)
        # The same again, for what was begun: repaired, and not one context more.
        self.ask("right", "--begun", "--budget", "1", name="short", out=out)
        self.assertEqual({r["context"] for r in long_ask.load_run(out)[1].values()}, begun)
        self.assertEqual(long_ask.main(["left", str(self.set), str(out), "--begun"]), 0)
        self.assertEqual(long_ask.main(["left", str(self.set), str(out)]), 1)

    def test_a_server_that_refuses_everything_is_left_soon(self):
        _, said, fake = self.ask("right", lose=lambda n, body: True, expect=3)
        self.assertEqual(fake.seen, long_ask.IN_A_ROW)
        self.assertIn("SERVER GONE", said)

    def test_the_trial_and_the_forecast(self):
        def trial(kind, name, expect=0, *more, **how):
            path, said, _ = self.ask(kind, *more, name=name, out=self.dir / f"trial-{name}.json", mode="trial", expect=expect, **how)
            return path, said
        a, said = trial("right", "vllm-x", 0, "--note", "flags")
        self.assertRegex(said, r"TRIAL OK vllm-x: 1048k-2, .* a context is kept for the next question, variant b begins at the opening")
        b, _ = trial("right", "rllm-x")
        for kind, why in (("empty", "no answer at all"), ("thinks", "its thoughts stand in the answers")):
            path, said = trial(kind, kind, 1)
            self.assertIn(f"TRIAL FAILED {kind}: {why}", said)
            self.assertFalse(path.exists())
        self.assertIn("TRIAL FAILED lost: opening", trial("right", "lost", 1, lose=lambda n, body: n == 2)[1])
        self.assertIn("NOT KEPT", trial("forgets", "forgets", 4)[1])
        trial("forgets", "forgets", 0, "--allow-rereads")
        there = lambda path, arm, *more: long_ask.main(["trial", str(self.set), str(path), "--arm", arm, *more])  # noqa: E731
        self.assertEqual([there(a, "vllm-x", "--note", "flags"), there(a, "vllm-x", "--note", "others"), there(a, "rllm-x"), there(self.dir / "none", "x")], [0, 1, 1, 1])
        # One that says NOT KEPT is none the next time either, unless that is wanted.
        forgot = trial("forgets", "forgets", 4)[0]
        self.assertEqual((there(forgot, "forgets"), there(forgot, "forgets", "--allow-rereads")), (1, 0))
        # A trial on 300K is none for 1M.
        c, _ = trial("right", "small", 0, "--only", "300k")
        self.assertEqual([there(c, "small", "--only", "300k"), there(c, "small")], [0, 1])
        # Numbers like those of the target: a read as estimated, 60 tokens a second.
        for path in (a, b):
            got = json.loads(path.read_text(encoding="utf-8"))
            path.write_text(json.dumps(dict(got, slower=1, speed=60, again=2, answer=300)), encoding="utf-8")

        def forecast(hours, *more):
            text = io.StringIO()
            none = str(self.dir / "nothing.jsonl")
            with contextlib.redirect_stdout(text):
                code = long_ask.main(["forecast", str(self.set), more[0] if more else none, str(a), none, str(b), "--hours", hours])
            return code, text.getvalue()
        code, text = forecast("8")
        self.assertEqual(code, 0)
        self.assertRegex(text, r"\| as in the trials: 300 and 300 \| 0\.\d \| 0\.\d \| \d\.\d \| 6 of 6 \|\n\| 200 \|.*\n\| 1,000 \|")
        most = float(re.search(r"budget=(\d+)", text)[1])
        self.assertTrue(.4 * 8 * 3600 < most < .6 * 8 * 3600, text)
        code, text = forecast("0.5")
        self.assertRegex(text, r"FORECAST fit=[1-5] of=6")
        self.assertEqual(forecast("0.01")[0], 1)
        # What is answered costs nothing more.
        self.assertRegex(forecast("8", str(self.right()[0]))[1], r"as in the trials: 300 and 300 \| 0\.0 \|")

    def test_right_without_the_code_does_not_count(self):
        out, _, _ = self.right()
        rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
        rows[0]["arm"] = "guesses"
        flip = next(q for q in self.contexts[0]["questions"] if q["kind"] == "flip")
        for r in rows[1:]:
            # The answer of b, while a was asked: a flip is known as well by either.
            if r["key"] == f"{flip['id']}|a|blind":
                r["reply"] = flip["answers"][1]
        file = self.dir / "guesses.jsonl"
        file.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        for pair in ((out, file), (file, out)):
            text = self.tell("report", *pair)
            self.assertIn(f"left out: 1 ['{flip['id']}']", text)
            self.assertIn("| all | 191 |", text)

    def test_the_key_is_never_written(self):
        ask.os.environ["NINFER_KEY"] = "s3cret"
        try:
            out, said, _ = self.ask("right", "--each", "1", "--only", "300k", name="key")
        finally:
            del ask.os.environ["NINFER_KEY"]
        self.assertNotIn("s3cret", out.read_text(encoding="utf-8") + said)


class Rule(unittest.TestCase):
    def test_the_verdict(self):
        labels = ["all", "300K", "600K", "1048K", "behind"]

        def settle(all_, longest=(0, 9, 95), behind=(0, 9, 95), **more):
            said = {"all": (*all_, 95), "300K": (0, 9, 95), "600K": (0, 9, 95), "1048K": longest, "behind": behind}
            return long_ask.settle({k: v for k, v in said.items() if k != more.get("without")}, labels, **{k: v for k, v in more.items() if k.startswith("floor")})
        self.assertEqual(settle((0, 2.9))[0], "HOLDS")
        self.assertEqual(settle((-.5, 2.6))[0], "OPEN")
        self.assertEqual(settle((-6, 2.9))[0], "WORSE")
        self.assertEqual(settle((0, 2.9), behind=(-9, 5.9, 95))[0], "WORSE")
        self.assertEqual(settle((-3, 1))[0], "OPEN")
        self.assertEqual(settle((0, None))[0], "OPEN")
        self.assertIn("no context of 1048K", settle((0, 1), without="1048K")[1])
        # The loss of one length, hidden in the sum of all three.
        self.assertEqual(settle((-1.1, 1.5), longest=(-2.9, 5, 95))[0], "HOLDS")
        word, why = settle((-1.1, 1.5), longest=(-3.4, 5, 95))
        self.assertEqual((word, why[-49:]), ("OPEN", "e difference at one length is not above -3: 1048K -3.4"[-49:]))
        # The floors of the base: one for the sum, a lower one for each length.
        self.assertEqual(settle((0, 1), longest=(0, 5, 70))[0], "HOLDS")
        self.assertIn("too few right: 1048K 69.4 % of 70", settle((0, 1), longest=(0, 5, 69.4))[1])
        self.assertEqual(settle((0, 1), longest=(0, 5, 69.4), floor_each=65)[0], "HOLDS")
        self.assertEqual(settle((0, 1), floor=96)[0], "OPEN")
        self.assertIn("too few right: all 95.0 % of 96", settle((0, 1), floor=96)[1])
        self.assertEqual(settle((-20, 1), longest=(-60, 5, 60))[0], "OPEN")
        # A kind below -3 that is not sure stands beside the verdict, and one that is sure is a verdict.
        self.assertIn("hop -3.9 (-7.7 to -0.1)", long_ask.unsure({"hop": (-3.9, 3.8, 90), "copy": (0, 1, 99)}))
        self.assertEqual(long_ask.unsure({"hop": (-2.9, 3.8, 90)}), "")

    def test_thoughts_in_the_answers(self):
        self.assertIsNone(long_ask.spoilt(["12345"] * 95 + ["x" * 300] * 5 + [""] * 5))
        self.assertIn("20 of 100 answers have words before their value", long_ask.spoilt(["12345"] * 80 + ["x" * 300] * 20))
        self.assertIsNone(long_ask.spoilt(["12345"] * 90 + ["Let me see.\n\n12345"] * 10))
        self.assertIn("11 of 100", long_ask.spoilt(["12345"] * 89 + ["Let me see.\n\n12345"] * 11))
        for reply, bad in (("`amber-1234`.", 0), ("**35,660**\n\nwords", 0), ("bd64288acc3c8085\n\n12", 0), ("Okay.\n\n**12**", 1), ("x " * 101, 1),
                           ("I can't find it.\n\nThe closest is `A_US = 12`", 0), ("not there", 0), ("It is 12", 0)):
            self.assertEqual(long_ask.mutters(reply), bool(bad), reply)
        # A server that finds nothing is wrong, and its verdict is not taken away.
        self.assertIsNone(long_ask.spoilt(["I can't find a function of that name."] * 100))
        # An answer that says afterwards where it was found is one, however long it gets.
        self.assertIsNone(long_ask.spoilt(["**12345**\n\n" + "It is defined in a file. " * 20] * 100))
        self.assertIn("thoughts stand", long_ask.spoilt(["12345\n</think>"] + ["12345"] * 99))
        self.assertIn("thoughts stand", long_ask.spoilt(["12345"] * 99 + ["so it is </think> 12345"]))
        self.assertEqual(long_ask.spoilt(["", " "]), "no answer at all")

    def test_contexts_from_a_number_on(self):
        entries = [dict(id=f"{k}-{n}", a="", b="", asked="") for k in ("300k", "1048k") for n in range(1, 41)]
        with tempfile.TemporaryDirectory() as d:
            Path(d, "index.json").write_text(json.dumps(dict(hash=long_ask.long_make.index_hash(entries), contexts=entries)), encoding="utf-8")
            chosen = lambda *a: [e["id"] for e in long_ask.load_set(Path(d), *a)[1]]  # noqa: E731
            self.assertEqual(chosen(20, None, 11), [f"{k}-{n}" for k in ("300k", "1048k") for n in range(11, 21)])
            self.assertEqual(chosen(20, "300k", 20), ["300k-20"])
            self.assertEqual((len(chosen()), len(chosen(None, None, 39)), len(chosen(10))), (80, 4, 20))

    def test_the_first_line_is_the_answer(self):
        for reply, fine in (("66340", 1), ("**66340**\n\nSince `8200 == 8200` it is not 1.", 1), ("\n `66340`. \nwords", 1), ("66340\n66341", 1),
                            ("66341\n\n66340", 0), ("It returns 66340", 0), ("Two are defined:\n\n**66340**", 0), ("663400", 0), ("", 0), ("\n", 0)):
            self.assertEqual(long_ask.right(dict(reply=reply), "66340"), bool(fine), reply)
        self.assertFalse(long_ask.right({}, "66340"))
        self.assertTrue(long_ask.blind_right(dict(reply="**2**\n\nIt is defined."), dict(answers=["1", "2"])))
        q = dict(answers=["66340"], older=["111", "222"])
        self.assertEqual(long_ask.edit_of(dict(reply="**222**\n\nThe last edit was 66340."), q, ["333"]), ("old", 1))
        self.assertEqual(long_ask.edit_of(dict(reply="66340\n\nIt was 222 before."), q, ["333"]), ("old", 0))
        self.assertEqual(long_ask.edit_of(dict(reply="333\nwords"), q, ["333"])[0], "other")

    def test_an_interval_is_never_nothing(self):
        same = {f"c-{n % 4}.{n}": (True,) for n in range(40)}
        self.assertEqual(long_ask.interval(same, copy.deepcopy(same), list(same)), (40, 4, 0, 9.25))

    def test_the_estimate_says_its_numbers(self):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            self.assertEqual(long_ask.main(["estimate"]), 0)
        self.assertIn("| 1,048,576 | 1.53 | 73 s", text.getvalue())
        self.assertEqual(re.findall(r"^\| 10 \|.*\| ([\d.]+) \| \d+ \|$", text.getvalue(), re.M), ["4.4", "10.8"])
        self.assertAlmostEqual(long_ask.needed(.047, 1.25), 1155, delta=2)


if __name__ == "__main__":
    unittest.main()
