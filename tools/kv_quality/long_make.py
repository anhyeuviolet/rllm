"""Contexts of 300K, 600K and 1M tokens of real source code with planted facts, for long_ask.py. The set of make.py, up to 160K, stays as it is; this one is made by other code from other text.

    python long_make.py make OUT [--each 10] [--tokens 300000,600000,1048576]    builds, and compares with the manifest
    python long_make.py verify OUT                                              the files of OUT against its own index and the manifest
    python long_make.py make OUT --new                                          chooses the sources anew and writes the manifest
    python long_make.py make OUT --each 40 --bar CRATE-VERSION                  a source goes: only the contexts that used it change
    python long_make.py make OUT --edits [the same]                             the other set, "the last value after many edits" (below)

Where the text comes from. Crates of crates.io as cargo unpacked them, whose licence allows copies (MIT, Apache, BSD, ISC, Zlib and
the like; every crate and its licence is in the manifest; one that needs any other licence beside them is out), and the standard library of Python. Nothing of this project. One
version of a crate. Files that are generated, tables, minified or not plain ASCII stay out, and a file goes when more than 2 %
of it stands in a file that was taken before, or twice in itself. A file is at most once in a context and never more than a tenth of it. What
still repeats is counted for every context: tokens in a stretch of 32 or more that stood earlier in the same context.

How long. A length counts prompt and answer together, as --context does. 8,192 tokens of it are left for the answer: 6,000 for
reasoning and answer (`max_tokens`), the question, and what is lost because the text ends just behind a multiple of 2,048. So
the prompts have about 290.8K, 589.8K and 1,040.4K tokens. All positions are tokens of the whole prompt, the template with it, counted by
qwen_tokens.py, which gave what two servers gave on 2,520 prompts.

What is planted, in each context, 32 questions:

- 10 `flip`: a function whose answer turns on one sign or word. Variant b of the context has the other sign, and nothing else differs. A
  pair is right when both answers are. Every such function has two neighbours, the same but for the name: one with the sign of a, one with
  that of b, in both variants. So neither variant is easier, and who reads a neighbour is wrong in one of the two.
- 12 `copy`: a constant, with a neighbour of a like name whose value has two characters changed over. One in every eighth.
- 10 `hop`: a function that returns a constant that stands elsewhere, with a constant of the more obvious name beside it.

Two or more questions of each kind have what they need behind token 262,144, one flip and one copy stand less than 2,048 tokens before
and behind it, and four needed places in the last 4,096. Answers have at least three tokens, and the first one is that of the wrong
answers too (the other variant, the neighbour): a server that is right about the first token only gets nothing here.

What reading costs. Neither server finds a context again by its middle: both keep the state of the model near the end of a prompt
only (measured: 0 tokens found again for the b of 160K, and rllm-runtime/src/prefix.rs, `snapshot_marks`). So the flips stand in the last
part of a context, behind 0, 1/2 or 3/4 of it in turn, and `opening` says where the text before the first of them ends: long_ask.py
sends that as a prompt of its own first, and both variants are read from there. A context costs 1.5 reads on average and not 2. The ends are placed so
that no multiple of the block of either server falls behind the text.

OUT/index.json has the contexts with their hashes, OUT/<id>.json one context each. The manifest, tools/kv_quality/long-manifest.json, is
in git: the seed, the crates and the hash of every context.

The set `--edits`. A set of its own, with a folder and a manifest of its own,
long-edits-manifest.json, so that the first one and the answers to it stay as they are. The same sources, lengths and way of counting,
other draws. What an agent sees that edits a file again and again: a constant or a function stands 8, 16 or 32 times in the text, each time
as an edit of the same made-up file with another value, and the question asks for the value after the last one.

- 18 questions in a context, 6 of each count, so that the three counts are known equally well. They are 336 edits; a text of 300K has some 700
  places between two functions, and with more than half of them taken an edit no longer stands near where it was meant to. Reading 1M takes
  about as long as the 18 answers, so a context is worth its read.
- A question has its first edit near the start and one in each equal part up to its last. The last ones stand all over the second half,
  and three in each context at the hard places: in the last 4,096 tokens, less than 2,048 before token 262,144, and less than 2,048 behind it with every older
  edit before it. Which count gets which place goes round with the number of the context. So a question is not answered by looking at the
  end, and the edits of all of them lie between each other.
- Later in the text is later: the question says so, the answer is taken from the order in which the edits came to stand, and nothing else
  tells it. All edits of a question look the same but for the value, no edit has a number or a date, and none shows the value before it,
  for then a wrong answer could be read off the right place.
- The values are drawn, each stands once in a context, and those of a question begin with the same token. So an old value is known for what
  it is, and which edit it came from: `older` has them in the order of the text.
- There is no variant b and no opening: a context is read once.
"""
import argparse
import bisect
import hashlib
import json
import os
import random
import re
import sys
import sysconfig
from pathlib import Path

from qwen_tokens import HEAD, TAIL, Tokenizer

HERE = Path(__file__).resolve().parent
MANIFEST, MANIFEST_EDITS = HERE / "long-manifest.json", HERE / "long-edits-manifest.json"
FORMAT = 1
SEED = 20261226
LENGTHS = (300_000, 600_000, 1_048_576)
MOST = 40
# The longest answer, reasoning with it, and what a length leaves for it, the question and the rounding.
ANSWER, LEAVE = 6_000, 8_192
FAR, NEAR, LAST = 262_144, 2_048, 4_096
# The blocks at which rllm (2,048) and vLLM (2,112 and 1,088, seen in its answers) keep the state of the model.
BLOCK, BLOCKS = 2_048, (2_048, 2_112, 1_088)
WINDOW = 32
FLIPS_FROM = (0, 1 / 2, 3 / 4, 1 / 2)
# How often a thing is edited, and how many questions there are of each.
COUNTS, OF_EACH = (8, 16, 32), 6
PREFACE = "Here is a part of a code base.\n\n"
ALLOWED = {"MIT", "MIT-0", "Apache-2.0", "Apache-2.0 WITH LLVM-exception", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "Unlicense", "CC0-1.0", "0BSD", "BSL-1.0"}
# Bindings and tables: text that nobody wrote.
SKIP_CRATES = re.compile(r"^(windows|winapi|libc$|linux-raw-sys|objc2?-|web-sys|js-sys|gl_generator|khronos|spirv$|fearless_simd|core_maths)|[-_]sys$|_data$|-protocols|unicode")
SKIP_PARTS = {"bindings", "generated", "tables", "data", "testdata", "vendor", "third_party", "site-packages", "encodings", "pydoc_data", "__pycache__", "test", "tests", "benches", "lib2to3", "idlelib"}
MADE = re.compile(r"auto-?generated|@generated|do not edit|generated (by|from|automatically)|automatically generated", re.I)

VERBS = ["admit", "retire", "defer", "merge", "flush", "probe", "yield", "pin", "drain", "split", "rotate", "settle"]
NOUNS = ["shard", "lane", "ticket", "ledger", "beacon", "parcel", "socket", "quorum", "anchor", "bucket", "courier", "valve"]
TAILS = [("early", "eager", "easy"), ("batch", "burst", "bunch"), ("window", "widow", "winder"), ("local", "locale", "locus"), ("strict", "static", "strait"), ("before", "behind", "beside")]
NAMED = re.compile(f"({'|'.join(VERBS)})_({'|'.join(NOUNS)})_", re.I)
WORDS = ["amber", "cobalt", "ivory", "walnut", "copper", "saffron", "indigo", "maple"]


def sha(text):
    return hashlib.sha256(text if isinstance(text, bytes) else text.encode()).hexdigest()


# ---------------------------------------------------------------- the sources

def version(text):
    core, _, more = text.split("+")[0].partition("-")
    return [int(x) for x in core.split(".")], not more, more


def crates(folder):
    """{name: (version, folder)} of the newest version of each."""
    out = {}
    for path in sorted(folder.iterdir()):
        m = re.match(r"^(.+?)-(\d+\.\d+\.\d+.*)$", path.name)
        if m and path.is_dir() and not SKIP_CRATES.search(m[1]) and (m[1] not in out or version(m[2]) > version(out[m[1]][0])):
            out[m[1]] = (m[2], path)
    return out


def allowed(words):
    """Whether an SPDX expression can be kept with licences of ALLOWED alone: every side of AND, one side of OR. `/` is an old OR."""
    parts = re.findall(r"[()]|[^\s()]+", words.replace("/", " OR "))

    def either():
        good = both()
        while parts and parts[0] == "OR":
            parts.pop(0)
            good = both() or good
        return good

    def both():
        good = one()
        while parts and parts[0] == "AND":
            parts.pop(0)
            good = one() and good
        return good

    def one():
        if not parts or parts[0] in (")", "AND", "OR"):
            raise ValueError(words)
        if parts[0] == "(":
            parts.pop(0)
            good = either()
            if not parts or parts.pop(0) != ")":
                raise ValueError(words)
            return good
        name = parts.pop(0)
        if parts[:1] == ["WITH"]:
            name = " ".join([name, parts.pop(0), parts.pop(0) if parts else ""])
        return name in ALLOWED

    try:
        return either() and not parts
    except ValueError:
        return False


def licence(folder):
    """The licence of a crate if it allows copies, else None."""
    try:
        text = (folder / "Cargo.toml").read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r'^license\s*=\s*"([^"]+)"', text, re.M)
    return m[1] if m and allowed(m[1]) else None


def clean(path):
    """The text of a file that somebody wrote, or None."""
    data = path.read_bytes()
    if not 3_000 <= len(data) <= 120_000 or not data.isascii():
        return None
    text = data.decode().replace("\r\n", "\n").replace("\r", "\n").rstrip() + "\n"
    lines = [line for line in text.split("\n") if line.strip()]
    if "<|" in text or "<think>" in text or MADE.search(text[:3_000]) or any(ord(c) < 32 and c not in "\n\t" for c in set(text)):
        return None
    if max(map(len, lines)) > 300 or sum(map(len, lines)) > 75 * len(lines) or sum(c.isdigit() for c in text) > .08 * len(text):
        return None
    return text


def files_of(name, folder):
    for path in sorted(folder.rglob("*"), key=lambda p: p.relative_to(folder).as_posix()):
        part = path.relative_to(folder)
        if path.suffix in (".rs", ".py") and path.is_file() and not SKIP_PARTS & {p.lower() for p in part.parts[:-1]} and not re.search(r"test|table|bindings", part.name):
            text = clean(path)
            if text:
                yield f"{name}/{part.as_posix()}", text


def cut_up(path, text):
    """The file as pieces that end where a function or a type may be put in between: at the top level, before a new item."""
    if path.endswith(".rs"):
        text = f"// file: {path}\n{text}\n"
        at = [m.end() for m in re.finditer(r"\n\}\n\n(?=(?:pub|fn|impl|struct|enum|use|mod|const|static|type|trait|unsafe|async|macro_rules)\b|#\[|///)", text)]
    else:
        text = f"# file: {path}\n{text}\n"
        at = [m.end() for m in re.finditer(r"\n[ \t]+\S[^\n]*\n\n+(?=def |class |@|async def )", text)]
        # Not inside a text of several lines.
        at = [p for p in at if text.count('"""', 0, p) % 2 == 0 and text.count("'''", 0, p) % 2 == 0]
    return [text[a:b] for a, b in zip([0, *at], [*at, len(text)])]


def windows(ids):
    raw = b"".join(i.to_bytes(4, "little") for i in ids)
    return [raw[4 * i:4 * (i + WINDOW)] for i in range(len(ids) - WINDOW + 1)]


def sampled(ids):
    """One window in eight, chosen by what it says, so that the same text gives the same ones wherever it stands."""
    marks = (int.from_bytes(hashlib.blake2b(w, digest_size=8).digest(), "little") for w in windows(ids))
    return [m for m in marks if m % 8 == 0]


def gather(tokenizer, crates_at, python_at, only=None, say=print):
    """The pool: [(path, language, [(piece, tokens)])], and what it was made of."""
    groups, used = [], []
    if python_at:
        head = re.search(r'PY_VERSION\s+"([^"]+)"', (python_at.parent / "include/patchlevel.h").read_text())
        groups.append(("python-" + (head[1] if head else "?"), "PSF-2.0", python_at))
    if crates_at:
        for name, (number, folder) in sorted(crates(crates_at).items()):
            terms = licence(folder)
            if terms:
                groups.append((f"{name}-{number}", terms, folder))
    if only is not None:
        # The versions of the manifest, also when a newer one has come since.
        groups = [(name, terms, python_at if name.startswith("python-") and terms == "PSF-2.0" else crates_at / name) for name, terms in only]
        for name, _, folder in groups:
            if not folder.is_dir():
                raise SystemExit(f"STOPPED: the manifest needs {name}, and {folder} is not there (cargo fetch, or --new)")
    seen, pool, dropped = set(), [], 0
    for name, terms, folder in groups:
        taken = []
        for path, text in files_of(name, folder):
            ids = tokenizer.encode(text)
            marks = sampled(ids)
            again = sum(m in seen for m in marks) + len(marks) - len(set(marks))
            if len(marks) < 10 or again > .02 * len(marks):
                dropped += 1
                continue
            seen.update(marks)
            pieces = [(p, tokenizer.count(p)) for p in cut_up(path, text)]
            pool.append((path, "rs" if path.endswith(".rs") else "py", pieces))
            taken.append(sha(text))
        if taken:
            used.append([name, terms, len(taken), sha("".join(taken))[:16]])
    say(f"pool: {len(pool)} files of {len(used)} sources, {sum(n for _, _, ps in pool for _, n in ps):,} tokens; {dropped} files left out because more than 2 % of them stands elsewhere or repeats")
    return pool, used


# ---------------------------------------------------------------- what is planted

def function(name, lang, args, line, result=" -> u32"):
    """One function of one line; `args` are (name, type of Rust, default of Python or None)."""
    if lang == "rs":
        return f"pub fn {name}({', '.join(f'{a}: {t}' for a, t, _ in args)}){result} {{\n    {line}\n}}\n"
    return f"def {name}({', '.join(a + (f'={d}' if d else '') for a, _, d in args)}):\n    return {line}\n"


def five(r, first):
    return int(first) * 10_000 + r.randrange(100, 9_900)


def flip(r, shape):
    """What a flip is in both languages: ({lang: maker of the text for (name, sign)}, {lang: (sign of a, sign of b)}, {lang: maker of the
    question}, answers of a and b)."""
    first = r.choice("123456789")
    x, y = five(r, first), five(r, first)
    while x == y:
        y = five(r, first)
    n, turned = r.randrange(200, 9_000), r.random() < .5
    u, both = "u32", ("rs", "py")
    # Their own x and y: below, those of the answers change places.
    choose = {"rs": lambda c, x=x, y=y: f"if {c} {{ {x} }} else {{ {y} }}", "py": lambda c, x=x, y=y: f"{x} if {c} else {y}"}
    if shape == "bound":
        signs = r.choice([(">=", ">"), ("<=", "<")])
        make = {k: lambda name, s, k=k: function(name, k, [("used", u, None), ("limit", u, None)], choose[k](f"used {s} limit")) for k in both}
        call = dict.fromkeys(both, f"({n}, {n})")
        words = dict.fromkeys(both, signs)
    elif shape == "equal":
        make = {k: lambda name, s, k=k: function(name, k, [("seen", u, None), ("want", u, None)], choose[k](f"seen {s} want")) for k in both}
        call = dict.fromkeys(both, f"({n}, {n})")
        words = dict.fromkeys(both, ("==", "!="))
    elif shape == "logic":
        make = {k: lambda name, s, k=k: function(name, k, [("ready", "bool", None), ("idle", "bool", None)], choose[k](f"ready {s} idle")) for k in both}
        one = r.random() < .5
        call = dict(rs=f"({str(one).lower()}, {str(not one).lower()})", py=f"({one}, {not one})")
        words = dict(rs=("||", "&&"), py=("or", "and"))
    elif shape == "default":
        make = dict(rs=lambda name, s: function(name, "rs", [("flag", "Option<bool>", None)], choose["rs"](f"flag.unwrap_or({s})")),
                    py=lambda name, s: function(name, "py", [("flag", "", s)], choose["py"]("flag")))
        call = dict(rs="(None)", py="()")
        words = dict(rs=("true", "false"), py=("True", "False"))
    elif shape == "step":
        # The same first digit on both sides of the base.
        base, step = int(first) * 10_000 + r.randrange(4_000, 6_000), r.randrange(1_001, 3_999)
        x, y = base + step, base - step
        make = {k: lambda name, s, k=k: function(name, k, [("at", u, None)], f"at {s} {step}") for k in both}
        call = dict.fromkeys(both, f"({base})")
        words = dict.fromkeys(both, ("+", "-"))
    else:
        assert shape == "larger"
        low, more = five(r, first), r.randrange(101, 999)
        high = min(low + r.randrange(150, 3_000), int(first) * 10_000 + 8_900)
        if high <= low:
            low = high - 170
        x, y = high + more, low + more
        make = dict(rs=lambda name, s: function(name, "rs", [("one", u, None), ("other", u, None)], f"one.{s}(other) + {more}"),
                    py=lambda name, s: function(name, "py", [("one", u, None), ("other", u, None)], f"{s}(one, other) + {more}"))
        call = dict.fromkeys(both, r.choice([f"({low}, {high})", f"({high}, {low})"]))
        words = dict.fromkeys(both, ("max", "min"))
    if turned:
        words, x, y = {k: v[::-1] for k, v in words.items()}, y, x
    return make, words, {k: lambda name, k=k: f"What does `{name}{call[k]}` return? Answer with the number only." for k in both}, (str(x), str(y))


def swapped(r, value, tokenizer):
    """The same characters with two neighbours changed over, behind the first token."""
    first = tokenizer.encode(value)[0]
    ways = [value[:i] + value[i + 1] + value[i] + value[i + 2:] for i in range(1, len(value) - 1) if value[i] != value[i + 1]]
    ways = [w for w in ways if tokenizer.encode(w)[0] == first]
    return r.choice(ways) if ways else None


def spread(r, low, high, count):
    """One place in each of `count` equal parts."""
    wide = (high - low) / count
    return [low + wide * (i + r.uniform(.1, .9)) for i in range(count)]


def plan(r, end, flips_from, tokenizer):
    """What to plant: [(wanted token, item)], and the questions. An item is dict(q, role, make) where make(lang) is its text and, for the
    function that differs, the signs of a and b."""
    # Three names that are alike; no two such groups begin the same.
    names = [tuple(f"{v}_{n}_{t}" for t in r.sample(r.choice(TAILS), 3)) for v, n in r.sample([(v, n) for v in VERBS for n in NOUNS], 32)]
    items, questions = [], []

    def beside(at):
        """Within 1 to 3 % of the length on one side of `at`, and inside of the text."""
        off = r.uniform(.01, .03) * end * r.choice([-1, 1])
        return at + off if 2_000 < at + off < end - 500 else at - off

    def tight(low, high):
        """A place that has to lie between the two tokens."""
        return dict(at=r.uniform(low + 200, high - 600), low=low, high=high)

    # Flips: at the very end, on both sides of token 262,144 where they may stand there, and spread over their part.
    begin = max(1_500, flips_from * end)
    spots = [tight(end + 1_500 - LAST, end + 300)]
    if begin < FAR - NEAR:
        spots += [tight(FAR - NEAR, FAR), tight(FAR, FAR + NEAR)]
    spots += [dict(at=at) for at in spread(r, begin, end - LAST, 10 - len(spots))]
    shapes = ["bound", "equal", "logic", "default", "step", "larger"]
    shapes = r.sample(shapes, 6) + r.sample(shapes, 4)
    for spot, shape in zip(spots, shapes):
        name, *others = names.pop()
        make, signs, ask, answers = flip(r, shape)
        q = dict(kind="flip", shape=shape, ask=lambda k, ask=ask, name=name: ask[k](name), answers=answers, wrong=[])
        questions.append(q)
        items.append((spot, dict(q=q, name=name, make=lambda k, make=make, name=name, signs=signs: (make[k](name, "\0"), signs[k]))))
        for which, other in enumerate(others):
            items.append((dict(at=beside(spot["at"])), dict(name=other, make=lambda k, make=make, other=other, signs=signs, which=which: (make[k](other, signs[k][which]), None))))
    # Constants: one in every eighth, the special places, and one more.
    spots = [tight(end + 1_500 - LAST, end + 300), tight(FAR - NEAR, FAR), tight(FAR, FAR + NEAR), dict(at=r.uniform(2_000, end - LAST))]
    spots += [dict(at=r.uniform(k * end / 8 + 1_500, (k + 1) * end / 8 - 1_500), low=k * end / 8, high=(k + 1) * end / 8) for k in range(8)]
    for n, spot in enumerate(spots):
        name, other, _ = (x.upper() for x in names.pop())
        near = None
        while near is None:
            value = "".join(r.choice("0123456789abcdef") for _ in range(16)) if n % 2 else str(r.randrange(10_000, 99_999))
            near = swapped(r, value, tokenizer)
        if n % 2:
            text, what = (lambda k, a, v: (f'pub const {a}_SALT: &str = "{v}";\n' if k == "rs" else f'{a}_SALT = "{v}"\n'), "_SALT`? Answer with the value only, without quotes.")
        else:
            text, what = (lambda k, a, v: (f"pub const {a}_US: u32 = {v};\n" if k == "rs" else f"{a}_US = {v}\n"), "_US`? Answer with the number only.")
        q = dict(kind="copy", shape="salt" if n % 2 else "number", ask=lambda k, name=name, what=what: f"What is the value of `{name}{what}", answers=(value,), wrong=[near])
        questions.append(q)
        items.append((spot, dict(q=q, name=name, make=lambda k, text=text, name=name, value=value: (text(k, name, value), None))))
        items.append((dict(at=beside(spot["at"])), dict(name=other, make=lambda k, text=text, other=other, near=near: (text(k, other, near), None))))
    # Two steps: a function, and the constant that it returns two fifths of the text away. One function and one constant stand at the end.
    places = [(dict(at=at), dict(at=(at / end + .4) % .95 * end + .02 * end)) for at in spread(r, 2_000, end - LAST, 8)]
    places += [(tight(end + 1_500 - LAST, end + 300), dict(at=r.uniform(.3, .8) * end)), (dict(at=r.uniform(.2, .7) * end), tight(end + 1_500 - LAST, end + 300))]
    for here, there in places:
        name, other, _ = names.pop()
        digits = str(r.randrange(1_000, 9_999))
        word, near = r.choice(WORDS), None
        while near is None or near == digits:
            digits = str(r.randrange(1_000, 9_999))
            near = "".join(r.sample(digits, 4))
        value, wrong = f"{word}-{digits}", f"{word}-{near}"
        q = dict(kind="hop", shape="hop", ask=lambda k, name=name: f"Which string does `{name}()` return? Answer with the string only, without quotes.", answers=(value,), wrong=[wrong])
        questions.append(q)
        constant = lambda k, a, v: ((f'pub const PROFILE_{a.upper()}: &str = "{v}";\n' if k == "rs" else f'PROFILE_{a.upper()} = "{v}"\n'), None)  # noqa: E731
        items.append((here, dict(q=q, name=name, make=lambda k, name=name, other=other: (function(name, k, [], f"PROFILE_{other.upper()}", " -> &'static str"), None))))
        items.append((there, dict(q=q, name=None, make=lambda k, constant=constant, other=other, value=value: constant(k, other, value))))
        items.append((dict(at=beside(there["at"])), dict(name=None, make=lambda k, constant=constant, name=name, wrong=wrong: constant(k, name, wrong))))
    return items, questions


def edited(name, shape, lang, value):
    """One edit, as it stands in the text. In the language and the file of its question, whatever stands around it: a constant of Rust and one
    of Python would be two."""
    folder, file = name.split("_")[:2]
    if shape == "function":
        text = function(name, lang, [], value)
    elif shape == "number":
        text = f"pub const {name.upper()}_US: u32 = {value};\n" if lang == "rs" else f"{name.upper()}_US = {value}\n"
    else:
        text = f'pub const {name.upper()}_PROFILE: &str = "{value}";\n' if lang == "rs" else f'{name.upper()}_PROFILE = "{value}"\n'
    return (f"// edit of src/{folder}/{file}.rs\n" if lang == "rs" else f"# edit of {folder}/{file}.py\n") + text


def edits_question(name, shape):
    called = f"{name}()" if shape == "function" else f"{name.upper()}_{'US' if shape == 'number' else 'PROFILE'}"
    return (f"`{called}` was edited more than once: every edit writes it down again with its new value, and what stands further down in the text is the later edit. "
            f"What {'does' if shape == 'function' else 'is the value of'} `{called}` {'return ' if shape == 'function' else ''}after the last edit? "
            f"Answer with the {'string only, without quotes' if shape == 'text' else 'number only'}.")


def plan_edits(r, end, n):
    """As `plan`, for the set of edits; `n` is the number of the context."""
    names = [f"{v}_{o}_{r.choice(r.choice(TAILS))}" for v, o in r.sample([(v, o) for v in VERBS for o in NOUNS], len(COUNTS) * OF_EACH)]
    shapes, items, questions, used = ["number", "function", "text"], [], [], set()

    def value(shape, first, word):
        while True:
            got = f"{word}-{r.randrange(1_000, 9_999)}" if shape == "text" else str(five(r, first))
            if got not in used:
                used.add(got)
                return got

    # The hard places, and what the older edits have to stay before.
    hard = [(end + 1_500 - LAST, end + 300, end * 2), (FAR - NEAR, FAR, FAR), (FAR, FAR + NEAR, FAR)]
    for g, count in enumerate(COUNTS):
        low, high, older = hard[(g + n) % len(hard)]
        lasts = [(dict(at=r.uniform(low + 200, high - 600), low=low, high=high), older)]
        lasts += [(dict(at=at), end * 2) for at in spread(r, end / 2, end - LAST, OF_EACH - 1)]
        for k, (last, older) in enumerate(lasts):
            name, shape, lang, first, word = names.pop(), shapes[(k + g + n) % 3], r.choice(["rs", "py"]), r.choice("123456789"), r.choice(WORDS)
            q = dict(kind="edits", shape=shape, lang=lang, count=count, values=[], ask=lambda _, name=name, shape=shape: edits_question(name, shape))
            questions.append(q)
            for spot in [*(dict(at=at, high=older) for at in spread(r, 2_000, last["at"], count - 1)), last]:
                # Whichever comes to stand last is the answer; all are drawn alike.
                v = value(shape, first, word)
                items.append((spot, dict(q=q, name=None, value=v, make=lambda _, name=name, shape=shape, lang=lang, v=v: (edited(name, shape, lang, v), None))))
    return items, questions


# ---------------------------------------------------------------- one context

def attempt(r, pool, tokenizer, nominal, flips_from, barred=(), edits_of=None):
    """One try: the context, or a word about what did not fit. A barred source keeps its places in the draw, so that a context that never
    came to one of its files stays as it was, and is passed over there. `edits_of` is the number of the context for the set of edits."""
    lead = tokenizer.around(HEAD) + tokenizer.count(PREFACE)
    end = (nominal - LEAVE) // BLOCK * BLOCK
    items, questions = plan(r, end, flips_from, tokenizer) if edits_of is None else plan_edits(r, end, edits_of)
    items.sort(key=lambda x: x[0]["at"])
    # The edits are too many for a guess at each: 3 tokens too much would be 1,000 in all.
    planted = sum(tokenizer.count(i["make"]("rs")[0]) + 3 if edits_of is None else tokenizer.count(i["make"]("rs")[0] + "\n") for _, i in items)
    # Whole files until the next would be too long; of the last one as many pieces as end where the text has to.
    want, size, pieces, paths, last = end - lead - planted, 0, [], [], False
    for path, lang, parts in r.sample(pool, len(pool)):
        length = sum(n for _, n in parts)
        if length > (end if end > 200_000 else 3 * end) / 10 or path.split("/")[0] in barred:
            continue
        if size + length > want + 300:
            total, stop = size, None
            for k, (_, n) in enumerate(parts, 1):
                total += n
                if want + 300 <= total <= want + 1_500:
                    stop = k
                    break
            if stop is None:
                continue
            parts, last = parts[:stop], True
        paths.append(path)
        for text, n in parts:
            pieces.append((text, n, lang))
            size += n
        if last:
            break
    if not last:
        return None, "the pool is too small"
    # The places between two pieces, each taken once; `starts` is where they are without what is planted.
    starts = [lead]
    for _, n, _ in pieces:
        starts.append(starts[-1] + n)
    free, chosen, before = set(range(1, len(pieces))), {}, 0
    for spot, item in items:
        aim = spot["at"] - before
        k = bisect.bisect_left(starts, aim)
        near = [p for p in range(max(1, k - 60), min(len(pieces), k + 60)) if p in free]
        if not near:
            return None, "no place left"
        k = min(near, key=lambda p: abs(starts[p] - aim))
        free.discard(k)
        body, signs = item["make"](pieces[k - 1][2])
        chosen[k] = (spot, item, body + "\n", signs)
        before += tokenizer.count(body.replace("\0", signs[0] if signs else "") + "\n")
    # The text, the edits of b, and the token at which every planted thing stands.
    out, at, token, edits, first, openings, more = [], 0, lead, [], None, [], 0
    for k, (text, n, lang) in enumerate(pieces):
        if k in chosen:
            spot, item, body, signs = chosen[k]
            if signs:
                hole = body.index("\0")
                edits.append([at + hole, signs[0], signs[1]])
                more += tokenizer.count(body.replace("\0", signs[1])) - tokenizer.count(body.replace("\0", signs[0]))
                body = body.replace("\0", signs[0])
                first = first or token
            n_body = tokenizer.count(body)
            if token < spot.get("low", 0) or token + n_body > spot.get("high", end * 2):
                return None, "a place that has to be exact"
            if "q" in item:
                item["q"].setdefault("needs", []).append(token + n_body)
                if item["name"]:
                    item["q"]["lang"] = pieces[k - 1][2]
                if "value" in item:
                    item["q"]["values"].append(item["value"])
            out.append(body)
            at += len(body)
            token += n_body
        # No block of a server may end between here and the end of a short question behind it.
        if first is None and token > 2 * BLOCK and not any((token + d) % b == 0 for b in BLOCKS for d in range(-4, 60)):
            openings.append((at, token))
        out.append(text)
        at += len(text)
        token += n
    text = "".join(out)
    # The questions about edits are longer: none may reach the next block, or the text would be read anew behind each.
    longest = 0 if edits_of is None else max(tokenizer.behind(text, "\n\n" + q["ask"](None)) for q in questions) + tokenizer.around(TAIL)
    if not 8 <= token % BLOCK <= BLOCK - 200 or token // BLOCK != end // BLOCK or any((token + d) % b == 0 for b in BLOCKS for d in range(-4, max(150, longest + 1))):
        return None, "the end stands badly in a block"
    if NAMED.search("".join(p for p, _, _ in pieces)):
        return None, "a name like those that are planted"
    made = []
    for q in questions:
        if q["kind"] == "edits":
            assert len(q["values"]) == q["count"]
            q.update(answers=q["values"][-1:], wrong=q["values"][:-1])
        tokens = [tokenizer.encode(a) for a in (*q["answers"], *q["wrong"])]
        assert min(map(len, tokens)) >= 3 and len({t[0] for t in tokens}) == 1 and len(set(map(tuple, tokens))) == len(tokens), q["answers"]
        ask = q["ask"](q["lang"])
        deep = max(q["needs"])
        prompt = token + tokenizer.behind(text, "\n\n" + ask) + tokenizer.around(TAIL)
        # A sign can take a token more in b.
        made.append(dict(kind=q["kind"], shape=q["shape"], lang=q["lang"], needs=sorted(q["needs"]), eighth=min(8, 1 + 8 * deep // end), far=deep > FAR, ask=ask, answers=list(q["answers"]),
                         prompts=[prompt, prompt + more], **(dict(count=q["count"], older=q["wrong"]) if q["kind"] == "edits" else {})))
    far = [q for q in made if q["far"]]
    if edits_of is not None:
        # `needs` has every edit in the order of the text, so what is far or in an eighth goes by the last one.
        if len(far) < 2 or not {5, 6, 7, 8} <= {q["eighth"] for q in made}:
            return None, "too little behind token 262,144, or no last edit in an eighth of the second half"
    elif any(sum(q["kind"] == k for q in far) < 2 for k in ("flip", "copy", "hop")) or {q["eighth"] for q in made} != set(range(1, 9)):
        return None, "too little behind token 262,144, or nothing in an eighth"
    assert max(max(q["prompts"]) for q in made) + ANSWER <= nominal
    # Without a variant b nothing begins anew at an opening.
    cut = openings[-1] if openings and edits_of is None else (0, 0)
    return dict(tokens=nominal, end=token, opening=dict(at=cut[0], tokens=cut[1]), files=paths, text=text, edits=edits, questions=made), None


def apply(text, edits):
    """Variant b."""
    out, last = [], 0
    for at, was, now in sorted(edits):
        assert text[at:at + len(was)] == was
        out += [text[last:at], now]
        last = at + len(was)
    return "".join(out) + text[last:]


def repeated(ids):
    """The share of tokens that stand in a stretch of WINDOW or more that stood earlier in the same text."""
    seen, covered, upto = set(), 0, 0
    for i, w in enumerate(windows(ids)):
        if w in seen:
            covered += i + WINDOW - max(upto, i)
            upto = i + WINDOW
        else:
            seen.add(w)
    return covered / max(1, len(ids))


def context(pool, tokenizer, seed, nominal, n, barred=(), edits=False):
    why = {}
    for turn in range(400):
        r = random.Random(f"{seed} {'edits ' if edits else ''}{nominal} {n} {turn}")
        got, word = attempt(r, pool, tokenizer, nominal, FLIPS_FROM[(n - 1) % len(FLIPS_FROM)], barred, n if edits else None)
        if got:
            break
        why[word] = why.get(word, 0) + 1
    else:
        raise SystemExit(f"STOPPED: no context of {nominal} tokens after 400 tries: {why}")
    name = f"{round(nominal / 1000) if nominal < 10 ** 6 else 1048}k-{n}"
    # Counted once more in one go: what was placed by the sum of its pieces has to stand there.
    ids = tokenizer.encode(got["text"])
    assert len(ids) + tokenizer.around(HEAD) + tokenizer.count(PREFACE) == got["end"], "the pieces are not cut between two pieces of the tokenizer"
    got = dict(id=name, tries=turn + 1, repeated=round(repeated(ids), 5), **got)
    for k, q in enumerate(got["questions"], 1):
        q["id"] = f"{name}.{k}"
    return got


def entry(c):
    """What the index and the manifest say of a context."""
    b = apply(c["text"], c["edits"])
    return dict(id=c["id"], tokens=c["tokens"], end=c["end"], opening=c["opening"]["tokens"], files=len(c["files"]), questions=len(c["questions"]), far=sum(q["far"] for q in c["questions"]),
                repeated=c["repeated"], a=sha(c["text"]), b=sha(b), asked=sha(json.dumps([c["edits"], c["opening"], c["questions"]], sort_keys=True)))


def index_hash(contexts):
    return sha(json.dumps([[e["id"], e["a"], e["b"], e["asked"]] for e in contexts]))


def write(path, value, indent=None):
    new = path.with_suffix(".new")
    new.write_text(json.dumps(value, ensure_ascii=False, indent=indent), encoding="utf-8", newline="\n")
    new.replace(path)


def kind_of(path):
    """Which set an index or a manifest is of; those of the first one say nothing."""
    return json.loads(path.read_text(encoding="utf-8")).get("of") if path.exists() else None


def make(args):
    lengths = [int(x) for x in args.tokens.split(",")]
    tokenizer, of = Tokenizer(args.tokenizer), "edits" if args.edits else None
    args.manifest = args.manifest or (MANIFEST_EDITS if args.edits else MANIFEST)
    # The contexts of both sets have the same names, and neither may come to lie on the other.
    for path in (args.manifest, args.out / "index.json"):
        if path.exists() and kind_of(path) != of:
            raise SystemExit(f"STOPPED: {path} is of the other set, {kind_of(path) or 'the first one'}")
    known = None if args.new or not args.manifest.exists() else json.loads(args.manifest.read_text(encoding="utf-8"))
    if known and (known["format"], known["seed"], known["tokenizer"]) != (FORMAT, args.seed, sha(tokenizer.path.read_bytes())):
        raise SystemExit("STOPPED: another format, seed or tokenizer than those of the manifest; --new makes another set")
    # A new set of edits is made of the sources of the first set, and without those that had to go there.
    like = known or (json.loads(MANIFEST.read_text(encoding="utf-8")) if args.edits else None)
    pool, used = gather(tokenizer, args.crates, args.python, [(name, terms) for name, terms, *_ in like["sources"]] if like else None)
    barred = sorted({*(like or {}).get("barred", []), *args.bar})
    if set(barred) - {name for name, *_ in used}:
        raise SystemExit(f"STOPPED: no source {sorted(set(barred) - {name for name, *_ in used})}")
    bad = [name for name, terms, *_ in used if name not in barred and terms != "PSF-2.0" and not allowed(terms)]
    if bad:
        raise SystemExit(f"STOPPED: the licence of {bad} does not allow copies: --bar them")
    if like and used != like["sources"]:
        differ = [a[0] for a, b in zip(used, like["sources"]) if a != b][:5]
        raise SystemExit(f"STOPPED: the sources are not those of the manifest: {len(used)} for {len(like['sources'])}, first {differ}")
    args.out.mkdir(parents=True, exist_ok=True)
    expected = {e["id"]: e for e in known["contexts"]} if known else {}
    entries, wrong, use = [], [], {}
    # By number first: a run that is cut short has asked as many of each length.
    for n in range(1, args.each + 1):
        for nominal in lengths:
            c = context(pool, tokenizer, args.seed, nominal, n, barred, args.edits)
            e = entry(c)
            if expected and expected.get(c["id"], e) != e:
                wrong.append(c["id"])
            for path in c["files"]:
                use[path] = use.get(path, 0) + 1
            write(args.out / f"{c['id']}.json", c)
            entries.append(e)
            print(f"{c['id']}: {e['end']} tokens of code, {e['files']} files, {e['repeated']:.2%} repeated, {e['far']} of {e['questions']} questions need text behind token {FAR}, opening {e['opening']}, try {c['tries']}", flush=True)
    named = dict(of=of) if of else {}
    write(args.out / "index.json", dict(**named, format=FORMAT, seed=args.seed, answer=ANSWER, far=FAR, hash=index_hash(entries), contexts=entries), 1)
    if not known or args.bar:
        if known and not {*expected} <= {e["id"] for e in entries}:
            raise SystemExit(f"STOPPED: the manifest has {len(expected)} contexts, and with --bar all of them are made anew")
        write(args.manifest, dict(**named, format=FORMAT, seed=args.seed, tokenizer=sha(tokenizer.path.read_bytes()), window=WINDOW, sources=used, barred=barred, contexts=entries), 0)
    print(f"{len(entries)} contexts, {sum(e['questions'] for e in entries)} questions, {sum(e['end'] for e in entries):,} tokens; at most {max(e['repeated'] for e in entries):.2%} of one repeats; "
          f"{len(use)} files, each in {sum(use.values()) / len(use):.1f} contexts on average")
    if args.bar:
        print(f"LONG SET OK, without {', '.join(args.bar)}: {len(wrong)} contexts are others than before, hash {index_hash(entries)[:16]}: {' '.join(wrong)}")
        return 0
    if wrong:
        print(f"LONG SET DIFFERS from the manifest: {wrong[:5]}")
        return 1
    missing = [e["id"] for e in entries if known and e["id"] not in expected]
    print(f"LONG SET OK, {'as in the manifest' if known and not missing else f'not in the manifest: {missing[:5]}' if missing else 'the manifest is new'}, hash {index_hash(entries)[:16]}")
    return 0


def verify(args):
    index = json.loads((args.out / "index.json").read_text(encoding="utf-8"))
    args.manifest = args.manifest or (MANIFEST_EDITS if index.get("of") == "edits" else MANIFEST)
    known = {e["id"]: e for e in json.loads(args.manifest.read_text(encoding="utf-8"))["contexts"]} if args.manifest.exists() else {}
    bad = [e["id"] for e in index["contexts"] if entry(json.loads((args.out / f"{e['id']}.json").read_text(encoding="utf-8"))) != e or known.get(e["id"], e) != e]
    if index["hash"] != index_hash(index["contexts"]):
        bad.append("index.json")
    print(f"LONG SET DIFFERS: {bad[:5]}" if bad else f"LONG SET OK, {len(index['contexts'])} contexts, hash {index['hash'][:16]}")
    return 1 if bad else 0


def main(argv=None):
    registry = Path.home() / ".cargo/registry/src"
    parser = argparse.ArgumentParser(prog="long_make.py")
    parser.add_argument("mode", choices=("make", "verify"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--each", type=int, default=10, help=f"contexts of each length; the manifest knows the first {MOST}")
    parser.add_argument("--tokens", default=",".join(map(str, LENGTHS)))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--new", action="store_true")
    parser.add_argument("--bar", action="append", default=[], metavar="SOURCE", help="a source of the manifest that is not to be used any more")
    parser.add_argument("--edits", action="store_true", help="make the set of edits; verify sees by itself which set it has")
    parser.add_argument("--manifest", type=Path, help="that of the set, unless said otherwise")
    parser.add_argument("--tokenizer", type=Path, default=os.environ.get("RLLM_TOKENIZER"), help="the folder with tiktoken.model of the checkpoint; default RLLM_TOKENIZER")
    parser.add_argument("--crates", type=Path, default=next(iter(sorted(registry.glob("index.crates.io-*"))), None))
    parser.add_argument("--python", type=Path, default=Path(sysconfig.get_path("stdlib")),
                        help="the standard library of Python, with include/patchlevel.h beside it as on Windows; the manifests want that of 3.13.2")
    args = parser.parse_args(argv)
    if args.mode == "make" and args.tokenizer is None:
        parser.error("make needs --tokenizer, or RLLM_TOKENIZER: the folder with tiktoken.model of the checkpoint")
    return make(args) if args.mode == "make" else verify(args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
