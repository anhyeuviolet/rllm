"""Long pieces of real source code with planted facts, for judging how much a KV format loses.

    python make.py OUT.json [--seed N] [--each 4] [--tokens 16000,64000,160000] [--tree COMMIT]
    python make.py cases-50.json --each 17 --cuts 0       a set of 51 contexts
    python make.py cases-hop.json --hops 12 --each 40 --tokens 16000,64000,160000,230000 --seed 20261227 --cuts 0    the set of ask.py hops

The filler is the source of this repository: the files as they are now, or those of one commit with --tree COMMIT, so that
later files do not change the set. Name the commit when two runs have to be compared. Each file is at most once in a context, never repeated to reach a length. A context
comes in two variants, a and b, that differ in ONE sign or word at each of six planted functions (10, 50 and 90 % of the
depth, two each) and, the other way round, at the neighbour of each; the question about such a function has another answer in
b than in a. A pair counts as right only when both
are right, so an answer that does not depend on the sign scores nothing. Beside them: constants to copy, and names that lead
to a constant over one more step. Every planted item has a neighbour with a like name and another value.

--hops N makes contexts with N hops and nothing else, spread evenly, in variant a only (b would ask the same again). Twelve put 36 items
into a context, as many as the mixed set has (33): the text does not get harder, only the question is always the one that takes two steps.

OUT holds {contexts: [{id, tokens, variant, text, questions: [{id, kind, depth, ask, answer}], cuts: [n characters]}]}. It is made, not
kept in git.
"""
import argparse
import io
import json
import random
import re
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHARS_PER_TOKEN = 3.15
VERBS = ["admit", "retire", "defer", "merge", "flush", "probe", "yield", "pin", "drain", "split"]
NOUNS = ["shard", "lane", "ticket", "ledger", "beacon", "parcel", "socket", "quorum", "anchor", "bucket", "courier", "valve"]
TAILS = [("early", "eager"), ("batch", "burst"), ("window", "widow"), ("local", "locale"), ("strict", "static"), ("before", "behind")]
DEPTHS = (0.1, 0.5, 0.9)


def flip(r, name, kind):
    """The function with a hole, its two fillings, the question and the two answers."""
    n = r.randrange(200, 9000)
    if kind == "bound":
        a, b = r.choice([(">", ">="), ("<", "<="), (">=", ">"), ("<=", "<")])
        body = f"pub fn {name}(used: u32, limit: u32) -> bool {{\n    used @ limit\n}}\n"
        return body, a, b, f"What does `{name}({n}, {n})` return? Answer with true or false only.", "true" if "=" in a else "false", "true" if "=" in b else "false"
    if kind == "logic":
        a, b = r.choice([("&&", "||"), ("||", "&&")])
        x, y = r.choice([("true", "false"), ("false", "true")])
        body = f"pub fn {name}(ready: bool, idle: bool) -> bool {{\n    ready @ idle\n}}\n"
        return body, a, b, f"What does `{name}({x}, {y})` return? Answer with true or false only.", str(a == "||").lower(), str(b == "||").lower()
    if kind == "equal":
        a, b = r.choice([("==", "!="), ("!=", "==")])
        body = f"pub fn {name}(seen: u64, want: u64) -> bool {{\n    seen @ want\n}}\n"
        return body, a, b, f"What does `{name}({n}, {n})` return? Answer with true or false only.", str(a == "==").lower(), str(b == "==").lower()
    if kind == "default":
        a, b = r.choice([("true", "false"), ("false", "true")])
        body = f"pub fn {name}(flag: Option<bool>) -> bool {{\n    flag.unwrap_or(@)\n}}\n"
        return body, a, b, f"What does `{name}(None)` return? Answer with true or false only.", a, b
    assert kind == "step"
    base, step = r.randrange(20, 90) * 100, r.randrange(2, 9) * 10
    a, b = r.choice([("+", "-"), ("-", "+")])
    body = f"pub fn {name}(at: u32) -> u32 {{\n    at @ {step}\n}}\n"
    value = {"+": base + step, "-": base - step}
    return body, a, b, f"What does `{name}({base})` return? Answer with the number only.", str(value[a]), str(value[b])


def names(r, count):
    """`count` pairs of names that are alike, none twice."""
    every = [(v, n, t) for v in VERBS for n in NOUNS for t in TAILS]
    return [(f"{v}_{n}_{t[0]}", f"{v}_{n}_{t[1]}") for v, n, t in r.sample(every, count)]


def near(value, r):
    """The same digits or letters with two neighbours changed over."""
    for _ in range(50):
        i = r.randrange(len(value) - 1)
        out = value[:i] + value[i + 1] + value[i] + value[i + 2:]
        if out != value:
            return out
    return value[::-1]


def planted(r):
    """[(depth, text with @ or not, a, b)] and the questions of both variants."""
    items, asks = [], []
    pairs = names(r, 15)
    kinds = r.sample(["bound", "bound", "logic", "equal", "default", "step"], 6)
    for k in range(6):
        depth = DEPTHS[k // 2]
        name, other = pairs.pop()
        body, a, b, ask, yes, no = flip(r, name, kinds[k])
        items.append((depth, body, a, b))
        # The neighbour always has the other sign: whoever reads it instead is wrong in both variants.
        items.append((min(.97, depth + r.uniform(.02, .06)), body.replace(name, other), b, a))
        asks.append(dict(kind="flip", depth=depth, ask=ask, answer=(yes, no)))
    for k in range(6):
        depth = DEPTHS[k // 2]
        name, other = (x.upper() for x in pairs.pop())
        if k % 2:
            value = "".join(r.choice("0123456789abcdef") for _ in range(16))
            line = 'pub const {}_SALT: &str = "{}";\n'
            ask = f"What is the value of `{name}_SALT`? Answer with the value only, without quotes."
        else:
            value = str(r.randrange(10_000, 99_999))
            line = "pub const {}_US: u32 = {};\n"
            ask = f"What is the value of `{name}_US`? Answer with the number only."
        items.append((depth, line.format(name, value), "", ""))
        items.append((max(.02, depth - r.uniform(.02, .06)), line.format(other, near(value, r)), "", ""))
        asks.append(dict(kind="copy", depth=depth, ask=ask, answer=(value, value)))
    hop(r, pairs, DEPTHS, items, asks)
    return items, asks


def only_hops(r, count):
    items, asks = [], []
    hop(r, names(r, count), [round(.04 + .92 * (k + .5) / count, 3) for k in range(count)], items, asks)
    return items, asks


def hop(r, pairs, depths, items, asks):
    """Functions that return a constant of the other name, that constant somewhere else, and the constant of the function's own name."""
    for depth in depths:
        name, other = pairs.pop()
        first, second = (f"{w}-{r.randrange(1000, 9999)}" for w in r.sample(["amber", "cobalt", "ivory", "walnut", "copper", "saffron"], 2))
        far = (depth + .4) % .95 + .02
        items.append((depth, f"pub fn {name}() -> &'static str {{\n    PROFILE_{other.upper()}\n}}\n", "", ""))
        items.append((far, f'pub const PROFILE_{other.upper()}: &str = "{first}";\n', "", ""))
        items.append(((far + .1) % .95 + .02, f'pub const PROFILE_{name.upper()}: &str = "{second}";\n', "", ""))
        asks.append(dict(kind="hop", depth=depth, ask=f"Which string does `{name}()` return? Answer with the string only, without quotes.", answer=(first, first)))


def context(r, files, tokens, hops=0):
    """Whole files up to the length, and the planted items at the top level between their items."""
    items, asks = only_hops(r, hops) if hops else planted(r)
    want, parts, size = int(tokens * CHARS_PER_TOKEN), [], 0
    while size < want:
        path, text = files.pop()
        piece = f"// file: {path}\n{text}\n"[:want - size + 200]
        parts.append(piece)
        size += len(piece)
    text = "".join(parts)
    # Between two top-level items: an empty line before a line that is not indented.
    places = [m.start() + 1 for m in re.finditer(r"\n\n(?=[^\s})\]])", text)]
    cut, taken = [], set()
    for depth, body, a, b in items:
        at = min((p for p in places if p not in taken), key=lambda p: abs(p - depth * len(text)))
        taken.add(at)
        cut.append((at, body, a, b))
    out = []
    for variant in (0, 1):
        done, last = [], 0
        for at, body, *signs in sorted(cut):
            done += [text[last:at], "\n", body.replace("@", signs[variant])]
            last = at
        out.append("".join(done) + text[last:])
    return out, asks


def sources(tree):
    """[(path, text)] of the code of a commit, or of the files as they are for `.`, in the order of git."""
    def git(*args):
        return subprocess.run(["git", "-c", "safe.directory=*", *args], cwd=ROOT, check=True, capture_output=True).stdout

    ends = (".rs", ".py", ".cu", ".sh")
    if tree == ".":
        listed = git("ls-files", "crates", "tools").decode().split()
        return [(p, (ROOT / p).read_text(encoding="utf-8").replace("\r\n", "\n")) for p in listed if p.endswith(ends)]
    if subprocess.run(["git", "-c", "safe.directory=*", "cat-file", "-e", tree], cwd=ROOT, capture_output=True).returncode:
        raise SystemExit(f"STOPPED: this repository has no commit {tree}. --tree . takes the files as they are")
    listed = git("ls-tree", "-r", "--name-only", "--full-tree", tree, "crates", "tools").decode().split()
    tar = tarfile.open(fileobj=io.BytesIO(git("archive", tree, "crates", "tools")))
    return [(p, tar.extractfile(p).read().decode("utf-8").replace("\r\n", "\n")) for p in listed if p.endswith(ends)]


def main():
    parser = argparse.ArgumentParser(prog="make.py")
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--each", type=int, default=4, help="contexts of each length")
    parser.add_argument("--tokens", default="16000,64000,160000")
    parser.add_argument("--cuts", type=int, default=24)
    parser.add_argument("--hops", type=int, default=0, help="this many hops in a context and nothing else, variant a only")
    parser.add_argument("--tree", default=".", help="the commit whose files are the filler; . for the files as they are, the default")
    args = parser.parse_args()
    source = [(p, t) for p, t in sources(args.tree) if 2_000 < len(t) < 120_000]
    contexts = []
    for tokens in map(int, args.tokens.split(",")):
        for n in range(args.each):
            r = random.Random(f"{args.seed} {tokens} {n}")
            # No file fills more than a fifth of a context.
            files = [(p, t) for p, t in r.sample(source, len(source)) if len(t) < tokens * CHARS_PER_TOKEN / 5]
            texts, asks = context(r, files, tokens, args.hops)
            assert len(texts[0]) - len(texts[1]) in range(-12, 13) and (texts[0] == texts[1]) == bool(args.hops)
            name = f"{tokens // 1000}k-{n + 1}"
            cuts = sorted(r.sample(range(2_000, len(texts[0]) - 10), args.cuts))
            for v, text in zip("a" if args.hops else "ab", texts):
                contexts.append(dict(id=name, tokens=tokens, variant=v, text=text, cuts=cuts if v == "a" else [], questions=[
                    dict(id=f"{name}.{k}", kind=q["kind"], depth=q["depth"], ask=q["ask"], answer=q["answer"]["ab".index(v)]) for k, q in enumerate(asks, 1)]))
    args.out.write_text(json.dumps(dict(contexts=contexts), ensure_ascii=False), encoding="utf-8")
    print(len(contexts), "contexts,", sum(len(c["questions"]) for c in contexts), "questions,", sum(len(c["cuts"]) for c in contexts), "cuts,", args.out.stat().st_size >> 10, "KB")


if __name__ == "__main__":
    main()
