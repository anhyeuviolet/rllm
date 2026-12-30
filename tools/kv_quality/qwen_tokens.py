"""The tokens of the model, counted without a server and without a package: crates/rllm-text/src/tokenizer.rs in plain Python, for
the tools that place things at known tokens (long_make.py). Standard library only.

    python qwen_tokens.py DIR FILE ...          tokens of each file
    python qwen_tokens.py DIR --against CASES.json ANSWERS.json ...
                                                every prompt of make.py against the count that a server gave for it (ask.py)

DIR has tiktoken.model of the checkpoint. A text is cut into pieces by the pattern of the tokenizer, and every piece is merged on
its own, so a cut between two pieces changes no token: `HEAD`, a text that ends with a newline, and what follows it can be counted
apart when what follows does not begin with white space.
"""
import base64
import json
import re
import sys
import unicodedata
from pathlib import Path

# What the chat template puts around one message of a user (crates/rllm-text/src/chat.rs, `render`), in control tokens and text.
HEAD = ("<|im_start|>", "system\nReasoning effort is set to {}.", "<|im_end|>", "\n", "<|im_start|>", "user\n")
TAIL = ("<|im_end|>", "\n", "<|im_start|>", "assistant\n", "<think>")
# White_Space of Unicode, which is \s of the pattern; \s of Python has four control characters more.
SPACE = "\\t\\n\\x0b\\x0c\\r \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000"


def letters():
    """The characters of the general categories L, M and N, as the inside of three character classes."""
    out = {"L": [], "M": [], "N": []}
    begin = last = None
    for code in range(sys.maxunicode + 2):
        kind = unicodedata.category(chr(code))[0] if code <= sys.maxunicode else ""
        if kind != last:
            if last in out:
                out[last].append(f"\\U{begin:08x}-\\U{code - 1:08x}")
            begin, last = code, kind
    return ("".join(out[k]) for k in "LMN")


def pattern():
    L, M, N = letters()
    return re.compile("|".join((
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)", f"[^\\r\\n{L}{N}]?[{L}{M}]+", f"[{N}]", f" ?[^{SPACE}{L}{M}{N}]+[\\r\\n]*", f"[{SPACE}]*[\\r\\n]+",
        f"[{SPACE}]+(?![^{SPACE}])", f"[{SPACE}]+")))


class Tokenizer:
    def __init__(self, folder):
        self.path = Path(folder, "tiktoken.model")
        lines = self.path.read_bytes().split(b"\n")
        self.ranks = {base64.b64decode(a): int(b) for a, b in (line.split() for line in lines if line.strip())}
        self.pattern, self.kept = pattern(), {}

    def merge(self, piece):
        """The tokens of one piece: the pair with the lowest rank becomes one, the first of equals, until none is left."""
        whole = self.ranks.get(piece)
        if whole is not None:
            return (whole,)
        parts = [piece[i:i + 1] for i in range(len(piece))]
        ranks = [self.ranks.get(a + b) for a, b in zip(parts, parts[1:])]
        while True:
            best = min((r for r in ranks if r is not None), default=None)
            if best is None:
                return tuple(self.ranks[p] for p in parts)
            i = ranks.index(best)
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
            del ranks[i]
            if i < len(ranks):
                ranks[i] = self.ranks.get(parts[i] + parts[i + 1])
            if i:
                ranks[i - 1] = self.ranks.get(parts[i - 1] + parts[i])

    def of(self, piece):
        got = self.kept.get(piece)
        if got is None:
            got = self.kept[piece] = self.merge(piece.encode("utf-8"))
        return got

    def encode(self, text):
        """Tokens of plain text; what looks like a control token stays text, as in a message."""
        return [t for m in self.pattern.finditer(text) for t in self.of(m.group())]

    def count(self, text):
        return sum(len(self.of(m.group())) for m in self.pattern.finditer(text))

    def behind(self, text, more):
        """How many tokens `more` adds behind `text`. An empty line at the seam goes into the last piece of the text, so the two are not
        counted apart but from the last line that begins with something else than white space."""
        at = len(text.rstrip())
        at = text.rfind("\n", 0, at) + 1
        while at and text[at] in " \t":
            at = text.rfind("\n", 0, at - 1) + 1
        return self.count(text[at:] + more) - self.count(text[at:])

    def spot(self, text, token):
        """The first character of `text` that is behind its first `token` tokens; a piece is not cut."""
        for m in self.pattern.finditer(text):
            if token <= 0:
                return m.start()
            token -= len(self.of(m.group()))
        return len(text)

    def around(self, parts, effort="high"):
        """Tokens of HEAD or TAIL: one for a control token."""
        return sum(1 if p.startswith("<|") or p == "<think>" else self.count(p.format(effort)) for p in parts)

    def prompt(self, content, effort="high"):
        """Tokens of the whole prompt of one user message, up to where the model begins to write."""
        return self.around(HEAD, effort) + self.count(content) + self.around(TAIL) + (effort == "off")


def against(tokenizer, cases, answers):
    """How many prompts a server counted otherwise."""
    import ask
    contexts = {(q["id"], c["variant"]): (c["text"], q["ask"]) for c in cases["contexts"] for q in c["questions"]}
    # The text of a context is counted once: its end is a cut between two pieces, for what follows is an empty line and a letter.
    kept, seen, wrong = {}, 0, []
    for r in answers["rows"]:
        if r["way"] == "cut" or r["status"] != 200:
            continue
        text, question = contexts[r["id"], r["variant"]]
        content, effort = ask.body("", text, question, r["way"], True)["messages"][0]["content"], "high" if r["way"] in ("think", "service") else "off"
        if (content, effort) not in kept:
            kept[content, effort] = tokenizer.prompt(content, effort)
        seen += 1
        if kept[content, effort] != r["prompt"]:
            wrong.append((r["id"], r["variant"], r["way"], kept[content, effort], r["prompt"]))
    return seen, wrong


def main():
    tokenizer = Tokenizer(sys.argv[1])
    if sys.argv[2] != "--against":
        for name in sys.argv[2:]:
            print(tokenizer.count(Path(name).read_text(encoding="utf-8")), name)
        return 0
    cases, bad = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")), 0
    for name in sys.argv[4:]:
        seen, wrong = against(tokenizer, cases, json.loads(Path(name).read_text(encoding="utf-8")))
        bad += len(wrong)
        print(f"{name}: {seen} prompts, {len(wrong)} counted otherwise by the server {wrong[:3]}")
    print("COUNTS " + ("DIFFER" if bad else "OK"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
