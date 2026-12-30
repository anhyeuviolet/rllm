"""Made-up servers for long_ask.py, to see that it catches what it has to. Standard library only.

    python long_fake.py TOKENIZER_DIR KIND [--port N] [--after N]

They answer from the prompt that they get, by looking for the function or the constant that the question names; nothing of the set or its
answers is known to them. When it is not in the text they see, they take one with a like name, as a model does. KIND:

    right     sees the whole prompt
    far       a fault that rllm had on 2026-12-26: the prompt is read right, so the first token of what it writes is right,
              and every later step sees nothing of the code behind token 262,144. The question itself it still sees, which is kinder than
              the fault is. With thinking the first token is one of the thoughts, and the whole answer comes from later steps
    cuts      right, but one answer in five runs into max_tokens
    dies      right, until --after requests; from then on nothing answers
    forgets   right, but keeps no prefix
    broken    answers 0 to everything
    empty     answers nothing, with status 200
    thinks    right, but its thoughts stand in the answer, as with a wrong --reasoning-parser
    explains  right, and says behind it where it was found, as both servers did on 2026-12-27
    mutters   right, but its thoughts stand before the answer without a tag, in short lines
    first     right, but of a thing that was edited it gives back the first edit
    before    the same with the last edit but one
    cuts16    right, but the answer about a thing that was edited 16 times or more runs into max_tokens
    cuts32    the same with 32 times

`lose`, for tests, says for a request (its number, its body) whether it gets a 500.

A prefix is kept as rllm keeps it: at the last multiple of 2,048 tokens before the end of a prompt.
"""
import argparse
import hashlib
import http.server
import json
import re
import sys
import threading

import long_make
from qwen_tokens import HEAD, TAIL, Tokenizer

FAR = 262_144


def value_of(text, name):
    m = re.search(rf'^(?:pub const )?{name}(?:: [^=]+)? = "?([^";\n]+)"?;?$', text, re.M)
    return m and m[1]


def line_of(text, name):
    """(names of the arguments, their defaults, the line that says what comes back) of a function."""
    m = re.search(rf"^pub fn {name}\((.*?)\)[^\n]*\{{\n    ([^\n]+)\n\}}", text, re.M)
    if m:
        line = re.sub(r"^if (.+) \{ (.+) \} else \{ (.+) \}$", r"\2 if \1 else \3", m[2]).replace("&&", "and").replace("||", "or").replace("true", "True").replace("false", "False")
        line = re.sub(r"(\w+)\.unwrap_or\((\w+)\)", r"(\2 if \1 is None else \1)", re.sub(r"(\w+)\.(max|min)\((\w+)\)", r"\2(\1, \3)", line))
        return [a.split(":")[0].strip() for a in m[1].split(",") if a], line
    m = re.search(rf"^def {name}\((.*?)\):\n    return ([^\n]+)$", text, re.M)
    return m and ([a.strip() for a in m[1].split(",") if a], m[2])


def alike(text, name, what):
    """Another planted name that begins the same."""
    begin = "_".join(name.split("_")[:2])
    return next((m for m in re.findall(what.format(begin), text) if m != name), None)


def edits_of(text, name):
    """Every value that the text gives to a constant or a function, in its order."""
    name, called, _ = name.partition("()")
    what = rf'^(?:pub fn|def) {name}\(\)[^\n]*\n    (?:return )?(\d+)$' if called else rf'^(?:pub const )?{name}(?:: [^=\n]+)? = "?([^";\n]+)"?;?$'
    return re.findall(what, text, re.M)


def solve(text, question, edit=-1):
    """The answer to a question, from `text` alone; `edit` is the one of many that is taken."""
    name = question.split("`")[1]
    if "after the last edit" in question:
        got = edits_of(text, name)
        return got[edit] if got and -len(got) <= edit else "not there"
    if question.startswith("What is the value"):
        return value_of(text, name) or value_of(text, alike(text, name, r"(?m)^(?:pub const )?({}_[A-Z]+_[A-Z]+)\b") or "?") or "not there"
    called = re.match(r"(\w+)\((.*)\)", name)
    got = line_of(text, called[1])
    if not got:
        other = next((m for m in re.findall(rf"^(?:pub fn|def) ({'_'.join(called[1].split('_')[:2])}_\w+)\(", text, re.M)), None)
        got = other and line_of(text, other)
    if not got:
        return "not there"
    if got[1].startswith("PROFILE_"):
        return value_of(text, got[1]) or value_of(text, "PROFILE_" + called[1].upper()) or "not there"
    args = [a.strip() for a in called[2].replace("true", "True").replace("false", "False").split(",") if a.strip()]
    head = ", ".join(got[0])
    # The line is one of long_make.py's own shapes and nothing else of the text gets here.
    if not re.fullmatch(r"[\w ()<>=!+\-,]+", got[1] + head):
        return "not there"
    try:
        return str(eval(f"(lambda {head}: {got[1]})({', '.join(args)})", {"__builtins__": {}, "max": max, "min": min}))  # noqa: S307
    except TypeError:
        return "not there"


class Fake:
    def __init__(self, tokenizer, kind, after=0, lose=None):
        self.tokenizer, self.kind, self.after, self.lose = tokenizer, kind, after, lose or (lambda n, body: False)
        self.seen, self.sizes, self.kept, self.lock, self.read = 0, {}, [], threading.Lock(), 0

    def size(self, text):
        """(tokens of the text, the text that ends at token FAR of the prompt): kept, for a long text takes seconds."""
        name = hashlib.sha256(text.encode()).digest()
        if name not in self.sizes:
            lead = self.tokenizer.around(HEAD)
            self.sizes[name] = self.tokenizer.count(text), text[:self.tokenizer.spot(text, FAR - lead)]
        return self.sizes[name]

    def answer(self, body):
        content, thinking = body["messages"][0]["content"], body["reasoning_effort"] != "none"
        # The question is behind the last empty line; without the code there is nothing else.
        text, _, question = content.rpartition("\n\n")
        tokens, near = self.size(text) if text else (0, "")
        prompt = self.tokenizer.around(HEAD, "high" if thinking else "off") + self.tokenizer.around(TAIL) + (not thinking)
        prompt += tokens + self.tokenizer.behind(text, "\n\n" + question) if text else self.tokenizer.count(question)
        block = (prompt - 1) // 2048 * 2048
        # A cut in the text that lies behind the block for sure: tokens are counted from the start, and the text is the same up to there.
        cached = 0
        if self.kind != "forgets":
            cached = max((b for b, n, h, t in self.kept if t == thinking and b < prompt and hashlib.sha256(content[:n].encode()).digest() == h), default=0)
            if block and not any(b == block and t == thinking and hashlib.sha256(content[:n].encode()).digest() == h for b, n, h, t in self.kept):
                n = self.tokenizer.spot(content, block - self.tokenizer.around(HEAD))
                self.kept = [*self.kept[-7:], (block, n, hashlib.sha256(content[:n].encode()).digest(), thinking)]
        self.read += prompt - cached
        reply, finish = "ready", "stop"
        if "`" in question:
            reply = solve(text, question, dict(first=0, before=-2).get(self.kind, -1))
            if self.kind == "far":
                later = solve(near, question)
                first, rest = self.tokenizer.encode(reply)[:1], self.tokenizer.encode(later)
                reply = later if thinking else self.words(first + rest[1:])
            reply = dict(broken="0", empty="", thinks=f"The function returns it.</think>\n\n{reply}",
                         explains=f"**{reply}**\n\n" + "It is defined in a file, and not as 12345. " * 8, mutters=f"Let me find it.\n\nThe code says so.\n\n{reply}").get(self.kind, reply)
            if self.kind == "cuts" and self.seen % 5 == 0 and text:
                reply, finish = "", "length"
            if self.kind in ("cuts16", "cuts32") and len(edits_of(text, question.split("`")[1])) >= int(self.kind[4:]):
                reply, finish = "", "length"
        return dict(choices=[dict(message=dict(content=reply), finish_reason=finish)], usage=dict(prompt_tokens=prompt, completion_tokens=4, prompt_tokens_details=dict(cached_tokens=cached)))

    def words(self, ids):
        if not hasattr(self, "back"):
            self.back = {v: k for k, v in self.tokenizer.ranks.items()}
        return b"".join(self.back[i] for i in ids).decode(errors="replace")


def serve(fake, port=0):
    """The server, running in a thread of its own."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.say(200 if self.path == "/health" else 404, {})

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            with fake.lock:
                fake.seen += 1
                if fake.kind == "dies" and fake.seen > fake.after:
                    # No answer to this one, and nobody listens for the next.
                    self.close_connection = True
                    self.server.shutdown()
                    self.server.server_close()
                    return
                body = json.loads(data)
                code, got = (404, {}) if self.path != "/v1/chat/completions" else (500, {}) if fake.lose(fake.seen, body) else (200, fake.answer(body))
            self.say(code, got)

        def say(self, code, got):
            reply = json.dumps(got).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    parser = argparse.ArgumentParser(prog="long_fake.py")
    parser.add_argument("tokenizer")
    parser.add_argument("kind", choices=("right", "far", "cuts", "dies", "forgets", "broken", "empty", "thinks", "explains", "mutters", "first", "before", "cuts16", "cuts32"))
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--after", type=int, default=0)
    args = parser.parse_args()
    server = serve(Fake(Tokenizer(args.tokenizer), args.kind, args.after), args.port)
    print(f"{args.kind} on http://127.0.0.1:{server.server_port}", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    assert long_make.FAR == FAR
    sys.exit(main())
