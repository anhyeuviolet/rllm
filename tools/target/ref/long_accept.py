"""One session up to the full context of a server, over HTTP: what it reads, keeps and draws there, and whether others still get answers.

  NINFER_KEY=... python3 long_accept.py --url http://127.0.0.1:18082 --out DIR [--only read end steps wait cut long sizes] [--read-at-most S]

The context is the one that /v1/models names; the server has to be alone on its cards and nobody else may ask it. Every document is
made here: numbered lines, all different between documents, with five codes at fixed depths, two of them past token 262,144 of a
server of 1M. The answers are therefore known. Greedy, without thinking.

  read     a document and the largest picture, 2,000 tokens short of the context, cold: every code and the colour (codes). The same
           once more: it has to come from the store, with the same text (store). Once more without drafts: the same text (same text)
  end      the same document, drawn on to the very last position of the context, with drafts and without: the same text (same text, codes)
  steps    64 tokens drawn one by one after a long text, then the text and the first k of them read as a prompt: the likeliest token and its
           score at the same place, drawn against read. The same at 200,000 tokens is the yard (same text)
  wait     while a cold document of nearly the whole context is read: a session that draws goes on, a short request that comes 5 s later
           is answered, and how long it waited (beside)
  cut      the reader of a cold document leaves in the middle: its pages come back, a short request is answered, and the same document
           goes on from a kept place (beside)
  long     a prompt over the context: 400 (too long)
  sizes    cold documents of 300,000 and 600,000 tokens: seconds, and the speed of drawing (speed)

The rule of `steps`, written before the first run (2026-12-27): RIGHT when drawn and read differ in the likeliest token at no more
places than in the yard, but for places where the two likeliest are 0.25 apart or less on one side, and the largest difference of a
score is at most twice that of the yard, or 0.25.

Lines: OK, MISSED or NOT JUDGED with the name of the check, as in brackets above, and NOTE with what was measured. DIR/long.json has the numbers and no text of an
answer. Exit code: 0 all OK, 1 something MISSED, 3 something NOT JUDGED and nothing missed, 2 the server cannot be asked.
"""
import argparse
import base64
import http.client
import json
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "api"))
import client  # noqa: E402
import pictures  # noqa: E402

CHAT, TEXT = "/v1/chat/completions", "/v1/completions"
PARTS = ("read", "end", "steps", "wait", "cut", "long", "sizes")
DEPTHS = (0.02, 0.24, 0.5, 0.75, 0.98)
SPARE = 2000                            # tokens between the end of the longest prompt and the context
YARD = 200_000
STEPS = 64
TALK = 4000                             # tokens of the session beside a read: more than it draws until the read ends
NEAR = 0.25
STATES = 131_072                        # a long read keeps its state each so many tokens (prefix.rs)


class Tool:
    def __init__(self, a):
        self.url, self.out, self.token, self.most = a.url.rstrip("/"), a.out, client.key(), a.read_at_most
        entry = client.request(self.url, "/v1/models", token=self.token, timeout=30).json()["data"][0]
        self.model, self.context = entry["id"], entry["max_model_len"]
        self.missed = self.unjudged = 0
        self.numbers = {"context": self.context}
        self.per_line = None

    # ---------------------------------------------------------------- lines
    def judge(self, good, criterion, text):
        kind = "NOT JUDGED" if good is None else "OK" if good else "MISSED"
        self.missed += good is False
        self.unjudged += good is None
        client.say(f"{kind} {criterion}: {text}")
        return good

    def note(self, name, **numbers):
        self.numbers[name] = numbers
        client.say(f"NOTE {name}: " + " ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in numbers.items()))

    # ---------------------------------------------------------------- documents
    def ids(self, text):
        reply = client.request(self.url, "/tokenize", {"model": self.model, "prompt": text, "add_special_tokens": False}, token=self.token)
        if reply.status != 200:
            raise ValueError(f"HTTP {reply.status} from /tokenize")
        return reply.json()["tokens"]

    def document(self, seed, tokens):
        """(lines, codes): a document of at most `tokens` tokens and at least 99 % of them, or all but two lines."""
        def lines(count):
            out = [f"{seed}.{i}: kho {i * 7919 % 100003} còn {100 + i * 37 % 900} thùng sơn." for i in range(count)]
            codes = [str(10000 + (seed * 7919 + k * 104729) % 90000) for k in range(len(DEPTHS))]
            for k, depth in enumerate(DEPTHS):
                out[int(depth * count)] += f" Mã số {k + 1} của tài liệu này là {codes[k]}."
            return out, codes
        if self.per_line is None:
            made, _ = lines(min(2000, self.context // 60))
            self.per_line = len(self.ids("\n".join(made))) / len(made)
        # Short of it at first: later lines have longer numbers, and /tokenize takes no more than the context.
        count = int(0.85 * tokens / self.per_line)
        for _ in range(6):
            made, codes = lines(count)
            has = len(self.ids("\n".join(made)))
            if min(0.99 * tokens, tokens - 60) <= has <= tokens:
                return made, codes
            count = int(count * tokens * 0.996 / has)
        raise ValueError(f"no document of {tokens} tokens: {has}")

    # ---------------------------------------------------------------- requests
    def stream(self, path, body, headers=None, leave_after=None, on_token=None):
        """A streamed answer. {status, text, first, seconds, cached, prompt, tokens, finish, comments, stamps, error}. `leave_after`: closes the
        connection after so many seconds without a first token."""
        out = dict(status=None, text="", first=None, seconds=None, cached=0, prompt=None, tokens=None, finish=None, comments=0,
                   stamps=[], error=None)
        began = time.monotonic()
        body = {"model": self.model, "temperature": 0, **body, "stream": True, "stream_options": {"include_usage": True}}
        conn = None
        try:
            conn, reply = client.open_stream(self.url, path, body, token=self.token, extra=headers, timeout=leave_after or 900)
            out["status"] = reply.status
            if reply.status != 200:
                out["error"] = client.snip(reply.read().decode("utf-8", "replace"), 300)
                return out
            if leave_after:
                conn.stream_sock.settimeout(1)
            while True:
                try:
                    line = reply.readline()
                except TimeoutError:
                    line = None
                if leave_after and time.monotonic() - began >= leave_after:
                    out["error"] = "left"
                    return out
                if line is None:
                    # A timeout breaks the reader of http.client: it cannot be read again, only waited beside.
                    time.sleep(max(0.0, leave_after - (time.monotonic() - began)))
                    out["error"] = "left"
                    return out
                if not line:
                    break
                if line.startswith(b":"):
                    out["comments"] += 1
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                if event.get("error"):
                    out["error"] = client.snip(json.dumps(event["error"], ensure_ascii=False), 300)
                    break
                if event.get("usage"):
                    usage = event["usage"]
                    out["prompt"], out["tokens"] = usage["prompt_tokens"], usage["completion_tokens"]
                    out["cached"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
                for choice in event.get("choices", []):
                    piece = choice.get("text") or (choice.get("delta") or {}).get("content") or ""
                    out["finish"] = choice.get("finish_reason") or out["finish"]
                    if piece:
                        now = time.monotonic()
                        if out["first"] is None:
                            out["first"] = now - began
                        out["stamps"].append(now)
                        out["text"] += piece
                        if on_token:
                            on_token()
        except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
            # Without a byte of an answer yet, not even its head, the time to leave shows as this.
            left = leave_after and isinstance(e, TimeoutError)
            out["error"] = "left" if left else f"{type(e).__name__}: {client.snip(str(e), 200)}"
        finally:
            if conn is not None:
                conn.close()
            out["seconds"] = time.monotonic() - began
        return out

    @staticmethod
    def rate(answer):
        """Tokens a second from the first piece to the last."""
        if not answer["tokens"] or len(answer["stamps"]) < 2:
            return None
        return (answer["tokens"] - 1) / (answer["stamps"][-1] - answer["stamps"][0])

    def fine(self, answer, what, criterion):
        if answer["status"] != 200 or answer["error"] or answer["finish"] is None:
            self.judge(False, criterion, f"{what}: HTTP {answer['status']}, {answer['error']}, finish {answer['finish']}")
            return False
        return True

    def pages(self):
        return client.metric(self.url, "vllm:kv_cache_usage_perc")

    # ---------------------------------------------------------------- the parts
    ASK = ("Liệt kê đủ năm mã số có trong tài liệu, theo thứ tự từ mã số 1 đến mã số 5, mỗi dòng một số, không viết gì khác.")

    def long_messages(self, question):
        """The document of `read` and `end`: text, the largest picture in the middle, text, and the question."""
        side = pictures.SIZES["large"][0]
        if not hasattr(self, "main"):
            shows = pictures.tokens_of(side, side)
            self.main = self.document(1, self.context - SPARE - shows - 200)
            self.shown = base64.b64encode(pictures.draw(side, side, "red", "blue")).decode()
        lines, _ = self.main
        half = len(lines) * 3 // 5
        return [{"role": "user", "content": [
            {"type": "text", "text": "\n".join(lines[:half])},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + self.shown}},
            {"type": "text", "text": "\n".join(lines[half:]) + "\n\n" + question}]}]

    def read(self):
        question = self.ASK + " Dòng thứ sáu: nửa trái của ảnh màu gì, trả lời bằng một từ tiếng Anh."
        body = {"messages": self.long_messages(question), "reasoning_effort": "none", "max_tokens": 200}
        first = self.stream(CHAT, body)
        if not self.fine(first, "the cold read", "codes"):
            return
        codes = self.main[1]
        said = re.findall(r"\d{5}", first["text"])
        self.judge(said == codes and "red" in first["text"].lower() and "blue" not in first["text"].lower(), "codes",
                   f"{first['prompt']} tokens of {self.context} read, {sum(c in said for c in codes)} of {len(codes)} codes right and in order: "
                   f"{said == codes}, the colour of the picture {'right' if 'red' in first['text'].lower() else 'wrong'}")
        self.judge(first["cached"] == 0, "speed", f"the read was cold: {first['cached']} tokens from the store")
        self.note("read 1M cold", prompt=first["prompt"], seconds=first["first"], tokens_per_second=first["prompt"] / first["first"],
                  comments=first["comments"])
        again = self.stream(CHAT, body)
        if self.fine(again, "the same once more", "store"):
            self.judge(again["cached"] > 0.99 * first["prompt"] and again["text"] == first["text"], "store",
                       f"from the store {again['cached']} of {again['prompt']} tokens, the same text: {again['text'] == first['text']}")
            self.note("read 1M from the store", seconds=again["first"], cached=again["cached"])
        plain = self.stream(CHAT, body, {"x-rllm-mtp": "off"})
        if self.fine(plain, "without drafts", "same text"):
            self.judge(plain["text"] == first["text"], "same text", f"with drafts and without the same text at {first['prompt']} tokens: "
                       f"{plain['text'] == first['text']}")

    def end(self):
        body = {"messages": self.long_messages("Hãy chép lại các dòng của tài liệu từ dòng đầu tiên, mỗi dòng nguyên văn, cho tới khi hết chỗ."),
                "reasoning_effort": "none", "ignore_eos": True}
        probe = self.stream(CHAT, {**body, "max_tokens": 1})
        if not self.fine(probe, "the length of the prompt", "codes"):
            return
        body["max_tokens"] = self.context - probe["prompt"]
        texts = []
        for name, headers in (("with drafts", None), ("without drafts", {"x-rllm-mtp": "off"})):
            answer = self.stream(CHAT, body, headers)
            if not self.fine(answer, name, "codes"):
                return
            texts.append(answer["text"])
            self.judge(answer["prompt"] + answer["tokens"] == self.context and answer["finish"] == "length", "codes",
                       f"{name}: drawn to position {answer['prompt'] + answer['tokens']} of {self.context}, finish {answer['finish']}")
            self.note(f"draw at 1M {name}", tokens=answer["tokens"], tokens_per_second=self.rate(answer))
        same = next((i for i, (x, y) in enumerate(zip(*texts)) if x != y), min(map(len, texts)))
        self.judge(texts[0] == texts[1], "same text", f"with drafts and without the same text to the last position: {texts[0] == texts[1]}"
                   + ("" if texts[0] == texts[1] else f", they part at character {same} of {len(texts[0])}"))

    def drawn_and_read(self, seed, tokens):
        """[(place, difference of the score, another likeliest, smaller gap of the two likeliest)]"""
        lines, _ = self.document(seed, tokens)
        prompt = self.ids("\n".join(lines) + "\n" + f"{seed}.")
        plain = {"model": self.model, "temperature": 0, "logprobs": 5}

        def ask(ids, most):
            reply = client.request(self.url, TEXT, {**plain, "prompt": ids, "max_tokens": most}, token=self.token, timeout=900)
            if reply.status != 200:
                raise ValueError(f"HTTP {reply.status} for {len(ids)} tokens: {client.snip(reply.text, 200)}")
            choice = reply.json()["choices"][0]
            return choice["text"], choice["logprobs"]
        text, drawn = ask(prompt, STEPS)
        follow = self.ids(text)
        if len(follow) != len(drawn["tokens"]):
            return len(prompt), None
        out = []
        for k in range(1, len(follow), 3):
            _, one = ask(prompt + follow[:k], 1)
            a, b = drawn["top_logprobs"][k], one["top_logprobs"][0]
            top = max(a, key=a.get)
            gaps = [x[0] - x[1] for x in (sorted(v.values(), reverse=True) for v in (a, b))]
            out.append((k, abs(a[top] - b[top]) if top in b else None, top != max(b, key=b.get), min(gaps)))
        return len(prompt), out

    def steps(self):
        found = {}
        for name, seed, tokens in (("yard", 5, min(YARD, self.context // 5)), ("long", 6, self.context - SPARE)):
            length, rows = self.drawn_and_read(seed, tokens)
            if rows is None:
                self.judge(None, "same text", f"drawn against read, {name}: the drawn text is not cut into the same tokens again")
                return
            apart = [d for _, d, *_ in rows if d is not None]
            found[name] = dict(prompt=length, places=len(rows), largest=max(apart), median=sorted(apart)[len(apart) // 2],
                               other=sum(1 for _, d, other, gap in rows if other and gap > NEAR), unseen=len(rows) - len(apart))
            self.note(f"drawn against read, {name}", **found[name])
        yard, far = found["yard"], found["long"]
        self.judge(far["other"] <= yard["other"] and far["unseen"] <= yard["unseen"] and far["largest"] <= max(2 * yard["largest"], NEAR), "same text",
                   f"drawn against read at {far['prompt']} tokens: largest difference {far['largest']:.4f} (yard {yard['largest']:.4f}), "
                   f"another likeliest at {far['other']} of {far['places']} places (yard {yard['other']})")

    def short(self, number):
        answer = self.stream(CHAT, {"messages": [{"role": "user", "content": f"{number} cộng 1 bằng bao nhiêu? Chỉ trả về số."}],
                                    "reasoning_effort": "none", "max_tokens": 16})
        return answer, str(number + 1) in answer["text"]

    def cold(self, seed, tokens, most=100):
        lines, codes = self.document(seed, tokens)
        return {"messages": [{"role": "user", "content": "\n".join(lines) + "\n\n" + self.ASK}], "reasoning_effort": "none", "max_tokens": most}, codes

    def wait(self):
        body, codes = self.cold(2, self.context - self.context // 20)
        kept, going = {}, threading.Event()

        def talk():
            kept["talk"] = self.stream(CHAT, {"messages": [{"role": "user", "content": "Viết một truyện dài về một người thợ sơn."}],
                                              "reasoning_effort": "none", "max_tokens": TALK, "ignore_eos": True}, on_token=going.set)

        def reader():
            kept["sent"] = time.monotonic()
            kept["read"] = self.stream(CHAT, body)
        threads = [threading.Thread(target=talk), threading.Thread(target=reader)]
        threads[0].start()
        if not going.wait(60):
            self.judge(None, "beside", "the session beside the read did not start to draw")
            threads[0].join()
            return
        threads[1].start()
        time.sleep(5)
        asked = time.monotonic()
        short, right = self.short(4711)
        for t in threads:
            t.join()
        talk_, read = kept["talk"], kept["read"]
        if not self.fine(read, "the long read", "beside") or not self.fine(talk_, "the session beside it", "beside"):
            return
        done = kept["sent"] + read["first"]
        while_read = [s for s in talk_["stamps"] if kept["sent"] <= s <= done]
        gaps = sorted(b - a for a, b in zip(while_read, while_read[1:]))
        if read["cached"] or asked > done or talk_["stamps"][-1] < done:
            self.judge(None, "beside", f"the case did not come: cached {read['cached']}, read in {read['first']:.0f} s, the session beside it "
                       f"ended {talk_['stamps'][-1] - done:+.0f} s from the end of the read")
            return
        said = re.findall(r"\d{5}", read["text"])
        self.judge(len(gaps) > 20 and said == codes, "beside",
                   f"while {read['prompt']} tokens were read in {read['first']:.1f} s the other session drew {len(while_read)} pieces; the codes: {said == codes}")
        self.judge(short["status"] == 200 and not short["error"] and right, "beside",
                   f"a short request sent 5 s into the read is answered right: {right}, HTTP {short['status']}")
        if short["first"] is not None:
            self.note("wait of a short request", seconds=short["first"], after_the_read=asked + short["first"] - done)
        if gaps:
            self.note("the session beside the read", pieces=len(while_read), median_gap=gaps[len(gaps) // 2], p95_gap=gaps[int(0.95 * len(gaps))],
                      longest_gap=gaps[-1])

    def cut(self):
        tokens = self.context - self.context // 20
        body, codes = self.cold(3, tokens)
        before = self.pages()
        left = self.stream(CHAT, body, leave_after=self.most / 2)
        if left["error"] != "left":
            self.judge(None, "beside", f"the read ended before the reader left: {left['error']}, first token after {left['first']}")
            return
        began, now = time.monotonic(), None
        while time.monotonic() - began < 30:
            now = self.pages()
            if now is not None and before is not None and now <= before + 1e-6:
                break
            time.sleep(0.5)
        self.judge(None if now is None or before is None else now <= before + 1e-6, "beside",
                   f"after the reader left at {self.most / 2:.0f} s the pages in use went back from the read to {now} (before {before}) in "
                   f"{time.monotonic() - began:.1f} s")
        short, right = self.short(815)
        self.judge(right and not short["error"], "beside", f"a short request after it is answered right: {right}")
        again = self.stream(CHAT, body)
        if self.fine(again, "the same document again", "beside"):
            said = re.findall(r"\d{5}", again["text"])
            self.judge(said == codes and again["cached"] >= STATES, "beside",
                       f"sent again it goes on from {again['cached']} kept tokens, the codes: {said == codes}")
            self.note("read after a cut", cached=again["cached"], seconds=again["first"])

    def long(self):
        reply = client.request(self.url, TEXT, {"model": self.model, "prompt": [198] * (self.context + 1), "max_tokens": 1}, token=self.token)
        said = client.snip(reply.text, 300)
        self.judge(reply.status == 400 and str(self.context) in said, "too long", f"{self.context + 1} tokens: HTTP {reply.status} {said}")

    def sizes(self):
        for seed, tokens in ((7, 300_000), (8, 600_000)):
            if tokens > self.context - SPARE:
                continue
            body, codes = self.cold(seed, tokens)
            answer = self.stream(CHAT, body)
            if not self.fine(answer, f"{tokens} tokens", "speed"):
                continue
            said = re.findall(r"\d{5}", answer["text"])
            self.judge(said == codes and answer["cached"] == 0, "speed", f"{answer['prompt']} tokens, cold: the codes {said == codes}")
            talk = self.stream(CHAT, {**body, "ignore_eos": True, "max_tokens": 500})
            self.note(f"{tokens} tokens", read_seconds=answer["first"], tokens_per_second=answer["prompt"] / answer["first"],
                      from_the_store=talk["first"], draw=self.rate(talk))


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", choices=PARTS, default=list(PARTS))
    ap.add_argument("--read-at-most", type=float, default=60, help="`cut` leaves after half of these seconds; a cold read has to take longer")
    a = ap.parse_args(argv)
    try:
        tool = Tool(a)
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError) as e:
        client.say(f"cannot ask {a.url}: {type(e).__name__}", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    for name in PARTS:
        if name not in a.only:
            continue
        client.say(f"--- {name}")
        began = time.monotonic()
        try:
            getattr(tool, name)()
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError) as e:
            tool.judge(None, name, f"{type(e).__name__}: {client.snip(str(e), 300)}")
        client.say(f"--- {name} took {time.monotonic() - began:.0f} s")
    (a.out / "long.json").write_text(json.dumps(tool.numbers, indent=1), encoding="utf-8")
    client.say(f"LONG ACCEPT missed={tool.missed} not_judged={tool.unjudged}")
    return 1 if tool.missed else 3 if tool.unjudged else 0


if __name__ == "__main__":
    raise SystemExit(client.guarded(main))
