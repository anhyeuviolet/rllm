"""The pictures of the soak: how they are drawn, asked about and judged. Standard library
only, so that soak.py can use it on the target and in the reference image.

A picture is a PNG with a left half of one colour and a right half of another, red and blue: the server answered the two questions
right for 256 x 256 before the soak used them. No picture shows a person or a thing.
`serial` flips the lowest bits of the first 8 pixels, so that every serial is another picture for the server (its cache of
vectors and its store of prefixes go by the pixels) and looks the same.

One turn asks about two pictures of one size, three requests in a row, the picture before the words:

    new     picture A, the colour of one side
    again   picture A once more, the colour of the other side: the store of prefixes gives back the blocks of A
    other   picture B, the words and the size of `new`, the colours swapped: the answer has to follow the new picture while
            the store holds A

An answer about the wrong picture of a turn, or about the wrong side, is always the wrong colour. A block of the store is
2,048 tokens and the picture starts in the first one: so `new` and `other` may find no cached token at all, and a picture
of 64 tokens never makes a block (it tests the encoder and the interfaces, not the store).
"""
import base64
import http.client
import json
import re
import struct
import time
import urllib.parse
import zlib

import speed

CHAT, MESSAGES = "/v1/chat/completions", "/v1/messages"
APIS = ("chat", "messages")
SIDES = ("left", "right")
ASKS = ("new", "again", "other")
BLOCK = 2048
# Sides are multiples of 32, so that nothing is resized: 64, 3,072 and 16,384 tokens, the last the most that one picture takes.
SIZES = {"small": (256, 256), "middle": (2048, 1536), "large": (4096, 4096)}
# A dry run has a smaller large one: still more than two blocks of the store.
DRY_SIZES = dict(SIZES, large=(2048, 2560))
COLOURS = {"red": (255, 0, 0), "blue": (0, 0, 255)}
QUESTIONS = {side: f"What colour is the {side} half of this image? Answer with one English word." for side in SIDES}
MOST_TOKENS = 24
# Tokens of a prompt that are not the picture: the marks of the chat and the question, about 30.
WORDS_MOST = 200
# Every kind of question. They are all asked once before the load (Load.picture_prelude in soak.py).
KINDS = tuple((size, api, side) for size in SIZES for api in APIS for side in SIDES)
# The sizes of the turns of the load, in this order: the large one is a fifth of them.
TURNS = ("small", "middle", "small", "middle", "large")


def turn_kind(k):
    """(size, api, side) of turn k of the load, from 0: every kind within the first 20 turns."""
    at, cycle = k % len(TURNS), k // len(TURNS)
    return TURNS[at], APIS[(at // 2 + cycle) % 2], SIDES[cycle // 2 % 2]


def tokens_of(width, height):
    """A token for 32 x 32 pixels."""
    if width % 32 or height % 32:
        raise ValueError(f"{width} x {height}: the sides have to be multiples of 32")
    return width // 32 * (height // 32)


def _chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def draw(width, height, left, right, serial=0):
    """The PNG (8 bit RGB), its rows packed 64 at a time and never all in memory."""
    half = width // 2
    row = b"\0" + bytes(COLOURS[left]) * half + bytes(COLOURS[right]) * (width - half)
    first = bytearray(row)
    for i in range(24):
        if serial >> i & 1:
            first[1 + i] ^= 1
    pack = zlib.compressobj(1)
    out, rest, piece = [pack.compress(bytes(first))], height - 1, row * 64
    while rest:
        n = min(rest, 64)
        out.append(pack.compress(piece if n == 64 else row * n))
        rest -= n
    out.append(pack.flush())
    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", head) + _chunk(b"IDAT", b"".join(out)) + _chunk(b"IEND", b"")


def body_of(api, data, side, model=None):
    """(path, body) of one question: the picture, then the words. No thinking, temperature 0. Without `model` the
    name is that of speed.model_name()."""
    coded, words = base64.b64encode(data).decode(), {"type": "text", "text": QUESTIONS[side]}
    body = dict(model=model or speed.model_name(), max_tokens=MOST_TOKENS, temperature=0)
    if api == "chat":
        part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + coded}}
        return CHAT, dict(body, reasoning_effort="none", messages=[{"role": "user", "content": [part, words]}])
    part = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": coded}}
    return MESSAGES, dict(body, chat_template_kwargs={"enable_thinking": False},
                          messages=[{"role": "user", "content": [part, words]}])


def read_reply(api, reply):
    """What a 200 said: text, the tokens of the prompt, how many of them were cached, those of the picture (None where the
    interface does not say), the tokens of the answer, and how it ended."""
    usage = reply.get("usage") or {}
    if api == "chat":
        choice = reply["choices"][0]
        details = usage.get("prompt_tokens_details") or {}
        return dict(text=choice["message"].get("content") or "", reported=usage.get("prompt_tokens"),
                    cached=details.get("cached_tokens") or 0, seen=(details.get("multimodal_tokens") or {}).get("image"),
                    tokens=usage.get("completion_tokens"), finish=choice.get("finish_reason"))
    cached = usage.get("cache_read_input_tokens") or 0
    parts = [usage.get("input_tokens"), cached, usage.get("cache_creation_input_tokens") or 0]
    return dict(text="".join(b.get("text", "") for b in reply["content"] if b.get("type") == "text"),
                reported=None if parts[0] is None else sum(parts), cached=cached, seen=None,
                tokens=usage.get("output_tokens"), finish=reply.get("stop_reason"))


def ask(url, api, data, side, headers, timeout=900):
    """One question, not streamed. A dict: t, t_end, status, error (None when a whole answer came), done, and what
    read_reply gives."""
    out = dict(t=time.time(), status=None, error=None, done=False, text="", reported=None, cached=None, seen=None,
               tokens=None, finish=None)
    path, body = body_of(api, data, side)
    u = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json", "anthropic-version": "2023-06-01",
                                                     **headers})
        response = conn.getresponse()
        out["status"] = response.status
        text = response.read()
        if response.status != 200:
            out["error"] = text[:2000].decode(errors="replace")
        else:
            out.update(read_reply(api, json.loads(text)), done=True)
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        conn.close()
    out["t_end"] = time.time()
    return out


# The one shape of an answer that names both colours and is still taken: the whole of it is "RED, not BLUE", with nothing but these
# words before. "Not red or blue", "not only red but blue" or "red and blue" are not of this shape, and stay wrong: to take a wrong
# answer is worse than to refuse a right one.
DENIES = r"[\W_]*(?:(?:it|that|this|the (?:left|right) half(?: of (?:this|the) image)?)(?: is|'s) )?[*_]*{want}[*_]*,? (?:and )?not [*_]*{other}[\W_]*"


def right(answer, want):
    """Whether the answer names the colour, and not the other one, or says that it is not the other one."""
    low = (answer or "").lower()
    others = [c for c in COLOURS if c != want and re.search(rf"\b{c}\b", low)]
    if not others:
        return bool(re.search(rf"\b{want}\b", low))
    return len(others) == 1 and bool(re.fullmatch(DENIES.format(want=want, other=others[0]), low))


def fault(row):
    """What is wrong with one row of the pictures (requests.jsonl), or None. Judged from what the server answered and what was
    asked, never from a verdict in the row."""
    if row["status"] != 200 or row["error"] or not row.get("done"):
        return f"HTTP {row['status']}, {(row['error'] or 'no whole answer')[:160]}"
    if not right(row["text"], row["want"]):
        return f"the {row['side']} half is {row['want']}, the answer is {row['text'][:60]!r}"
    if row["finish"] not in ("stop", "length", "end_turn", "max_tokens"):
        return f"the answer ended with {row['finish']!r}"
    n = row["picture_tokens"]
    if not isinstance(row["reported"], int) or not n < row["reported"] <= n + WORDS_MOST:
        return f"a prompt of {row['reported']} tokens, for a picture of {n} and a question"
    if row["seen"] is not None and row["seen"] != n:
        return f"the server says {row['seen']} tokens of pictures, the picture has {n}"
    if row["ask"] != "again" and row["cached"]:
        return f"{row['cached']} cached tokens under a picture that the server never saw"
    return None
