"""The eyes of the stand-in servers, for the tests of the soak with pictures: no model. It decodes the PNG of a request and says the
colour of the half that was asked for, from the pixels. It keeps blocks of prompts as the store of the server does, with the
picture in their key. `how` makes it wrong in one way:

    right     as the server should be
    stale     its store forgets the picture in the key: the same words and size give the answer of the picture before
    same      always "Red."
    sides     the other half
    fails     HTTP 500 for every tenth picture
"""
import base64
import hashlib
import json
import struct
import threading
import zlib

BLOCK = 2048
WORDS = 26                      # tokens of a prompt that are not the picture


def halves(data):
    """(width, height, the colour of the left half, that of the right) of a PNG of 8 bit RGB, read from its pixels."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("no PNG")
    at, packed, head = 8, b"", None
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + size]
        if struct.unpack(">I", data[at + 8 + size:at + 12 + size])[0] != zlib.crc32(kind + body) & 0xFFFFFFFF:
            raise ValueError("a wrong CRC")
        if kind == b"IHDR":
            head = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            packed += body
        at += 12 + size
    width, height, depth, colour = head[:4]
    raw, stride = zlib.decompress(packed), 1 + 3 * width
    if (depth, colour) != (8, 2) or len(raw) != height * stride:
        raise ValueError("not 8 bit RGB, or cut")
    row = raw[(height // 2) * stride + 1:(height // 2 + 1) * stride]
    names = {(255, 0, 0): "red", (0, 0, 255): "blue"}
    return width, height, names[tuple(row[3 * (width // 4):][:3])], names[tuple(row[3 * (3 * width // 4):][:3])]


class Eyes:
    def __init__(self, how="right"):
        self.how, self.lock, self.kept, self.vectors, self.first = how, threading.Lock(), set(), set(), {}
        self.counts = dict(requests=0, encoded=0, hits=0, failures=0)

    def reply(self, path, body):
        """(HTTP status, the JSON of the answer) of a request of /v1/chat/completions or /v1/messages with a picture."""
        part, words = body["messages"][0]["content"]
        chat = path == "/v1/chat/completions"
        coded = part["image_url"]["url"].split("base64,", 1)[1] if chat else part["source"]["data"]
        data = base64.b64decode(coded)
        width, height, left, right = halves(data)
        tokens, picture = width // 32 * (height // 32), hashlib.sha256(data).hexdigest()
        with self.lock:
            self.counts["requests"] += 1
            self.counts["hits" if picture in self.vectors else "encoded"] += 1
            self.vectors.add(picture)
            if self.how == "fails" and self.counts["requests"] % 10 == 0:
                self.counts["failures"] += 1
                return 500, {"error": {"message": "the image encoder failed"}}
            blocks = (tokens + 4) // BLOCK
            key = (width, height) if self.how == "stale" else picture
            cached = blocks * BLOCK if blocks and key in self.kept else 0
            self.kept.add(key)
            if self.how == "stale" and blocks:
                left, right = self.first.setdefault(key, (left, right))
        side = "left" if "left half" in words["text"] else "right"
        if self.how == "sides":
            side = "right" if side == "left" else "left"
        said = "Red." if self.how == "same" else {"left": left, "right": right}[side].capitalize()
        prompt = tokens + WORDS
        if chat:
            return 200, dict(choices=[dict(index=0, message=dict(role="assistant", content=said), finish_reason="stop")],
                             usage=dict(prompt_tokens=prompt, completion_tokens=2, prompt_tokens_details=dict(
                                 cached_tokens=cached, multimodal_tokens={"image": tokens})))
        return 200, dict(type="message", content=[dict(type="text", text=said)], stop_reason="end_turn",
                         usage=dict(input_tokens=prompt - cached, cache_read_input_tokens=cached, output_tokens=2))

    def metrics(self, labels='engine="0",model_name="m"'):
        """The lines of /metrics of a server that reads images."""
        with self.lock:
            c = dict(self.counts)
        lines = [f"rllm:{name}{{{labels}}} {v}" for name, v in (
            ("image_requests_total", c["requests"]), ("images_encoded_total", c["encoded"]),
            ("image_cache_hits_total", c["hits"]), ("image_encoder_up", 1), ("image_encoder_loads_total", 1))]
        return lines + [f'rllm:image_failures_total{{{labels},kind="{k}"}} {c["failures"] if k == "encoder" else 0}'
                        for k in ("file", "busy", "down", "encoder", "timeout", "stopped")]


if __name__ == "__main__":
    print(json.dumps(Eyes().counts))
