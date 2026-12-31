"""A stand-in for rllm-server and for vLLM, for the tests of long_soak.py and versus.py: no model, no
card. It answers /health, /metrics, /v1/completions (token IDs, streamed), /v1/chat/completions and
/v1/messages with made-up words at given speeds, keeps prefixes by blocks, and draws several tokens in
one event as an engine with drafting does.

python stub_server.py --port N [--engine rllm|vllm] [--read TOK_S] [--draw TOK_S] [--accept X]
                      [--control FILE]

--accept is the mean number of accepted tokens a round (0: no drafting, no such counters).
--control names a JSON file that is read again at every request: `slow` (a factor on the speeds),
`wrong` (one word of every answer at temperature 0 is another one), `fail` (HTTP 500), `die` (the
process ends, exit code 9). Whether an answer is right is seen by the text, as with a real server.
"""
import argparse
import http.server
import json
import os
import random
import signal
import sys
import threading
import time
from pathlib import Path

WORDS = "một hai ba bốn năm sáu bảy tám chín mười kho sơn thùng dòng mã hàm".split()
LABELS = 'engine="0",model_name="qwen4-35b-a3b"'
STATES = ("live", "off", "absent", "busy", "too_small", "failed", "dead", "hung", "reviving")
WHY = ("short", "restored_short", "refused", "dead", "off", "cancelled", "reviving", "between")


class Engine:
    def __init__(self, a):
        self.a, self.lock = a, threading.Lock()
        self.c = dict.fromkeys(("prompts", "tokens", "seeded", "off", "off_tokens", "short", "short_tokens", "finished",
                                "failed", "cancelled", "running", "generated", "hits", "asked", "rounds", "drafted",
                                "accepted"), 0)
        self.kept = set()
        self.slots = threading.Semaphore(4)

    def control(self):
        try:
            return json.loads(Path(self.a.control).read_text()) if self.a.control else {}
        except (OSError, ValueError):
            return {}

    def add(self, **values):
        with self.lock:
            for k, v in values.items():
                self.c[k] += v

    def keep(self, prompt, block):
        """Tokens of the prompt that were read before, in whole blocks."""
        marks = [hash(tuple(prompt[:n])) for n in range(block, len(prompt), block)]
        with self.lock:
            cached = 0
            for i, mark in enumerate(marks, 1):
                if mark not in self.kept:
                    break
                cached = i * block
            self.kept.update(marks)
        return cached

    def metrics(self):
        with self.lock:
            c = dict(self.c)
        out = [f"vllm:num_requests_running{{{LABELS}}} {c['running']}", f"vllm:num_requests_waiting{{{LABELS}}} 0"]
        if self.a.accept:
            for name, key in (("drafts", "rounds"), ("draft_tokens", "drafted"), ("accepted_tokens", "accepted")):
                out.append(f"vllm:spec_decode_num_{name}_total{{{LABELS}}} {c[key]}")
            out.append(f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{{LABELS},position="0"}} {c["accepted"]}')
        if self.a.engine == "vllm":
            return "\n".join(out + [f"vllm:generation_tokens_total{{{LABELS}}} {c['generated']}"]) + "\n"
        out += [f'rllm:front_state{{{LABELS},state="{s}"}} {int(s == "live")}' for s in STATES]
        for name, v in (("prompts", c["prompts"]), ("tokens", c["tokens"]), ("seeded_tokens", c["seeded"]),
                        ("fell_back", 0), ("deaths", 0), ("hangs", 0)):
            out.append(f"rllm:front_{name}_total{{{LABELS}}} {v}")
        for why in WHY:
            out.append(f'rllm:front_passed_by_total{{{LABELS},why="{why}"}} {c.get(why, 0) if why in ("off", "short") else 0}')
        for name in ("finished", "failed", "cancelled"):
            out.append(f"rllm:requests_{name}_total{{{LABELS}}} {c[name]}")
        out += [f"rllm:prefix_cache_bytes{{{LABELS}}} {len(self.kept) * 1000}",
                f"rllm:prefix_cache_cap_bytes{{{LABELS}}} {16 * 2 ** 30}", f"rllm:prefix_cache_failed{{{LABELS}}} 0",
                f"rllm:prefix_cache_prompts_total{{{LABELS}}} {c['asked']}", f"rllm:prefix_cache_hits_total{{{LABELS}}} {c['hits']}"]
        return "\n".join(out) + "\n"


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def send(self, code, body, kind="application/json"):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        e = self.server.engine
        if e.control().get("die"):
            os._exit(9)
        self.send(200, e.metrics() if self.path == "/metrics" else '{"front":"live"}')

    def event(self, data, name=None):
        text = (f"event: {name}\n" if name else "") + f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n"
        self.wfile.write(text.encode())
        self.wfile.flush()

    def do_POST(self):
        e = self.server.engine
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        control = e.control()
        if control.get("die"):
            os._exit(9)
        if control.get("fail"):
            e.add(failed=1)
            return self.send(500, '{"error":{"message":"told to fail"}}')
        if body.get("return_token_ids") and e.a.engine == "rllm":
            return self.send(400, '{"error":{"message":"`return_token_ids` is not supported with this value"}}')
        e.add(running=1)
        try:
            with e.slots:
                self.answer(e, body, control)
            e.add(finished=1)
        except (BrokenPipeError, ConnectionError):
            e.add(cancelled=1)
            self.close_connection = True
        finally:
            e.add(running=-1)

    def answer(self, e, body, control):
        kind = self.path.split("?")[0]
        slow = control.get("slow", 1)
        if kind == "/v1/completions":
            prompt = body["prompt"]
        else:
            text = json.dumps([body.get("system"), body["messages"]], ensure_ascii=False).replace(', "cache_control": {"type": "ephemeral"}', "")
            prompt = [text[i:i + 4] for i in range(0, len(text), 4)]
        kept = self.headers.get("X-Rllm-Prefix") != "off"
        cached = e.keep(prompt, 2048 if e.a.engine == "rllm" else 16) if kept else 0
        rest = len(prompt) - cached
        if self.headers.get("X-Rllm-Front") == "off":
            e.add(off=1, off_tokens=rest)
        elif rest > 4096:
            e.add(prompts=1, tokens=rest)
        else:
            e.add(short=1, short_tokens=rest)
        e.add(asked=int(kept), hits=int(cached > 0))
        time.sleep(rest / (e.a.read * slow))
        seed = json.dumps([body.get("seed"), hash(tuple(prompt)) if body.get("temperature") != 0 else len(prompt)])
        rng = random.Random(seed)
        most = min(body["max_tokens"], 4000)
        if not body.get("ignore_eos"):
            most = min(most, rng.randint(20, 60))
        out = [rng.choice(WORDS) for _ in range(most)]
        if control.get("wrong") and body.get("temperature") == 0:
            out[most // 2] = "SAI"
        sizes, left = [1], most - 1
        while left > 0:                          # the rounds of the drafting, one event each
            got = 1 + (min(3, max(0, round(rng.gauss(e.a.accept, .8)))) if e.a.accept else 0)
            if e.a.accept:
                e.add(rounds=1, drafted=3, accepted=min(got, left) - 1)
            sizes.append(min(got, left))
            left -= got
        usage = dict(prompt_tokens=len(prompt), completion_tokens=most, total_tokens=len(prompt) + most,
                     prompt_tokens_details=dict(cached_tokens=cached))
        step = 1 / (e.a.draw * slow) * (1 + e.a.accept * .25)
        if kind == "/v1/chat/completions":
            time.sleep(step * len(sizes))
            text = " ".join(out) if "image_url" not in json.dumps(body) else "đỏ, xanh, vàng, đen"
            return self.send(200, json.dumps(dict(choices=[dict(message=dict(content=text, reasoning="r"), finish_reason="stop")], usage=usage)))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        at = 0
        if kind == "/v1/completions":
            for n in sizes:
                piece = out[at:at + n]
                at += n
                choice = dict(index=0, text=" ".join(piece) + " ", finish_reason="length" if at >= most else None, token_ids=None)
                if body.get("return_token_ids"):
                    choice["token_ids"] = [1] * n
                self.event(dict(choices=[choice]))
                time.sleep(step)
            self.event(dict(choices=[], usage=usage))
            return self.event("[DONE]")
        first = dict(input_tokens=len(prompt) - cached, cache_read_input_tokens=cached, output_tokens=0)
        self.event(dict(type="message_start", message=dict(usage=first, content=[])), "message_start")
        self.event(dict(type="content_block_start", index=0, content_block=dict(type="thinking", thinking="")))
        for n in sizes:
            piece = " ".join(out[at:at + n]) + " "
            at += n
            self.event(dict(type="content_block_delta", index=0, delta=dict(type="thinking_delta", thinking=piece)))
            time.sleep(step)
        self.event(dict(type="content_block_stop", index=0))
        call = body.get("tools") and rng.random() < .8
        if call:
            self.event(dict(type="content_block_start", index=1, content_block=dict(type="tool_use", id=f"toolu_{rng.random()}", name="Read", input={})))
            self.event(dict(type="content_block_delta", index=1, delta=dict(type="input_json_delta", partial_json='{"file_path":"a.rs"}')))
        else:
            self.event(dict(type="content_block_start", index=1, content_block=dict(type="text", text="")))
            self.event(dict(type="content_block_delta", index=1, delta=dict(type="text_delta", text="xong")))
        self.event(dict(type="content_block_stop", index=1))
        self.event(dict(type="message_delta", delta=dict(stop_reason="tool_use" if call else "end_turn"), usage=dict(output_tokens=most)))
        self.event(dict(type="message_stop"))
        e.add(generated=most)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def handle_error(self, *_):
        pass


def serve(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--engine", choices=("rllm", "vllm"), default="rllm")
    p.add_argument("--read", type=float, default=2e6)
    p.add_argument("--draw", type=float, default=5000)
    p.add_argument("--accept", type=float, default=0)
    p.add_argument("--control")
    a, _ = p.parse_known_args(argv)
    server = Server(("127.0.0.1", a.port), Handler)
    server.engine = Engine(a)
    return server


if __name__ == "__main__":
    running = serve()
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    print(f"ready on 127.0.0.1:{running.server_port}", flush=True)
    sys.exit(running.serve_forever())
