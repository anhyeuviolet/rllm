"""The long soak: 24 or 72 hours of coding-agent work, mixed with the load of soak.py, against one server that lives through all of it.
long-soak.sh starts the server and calls this file; long_soak_report.py judges the directory.

python long_soak.py run DIR --cases DIR --hours N [--url URL] [--text-root DIR] [--seed N]
                    [--container NAME] [--images] [--dry] [--scale X]
python long_soak.py run DIR                       # goes on with the run of DIR (state.json)
python long_soak.py sample DIR --container NAME --main UUID [--peer UUID] [--url URL]
python long_soak.py stop DIR                      # ends the load early; the report is PARTIAL

`run` is the load. Its state is on disk (state.json, written whole at every change), so a process
that dies is replaced by another `run DIR`: it goes on with the same server, the same plan and end
time, new prompts, and says so (a line RESUMED, a segment in state.json, the gap counted by the
report). The end is on the clock: a gap does not make the run longer.

The streams (every rate is chosen, not measured):

- agent0..agent2: three conversations as a coding agent has them (POST /v1/messages?beta=true, the body
  of tools/capture/samples/req-write-turn1.json: its fields, tools, thinking and effort; the texts,
  which the samples have replaced, come from --text-root). All three start with one long brief, so
  that they share a prefix; the answers of the model go back into the history with their thinking,
  and every tool call gets a piece of a source file. A conversation ends at AGENT_TURNS turns or at a
  length drawn for it. Some turns are cut by the client and sent again.
- long, batch, cancel, short: the streams of soak.py with its prompts, at two rates (RATES).
- viet: a short Vietnamese question of tools/api/greedy_answers.py with the defaults of the server.
- image: only with --images: one picture of two colours, which the answer must name.

Phases, over and over (CYCLE): `mixed` with pauses like real use, `busy` with the rates of soak.py,
`idle` without a new request.

The probe, every PROBE_EVERY_S, in a quiet window (every stream held, every request ended, the
server idle): a fixed short prompt drawn twice (its tokens a second), then a fixed 88K prompt three
times at temperature 0: through the second card, on one card, and with kept prefixes. All answers must be
those of the first window of the run, token by token as far as the text shows it.

`sample` is a process of its own, so that the measures go on while the load is dead: host.jsonl
(the process of the server, its memory by kind, MemAvailable) every 10 s, metrics.jsonl and
/health every 30 s, machine.jsonl (kernel log, Docker) every 60 s, smaps.jsonl every hour, gpu.csv
(nvidia-smi itself) every second, cards.json once. Below 8 GiB of MemAvailable it stops the server,
as soak.sh does, and writes memavailable-stop.txt.
"""
import argparse
import base64
import copy
import hashlib
import http.client
import json
import math
import os
import random
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "api"))
import client  # noqa: E402
import soak  # noqa: E402
import speed  # noqa: E402
import greedy_answers  # noqa: E402

VERSION = 1
SAMPLE = HERE.parents[1] / "capture" / "samples" / "req-write-turn1.json"
HOUR = 3600

# ---- phases: seconds of a cycle at scale 1
CYCLE = (("mixed", 5400), ("busy", 1200), ("idle", 600))
CYCLE_S = sum(s for _, s in CYCLE)
# The pause after each request, s. `busy` has the numbers of soak.py.
RATES = {"mixed": dict(long=180, batch=1200, cancel=60, short=10, viet=120, image=300),
         "busy": dict(long=soak.LONG_PAUSE_S, batch=soak.BATCH_EVERY_S, cancel=soak.CANCEL_PAUSE_S,
                      short=soak.SHORT_PAUSE_S, viet=120, image=300)}
# ---- the agents
AGENTS = 3
AGENT_TURNS = 40                         # the most turns of a conversation
AGENT_MOST_TOKENS = (60_000, 190_000)    # where a conversation ends; Claude Code compacts near 200K
AGENT_FOLLOW_UPS = 3                     # new questions after an answer without a tool call
AGENT_CUT = .03                          # share of the turns that the client cuts and sends again
RESULT_CHARS = (300, 60_000, 6_000, 1.1)  # a tool result: least, most, median, sigma of the log
TOOL_PAUSE = (4, .8, 60)                 # median, sigma of the log, most: the tool runs
TALK_PAUSE = (30, 300)                   # between two conversations
BRIEF_CHARS = 24_000
# ---- the probe
PROBE_EVERY_S = 900
PROBE_TOKENS = 512
PAIR_TOKENS = 128
QUIET_WAIT_S = 1800
# ---- ends
GONE_S = 120                             # without /health so long: the server is gone
DRAIN_S = 180                            # for the requests under way at the end
BEAT_S = 5
# ---- samples
HOST_EVERY_S, METRICS_EVERY_S, MACHINE_EVERY_S, SMAPS_EVERY_S = 10, 30, 60, 3600
MEM_AVAILABLE_STOP_MIB = soak.MEM_AVAILABLE_STOP_MIB
GPU_FIELDS = ("timestamp,uuid,memory.used,temperature.gpu,clocks.sm,power.draw,"
              "{reasons},clocks.mem,temperature.memory")
XID = re.compile(r"NVRM: Xid")
OOM = re.compile(r"Out of memory:|oom-kill:|Memory cgroup out of memory|invoked oom-killer", re.I)

now = time.time


def phase_of(seconds, scale=1.0):
    """The phase, `seconds` after the start of the load."""
    at = seconds * scale % CYCLE_S
    for name, length in CYCLE:
        if at < length:
            return name
        at -= length
    return CYCLE[-1][0]


# ======================================================================= the state on disk


class State:
    """state.json: whole after every change, whatever kills the process."""

    def __init__(self, path):
        self.path, self.lock = Path(path), threading.RLock()
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else None

    def save(self):
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            for i in range(50):
                try:
                    os.replace(tmp, self.path)
                    return
                except PermissionError:          # Windows: a reader holds the file
                    if i == 49:
                        raise
                    time.sleep(.02)

    def update(self, **values):
        with self.lock:
            self.data.update(values)
            self.save()

    def take(self, name):
        """The next number of a counter. It is on disk before it is used: a new process never sends a
        cold prompt a second time."""
        with self.lock:
            n = self.data["counters"].get(name, 0)
            self.data["counters"][name] = n + 1
            self.save()
            return n

    def segment(self, **values):
        with self.lock:
            self.data["segments"][-1].update(values)
            self.save()


def hold(path):
    """An exclusive lock for the life of the process: one load at a time in a directory."""
    f = open(path, "a+")
    try:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass
    except OSError:
        raise SystemExit(f"another load runs in {Path(path).parent}")
    return f


# ======================================================================= the texts of the agents


def filler(n, seed=0):
    words = ("the", "file", "path", "command", "to", "run", "in", "shell", "read", "a", "line", "of", "text",
             "output", "when", "needed", "absolute", "optional", "limit", "default")
    rng = random.Random(seed)
    out = ""
    while len(out) < n:
        out += rng.choice(words) + " "
    return out[:n]


REPLACED = re.compile(r"^<[^>]*?(\d+) characters>$")


def refill(value):
    """The samples of tools/capture have `<... N characters>` where a text of N characters was: a text of that
    length again."""
    if isinstance(value, dict):
        return {k: refill(v) for k, v in value.items()}
    if isinstance(value, list):
        return [refill(v) for v in value]
    if isinstance(value, str) and (found := REPLACED.match(value)):
        return filler(int(found[1]), value)
    return value


class Texts:
    """Source files as the results of tools. Read once, in a fixed order."""

    def __init__(self, root):
        root = Path(root)
        files = sorted([*root.glob("crates/**/*.rs"), *root.glob("tools/**/*.py")], key=lambda p: p.as_posix())
        self.files = [(p.relative_to(root).as_posix(), p.read_text(encoding="utf-8", errors="replace"))
                      for p in files if p.is_file() and "target" not in p.relative_to(root).parts[:1]]
        self.files = [(name, text) for name, text in self.files if len(text) > 400]
        if len(self.files) < 5:
            raise ValueError(f"{len(self.files)} source files under {root}: the agents need texts to read")
        docs = sorted(root.glob("docs/en/*.md"))
        self.brief = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in docs)[:BRIEF_CHARS]

    def piece(self, rng, chars):
        name, text = rng.choice(self.files)
        while len(text) < chars:
            more = rng.choice(self.files)
            text += f"\n// ==== {more[0]}\n{more[1]}"
        lines = text[:chars].splitlines()
        first = rng.randrange(1, 400)
        return name, "\n".join(f"{first + i:6}\t{line}" for i, line in enumerate(lines))


TASKS = ("Find every place that can lose a request when a client leaves, and list file, function and line.",
         "Đọc các tệp cần thiết rồi giải thích đường đi của một prompt dài từ lúc nhận tới token đầu tiên.",
         "Write a test for the case that the queue is full while a prompt is read. Show the whole test.",
         "Tìm chỗ đếm sai số token đã đệm và đề xuất cách sửa, kèm đoạn mã đầy đủ.",
         "Review the error handling of the modules you read. Say what is wrong, with an example for each.")


class Talk:
    """One conversation of a coding agent: what it sends next, and what the answer does to it."""

    def __init__(self, body, texts, stream, n, rng):
        self.body, self.texts, self.rng = body, texts, rng
        self.limit = rng.randint(*AGENT_MOST_TOKENS)
        self.turns = self.follow_ups = 0
        self.open = True
        files = ", ".join(name for name, _ in rng.sample(texts.files, 4))
        self.messages = [dict(role="user", content=(
            f"{texts.brief}\n\n# Task {stream}.{n}\n{rng.choice(TASKS)}\n"
            f"Use the tools to read the files first, one call at a time: {files}."))]

    def request(self):
        body = dict(self.body)
        messages = [dict(m) for m in self.messages]
        # As Claude Code sends them: blocks with cache_control on the last message only.
        last = messages[-1]
        blocks = last["content"] if isinstance(last["content"], list) else [dict(type="text", text=last["content"])]
        last["content"] = blocks[:-1] + [dict(blocks[-1], cache_control={"type": "ephemeral"})]
        body["messages"] = messages
        return body

    def answered(self, got):
        self.turns += 1
        blocks = got["blocks"]
        if not blocks or got["stop"] == "max_tokens" or self.turns >= AGENT_TURNS or got["prompt"] > self.limit:
            self.open = False
            return
        self.messages.append(dict(role="assistant", content=blocks))
        calls = [b for b in blocks if b["type"] == "tool_use"]
        if calls:
            least, most, median, sigma = RESULT_CHARS
            results = []
            for call in calls:
                chars = int(min(most, max(least, self.rng.lognormvariate(math.log(median), sigma))))
                results.append(dict(type="tool_result", tool_use_id=call["id"],
                                    content=self.texts.piece(self.rng, chars)[1]))
            self.messages.append(dict(role="user", content=results))
        elif self.follow_ups < AGENT_FOLLOW_UPS:
            self.follow_ups += 1
            name, text = self.texts.piece(self.rng, 4000)
            self.messages.append(dict(role="user", content=(
                f"Continue with this part of {name}, and use the tools to read what else you need:\n{text}")))
        else:
            self.open = False


def converse(url, body, cut_s=None, live=None):
    """One streamed turn over /v1/messages. The tokens are those of the usage. A cut is a reset of the
    connection, as in soak.ask."""
    u = urllib.parse.urlsplit(url)
    out = dict(status=None, error=None, done=False, blocks=[], stop=None, prompt=None, cached=None, tokens=None,
               t=now(), t_first=None, t_last=None, cut_at=None, events=0)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=900)
    usage, parts, timer, lock = {}, {}, None, threading.Lock()
    try:
        conn.connect()
        sock = conn.sock

        def cut():
            with lock:
                if not out["done"] and "t_end" not in out and out["cut_at"] is None:
                    out["cut_at"] = now()
                    soak.hard_close(sock)
        if live is not None:
            live[threading.get_ident()] = cut
        headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01", "x-app": "cli"}
        conn.request("POST", "/v1/messages?beta=true", json.dumps(body, ensure_ascii=False).encode(), headers)
        if cut_s is not None:
            timer = threading.Timer(cut_s, cut)
            timer.daemon = True
            timer.start()
        response = conn.getresponse()
        out["status"] = response.status
        if response.status != 200:
            out["error"] = response.read(2000).decode(errors="replace")
            return out
        for line in iter(response.readline, b""):
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            kind = event.get("type")
            if kind == "message_start":
                usage.update(event["message"].get("usage") or {})
            elif kind == "content_block_start":
                parts[event["index"]] = dict(event["content_block"], _json="")
            elif kind == "content_block_delta":
                out["t_last"] = now()
                out["t_first"] = out["t_first"] or out["t_last"]
                out["events"] += 1
                block, delta = parts[event["index"]], event["delta"]
                for name in ("thinking", "text", "signature"):
                    if name in delta:
                        block[name] = block.get(name, "") + delta[name]
                block["_json"] += delta.get("partial_json", "")
            elif kind == "message_delta":
                usage.update({k: v for k, v in (event.get("usage") or {}).items() if v is not None})
                out["stop"] = event["delta"].get("stop_reason")
            elif kind == "message_stop":
                with lock:
                    out["done"] = True
                break
            elif kind == "error":
                out["error"] = f"stream error: {event.get('error')}"
        if not out["done"] and not out["error"] and out["cut_at"] is None:
            out["error"] = "the stream ended without message_stop"
    except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
        if out["cut_at"] is None and not out["error"]:
            out["error"] = f"{type(e).__name__}: {e}"
    finally:
        with lock:
            out["t_end"] = now()
        if timer:
            timer.cancel()
        if live is not None:
            live.pop(threading.get_ident(), None)
        conn.close()
    if usage:
        out["cached"] = usage.get("cache_read_input_tokens") or 0
        out["prompt"] = (usage.get("input_tokens") or 0) + out["cached"] + (usage.get("cache_creation_input_tokens") or 0)
        out["tokens"] = usage.get("output_tokens")
    for _, block in sorted(parts.items()):
        raw = block.pop("_json")
        if block["type"] == "tool_use":
            try:
                block["input"] = json.loads(raw) if raw.strip() else block.get("input") or {}
            except ValueError:
                block["input"] = {}
        if block["type"] == "text" and not block.get("text"):
            continue
        out["blocks"].append(block)
    return out


# ======================================================================= pictures


COLOURS = {"red": ((220, 20, 20), ("đỏ", "red")), "blue": ((20, 40, 220), ("xanh", "blue")),
           "yellow": ((240, 220, 20), ("vàng", "yellow")), "black": ((0, 0, 0), ("đen", "black"))}


def picture(left, right, side=224):
    """A PNG of two halves, without an image library."""
    row = b"\0" + bytes(COLOURS[left][0]) * (side // 2) + bytes(COLOURS[right][0]) * (side - side // 2)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * side)) + chunk(b"IEND", b""))


# ======================================================================= the load


class Load:
    def __init__(self, path, state, stop_file=None):
        self.dir, self.state = Path(path), state
        d = state.data
        self.url, self.scale, self.dry, self.seed = d["url"], d["scale"], d["dry"], d["seed"]
        self.cases = json.loads((Path(d["cases"]) / "soak.json").read_text())
        self.texts = Texts(d["text_root"])
        self.body = refill(json.loads(SAMPLE.read_text(encoding="utf-8"))["body"])
        self.body["system"][0]["text"] = "x-anthropic-billing-header: cc_version=2.1.351.eac; cc_entrypoint=sdk-cli;"
        self.stop, self.finish = threading.Event(), threading.Event()
        self.gate = soak.Gate(self.stop)
        self.requests = soak.Log(self.dir / "requests.jsonl", self.dry)
        self.probes = soak.Log(self.dir / "probes.jsonl", self.dry)
        self.events = soak.Log(self.dir / "events.jsonl", self.dry)
        self.live = {}
        self.ended = "done"
        self.stop_file = Path(stop_file or self.dir / "stop-request")
        self.pairs = {name: soak.cold_pairs(p) for name, p in self.cases["long"].items()}
        self.pairs.update({f"batch{s}": soak.cold_pairs(p) for s, p in enumerate(self.cases["batch"])})
        self.chunk_s = soak.CHUNK_S
        self.questions = greedy_answers.prompts()

    # -- helpers
    def phase(self):
        return phase_of(now() - self.state.data["t_load_start"], self.scale)

    def pause(self, seconds):
        self.stop.wait(seconds / self.scale)

    def after(self, name):
        """The pause of a stream, at the rate of the phase that it is in now."""
        began = now()
        while not self.stop.is_set():
            left = RATES.get(self.phase(), RATES["mixed"])[name] / self.scale - (now() - began)
            if left <= 0:
                return
            self.stop.wait(min(1, left))

    def turn(self, n=1):
        """A place for a request: none in the idle phase, none while the probe runs."""
        while self.phase() == "idle" and not self.stop.is_set():
            self.stop.wait(1 / max(1, self.scale))
        return self.gate.enter(n)

    def cold(self, region, name, prompt):
        n = self.state.take(f"cold-{region}")
        return soak.variant(prompt, region, n % soak.variants_of(prompt), self.pairs[name])

    def write(self, stream, kind, got, prompt, most, **extra):
        cut = got["cut_at"] is not None and not got["done"]
        row = dict(id=self.state.data["segments"][-1]["n"] * 1_000_000 + next(self.ids), stream=stream, kind=kind,
                   t=got["t"], prompt=prompt, max_tokens=most, status=got["status"], error=got["error"],
                   done=got["done"], cached=got["cached"], tokens=got["tokens"], t_first=got["t_first"],
                   t_last=got["t_last"], t_end=got["t_end"], cancelled=cut, **extra)
        self.requests.write({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
        return row

    def ids_request(self, stream, kind, prompt, most, *, seed, temperature=1.0, front=None, prefix=None,
                    log=True, **cut):
        """A request of token IDs, by soak.ask."""
        got = soak.ask(self.url, prompt, most, seed, temperature, front, prefix, **cut)
        usage = got["usage"] or {}
        stamps = got["stamps"]
        got.update(cached=speed.cached_of(usage) if usage else None, tokens=usage.get("completion_tokens"),
                   reported=usage.get("prompt_tokens"), t_first=stamps[0] if stamps else None,
                   t_last=stamps[-1] if stamps else None)
        if log:
            gaps = soak.gaps_ms(stamps)
            self.write(stream, kind, got, len(prompt), most, reported=got["reported"], seed=seed,
                       gap_max_ms=max(gaps) if gaps else None, aim=kind if stream == "cancel" else None)
        return got

    def loop(self, name, body):
        while not self.stop.is_set():
            try:
                body()
            except soak.Stopped:
                return
            except Exception as e:  # noqa: BLE001: the load goes on, the row says what happened
                self.events.write(dict(kind="error", stream=name, error=f"{type(e).__name__}: {e}"))
                self.pause(5)

    def rng(self, name):
        return random.Random(f"{self.seed}/{name}/{self.state.take('rng-' + name)}")

    # -- the streams
    def agent(self, k):
        name = f"agent{k}"

        def one():
            n = self.state.take(name)
            rng = random.Random(f"{self.seed}/{name}/{n}")
            talk = Talk(self.body, self.texts, name, n, rng)
            while talk.open and not self.stop.is_set():
                cut = rng.uniform(.5, 15) / self.scale if rng.random() < AGENT_CUT else None
                with self.turn():
                    got = converse(self.url, talk.request(), cut, self.live)
                self.write(name, "turn", got, got["prompt"], self.body["max_tokens"], talk=n, turn=talk.turns,
                           stop=got["stop"], calls=sum(b["type"] == "tool_use" for b in got["blocks"]))
                if got["error"]:
                    self.pause(5)
                    return
                if got["done"]:
                    talk.answered(got)
                median, sigma, most = TOOL_PAUSE
                self.pause(min(most, rng.lognormvariate(math.log(median), sigma)))
            self.pause(rng.uniform(*TALK_PAUSE))
        self.loop(name, one)

    def long(self):
        def one():
            name = soak.LONG_SIZES[self.state.take("long") % len(soak.LONG_SIZES)]
            prompt = self.cold("long", name, self.cases["long"][name])
            with self.turn():
                got = self.ids_request("long", name, prompt, soak.LONG_ANSWER, seed=self.state.take("seed"))
            if got["done"] and got["t_first"]:
                self.chunk_s = (got["t_first"] - got["t"]) * soak.CHUNK / len(prompt)
            self.after("long")
        self.loop("long", one)

    def batch(self):
        def one():
            self.after("batch")
            if self.stop.is_set():
                return
            run = self.state.take("batch")
            prompts = [self.cold("batch", f"batch{s}", p) for s, p in enumerate(self.cases["batch"])]
            seeds = [self.state.take("seed") for _ in prompts]
            with self.turn(len(prompts)):
                threads = [threading.Thread(target=self.ids_request, daemon=True, kwargs=dict(seed=seeds[s]),
                                            args=("batch", f"run{run}", p, soak.BATCH_ANSWER))
                           for s, p in enumerate(prompts)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
        self.loop("batch", one)

    def cancel(self):
        def one():
            n = self.state.take("cancel")
            where = soak.CANCEL_AT[n % len(soak.CANCEL_AT)]
            if where.startswith("read"):
                prompt = self.cold("cancel", "long", self.cases["long"]["long"])
                cut = dict(cut_s=(int(where[4:]) + .5) * self.chunk_s)
            elif where == "seed":
                a, rng = self.cases["agent"], self.rng("cancel")
                size = 4 * soak.CHUNK + rng.randrange(soak.CHUNK)
                start = rng.randrange(max(1, len(a["pool"]) - size))
                prompt = list(a["head"]) + a["pool"][start:start + size] + a["close"] + a["after"]
                cut = dict(cut_s=.5 * self.chunk_s)
            else:
                prompt, cut = self.cases["short"][speed.SHORT[n % len(speed.SHORT)]], dict(cut_events=soak.CANCEL_DRAW_AFTER)
            with self.turn():
                self.ids_request("cancel", where, prompt, soak.SHORT_ANSWER, seed=self.state.take("seed"), **cut)
            self.after("cancel")
        self.loop("cancel", one)

    def short(self):
        def one():
            name = speed.SHORT[self.state.take("short") % len(speed.SHORT)]
            with self.turn():
                self.ids_request("short", name, self.cases["short"][name], soak.SHORT_ANSWER, seed=self.state.take("seed"))
            self.after("short")
        self.loop("short", one)

    def chat(self, stream, kind, content, most, judge):
        """A whole answer of /v1/chat/completions, with the sampling defaults of the server."""
        began = now()
        body = dict(model="qwen4-35b-a3b", messages=[dict(role="user", content=content)], max_tokens=most,
                    reasoning_effort="high")
        got = dict(t=began, status=None, error=None, done=False, cached=None, tokens=None, t_first=None, t_last=None,
                   cut_at=None)
        said = {}
        try:
            reply = client.request(self.url, greedy_answers.CHAT, body, timeout=900)
            got["status"] = reply.status
            if reply.status != 200:
                got["error"] = client.snip(reply.text, 300)
            else:
                answer = greedy_answers.answer_of(reply.json())
                usage = answer["usage"] or {}
                got.update(done=True, tokens=usage.get("completion_tokens"), cached=speed.cached_of(usage))
                said = dict(judge(answer["content"]), finish=answer["finish"], chars=len(answer["content"]),
                            reported=usage.get("prompt_tokens"))
        except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError) as e:
            got["error"] = f"{type(e).__name__}: {e}"
        got["t_end"] = now()
        self.write(stream, kind, got, None, most, **said)

    def viet(self):
        def one():
            kind, text = self.questions[self.state.take("viet") % len(self.questions)]
            with self.turn():
                self.chat("viet", kind, text, 3000, lambda said: dict(
                    cjk=greedy_answers.cjk_count(said), other=greedy_answers.other_count(said), broken=said.count("\ufffd")))
            self.after("viet")
        self.loop("viet", one)

    def image(self):
        def one():
            n = self.state.take("image")
            names = sorted(COLOURS)
            left = names[n % len(names)]
            right = names[(n + 1 + n // len(names) % (len(names) - 1)) % len(names)]
            url = "data:image/png;base64," + base64.b64encode(picture(left, right)).decode()
            content = [dict(type="image_url", image_url=dict(url=url)),
                       dict(type="text", text="Ảnh này có hai nửa. Nửa trái màu gì, nửa phải màu gì? Trả lời ngắn.")]
            with self.turn():
                self.chat("image", f"{left}-{right}", content, 2000, lambda said: dict(
                    right=all(any(w in said.lower() for w in COLOURS[c][1]) for c in (left, right))))
            self.after("image")
        self.loop("image", one)

    # -- the probe
    def probe(self):
        def one():
            start, every = self.state.data["t_load_start"], PROBE_EVERY_S / self.scale
            slot = self.state.data["counters"].get("probe-slot", 0)
            self.stop.wait(max(0, start + slot * every - now()))
            if self.stop.is_set():
                return
            self.window(slot)
            late = math.floor((now() - start) / every)
            self.state.data["counters"]["probe-slot"] = max(slot, late) + 1
            self.state.save()
        self.loop("probe", one)

    def window(self, slot):
        t_shut = now()
        row = dict(slot=slot, t_shut=t_shut, outcome="busy")
        try:
            if not self.gate.shut(QUIET_WAIT_S):
                row["why"] = f"requests still ran after {QUIET_WAIT_S} s"
                return
            if self.stop.is_set() and not self.finish.is_set():
                row["outcome"] = "stopped"
                return
            row["t"] = now()
            before = soak.idle_metrics(self.url)
            if not soak.idle(before):
                row.update(outcome="noisy", why="the server runs or holds a request that no client of ours waits for")
                return
            self.measure(row, before)
        finally:
            row["t_close"] = now()
            self.probes.write(row)
            self.gate.reopen()

    def measure(self, row, before):
        """The fixed prompts of one window, against the answers of the first window of the run."""
        def ask(prompt, most, **headers):
            got = self.ids_request("probe", "probe", prompt, most, seed=4729, temperature=0, log=False, **headers)
            if got["status"] != 200 or got["error"] or got["tokens"] != most or got["reported"] != len(prompt):
                raise RuntimeError(f"HTTP {got['status']}, {got['tokens']} of {most} tokens, {got['error']}")
            return got

        def rate(got):
            # The first token ends the reading; the rest is drawn between the first and the last event.
            return round((got["tokens"] - 1) / max(1e-9, got["t_last"] - got["t_first"]), 3)
        short, long = self.cases["short"]["code"], self.cases["long"]["long"]
        answers = {}
        try:
            draws = [ask(short, PROBE_TOKENS) for _ in range(2)]
            answers["draw"], answers["draw2"] = (g["text"] for g in draws)
            pipe = ask(long, PAIR_TOKENS, prefix="off")
            after = soak.idle_metrics(self.url)
            alone = ask(long, PAIR_TOKENS, prefix="off", front="off")
            kept = ask(long, PAIR_TOKENS)
        except RuntimeError as e:
            row.update(outcome="failed", why=str(e))
            return
        answers.update(pipe=pipe["text"], alone=alone["text"], kept=kept["text"])
        hashes = {k: soak.digest(v) for k, v in answers.items()}
        # `t` of a request is the wall clock; the length of a step is far above its grain.
        row.update(outcome="ok", draw=[rate(g) for g in draws], hashes=hashes, kept_cached=kept["cached"],
                   read=round(len(long) / (pipe["t_first"] - pipe["t"]), 1),
                   read_alone=round(len(long) / (alone["t_first"] - alone["t"]), 1),
                   piped=sum(v for k, v in soak.delta(before, after).items() if k[0] == "rllm:front_prompts_total"))
        with self.state.lock:
            reference = self.state.data.get("reference")
            if reference is None:
                reference = self.state.data["reference"] = dict(draw=hashes["draw"], long=hashes["pipe"], slot=row["slot"])
                self.state.save()
                (self.dir / "reference.json").write_text(json.dumps(answers, ensure_ascii=False), encoding="utf-8")
        want = dict(draw=reference["draw"], draw2=reference["draw"], pipe=reference["long"], alone=reference["long"],
                    kept=reference["long"])
        wrong = sorted(k for k in want if hashes[k] != want[k])
        row["bits"] = "same" if not wrong else "differ"
        if wrong:
            row.update(wrong=wrong, texts={k: answers[k][:2000] for k in wrong})

    # -- all of it
    def healthy(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=10) as r:
                return r.status == 200
        except (OSError, http.client.HTTPException):
            return False

    def begin(self, identity):
        """A new segment. Says whether it goes on, after what gap, and with the same server."""
        d = self.state.data
        t = now()
        if not d["segments"]:
            d.update(t_load_start=t, server=identity)
            d["segments"].append(dict(n=1, pid=os.getpid(), t0=t, beat=t))
            self.state.save()
            print(f"LONG SOAK START {d['planned_s'] / HOUR:g} h, server {show(identity)}", flush=True)
            return
        last = d["segments"][-1]
        gap = t - (last.get("t_end") or last["beat"])
        # None when a side is not known: that is not the same server.
        same = identity == d["server"] if identity and d["server"] else None
        d["segments"].append(dict(n=last["n"] + 1, pid=os.getpid(), t0=t, beat=t, gap=gap, same_server=same))
        self.state.save()
        said = (f"the same server process, {show(identity)}" if same
                else f"the server process is not known (now {show(identity)}, before {show(d['server'])})" if same is None
                else f"ANOTHER SERVER PROCESS: {show(identity)}, before {show(d['server'])}")
        print(f"LONG SOAK RESUMED segment {last['n'] + 1} (the load process before, pid {last['pid']}, is gone) after a "
              f"gap of {gap:.0f} s, {said}; {(d['t_load_start'] + d['planned_s'] - t) / HOUR:.2f} h left", flush=True)

    def run(self, identity=None):
        d = self.state.data
        self.begin(identity)
        self.ids = iter(range(1, 1 << 60))
        end = d["t_load_start"] + d["planned_s"]

        def told(*_):
            self.ended = "stopped"
            self.stop.set()
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, told)
            signal.signal(signal.SIGINT, told)
        bodies = [(f"agent{k}", lambda k=k: self.agent(k)) for k in range(AGENTS)]
        bodies += [(n, getattr(self, n)) for n in ("long", "batch", "cancel", "short", "viet", "probe")]
        if d["images"]:
            bodies.append(("image", self.image))
        threads = [threading.Thread(target=f, daemon=True, name=n) for n, f in bodies]
        for t in threads:
            t.start()
        beat = seen = said = now()
        while not self.stop.is_set():
            t = now()
            if t >= end:
                break
            if self.stop_file.exists():
                told()
                break
            if t - beat >= BEAT_S:
                beat = now()
                self.state.segment(beat=beat)
                if self.healthy():
                    seen = now()
                elif now() - seen > max(10, GONE_S / self.scale):
                    self.ended = "server-gone"
                    break
            if t - said >= HOUR:
                said = t
                print(f"LONG SOAK {(t - d['t_load_start']) / HOUR:.1f} h of {d['planned_s'] / HOUR:g} h", flush=True)
            self.stop.wait(min(1, max(.01, end - t)))
        self.stop.set()
        late = now() + (DRAIN_S if self.ended != "server-gone" else 5)
        for t in threads:
            t.join(max(.1, late - now()))
        for cut in list(self.live.values()):
            cut()
        for t in threads:
            t.join(5)
        left = [t.name for t in threads if t.is_alive()]
        self.state.segment(beat=now())
        if self.ended != "server-gone" and not left:
            # The last window of the run: the last hour always has one, however early the end came.
            self.finish.set()
            self.window(self.state.data["counters"].get("probe-slot", 0))
        self.state.segment(t_end=now(), ended=self.ended, in_flight=left)
        self.state.update(ended=self.ended, t_load_end=now())
        print(f"LONG SOAK END {self.ended} after {(now() - d['t_load_start']) / HOUR:.2f} h"
              + (f", streams still in a request: {left}" if left else ""), flush=True)
        return 7 if self.ended == "server-gone" else 0


def show(identity):
    if not identity:
        return "unknown"
    return f"container {str(identity.get('container'))[:12]} pid {identity.get('pid')} started {identity.get('start')}"


# ======================================================================= the samples


class Machine:
    """What the host says. Every method answers None, or readable False, for what it cannot read."""

    def __init__(self, container, main=None, peer=None):
        self.container, self.main, self.peer = container, main, peer

    def call(self, *command, timeout=30):
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, errors="replace")
            return done.returncode, done.stdout, done.stderr
        except (OSError, subprocess.TimeoutExpired) as e:
            return 127, "", f"{type(e).__name__}: {e}"

    def docker(self):
        code, out, err = self.call("docker", "inspect", self.container)
        if code:
            return dict(readable=False, why=err.strip()[:200])
        d = json.loads(out)[0]
        s = d["State"]
        return dict(readable=True, id=d["Id"], status=s.get("Status"), running=s.get("Running"), init=s.get("Pid"),
                    oom_killed=s.get("OOMKilled"), exit_code=s.get("ExitCode"), started=s.get("StartedAt"),
                    restarts=d.get("RestartCount"))

    def server(self, docker):
        """The process under the init of the container: {pid, start, inner} or None."""
        init = docker.get("init") if docker.get("running") else None
        if not init:
            return None
        code, out, _ = self.call("pgrep", "-P", str(init))
        pid = int(out.split()[0]) if out.split() else init
        try:
            # The command name may hold blanks: count the fields after its bracket.
            start = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19]
            inner = re.search(r"^NSpid:.*?(\d+)\s*$", Path(f"/proc/{pid}/status").read_text(), re.M)
        except (OSError, IndexError):
            return None
        return dict(pid=pid, start=int(start), inner=int(inner[1]) if inner else None)

    def identity(self):
        docker = self.docker()
        server = self.server(docker) if docker["readable"] else None
        return dict(container=docker["id"], pid=server["pid"], start=server["start"]) if server else None

    def memory(self, pid):
        """MiB by kind. RssShmem holds the page-locked buffers of CUDA (/dev/zero, shared); VmPin is
        what the kernel says is pinned; RssFile is the checkpoint, which the kernel may drop."""
        out = {}
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                name, _, rest = line.partition(":")
                if name in ("RssAnon", "RssFile", "RssShmem", "VmLck", "VmPin", "VmSwap"):
                    out[name] = round(int(rest.split()[0]) / 1024, 1)
        except (OSError, ValueError, IndexError):
            return None
        return out or None

    def available(self):
        try:
            text = Path("/proc/meminfo").read_text()
            return int(re.search(r"^MemAvailable:\s+(\d+)", text, re.M)[1]) // 1024
        except (OSError, TypeError):
            return None

    def smaps(self, inner):
        code, out, _ = self.call("docker", "exec", self.container, "cat", f"/proc/{inner}/smaps", timeout=60)
        return smaps_kinds(out) if code == 0 and out else None

    def kernel(self, since):
        """The Xid and OOM lines of the kernel log since then. An empty answer to `-n 1` means that this
        user may not read it: every machine has said something since it started."""
        code, out, err = self.call("journalctl", "-k", "-q", "--no-pager", "-n", "1")
        if code or not out.strip():
            return dict(readable=False, why=(err.strip() or "an empty kernel log")[:200])
        code, out, err = self.call("journalctl", "-k", "-q", "--no-pager", "-o", "short-iso", "--since", f"@{int(since)}")
        if code:
            return dict(readable=False, why=err.strip()[:200])
        lines = out.splitlines()
        return dict(readable=True, xid=[x[:300] for x in lines if XID.search(x)], oom=[x[:300] for x in lines if OOM.search(x)])

    def limits(self, uuid):
        code, out, _ = self.call("nvidia-smi", "-i", uuid, "-q", "-d", "TEMPERATURE,POWER,PERFORMANCE")
        return dict(card_limits(out), text=out[:6000]) if code == 0 else {}

    def gpu(self, path):
        """nvidia-smi itself writes a line a second for each card, with its own time."""
        cards = ",".join(c for c in (self.main, self.peer) if c)
        code, _, _ = self.call("nvidia-smi", "-i", cards, "--query-gpu=clocks_event_reasons.active", "--format=csv,noheader")
        reasons = "clocks_event_reasons.active" if code == 0 else "clocks_throttle_reasons.active"
        with open(path, "a") as out, open(str(path) + ".err", "a") as err:
            return subprocess.Popen(["nvidia-smi", "-i", cards, f"--query-gpu={GPU_FIELDS.format(reasons=reasons)}",
                                     "--format=csv,noheader,nounits", "-lms", "1000"], stdout=out, stderr=err)

    def stop_server(self):
        self.call("docker", "kill", self.container)


def smaps_kinds(text):
    """MiB resident by kind of mapping."""
    out, kind = {}, None
    for line in text.splitlines():
        if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
            name = line.split(None, 5)[5].strip() if len(line.split(None, 5)) > 5 else ""
            kind = ("heap" if name == "[heap]" else "anon" if not name or name.startswith("[anon")
                    else "nvidia" if name.startswith("/dev/nvidia") else "pinned" if name.startswith("/dev/zero")
                    else "other" if name.startswith("[") else "files")
        elif line.startswith("Rss:") and kind:
            out[kind] = out.get(kind, 0) + int(line.split()[1])
    return {k: round(v / 1024, 1) for k, v in out.items()}


def card_limits(text):
    """The temperatures of `nvidia-smi -q -d TEMPERATURE`, in degrees C. Newer cards give distances from
    their limit (T.Limit): then current + distance is the limit itself, and slowdown and shutdown
    lie beyond it by what their (negative) distances say."""
    found = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        number = re.match(r"\s*(-?\d+)\s*C\b", value)
        if number and name.strip() not in found:
            found[name.strip()] = int(number[1])
    out = {}
    now_c, room = found.get("GPU Current Temp"), found.get("GPU T.Limit Temp")
    for key, words in (("max_operating", "Max Operating"), ("slowdown", "Slowdown"), ("shutdown", "Shutdown")):
        if f"GPU {words} Temp" in found:
            out[key] = found[f"GPU {words} Temp"]
        elif now_c is not None and room is not None and f"GPU {words} T.Limit Temp" in found:
            out[key] = now_c + room - found[f"GPU {words} T.Limit Temp"]
    return out


def compact(text):
    """A /metrics as {"name{label=value,...}": value}, without the labels that every line has."""
    out = {}
    for (name, labels), value in soak.parsed(text).items():
        rest = ",".join(f"{k}={v}" for k, v in labels if k not in ("engine", "model_name"))
        out[name + (f"{{{rest}}}" if rest else "")] = value
    return out


class Sampler:
    def __init__(self, path, machine, url, session=None):
        self.dir, self.machine, self.url = Path(path), machine, url
        self.stop = threading.Event()
        self.logs = {n: soak.Log(self.dir / f"{n}.jsonl", False) for n in ("host", "metrics", "machine", "smaps")}
        for log in self.logs.values():
            log.session = session
        self.gpu = None
        cards = self.dir / "cards.json"
        self.since = json.loads(cards.read_text())["since"] if cards.exists() else now()
        self.docker = {}

    def once(self, what):
        getattr(self, what)()

    def cards(self):
        path = self.dir / "cards.json"
        if path.exists():
            return
        m = self.machine
        path.write_text(json.dumps(dict(main=m.main, peer=m.peer, utc_offset=time.strftime("%z"), since=self.since,
                                        limits={k: m.limits(u) for k, u in (("main", m.main), ("peer", m.peer)) if u}),
                                   ensure_ascii=False))

    def host(self):
        docker = self.docker = self.machine.docker()
        server = self.machine.server(docker) if docker.get("readable") else None
        left = self.machine.available()
        memory = self.machine.memory(server["pid"]) if server else None
        self.logs["host"].write(dict(container=docker.get("id"), pid=server and server["pid"],
                                     start=server and server["start"], available=left, **(memory or {})))
        stopped = self.dir / "memavailable-stop.txt"
        if left is not None and left < MEM_AVAILABLE_STOP_MIB and not stopped.exists():
            stopped.write_text(f"MemAvailable {left} MiB below {MEM_AVAILABLE_STOP_MIB} at {now():.0f}: the server is stopped\n")
            self.machine.stop_server()

    def metrics(self):
        got = soak.sample(self.url)
        self.logs["metrics"].write(dict(health=got["health"], front=soak.front_state(got["metrics"] or ""),
                                        m=compact(got["metrics"]) if got["metrics"] else None))

    def machine_(self):
        if self.gpu is not None and self.gpu.poll() is not None:
            self.logs["machine"].write(dict(kind="nvidia-smi", code=self.gpu.returncode))
            self.gpu = None
        if self.gpu is None and self.machine.main:
            self.end_gpu()
            self.gpu = self.machine.gpu(self.dir / "gpu.csv")
            (self.dir / "gpu.pid").write_text(str(self.gpu.pid))
        self.logs["machine"].write(dict(kind="machine", kernel=self.machine.kernel(self.since), docker=self.machine.docker()))

    def end_gpu(self):
        """nvidia-smi outlives a sampler that is killed: the next one ends it before it starts its own."""
        try:
            pid = int((self.dir / "gpu.pid").read_text())
            if b"nvidia-smi" in Path(f"/proc/{pid}/cmdline").read_bytes():
                os.kill(pid, signal.SIGTERM)
        except (OSError, ValueError):
            pass

    def smaps(self):
        server = self.machine.server(self.docker) if self.docker.get("readable") else None
        kinds = self.machine.smaps(server["inner"]) if server and server["inner"] else None
        self.logs["smaps"].write(dict(kinds=kinds))

    def run(self):
        """Until DIR/finish is there, or a signal. What fails once is tried again at its next turn."""
        self.cards()
        jobs = [["host", HOST_EVERY_S, 0], ["machine_", MACHINE_EVERY_S, 0], ["metrics", METRICS_EVERY_S, 0],
                ["smaps", SMAPS_EVERY_S, 0]]
        finish = self.dir / "finish"
        while not self.stop.is_set():
            last = finish.exists()
            for job in jobs:
                if last and job[0] == "metrics":
                    continue                     # the server is stopped by now
                if last or time.monotonic() >= job[2]:
                    job[2] = max(job[2] + job[1], time.monotonic()) if job[2] else time.monotonic() + job[1]
                    try:
                        self.once(job[0])
                    except Exception as e:  # noqa: BLE001
                        self.logs["machine"].write(dict(kind="error", what=job[0], error=f"{type(e).__name__}: {e}"))
            if last:
                break
            self.stop.wait(.5)
        if self.gpu:
            self.gpu.terminate()


# ======================================================================= main


def fresh(a):
    if a.cases is None or a.hours is None:
        raise SystemExit("a new run needs --cases and --hours")
    root = Path(a.text_root) if a.text_root else HERE.parents[2]
    cases = json.loads((a.cases / "soak.json").read_text())
    dry = bool(a.dry or cases.get("dry"))
    return dict(version=VERSION, session=os.environ.get("RLLM_SESSION") or time.strftime("rllm-long-%Y%m%dT%H%M%SZ", time.gmtime()),
                planned_s=a.hours * HOUR, dry=dry, scale=a.scale or (20.0 if a.dry else 1.0), seed=a.seed, url=a.url.rstrip("/"),
                cases=str(a.cases.resolve()), text_root=str(root.resolve()), images=a.images, container=a.container,
                counters={}, segments=[])


def main(argv=None, machine=Machine):
    parser = argparse.ArgumentParser(prog="long_soak.py")
    modes = parser.add_subparsers(dest="mode", required=True)
    g = modes.add_parser("run")
    g.add_argument("dir", type=Path)
    g.add_argument("--cases", type=Path, help="a directory with soak.json (soak.py prompts)")
    g.add_argument("--hours", type=float)
    g.add_argument("--url", default="http://127.0.0.1:18082")
    g.add_argument("--text-root", help="the source tree whose files the agents read; default this one")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--container")
    g.add_argument("--images", action="store_true", help="the picture case: needs a server that reads images")
    g.add_argument("--dry", action="store_true", help="a run of minutes: every pause 20 times shorter, not evidence")
    g.add_argument("--scale", type=float)
    s = modes.add_parser("sample")
    s.add_argument("dir", type=Path)
    s.add_argument("--container", required=True)
    s.add_argument("--main", required=True)
    s.add_argument("--peer")
    s.add_argument("--url", default="http://127.0.0.1:18082")
    modes.add_parser("stop").add_argument("dir", type=Path)
    a = parser.parse_args(argv)
    if a.mode == "stop":
        (a.dir / "stop-request").write_text(f"{now():.0f}\n")
        print(f"asked the load of {a.dir} to end; its report will be PARTIAL")
        return 0
    if a.mode == "sample":
        lock = hold(a.dir / "sampler.lock")  # noqa: F841
        (a.dir / "sampler.pid").write_text(str(os.getpid()))
        sampler = Sampler(a.dir, machine(a.container, a.main, a.peer), a.url, os.environ.get("RLLM_SESSION"))
        signal.signal(signal.SIGTERM, lambda *_: sampler.stop.set())
        sampler.run()
        return 0
    a.dir.mkdir(parents=True, exist_ok=True)
    lock = hold(a.dir / "run.lock")  # noqa: F841
    state = State(a.dir / "state.json")
    if state.data is None:
        state.data = fresh(a)
        state.save()
    elif state.data.get("ended"):
        print(f"LONG SOAK: the run of {a.dir} has ended ({state.data['ended']}); nothing to go on with")
        return 0
    os.environ["RLLM_SESSION"] = state.data["session"]
    name = state.data["container"]
    return Load(a.dir, state).run(machine(name).identity() if name else None)


if __name__ == "__main__":
    sys.exit(main())
