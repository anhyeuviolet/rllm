"""The soak: a mixed load against one server for hours, what it measured, and its rules judged by
machine. The rules were written before the first run.

python soak.py prompts DIR                      # in the reference image, with the tokenizer
python soak.py prompts DIR --synthetic FROM     # without one: the IDs of speed.json and
                                                # batch_speed.json in FROM, for the fake server
python soak.py run DIR --cases DIR --expect STATE --seconds N [--scale X] [--seed N] [--url URL]
                   [--watch-every S] [--no-r6] [--dry] [--mtp-off-every N] [--watch-mtp off] [--r6-nodraft]
                   [--pictures] [--api-forms]
python soak.py report DIR --r R --host-rule a|b [--host-limit-mib N --host-flat-mib N
                   --host-level-mib N --host-follow-slope X] [--vllm LOG ... | --gate-elsewhere WHY]
                   [--kv fp8|bf16|fp4|fp4b] [--front-timeout-ms N] [--peer-budget-mib N] [--main-limit-mib N]
                   [--decode-nodraft-judges] [--images on]
python soak.py encoder LOG                      # what the server says of its image encoder (server.sh)
python soak.py host-limit [--images] [FLAG ...] # rule 6: the limit for the store of these server flags
python soak.py short LOG                        # whether a longer run may follow the short one of this report
python soak.py again DIR [--session-file FILE]  # a finished directory by the rules of this file, beside what its report said

The service soak (soak.sh RLLM_SOAK_SERVICE=1) adds, each only when asked:
the key of the service, from NINFER_KEY in the environment and nowhere else, on every request (never
in a row, a log or an error: scrub); `--mtp-off-every N`, every N-th request of the stream of short
prompts with x-rllm-mtp: off, by its turn and not by a random draw, so that the seeds and the turns of
every stream stay as they were; `--watch-mtp off`, the two sentences of the bit watch with that header;
`--main-limit-mib`, the ceiling of the main card (default MAIN_LIMIT_MIB); `--gate-elsewhere`, rule 7
without the hard gate against vLLM, which is said to be judged in another session.

Decode of R6 (the single requests of speed.py) without drafts (`run --r6-nodraft`, default off; the service soak asks for it): with drafts the
two R6 of a soak do not measure the same work, for the cold prompts of each are other texts, so the answers
differ and so does the share of accepted drafts. Each R6 then gets a second pass on the same cases, every
request (the warm-up too) with x-rllm-mtp: off, into r6-start-nodraft.log and r6-end-nodraft.log; its
requests go to the sent file of that R6 and are counted with the others. `report` prints, beside the
decode lines of rule 7 that are not changed, one line a case "decode without drafts: start, end, change",
against the same R6_SLOWER, with its own verdict. They judge rule 7 only with `report
--decode-nodraft-judges` (default off): then they are the judge of the decode and the
lines with drafts are printed with their verdict and do not count; read, the short prompts and the gate are
judged as before. Absent at an end they are NOT JUDGED when they judge, never passed.

Pictures (`run --pictures`, default off, and then nothing changes): a stream of its own beside
the others, a turn of three requests every PICTURE_PAUSE_S (pictures.py: a new picture, the same one asked again, the same
words and size with another picture), and before the first R6 one turn of every kind of question. It draws no number from
the generator of the other streams, and replaces none of their requests: the store is filled by the same text as before,
the pictures add about 2% to the tokens that are read. `report` then has a rule 11, "Pictures": every picture request
answered and every answer right, another picture of the same words and size answered as such, the counters of the encoder. Rule 5 adds to the limit and to the budget of the second
card what the server itself says that its encoder takes (the line "images: read by an encoder on the second card"), and a
server that reads images without that line is a miss. That it reads images is known from elsewhere: `--images on`, the load
of the run, or rllm:image_encoder_up in /metrics.

API forms (`run --api-forms`; default off, and then nothing changes): a stream of its own with what the other streams never ask:
answers forced into JSON, forced calls, /v1/responses, logprobs, penalties, two answers, a limit of the reasoning, a client that
leaves such an answer, and a schema that has to be refused (apiforms.py). One request every FORM_PAUSE_S, the kinds in turn, and
every kind once before the first R6. Like the pictures it draws no number from the generator of the other streams and replaces
none of their requests. `report` then has a rule 12, "API forms": no answer with a broken form, every kind often enough, the
values of the prompt copied in nearly all answers, the counters of the server. Rules 1 to 11 judge the other streams as before;
only the count of the prompts that the server read (rule 4) has these too, two for a request with two answers and none for a
refused one.

Three parts that share nothing but the files of DIR:

- The load (`run`): the streams, each in a thread of its own: long cold prompts
  of 88K, 220K and 255K in turn; an agent loop (a shared head, then turns that add a tool result of
  2K to 30K tokens); four sessions of 86K with 1,024 tokens each; clients that leave while a prompt
  is read (after 1, 2 or 3 chunks), while a restored prompt is seeded, and while an answer is drawn;
  short prompts without a break; the bit watch; R6 at the start and at the end (speed.py http,
  kept prefixes, cold prompts). SOAK PACE estimates the three counts of rule 1 each hour of
  load, or at the end of a load shorter than an hour.
- What it measured (`run` too): every request (requests.jsonl, its token times in stamps.jsonl),
  /metrics and /health every 10 s (metrics.jsonl, the text as the server gave it), every pair of
  the bit watch (watch.jsonl), R6 (r6-start.log, r6-end.log). soak.sh adds the samples of the cards
  and of the host into the same directory (gpu.csv, peer.txt, host.txt, cards.txt,
  anon-loaded.txt, xid.txt, server.log, and memavailable-stop.txt when it stopped the server).
- The rules (`report`): rules 1 to 10, each with its numbers, from the files alone; no
  server is needed. Every rule ends as OK, MISSED, NOT JUDGED (what it needs is not there: never
  taken for OK) or, rule 1 only, NOT ENOUGH LOAD (run again, no conclusion). Exit code: 0 every
  rule OK; 1 a rule MISSED; 3 no rule missed but not enough load; 4 no rule missed, enough load,
  but a rule not judged; 2 the directory could not be read; 5 no rule missed, but the run is no
  evidence: dry, planned shorter than the soak (SOAK_SECONDS), or a watch less
  frequent than every ten minutes. Rows of a dry run (`--dry`, every run of `--synthetic` cases,
  and the small cases of RLLM_SIZE=dry) end the report with `DRY RUN: not evidence`, a short
  one with `SHORT RUN: not evidence`; dry and real rows in one directory are an error (exit
  code 1, `MIXED: dry and real rows`).

The bit watch: every --watch-every seconds the load holds every new request of
every stream and waits until every running one has ended (its last token, or its cut), then reads
/metrics twice 1 s apart, and all counters rllm:front_*_total must be equal. Then the first
sentence (a cold 88K prompt of a range of its own, 128 tokens at temperature 0, end tokens
ignored, no header), /metrics, the second one (the same prompt with X-Rllm-Front: off and
X-Rllm-Prefix: off), /metrics, and the load goes on. `pair_evidence` judges a pair, for `run` (a
pair without evidence of the pipe is sent again with a new prompt, at most 3 times in a row) and
for `report` alike.

Every row has `t` (time.time() when it was written), `session` (RLLM_SESSION, when set) and, in a
dry run, `dry: true`.
"""
import argparse
import contextlib
import datetime
import functools
import hashlib
import http.client
import io
import json
import math
import os
import random
import re
import signal
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from bisect import bisect_left, bisect_right
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import apiforms  # noqa: E402
import front_metrics  # noqa: E402
# The rules of a full store, and their numbers, are those of store_memory.py
# (rule 6): its block size, SHIFT_MIB, thirds and slope, not copies.
import store_memory  # noqa: E402
import pictures  # noqa: E402
import speed  # noqa: E402

# ---- The load. Every rate is a chosen number, not one of a real load.
LONG_SIZES = ("long", "long_220k", "long_255k")       # 88K, 220K, 255K, in turn
LONG_PAUSE_S = 20
LONG_ANSWER = 64
AGENT_RESULT = (2 * speed.BLOCK, 15 * speed.BLOCK)    # a tool result of 2K to 30K tokens
AGENT_TURNS = 8
AGENT_MOST_TOKENS = 200_000
AGENT_PAUSE_S = 2
AGENT_ANSWER = 64
BATCH_SESSIONS = 4                                    # four sessions of 86K at once
BATCH_EVERY_S = 240
# Keep drawing while the fourth session waits for a slot and reads its prompt.
# At 90 tokens/s this takes about 11 s per session, longer during reads.
BATCH_ANSWER = 1024
CANCEL_AT = ("read1", "read2", "read3", "seed", "draw")
CANCEL_PAUSE_S = 20
CANCEL_DRAW_AFTER = 16                                # events of an answer of SHORT_ANSWER
SHORT_PAUSE_S = 1
SHORT_ANSWER = 256
# A chunk of the prompt, tokens (model.rs:67), and how long one takes before any is measured:
# 88K at about 18,000 tok/s.
CHUNK = speed.BLOCK
CHUNK_S = CHUNK / 18_000
# The pictures: the pause between two turns. A turn takes about 2 s (small), 5 s (middle) or 15 s (large) [estimate:
# the largest picture took 6.9 s beside a prompt of 88K], so about one a minute and a large one in five: some 160 tokens
# a second, where the text of the last 24 hours read 11,300.
PICTURE_PAUSE_S = 45
# The API forms: the pause between two requests. They take 1 to 5 s and draw some 100 tokens each [estimate], so about 5 tokens a
# second and one of the four sessions for about a tenth of the time.
FORM_PAUSE_S = 20
# The bit watch: a pair every 10 minutes, 128 tokens at temperature 0, end tokens ignored,
# at most 3 pairs in a row without evidence of the pipe (rule 3).
WATCH_EVERY_S = 600
WATCH_TOKENS = 128
WATCH_TRIES = 3
QUIET_GAP_S = 1
QUIET_TRIES = 30
QUIET_WAIT_S = 1800
# /metrics and /health every 10 s.
SAMPLE_EVERY_S = 10
TAIL_S = 5                                            # time for the body to end after [DONE]
FRONT_HEADER = "X-Rllm-Front"
PREFIX_HEADER = "X-Rllm-Prefix"
MTP_HEADER = "x-rllm-mtp"
# The cold variants: two pairs of the first block swapped (speed.cold swaps one; R6 uses those),
# each stream in a range of its own, so that no two sends share a first block (the variants
# of the bit watch lie in a range of their own).
REGIONS = ("long", "cancel", "watch", "batch")
MIB = 2 ** 20

# ---- The rules, written before the first run.
# Rule 1: the store reaches 95% of its cap and drops old blocks; at least 100 restores then seeded,
# 100 cuts, 50 runs of four sessions at once. A restored prompt is seeded from this many chunks of
# its rest (SEED_MIN_CHUNKS, crates/rllm-runtime/src/model/front.rs).
STORE_FULL = 0.95
# A turn that is read between two chunks of another prompt (--read-order between) is read on the main card and seeds
# nothing. In a soak of 24 hours on the reference machine, before that order, 21% of the 12,238 turns with such a rest
# waited behind another prompt and were short enough to go between: about a fifth of the count at most.
LEAST_SEEDED = 100
LEAST_CUT = 100
LEAST_FOUR = 50
SEED_MIN_CHUNKS = 3
# The load ran at least this share of the length asked for (chosen).
LEAST_LENGTH = 0.99
# The length of the soak, s (6 hours; soak.sh RLLM_SOAK_SECONDS): planned shorter, a
# run is no evidence (exit code 5).
SOAK_SECONDS = 21600
# Rule 4: fell_back and refused together at most 1% of the prompts through the pipe, and at most
# max(2 r N, 3); r from an earlier run, a required argument of `report`.
FRONT_SHARE = 0.01
FRONT_TIMES_R = 2
FRONT_FLOOR = 3
# Rule 5: the main card, the peer card (and its budget printed at the start), and the rise of the
# peer card while no prompt is read, in the last third (64 MiB, chosen).
MAIN_LIMIT_MIB = 46_592
PEER_LIMIT_MIB = 13_141
PEER_RISE_MIB = 64
# Rule 6: soak.sh stops the server below this much MemAvailable, and that is
# a miss of rule 6 (--host-rule a) or a stop without a conclusion (--host-rule b).
MEM_AVAILABLE_STOP_MIB = 8 * 1024
# What the store may take beside its cap, MiB (LIMIT_MIB of store_memory.py, for a cap of 16 GiB: 17,920).
STORE_BESIDE_MIB = store_memory.LIMIT_MIB - store_memory.CAP_MIB
# What images may take in the memory of the host while the load sends one picture at a time, MiB, by the sizes of the server
# itself: the cache of vectors (CACHE_BYTES, crates/rllm-server/src/vision/mod.rs), the decoding of a PNG of 4096 x 4096
# (peak_bytes, crates/rllm-image/src/lib.rs: 24 bytes a pixel, three times the resized pixels, 16 MiB), and the patches and
# vectors that its request holds (10,240 bytes for each of 16,384 tokens).
PICTURES_CACHE_MIB = 256
PICTURE_DECODE_MIB = (24 * 4096 ** 2 + 3 * 16_384 * 32 * 32 * 3) // MIB + 16
PICTURE_HELD_MIB = 16_384 * (4 * 1536 + 2 * 2048) // MIB
PICTURES_HOST_MIB = PICTURES_CACHE_MIB + PICTURE_DECODE_MIB + PICTURE_HELD_MIB
# Rule 7: R6 at the end at most 2% slower than at the start; the short prompts of the last hour
# draw at least 95% of the first hour.
R6_SLOWER = 0.02
SHORT_KEEPS = 0.95
HOUR_S = 3600
# Rule 8: the gaps between tokens while another session reads: p95 of every hour at most 200 ms;
# the longest at most the wait of the server and two steps that read a chunk, measured in the run.
GAP_P95_MS = 200
GAP_STEPS = 2
FRONT_TIMEOUT_MS = 1000                               # --front-timeout-ms of the server, default
# Rule 9: no temperature of a card for more than 60 s in a row.
TEMP_GAP_S = 60
# Rule 11, enough load (chosen before the first run, for 6 hours; 24 hours give about four times what 6 do): requests of each
# size that were answered right, pictures asked again whose blocks came from the store, and swapped pictures (another picture
# of the same words and size while the store held the first).
# The longest time of the load without a new picture request, s, its two ends included: a turn a minute, and a bit watch that holds
# the load for some 45 s, make far less. The counts above say how many pictures there were and not when (review of 2026-12-26).
PICTURE_GAP_S = 600
LEAST_PICTURES = 100
LEAST_PICTURES_KEPT = 100
LEAST_PICTURE_PAIRS = 100
# Rule 12, chosen before the first run. The least answers in full of every kind, for 6 hours as above: a request every 25 s or so
# makes about 65 of each of the 13 kinds, and this is half of that. The longest time without a request: as for the pictures.
LEAST_FORMS = 30
FORM_GAP_S = 600
# The share of the answers that hold what the prompt gave (apiforms.right). It is a share and not every answer, because to copy a
# value is the work of the model and not of the form, and the model that serves is a tuned one that may slip. 11 kinds are asked for
# something, so one of them that is always wrong, as by a prompt that got lost on its way, is 9% of the answers: 95% finds it.
# FORM_SLIPS wrong answers are let go however few there are: in a short run every kind comes four times, and a kind that is always
# wrong is still found.
FORM_RIGHT = 0.95
FORM_SLIPS = 3

COUNTERS_PIPE = ("rllm:front_prompts_total", "rllm:front_tokens_total", "rllm:front_fell_back_total",
                 "rllm:front_seeded_tokens_total")
PASSED = "rllm:front_passed_by_total"


def now():
    return time.time()


def scrub_all(value):
    """The same of every text in lists and dicts."""
    if isinstance(value, dict):
        return {scrub(k): scrub_all(v) for k, v in value.items()}
    return [scrub_all(v) for v in value] if isinstance(value, list) else scrub(value)


def scrub(text):
    """A text without the key of NINFER_KEY in it, for what goes into a row, a log or an error."""
    key = (os.environ.get(speed.KEY_ENV) or "").strip()
    return text.replace(key, "***") if key and isinstance(text, str) else text


# ======================================================================= cases


def cold_pairs(prompt):
    """Where speed.cold may swap: the starts of unequal neighbours in the first block."""
    return [at for at in range(speed.COLD_FROM, min(speed.BLOCK, len(prompt)) - 1, 2) if prompt[at] != prompt[at + 1]]


def variant(prompt, region, n, pairs=None):
    """The n-th cold variant (n from 0) of a stream: two pairs swapped, one of the first half of the
    pairs (a quarter of it for each region) and one of the second half. Two variants of the same
    prompt differ in their first block when (region, n) does, and none is one of speed.cold."""
    pairs = cold_pairs(prompt) if pairs is None else pairs
    half = len(pairs) // 2
    quarter = half // len(REGIONS)
    if quarter < 1:
        raise ValueError(f"the first block has {len(pairs)} pairs to swap, too few")
    second = len(pairs) - half
    if n >= quarter * second:
        raise ValueError(f"out of cold variants: {region} {n} of {quarter * second}")
    i = pairs[REGIONS.index(region) * quarter + n % quarter]
    j = pairs[half + n // quarter]
    out = list(prompt)
    out[i], out[i + 1] = out[i + 1], out[i]
    out[j], out[j + 1] = out[j + 1], out[j]
    return out


def variants_of(prompt):
    """How many cold variants each region has."""
    pairs = cold_pairs(prompt)
    return (len(pairs) // 2 // len(REGIONS)) * (len(pairs) - len(pairs) // 2)


CALLS = ("Read", "Grep", "Bash", "Edit", "Glob", "Write", "Read", "Bash")


def agent_texts(sample):
    """The head of the agent loop in the shape of a request of tools/capture/samples: its system
    prompt and its tools, as text."""
    body = json.loads(Path(sample).read_text(encoding="utf-8"))["body"]
    system = body.get("system")
    if isinstance(system, list):
        system = "\n\n".join(part.get("text", "") for part in system)
    tools = [dict(type="function", function=dict(name=t["name"], description=t.get("description", ""),
                                                 parameters=t.get("input_schema", {})))
             for t in body.get("tools", [])]
    return system or "", tools


def prompts(out, synthetic=None, sample=None, tok=None):
    """speed.json, batch_speed.json and soak.json in `out`."""
    out.mkdir(parents=True, exist_ok=True)
    if synthetic:
        # The IDs of a real tokenizer, from files that speed.py and batch_speed.py wrote before.
        cases = json.loads((synthetic / "speed.json").read_text())
        batch = json.loads((synthetic / "batch_speed.json").read_text())
        for c in cases:
            c["dry"] = True
            # Dry rows are read at the lengths of a dry run (speed.summary): a long case of FROM
            # written at full size is cut to them, or R6 cannot be read.
            if c["name"] in speed.LONG_DRY:
                c["prompt"] = c["prompt"][:speed.LONG_DRY[c["name"]][1]]
        (out / "speed.json").write_text(json.dumps(cases))
        (out / "batch_speed.json").write_text(json.dumps(batch))
        by = {c["name"]: c["prompt"] for c in cases}
        tail = by["code"][-6:]
        doc = by["long_255k"]
        pool = [t for p in batch[-1]["prompts"] for t in p[200:-200]]
        agent = dict(head=doc[:12_000], pool=pool[:40 * speed.BLOCK],
                     calls=[by[name][8:-6] * 2 for name in ("code", "explain", "story")] * 3,
                     close=by["story"][8:12], after=tail)
        dry = True
    else:
        import batch_speed
        tok = tok or speed.tokenizer()
        speed.prompts(out / "speed.json", tok)
        batch_speed.prompts(out / "batch_speed.json", tok)
        cases = json.loads((out / "speed.json").read_text())
        batch = json.loads((out / "batch_speed.json").read_text())
        mark = "@@SOAK@@"
        system, tools = agent_texts(sample or Path(__file__).parents[2] / "capture/samples/req-write-turn1.json")
        whole = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": mark}],
                                        tools=tools or None, add_generation_prompt=True, enable_thinking=False,
                                        tokenize=False)
        before, after = whole.split(mark)
        ids = lambda text: speed.ids_of(tok, text)  # noqa: E731
        pool = speed.long_ids(tok, 7, 40 * speed.BLOCK)
        calls = [ids(f"\n</tool_response><|im_end|>\n<|im_start|>assistant\n<tool_call>\n"
                     f'{{"name": "{name}", "arguments": {{"path": "src/part_{k}.rs"}}}}\n</tool_call><|im_end|>\n'
                     f"<|im_start|>user\n<tool_response>\n") for k, name in enumerate(CALLS)]
        # The head: the system prompt and the tools, the first ask, the first call, the opening of
        # its result. Every turn then adds a result and the next call.
        opening = ids("Đọc mã trong src/ rồi sửa lỗi đếm.<|im_end|>\n<|im_start|>assistant\n<tool_call>\n"
                      '{"name": "Read", "arguments": {"path": "src/main.rs"}}\n</tool_call><|im_end|>\n'
                      "<|im_start|>user\n<tool_response>\n")
        agent = dict(head=ids(before) + opening, pool=pool, calls=calls, close=ids("\n</tool_response>"),
                     after=ids(after))
        # The small cases of RLLM_SIZE=dry (speed.prompts, batch_speed.prompts) make a dry soak.
        dry = any(c.get("dry") for c in cases) or any(c.get("dry") for c in batch)
    soak = dict(dry=dry, agent=agent, short={c["name"]: c["prompt"] for c in cases if c["name"] in speed.SHORT},
                long={c["name"]: c["prompt"] for c in cases if c["name"] in speed.LONG},
                batch=batch[-1]["prompts"])
    if len(soak["batch"]) != BATCH_SESSIONS:
        raise ValueError(f"{len(soak['batch'])} sessions in batch_speed.json, not {BATCH_SESSIONS}")
    (out / "soak.json").write_text(json.dumps(soak))
    for name, p in soak["long"].items():
        print(f"SOAK PROMPT {name} {len(p)} tokens, {variants_of(p)} cold variants a stream")
    print(f"SOAK PROMPT agent head {len(agent['head'])} tokens, a pool of {len(agent['pool'])}; batch "
          f"{[len(p) for p in soak['batch']]}; dry={dry}")


# ======================================================================= the load


class Log:
    """JSON lines, one file, from many threads. Every row gets `t`, `session` and `dry`."""

    def __init__(self, path, dry):
        self.path, self.dry, self.lock = path, dry, threading.Lock()
        self.session = os.environ.get("RLLM_SESSION")
        path.touch()

    def write(self, row):
        row = dict(row)
        row.setdefault("t", now())
        if self.session:
            row["session"] = self.session
        if self.dry:
            row["dry"] = True
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def rows(self):
        # Stop at the last complete row. Let the stream go on while we read.
        with self.lock:
            end = self.path.stat().st_size
        with self.path.open("rb") as f:
            while f.tell() < end:
                yield json.loads(f.readline())


class Gate:
    """Holds every new request while the bit watch runs: `enter` waits while the gate is shut and
    counts the requests under way, `shut` waits until none is."""

    def __init__(self, stop):
        self.cond, self.open, self.running, self.stop = threading.Condition(), True, 0, stop

    @contextlib.contextmanager
    def enter(self, n=1):
        with self.cond:
            while not self.open and not self.stop.is_set():
                self.cond.wait(0.5)
            if self.stop.is_set():
                raise Stopped()
            self.running += n
        try:
            yield
        finally:
            with self.cond:
                self.running -= n
                self.cond.notify_all()

    def shut(self, most_s):
        """Whether every request under way ended within most_s seconds."""
        end = time.monotonic() + most_s
        with self.cond:
            self.open = False
            while self.running and time.monotonic() < end:
                self.cond.wait(0.5)
            return self.running == 0

    def reopen(self):
        with self.cond:
            self.open = True
            self.cond.notify_all()


class Stopped(Exception):
    pass


def hard_close(sock):
    """A reset, not a polite close (tools/api/functional_check.py), also from another thread: the shutdown
    wakes a thread that waits in recv."""
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    except OSError:
        pass
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def ask(url, prompt, max_tokens, seed, temperature=1.0, front=None, prefix=None, cut_s=None, cut_events=None,
        mtp=None):
    """One streamed completion. Returns a dict: status, error, text, pieces, usage, the times of the
    send, of every event, of the cut. `cut_s` resets the connection that many seconds after the
    HTTP 200 response headers, `cut_events` after that many events. The key of NINFER_KEY, when there
    is one, goes with it."""
    u = urllib.parse.urlsplit(url)
    body = dict(model=speed.model_name(), prompt=prompt, max_tokens=max_tokens, seed=seed, stream=True,
                stream_options={"include_usage": True}, ignore_eos=True, temperature=temperature)
    if temperature:
        body.update(top_k=20, top_p=.95, min_p=.05)
    headers = {"Content-Type": "application/json", **speed.key_headers()}
    if front:
        headers[FRONT_HEADER] = front
    if prefix:
        headers[PREFIX_HEADER] = prefix
    if mtp:
        headers[MTP_HEADER] = mtp
    out = dict(status=None, error=None, done=False, text="", pieces=[], usage=None, stamps=[], cut_at=None)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=900)
    lock = threading.Lock()
    timer = None
    out["t"] = now()
    try:
        conn.connect()
        sock = conn.sock

        def cut():
            with lock:
                if not out["done"] and out["cut_at"] is None and "t_end" not in out:
                    out["cut_at"] = now()
                    hard_close(sock)

        def tail_timeout():
            with lock:
                if "t_end" not in out:
                    out["error"] = "stream error: timeout after [DONE]"
                    hard_close(sock)

        conn.request("POST", "/v1/completions", json.dumps(body), headers)
        response = conn.getresponse()
        out["status"] = response.status
        if response.status != 200:
            out["error"] = scrub(response.read(2000).decode(errors="replace"))
            return out
        if cut_s is not None:
            timer = threading.Timer(cut_s, cut)
            timer.daemon = True
            timer.start()
        while True:
            line = response.readline()
            if not line:
                break
            if out["done"]:
                if line not in (b"\n", b"\r\n"):
                    out["error"] = "stream error: nonempty line after [DONE]"
                continue
            if line.strip() == b"data: [DONE]":
                # The cut callback may already be awake when we cancel it.
                with lock:
                    out["done"] = True
                if timer:
                    timer.cancel()
                # On Windows shutdown alone may leave a read waiting on the socket.
                if not response.isclosed():
                    sock.settimeout(TAIL_S)
                # Bound the whole tail, even if blank lines keep coming.
                timer = threading.Timer(TAIL_S, tail_timeout)
                timer.daemon = True
                timer.start()
                continue
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event.get("error") is not None:
                out["error"] = scrub(f"stream error: {event['error']}")
            out["usage"] = event.get("usage") or out["usage"]
            if event.get("choices"):
                out["stamps"].append(now())
                piece = event["choices"][0].get("text", "")
                out["text"] += piece
                out["pieces"].append(piece)
                if cut_events is not None and len(out["pieces"]) >= cut_events:
                    cut()
                    break
    except (OSError, http.client.HTTPException, ValueError) as e:
        if out["done"] and isinstance(e, TimeoutError):
            out["error"] = "stream error: timeout after [DONE]"
        elif out["cut_at"] is None and not out["error"]:
            out["error"] = scrub(f"{type(e).__name__}: {e}")
    finally:
        with lock:
            out["t_end"] = now()
        if timer:
            timer.cancel()
        conn.close()
    return out


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# The seeds of every case in one R6 (speed.http).
R6_SEEDS = 5


def r6_variants(path):
    """How many cold variants one R6 of speed.http takes from the cases of `path`: one for each
    send of a prompt longer than a block, five seeds a case, and the warm-up of the first case."""
    cases = json.loads(Path(path).read_text())
    long = sum(1 for c in cases if len(c["prompt"]) > speed.BLOCK)
    return R6_SEEDS * long + (len(cases[0]["prompt"]) > speed.BLOCK)


def gaps_ms(stamps):
    return [(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])]


class Load:
    def __init__(self, args):
        self.url = args.url.rstrip("/")
        self.dir = args.dir
        self.cases = json.loads((args.cases / "soak.json").read_text())
        self.speed_cases = args.cases / "speed.json"
        self.dry = bool(args.dry or self.cases.get("dry"))
        self.expect = args.expect
        self.scale = args.scale
        self.rng = random.Random(args.seed)
        self.seed = args.seed
        self.watch_every = args.watch_every
        self.t_load_start = now()
        self.stop = threading.Event()
        self.done = threading.Event()
        self.gate = Gate(self.stop)
        self.requests = Log(self.dir / "requests.jsonl", self.dry)
        self.stamps = Log(self.dir / "stamps.jsonl", self.dry)
        self.metrics = Log(self.dir / "metrics.jsonl", self.dry)
        self.watch = Log(self.dir / "watch.jsonl", self.dry)
        self.events = Log(self.dir / "events.jsonl", self.dry)
        self.lock = threading.Lock()
        self.ids = 0
        self.counters = {r: 0 for r in REGIONS}
        self.pairs = {name: cold_pairs(p) for name, p in self.cases["long"].items()}
        self.pairs.update({f"batch{s}": cold_pairs(p) for s, p in enumerate(self.cases["batch"])})
        self.chunk_s = CHUNK_S
        self.errors = []
        # Only when asked (the service soak): neither changes a seed or a turn of any stream.
        self.mtp_off_every = getattr(args, "mtp_off_every", 0) or 0
        self.watch_mtp = getattr(args, "watch_mtp", None)
        # The second pass of each R6, without drafts (--r6-nodraft): only when asked.
        self.r6_nodraft = bool(getattr(args, "r6_nodraft", False))
        # The pictures: only when asked. A generator of their own, so that the seeds of the other streams stay as they were.
        self.pictures = bool(getattr(args, "pictures", False))
        self.picture_rng = random.Random(f"pictures {args.seed}")
        self.picture_serial = 0
        self.picture_turn = 0
        # The API forms: the same.
        self.api_forms = bool(getattr(args, "api_forms", False))
        self.form_rng = random.Random(f"api forms {args.seed}")
        # A key that cannot be sent ends the run here, before any thread, without its value; so does a name of the model.
        speed.key_headers()
        speed.model_name()

    # -- helpers
    def next_id(self):
        with self.lock:
            self.ids += 1
            return self.ids

    def cold(self, region, name, prompt):
        with self.lock:
            n = self.counters[region]
            self.counters[region] += 1
        return variant(prompt, region, n, self.pairs[name]), n

    def sleep(self, s):
        self.stop.wait(s / self.scale)

    def send(self, stream, kind, prompt, max_tokens, *, seed=None, temperature=1.0, front=None, prefix=None,
             cut_s=None, cut_events=None, cancel=None, seeded=False, mtp=None, **extra):
        """A request, its row and its token times. Returns the row. `seeded`: rllm:front_seeded_tokens_total
        is read just before the send and just after the end (seeded_before, seeded_after, at
        t_before, t_after), so that report can tell whether this request seeded the band. `mtp`: the
        value of x-rllm-mtp, also in the row (no field without it)."""
        rid = self.next_id()
        seed = self.rng.randrange(1 << 31) if seed is None else seed
        if mtp:
            extra["mtp"] = mtp
        if seeded:
            extra.update(t_before=now(), seeded_before=seeded_of(text_of(self.url)))
        got = ask(self.url, prompt, max_tokens, seed, temperature, front, prefix, cut_s, cut_events, mtp)
        if seeded:
            extra.update(seeded_after=seeded_of(text_of(self.url)), t_after=now())
        usage = got["usage"] or {}
        stamps = got["stamps"]
        cut = not got["done"] and got["cut_at"] is not None and (not stamps or len(stamps) < max_tokens) and \
            usage.get("completion_tokens") != max_tokens
        row = dict(id=rid, stream=stream, kind=kind, t=got["t"], prompt=len(prompt), max_tokens=max_tokens,
                   seed=seed, front=front, prefix=prefix, status=got["status"], error=got["error"],
                   reported=usage.get("prompt_tokens"), cached=speed.cached_of(usage) if usage else None,
                   tokens=usage.get("completion_tokens"), events=len(stamps), done=got["done"],
                   ttft=(stamps[0] - got["t"]) if stamps else None, t_first=stamps[0] if stamps else None,
                   t_last=stamps[-1] if stamps else None, t_end=got["t_end"], cancel=cancel, cancelled=cut,
                   cut_at=got["cut_at"], cut_phase=None if not cut else ("draw" if stamps else "read"),
                   answer=digest(got["text"]), pieces=digest(json.dumps(got["pieces"])), **extra)
        gaps = gaps_ms(stamps)
        if gaps:
            ordered = sorted(gaps)
            row.update(gap_p95_ms=ordered[95 * (len(ordered) - 1) // 100], gap_max_ms=ordered[-1])
        self.requests.write(row)
        self.stamps.write(dict(id=rid, t0=got["t"], ms=[round((s - got["t"]) * 1e3, 2) for s in stamps]))
        row["text"], row["piece_list"] = got["text"], got["pieces"]
        return row

    def loop(self, name, body):
        """Runs `body` until the end; an error is a row of events.jsonl, and the stream goes on."""
        while not self.stop.is_set():
            try:
                body()
            except Stopped:
                return
            except Exception as e:  # noqa: BLE001: the load goes on, the row says what happened
                self.events.write(dict(kind="error", stream=name, error=scrub(f"{type(e).__name__}: {e}")))
                self.sleep(5)

    # -- the streams
    def long_stream(self):
        turn = [0]

        def one():
            name = LONG_SIZES[turn[0] % len(LONG_SIZES)]
            turn[0] += 1
            prompt, n = self.cold("long", name, self.cases["long"][name])
            with self.gate.enter():
                row = self.send("long", name, prompt, LONG_ANSWER, variant=n)
            if row["status"] == 200 and row["ttft"] and not row["cancelled"]:
                # How long a chunk takes now: what the cuts while reading aim at.
                self.chunk_s = row["ttft"] * CHUNK / len(prompt)
            self.sleep(LONG_PAUSE_S)
        self.loop("long", one)

    def agent_prompt(self, results):
        a = self.cases["agent"]
        out = list(a["head"])
        for k, (start, n) in enumerate(results):
            if k:
                out += a["calls"][k % len(a["calls"])]
            out += a["pool"][start:start + n]
        return out + a["close"] + a["after"]

    def agent_stream(self):
        a = self.cases["agent"]
        conversation = [0]

        def one():
            conversation[0] += 1
            results = []
            for turn in range(AGENT_TURNS):
                n = self.rng.randint(*AGENT_RESULT)
                start = self.rng.randrange(max(1, len(a["pool"]) - n))
                if len(self.agent_prompt(results + [(start, n)])) > AGENT_MOST_TOKENS:
                    break
                results.append((start, n))
                with self.gate.enter():
                    self.send("agent", "turn", self.agent_prompt(results), AGENT_ANSWER, seeded=True,
                              conversation=conversation[0], turn=turn, result=n)
                self.sleep(AGENT_PAUSE_S)
        self.loop("agent", one)

    def batch_stream(self):
        run = [0]

        def one():
            self.sleep(BATCH_EVERY_S)
            if self.stop.is_set():
                return
            run[0] += 1
            prompts = [self.cold("batch", f"batch{s}", p) for s, p in enumerate(self.cases["batch"])]
            rows = [None] * BATCH_SESSIONS
            with self.gate.enter(BATCH_SESSIONS):
                threads = [threading.Thread(target=lambda s=s: rows.__setitem__(
                    s, self.send("batch", f"session{s}", prompts[s][0], BATCH_ANSWER, batch=run[0], session_of=s,
                                 variant=prompts[s][1]))) for s in range(BATCH_SESSIONS)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
        self.loop("batch", one)

    def cancel_stream(self):
        turn = [0]

        def one():
            where = CANCEL_AT[turn[0] % len(CANCEL_AT)]
            turn[0] += 1
            if where.startswith("read"):
                k = int(where[4:])
                prompt, n = self.cold("cancel", "long", self.cases["long"]["long"])
                with self.gate.enter():
                    self.send("cancel", where, prompt, LONG_ANSWER, cut_s=(k + .5) * self.chunk_s, cancel=where,
                              variant=n)
            elif where == "seed":
                # A restored prompt: the head of the agent loop, kept, and a rest of its own of more
                # chunks than seeding needs; cut while the band is seeded.
                a = self.cases["agent"]
                n = 4 * CHUNK + self.rng.randrange(CHUNK)
                start = self.rng.randrange(max(1, len(a["pool"]) - n))
                with self.gate.enter():
                    self.send("cancel", where, self.agent_prompt([(start, n)]), LONG_ANSWER,
                              cut_s=.5 * self.chunk_s, cancel=where)
            else:
                name = speed.SHORT[turn[0] % len(speed.SHORT)]
                with self.gate.enter():
                    self.send("cancel", where, self.cases["short"][name], SHORT_ANSWER, cut_events=CANCEL_DRAW_AFTER,
                              cancel=where)
            self.sleep(CANCEL_PAUSE_S)
        self.loop("cancel", one)

    def short_stream(self):
        turn = [0]

        def one():
            name = speed.SHORT[turn[0] % len(speed.SHORT)]
            # --mtp-off-every N: the N-th, 2N-th ... turn, which walks through every short prompt when N
            # and len(speed.SHORT) share no factor, and is the same share in every hour.
            every = self.mtp_off_every
            mtp = "off" if every and turn[0] % every == every - 1 else None
            turn[0] += 1
            with self.gate.enter():
                self.send("short", name, self.cases["short"][name], SHORT_ANSWER, mtp=mtp)
            self.sleep(SHORT_PAUSE_S)
        self.loop("short", one)

    # -- the pictures
    def picture_send(self, turn, size, api, ask, side, serial, colours, data, prelude):
        """One question about a picture, its row. The row has every field of the rows of `send` that the report reads, so that
        no rule has to know which stream it came from: no event, no first token (the answer is not streamed), and `prompt`
        as the server counted it."""
        width, height = (pictures.DRY_SIZES if self.dry else pictures.SIZES)[size]
        rid = self.next_id()
        got = pictures.ask(self.url, api, data, side, speed.key_headers())
        row = dict(id=rid, stream="picture", kind=f"{size}-{api}-{ask}", t=got["t"], prompt=got["reported"],
                   max_tokens=pictures.MOST_TOKENS, seed=None, front=None, prefix=None, status=got["status"],
                   error=scrub(got["error"]), reported=got["reported"], cached=got["cached"], tokens=got["tokens"], events=0,
                   done=got["done"], ttft=None, t_first=None, t_last=None, t_end=got["t_end"], cancel=None, cancelled=False,
                   cut_at=None, cut_phase=None, answer=digest(got["text"]), pieces=None,
                   turn=turn, size=size, api=api, ask=ask, side=side, want=colours[pictures.SIDES.index(side)],
                   text=scrub(got["text"][:200]), finish=got["finish"], serial=serial, seen=got["seen"],
                   picture_tokens=pictures.tokens_of(width, height), prelude=prelude)
        self.requests.write(row)
        self.stamps.write(dict(id=rid, t0=got["t"], ms=[]))
        return row

    def picture_turn_of(self, size, api, side, prelude=False):
        """A new picture, the same one with the other question, and another picture with the first question."""
        self.picture_turn += 1
        sizes = pictures.DRY_SIZES if self.dry else pictures.SIZES
        colours = list(pictures.COLOURS)
        self.picture_rng.shuffle(colours)
        other_side = pictures.SIDES[1 - pictures.SIDES.index(side)]
        serial = data = None
        for ask in pictures.ASKS:
            if ask != "again":
                if ask == "other":
                    colours = colours[::-1]
                self.picture_serial += 1
                serial = self.picture_serial
                data = pictures.draw(*sizes[size], *colours, serial=serial)
            with self.gate.enter():
                self.picture_send(self.picture_turn, size, api, ask, other_side if ask == "again" else side, serial, colours,
                                  data, prelude)

    def picture_prelude(self):
        """Every kind of question once, before the first R6. So a model or a server that cannot answer one of them is seen at
        once and not after hours; and the cache of vectors of the server is full (four of the largest pictures) before the
        store of prefixes is, which the R6 at the start fills: rule 6 holds the memory outside the store to what it was before
        the store was full, and that cache belongs to it."""
        try:
            for kind in pictures.KINDS:
                self.picture_turn_of(*kind, prelude=True)
        except Stopped:
            return
        except Exception as e:  # noqa: BLE001: rule 11 misses the kinds that were not asked, and the row says why
            self.events.write(dict(kind="error", stream="picture", error=scrub(f"{type(e).__name__}: {e}")))
        print(f"SOAK PICTURES before the load: {self.picture_turn} turns, a new picture each and another", flush=True)

    def picture_stream(self):
        turn = [0]

        def one():
            kind = pictures.turn_kind(turn[0])
            turn[0] += 1
            self.picture_turn_of(*kind)
            self.sleep(PICTURE_PAUSE_S)
        self.loop("picture", one)

    # -- the API forms
    def form_send(self, kind, prelude=False):
        """One request of a kind, its row. It has every field of the rows of `send` that the report reads, as picture_send has: no
        token times, so no gap; `events` 0, those of its stream are `stream_events`; `cancel` None, since rule 1 counts the cuts
        of the stream `cancel` only. `answers`: how many requests the server makes of it."""
        about, seed = apiforms.fact(self.form_rng), self.form_rng.randrange(1 << 31)
        with self.gate.enter():
            rid = self.next_id()
            got = apiforms.ask(self.url, kind, about, seed, speed.key_headers())
            choices = scrub_all(got["choices"])
            row = dict(id=rid, stream="form", kind=kind, t=got["t"], prompt=got["reported"],
                       max_tokens=apiforms.MOST_THINKING if kind in apiforms.THINKING else apiforms.MOST_TOKENS, seed=seed, front=None,
                       prefix=None, status=got["status"], error=scrub(got["error"]), reported=got["reported"], cached=got["cached"],
                       tokens=got["tokens"], events=0, done=got["done"], ttft=None, t_first=None, t_last=None, t_end=got["t_end"],
                       cancel=None, cancelled=got["cut_at"] is not None, cut_at=got["cut_at"], cut_phase=None,
                       answer=digest(json.dumps(choices)), pieces=None, about=about, choices=choices, order=scrub(got["order"]),
                       why=scrub(got["why"]), reasoning=got["reasoning"], stream_events=got["events"],
                       answers=apiforms.ANSWERS if kind == "chat-several" else 1, prelude=prelude)
            self.requests.write(row)
            self.stamps.write(dict(id=rid, t0=got["t"], ms=[]))
        return row

    def form_prelude(self):
        """Every kind once, before the first R6: a server or a model that cannot do one of them is seen at once and not after hours."""
        rows = []
        try:
            for kind in apiforms.KINDS:
                rows.append(self.form_send(kind, prelude=True))
        except Stopped:
            return
        except Exception as e:  # noqa: BLE001: rule 12 misses the kinds that were not asked, and the row says why
            self.events.write(dict(kind="error", stream="form", error=scrub(f"{type(e).__name__}: {e}")))
        broken = [f"{row['kind']}: {why}" for row in rows if (why := apiforms.fault(row))]
        print(f"SOAK FORMS before the load: {len(rows)} of {len(apiforms.KINDS)} kinds asked, {len(broken)} with a fault"
              + "".join(f"; {why}" for why in broken), flush=True)

    def form_stream(self):
        turn = [0]

        def one():
            kind = apiforms.KINDS[turn[0] % len(apiforms.KINDS)]
            turn[0] += 1
            self.form_send(kind)
            self.sleep(FORM_PAUSE_S)
        self.loop("form", one)

    def sampler(self):
        """/metrics and /health every 10 s, as the server gave them, R6 included."""
        while not self.done.is_set():
            self.metrics.write(sample(self.url))
            self.done.wait(SAMPLE_EVERY_S)

    # -- the bit watch
    def watch_stream(self):
        """A pair every --watch-every seconds of the load (one pair every 10 minutes by default), on the
        clock: slot k at t_load_start + k * watch_every. A pair that runs past the next slot
        skips it, and the skip is a row of events.jsonl; report counts the pairs against the slots."""
        pair, slot = [0], [1]

        def one():
            due = self.t_load_start + slot[0] * self.watch_every
            self.stop.wait(max(0.0, due - now()))
            if self.stop.is_set():
                return
            pair[0] += 1
            self.watch_pair(pair[0])
            missed = max(0, math.floor((now() - self.t_load_start) / self.watch_every) - slot[0])
            if missed:
                self.events.write(dict(kind="watch-skipped", after_pair=pair[0], slots=missed))
            slot[0] += 1 + missed
        self.loop("watch", one)

    def watch_pair(self, pair):
        t_shut = now()
        if not self.gate.shut(QUIET_WAIT_S):
            self.watch.write(dict(pair=pair, attempt=0, outcome="busy", t_shut=t_shut, t_close=now(),
                                  why=f"requests still ran after {QUIET_WAIT_S} s"))
            self.gate.reopen()
            return
        try:
            for attempt in range(1, WATCH_TRIES + 1):
                outcome = self.watch_once(pair, attempt, t_shut)
                if outcome != "no-pipe" or self.stop.is_set():
                    break
                t_shut = now()
        finally:
            self.gate.reopen()

    def watch_once(self, pair, attempt, t_shut):
        """One try of a pair, in a quiet window. Returns the outcome of `pair_evidence`."""
        t_open = now()
        quiet = None
        for _ in range(QUIET_TRIES):
            first = text_of(self.url)
            time.sleep(QUIET_GAP_S)
            second = text_of(self.url)
            if quiet_window(first, second):
                quiet = (first, second)
                break
        if quiet is None:
            row = dict(pair=pair, attempt=attempt, outcome="noisy", t_shut=t_shut, t_open=t_open, t_close=now(),
                       why=f"the counters of the front moved, or the server ran or held a request, in each of "
                           f"{QUIET_TRIES} quiet checks")
            self.watch.write(row)
            return "noisy"
        prompt, n = self.cold("watch", "long", self.cases["long"]["long"])
        seed = 4729
        one = self.send("watch", "first", prompt, WATCH_TOKENS, seed=seed, temperature=0, pair=pair, attempt=attempt,
                        mtp=self.watch_mtp)
        after1 = idle_metrics(self.url)
        two = self.send("watch", "second", prompt, WATCH_TOKENS, seed=seed, temperature=0, front="off",
                        prefix="off", pair=pair, attempt=attempt, mtp=self.watch_mtp)
        after2 = idle_metrics(self.url)
        row = dict(pair=pair, attempt=attempt, variant=n, prompt=len(prompt), t_shut=t_shut, t_open=t_open,
                   t_close=now(), requests=[one["id"], two["id"]], expect=self.expect,
                   metrics=dict(quiet1=quiet[0], quiet2=quiet[1], after1=after1, after2=after2),
                   first=answer_of(one), second=answer_of(two))
        verdict = pair_evidence(row)
        row.update(outcome=verdict["outcome"], why=verdict["why"])
        self.watch.write(row)
        return verdict["outcome"]

    # -- R6
    def r6(self, name, cold_first=1):
        """speed.py http with cold prompts, as server.sh runs it with kept prefixes. `cold_first`:
        its first cold variant (speed.py http --cold-first).

        With --r6-nodraft a second pass follows the first, on the same cases, every request with
        x-rllm-mtp: off (r6-NAME-nodraft.log). It takes the variants past those of both ends' plain
        passes, 1 + 2 V at the start and 1 + 3 V at the end (V = r6_variants), so that the plain
        passes keep the variants they always had, and no pass finds what another left in the store.
        Its requests go to the same r6-NAME-sent.jsonl, the warm-up included, and the server counts
        them like any other."""
        path = self.dir / f"r6-{name}.log"
        sent = self.dir / f"r6-{name}-sent.jsonl"
        second = getattr(self, "r6_nodraft", False)
        # Through the class: the tests call this with a stand-in for `self`.
        try:
            error = Load.r6_pass(self, name, path, sent, cold_first)
            if second and not error:
                Load.r6_pass(self, f"{name} without drafts", self.dir / f"r6-{name}-nodraft.log", sent,
                             cold_first + 2 * r6_variants(self.speed_cases), mtp="off", fresh=False)
        finally:
            # Whatever happened, the lines of the sent file are tagged once, after every pass: the evidence of the
            # first pass does not depend on the second.
            Load.r6_tag(self, sent)

    def r6_tag(self, sent):
        """speed.note also records the warm-up. Give the lines of `sent` the tags of the load."""
        try:
            rows = jsonl(sent)
            if rows:
                tags = dict(t=now(), session=os.environ.get("RLLM_SESSION"), dry=self.dry)
                sent.write_text("".join(json.dumps(dict(tags, **row)) + "\n" for row in rows), encoding="utf-8")
        except Exception as e:  # noqa: BLE001: said, and the run goes on
            error = scrub(f"{type(e).__name__}: {e}")
            self.events.write(dict(kind="r6", name="tags of " + sent.name, error=error))
            self.errors.append(f"R6 tags of {sent.name}: {error}")

    def r6_pass(self, name, path, sent, cold_first, mtp=None, fresh=True):
        """One speed.http into `path`, its requests into `sent`. Returns the error, or None. The first pass
        of an R6 makes `sent` (`fresh`); the one after it adds to it. The caller tags the lines."""
        buffer = io.StringIO()
        error = None
        more = dict(mtp=mtp) if mtp else {}
        try:
            if fresh:
                sent.touch(exist_ok=False)
            with contextlib.redirect_stdout(buffer):
                speed.http(self.speed_cases, self.url, "rllm", None, cold_prompts=True,
                           sent=sent, cold_first=cold_first, **more)
        except Exception as e:  # noqa: BLE001: the rows so far are kept, and the error with them
            error = scrub(f"{type(e).__name__}: {e}")
        path.write_text(buffer.getvalue(), encoding="utf-8")
        self.events.write(dict(kind="r6", name=name, error=error))
        if error:
            self.errors.append(f"R6 {name}: {error}")
        print(f"SOAK R6 {name}: {sum(1 for x in buffer.getvalue().splitlines() if x.startswith('R6 '))} rows"
              + (f", {error}" if error else ""), flush=True)
        return error

    def r6_end(self):
        """The R6 at the end. The server kept the variants of the one at the start: this one starts
        past them, or its long prompts would restore what that one read, and not be cold."""
        self.r6("end", cold_first=1 + r6_variants(self.speed_cases))

    def pace(self, elapsed, planned):
        """An estimate from the rows so far. It has no part in the verdict."""
        try:
            requests = list(self.requests.rows())
            seeded, _, _ = restores_seeded(requests)
            fours, runs = batch_runs(requests)
            grew = [value(parsed(s["metrics"]), "rllm:requests_cancelled_total")
                    for s in self.metrics.rows() if s.get("kind") == "sample" and s.get("metrics")]
            _, _, cut = cut_counts(requests, [v for v in grew if v is not None])
            projected = [math.floor(n * planned / elapsed) for n in (seeded, cut, fours)]
            enough = all(n >= need for n, need in zip(projected, (LEAST_SEEDED, LEAST_CUT, LEAST_FOUR)))
            print(f"SOAK PACE after {elapsed:g} s: restored {seeded}, cuts {cut}, four at once {fours} of {runs} runs; "
                  f"at this pace {projected[0]} / {projected[1]} / {projected[2]} in {planned:g} s "
                  f"{'OK' if enough else 'TOO THIN'}", flush=True)
        except Exception as e:  # A bad sample must not stop the load.
            with contextlib.suppress(OSError):
                print(f"SOAK PACE after {elapsed:g} s: unavailable ({e})", flush=True)

    # -- all of it
    def run(self, seconds, r6=True):
        info = dict(kind="run", planned_seconds=seconds, expect=self.expect, scale=self.scale, seed=self.seed,
                    url=self.url, watch_every=self.watch_every, dry=self.dry, t_start=now(),
                    session=os.environ.get("RLLM_SESSION"))
        if self.mtp_off_every:
            info["mtp_off_every"] = self.mtp_off_every
        if self.watch_mtp:
            info["watch_mtp"] = self.watch_mtp
        if self.r6_nodraft:
            info["r6_nodraft"] = True
        if self.pictures:
            info["pictures"] = True
        if self.api_forms:
            info["api_forms"] = True
        (self.dir / "run.json").write_text(json.dumps(info))
        state = front_state(text_of(self.url) or "")
        print(f"SOAK START the server says front_state {state}, expected {self.expect}", flush=True)
        # Enough cold variants for every send of the longest stream at this rate, from the start.
        sends = seconds * self.scale / min(LONG_PAUSE_S, CANCEL_PAUSE_S) + seconds / max(self.watch_every, 1) * WATCH_TRIES
        have = min(variants_of(p) for p in [*self.cases["long"].values(), *self.cases["batch"]])
        if have < 2 * sends:
            raise ValueError(f"{have} cold variants a stream, about {sends:.0f} sends planned")
        sampler = threading.Thread(target=self.sampler, daemon=True)
        sampler.start()
        ended = "done"

        def stop_now(*_):
            nonlocal ended
            ended = "signal"
            self.stop.set()
            self.done.set()
        signal.signal(signal.SIGTERM, stop_now)
        try:
            if self.pictures:
                self.picture_prelude()
            if self.api_forms and not self.stop.is_set():
                self.form_prelude()
            if r6 and not self.stop.is_set():
                self.r6("start")
            info["t_load_start"] = self.t_load_start = now()
            start = time.monotonic()
            streams = [threading.Thread(target=f, daemon=True, name=f.__name__)
                       for f in (self.long_stream, self.agent_stream, self.batch_stream, self.cancel_stream,
                                 self.short_stream, self.watch_stream,
                                 *([self.picture_stream] if self.pictures else []),
                                 *([self.form_stream] if self.api_forms else []))]
            for s in streams:
                s.start()
            hour = HOUR_S
            while hour < seconds:
                if self.stop.wait(max(0, start + hour - time.monotonic())):
                    break
                self.pace(hour, seconds)
                hour += HOUR_S
            self.stop.wait(max(0, start + seconds - time.monotonic()))
            if not self.stop.is_set():
                self.stop.set()
            else:
                ended = ended if ended != "done" else "stopped"
            for s in streams:
                s.join()
            info["t_load_end"] = now()
            if ended == "done" and (0 < seconds < HOUR_S or seconds == hour):
                self.pace(seconds, seconds)
            if r6 and ended == "done":
                self.stop.clear()
                self.r6_end()
        except KeyboardInterrupt:
            ended = "interrupted"
        finally:
            self.stop.set()
            self.done.set()
            sampler.join(15)
            self.metrics.write(sample(self.url, final=True))
            info.update(t_end=now(), ended=ended, errors=self.errors, requests=self.ids)
            (self.dir / "run.json").write_text(json.dumps(info))
        print(f"SOAK END {ended} after {info['t_end'] - info['t_start']:.0f} s, {self.ids} requests", flush=True)
        return 0 if ended == "done" else 1


def text_of(url, timeout=10):
    try:
        with urllib.request.urlopen(url + "/metrics", timeout=timeout) as r:
            return r.read().decode()
    except OSError:
        return None


def seeded_of(text):
    """rllm:front_seeded_tokens_total of a /metrics, None when it was not read."""
    return value(parsed(text), "rllm:front_seeded_tokens_total") if text is not None else None


def sample(url, final=False):
    row = dict(kind="sample", metrics=idle_metrics(url) if final else text_of(url), health=None, health_body=None)
    try:
        with urllib.request.urlopen(url + "/health", timeout=10) as r:
            row["health"], row["health_body"] = r.status, r.read(400).decode(errors="replace")
    except urllib.error.HTTPError as e:
        row["health"] = e.code
    except OSError as e:
        row["health_error"] = f"{type(e).__name__}: {e}"
    return row


def answer_of(row):
    return dict(id=row["id"], status=row["status"], error=row["error"], cached=row["cached"],
                done=row["done"],
                tokens=row["tokens"], reported=row["reported"], text=row["text"], pieces=row["piece_list"])


# ======================================================================= /metrics


def parsed(text):
    return front_metrics.parse(text or "")


def value(m, name, **labels):
    return m.get((name, tuple(sorted(labels.items()))))


def front_state(text):
    """The label of rllm:front_state that is 1, None without those lines."""
    m = parsed(text)
    on = [dict(k[1]).get("state") for k, v in m.items() if k[0] == "rllm:front_state" and v == 1]
    lines = [k for k in m if k[0] == "rllm:front_state"]
    if not lines:
        return None
    return on[0] if len(on) == 1 else f"{len(on)} labels at 1"


def front_counters(m):
    """{key: value} of every counter rllm:front_*_total."""
    return {k: v for k, v in m.items() if k[0].startswith("rllm:front_") and k[0].endswith("_total")}


def quiet_equal(a, b):
    return front_counters(parsed(a)) == front_counters(parsed(b))


# The gauges of crates/rllm-server/src/metrics.rs:216-217 (engine_thread.rs, Worker::gauge): the
# requests the engine runs (a cut request until the engine thread hears the cut, too) and those it
# holds in its queue. front_metrics.py judges its equality only when both are 0, for the same reason.
BUSY = front_metrics.QUIET


def idle(text):
    """Whether /metrics shows the server running and holding no request; a missing gauge is not idle."""
    m = parsed(text)
    return all(value(m, name) == 0 for name in BUSY)


def idle_metrics(url):
    """The last slice may reach us before the engine updates the gauges."""
    end = time.monotonic() + 2
    text = text_of(url, timeout=2)
    while not idle(text):
        if end - time.monotonic() <= .05:
            break
        time.sleep(.05)
        left = end - time.monotonic()
        if left <= 0:
            break
        text = text_of(url, timeout=left) or text
    return text


def quiet_window(a, b):
    """Two reads of /metrics 1 s apart make a quiet window: every counter rllm:front_*_total equal,
    and in both no request running or waiting in the server."""
    return a is not None and b is not None and quiet_equal(a, b) and idle(a) and idle(b)


def delta(before, after):
    """What grew from one /metrics to the next, by (name, labels), counters of the front only."""
    a, b = front_counters(parsed(before)), front_counters(parsed(after))
    return {k: b.get(k, 0) - a.get(k, 0) for k in set(a) | set(b) if b.get(k, 0) != a.get(k, 0)}


def passed(why):
    return (PASSED, (("why", why),))


def pair_evidence(row):
    """Rule 3 for one try of a pair: `bits` same or differ, and `outcome`:
    ok         the first sentence went through the pipe and the second one past it, as the rule says;
    no-pipe    the first one fell back or was refused instead (not a miss: sent again, at most 3);
    wrong      a counter grew in another way, or a cached token: a miss;
    differ     the two answers are not the same, token by token: a miss, always;
    unjudged   the server is not expected to have a live front: only the bits are compared;
    failed     a sentence did not answer with every token;
    noisy, busy  the window did not get quiet: a miss."""
    if row.get("outcome") in ("noisy", "busy"):
        return dict(outcome=row["outcome"], why=row.get("why", ""), bits=None)
    one, two, m = row["first"], row["second"], row["metrics"]
    why = []
    for name, s in (("first", one), ("second", two)):
        if (s["status"] != 200 or s["error"] or s["tokens"] != WATCH_TOKENS or s["reported"] != row["prompt"]
                or len(s["pieces"]) != WATCH_TOKENS or not s.get("done")):
            why.append(f"the {name} sentence: HTTP {s['status']}, {s['tokens']} tokens of {s['reported']}, "
                       f"{len(s['pieces'])} events, [DONE] {s.get('done')}, {s['error'] or 'no error'}")
    if why:
        return dict(outcome="failed", why="; ".join(why), bits=None)
    same = one["text"] == two["text"] and one["pieces"] == two["pieces"]
    if not same:
        at = next((i for i, (a, b) in enumerate(zip(one["pieces"], two["pieces"])) if a != b),
                  min(len(one["pieces"]), len(two["pieces"])))
        return dict(outcome="differ", why=f"the answers part at event {at}", bits="differ")
    if any(m.get(k) is None for k in ("quiet2", "after1", "after2")):
        return dict(outcome="wrong", why="/metrics was not read around the pair", bits="same")
    # The window was quiet only if the server ran and held no request at both of its reads: a request
    # cut by its client may still run in the server, and share the steps of the pair.
    busy = [k for k in ("quiet1", "quiet2") if not idle(m.get(k) or "")]
    if busy:
        return dict(outcome="noisy", bits="same", why=f"{' and '.join(busy)} of the quiet window show requests "
                    f"running or waiting in the server, or no {' and '.join(BUSY)}")
    if row.get("expect", "live") != "live":
        return dict(outcome="unjudged", why=f"the front is expected {row.get('expect')}: no pipe to see", bits="same")
    d1, d2 = delta(m["quiet2"], m["after1"]), delta(m["after1"], m["after2"])
    n = row["prompt"]
    piped = {("rllm:front_prompts_total", ()): 1, ("rllm:front_tokens_total", ()): n}
    past = {passed("off"): 1}
    tokens = ("rllm:front_passed_by_tokens_total", (("why", "off"),))
    # The tokens of the prompt that went past also grow; the rule names the count only.
    d2_core = {k: v for k, v in d2.items() if k != tokens}
    wait = {k for k in d1 if k[0] in ("rllm:front_wait_seconds_total", "rllm:front_waits_total",
                                      "rllm:front_wait_first_seconds_total", "rllm:front_waits_first_total")}
    d1_core = {k: v for k, v in d1.items() if k not in wait}
    cached = (one["cached"], two["cached"])
    if d1_core == piped and d2_core == past and cached == (0, 0):
        return dict(outcome="ok", why=f"+1 prompt and +{n} tokens through the pipe, then +1 past it (off)", bits="same")
    # read_piped counts only chunks completed before Late. A refusal comes before the first chunk.
    through = d1_core.get(("rllm:front_tokens_total", ()), 0)
    fell = {("rllm:front_prompts_total", ()): 1, ("rllm:front_fell_back_total", ()): 1}
    if through:
        fell[("rllm:front_tokens_total", ())] = through
    late = d1_core == fell and 0 <= through < n and through % CHUNK == 0
    refused = {passed("refused"): 1, ("rllm:front_passed_by_tokens_total", (("why", "refused"),)): n}
    if (late or d1_core == refused) and d2_core == past and cached == (0, 0):
        return dict(outcome="no-pipe", why=f"the first sentence fell back or was refused: {show(d1)}", bits="same")
    return dict(outcome="wrong", why=f"first {show(d1)}, second {show(d2)}, cached {cached}", bits="same")


def show(d):
    return ", ".join(f"{k[0].replace('rllm:front_', '')}{dict(k[1]) if k[1] else ''} {v:+g}" for k, v in sorted(d.items())) or "nothing"


# ======================================================================= the report


class Rule:
    def __init__(self, n, title):
        self.n, self.title, self.state, self.lines, self.why = n, title, None, [], []

    def say(self, text):
        self.lines.append(text)

    def miss(self, text):
        self.why.append(text)
        self.state = "MISSED"

    def unjudged(self, text):
        self.why.append(text)
        if self.state is None:
            self.state = "NOT JUDGED"

    def short(self, text):
        self.why.append(text)
        if self.state in (None, "NOT JUDGED"):
            self.state = "NOT ENOUGH LOAD"

    def end(self):
        if self.state is None:
            self.state = "OK"
        return self


def jsonl(path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


class Run:
    """Everything of a result directory."""

    def __init__(self, path):
        self.path = path
        if not (path / "run.json").exists():
            raise ValueError(f"no run.json in {path}")
        self.info = json.loads((path / "run.json").read_text())
        self.requests = jsonl(path / "requests.jsonl")
        metrics = jsonl(path / "metrics.jsonl")
        self.samples = [r for r in metrics if r.get("kind") == "sample"]
        self.watch = jsonl(path / "watch.jsonl")
        self.events = jsonl(path / "events.jsonl")
        stamps = jsonl(path / "stamps.jsonl")
        self.stamps = {}
        for row in stamps:
            i = row["id"]
            self.stamps[i] = row if i not in self.stamps else None
        self.t0 = self.info["t_start"]
        self.t1 = self.info.get("t_end") or max([r["t_end"] for r in self.requests] + [self.t0])
        for s in self.samples:
            s["m"] = parsed(s["metrics"]) if s.get("metrics") else None
        logs = {"requests.jsonl": self.requests, "metrics.jsonl": metrics, "watch.jsonl": self.watch,
                "events.jsonl": self.events, "stamps.jsonl": stamps,
                "run.json": [dict(self.info, t=t) for t in (self.t0, self.info.get("t_end"))]}
        self.r6_sent = {}
        self.r6_missing = []
        for name in ("start", "end"):
            log = path / f"r6-{name}.log"
            sent = path / f"r6-{name}-sent.jsonl"
            logs[log.name] = speed.load(log) if log.exists() else []
            logs[sent.name] = self.r6_sent[name] = jsonl(sent)
            # The second pass of the R6 (soak.py run --r6-nodraft): its requests are in the same sent file,
            # its warm-up too, each with x-rllm-mtp: off, and the server counted them all.
            later = path / f"r6-{name}-nodraft.log"
            extra = 0
            if later.exists():
                logs[later.name] = speed.load(later)
                extra = len(logs[later.name]) + 1
            asked_off = sum(1 for row in logs[sent.name] if row.get("mtp") == "off")
            if log.exists() and (len(logs[sent.name]) != len(logs[log.name]) + 1 + extra or asked_off != extra):
                self.r6_missing.append(sent.name)
        dry = {bool(row.get("dry")) for rows in logs.values() for row in rows}
        self.mixed = len(dry) > 1
        self.dry = True in dry
        session = self.info.get("session")
        self.invalid = []
        if not isinstance(session, str) or not session.strip():
            self.invalid.append("run.json: no session")
        elif os.environ.get("RLLM_SESSION", session) != session:
            self.invalid.append(f"run.json: {session} differs from RLLM_SESSION")
        for name, rows in logs.items():
            if any(not row.get("session") or row["session"] != session for row in rows):
                self.invalid.append(f"{name}: missing session or different from run.json ({session})")
            if any(not isinstance(row.get("t"), (float, int)) or not math.isfinite(row["t"]) for row in rows):
                self.invalid.append(f"{name}: missing or invalid time")
        file = os.environ.get("RLLM_SESSION_FILE")
        if file and not self.invalid:
            self.invalid += speed.same_session([(k, k) for k in logs if logs[k]], file, rows_of=logs.get)
        # soak.sh killed the server below 8 GiB of MemAvailable (rule 6): what fails after that is the
        # stop, not the server. "... at <seconds since 1970>: ..."
        stop = path / "memavailable-stop.txt"
        said = re.search(r" at (\d+(?:\.\d+)?)", stop.read_text()) if stop.exists() else None
        self.stop_t = float(said.group(1)) if said else (self.t0 if stop.exists() else None)

    def before_stop(self, t):
        return self.stop_t is None or (t or 0) < self.stop_t

    def coverage(self, r, name, times, limit, rate=None):
        """Count the gaps at both ends too. Ignore samples after a stop by soak.sh."""
        end = min(self.t1, self.stop_t) if self.stop_t is not None else self.t1
        times = sorted(set(t for t in times if self.t0 <= t <= end))
        edges = [self.t0, *times, end]
        a, b = max(zip(edges, edges[1:]), key=lambda pair: pair[1] - pair[0])
        if not times or b - a > limit:
            r.unjudged(f"{name}: gap {a - self.t0:.2f}..{b - self.t0:.2f} s, at most {limit:g} s")
            return False
        if rate and (len(times) < 2 or len(times) - 1 < rate * (times[-1] - times[0])):
            r.unjudged(f"{name}: {len(times)} samples from {times[0] - self.t0:.2f} to "
                       f"{times[-1] - self.t0:.2f} s, need {rate} a second")
            return False
        return True

    def metrics_coverage(self, r, *names):
        times = (s["t"] for s in self.samples if s["m"] and all(value(s["m"], k) is not None for k in names))
        return self.coverage(r, "/metrics", times, 5 * SAMPLE_EVERY_S)

    def reading(self, which=lambda q: True):
        """Sorted, merged intervals in which some prompt was being read: from its send to its first
        token, or to its cut (a picture: to its answer). (starts, intervals). `which`: of these requests only."""
        self._reading = getattr(self, "_reading", None) or {}
        if which not in self._reading:
            spans = sorted((r["t"], r["t_first"] or r["cut_at"] or r["t_end"]) for r in self.requests if which(r))
            merged = []
            for a, b in spans:
                if merged and a <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            self._reading[which] = ([x[0] for x in merged], merged)
        return self._reading[which]

    def series(self, name, **labels):
        return [(s["t"], value(s["m"], name, **labels)) for s in self.samples if s["m"] is not None]

    def last(self, name, **labels):
        found = [v for _, v in self.series(name, **labels) if v is not None]
        return found[-1] if found else None


def overlaps(reading, a, b):
    """Whether (a, b) overlaps an interval of `reading`, (starts, merged intervals)."""
    starts, merged = reading
    i = bisect_right(starts, b)
    return i > 0 and merged[i - 1][1] > a


def is_picture(q):
    return q["stream"] == "picture"


def is_form(q):
    return q["stream"] == "form"


def is_not_form(q):
    return not is_form(q)


def is_text(q):
    """A prompt of the streams that measure text: neither a picture nor an API form."""
    return not is_picture(q) and not is_form(q)


def prompts_of(q):
    """How many prompts the server read for a request, as its counters have it: one, but of the API forms one for each of `n`
    answers, and none for one that was refused before it came to the engine."""
    if not is_form(q):
        return 1
    return 0 if q["status"] is not None and 400 <= q["status"] < 500 else q["answers"]


def successful(q):
    return q["status"] == 200 and not q["error"] and not q["cancelled"]


def left_at_the_end(q):
    """A client that means to leave did so with every token in hand, before the usage or the [DONE] came: that is no
    cut for the row, and nothing failed either."""
    return (q.get("cut_at") is not None and not q["cancelled"] and not q.get("done") and q["status"] == 200 and not q["error"]
            and q["tokens"] in (None, q["max_tokens"]) and q["reported"] in (None, q["prompt"]))


def batch_runs(requests, r=None):
    """Count every batch number, even when none of its sessions finished."""
    batches = {}
    for q in requests:
        if q["stream"] == "batch":
            batches.setdefault(q["batch"], []).append(q)
    sessions = set(range(BATCH_SESSIONS))
    counted = 0
    for batch, rows in sorted(batches.items()):
        full = [q for q in rows if successful(q) and q["tokens"] == q["max_tokens"]]
        gap = None
        if len(full) == BATCH_SESSIONS:
            rows = full
        if (len(rows) == BATCH_SESSIONS and {q.get("session_of") for q in rows} == sessions
                and all(q.get("t_first") is not None and q.get("t_last") is not None for q in rows)):
            gap = max(q["t_first"] for q in rows) - min(q["t_last"] for q in rows)
        if len(full) == BATCH_SESSIONS and gap is not None and gap < 0:
            counted += 1
        elif r is not None:
            detail = "gap unavailable" if gap is None else f"last first token minus first last token {gap:.3f} s"
            r.say(f"batch {batch}: {detail}" + (" (incomplete answers)" if len(full) != BATCH_SESSIONS else ""))
    if r is not None:
        r.say(f"batch: {len(batches)} runs, {counted} counted")
    return counted, len(batches)


def rule1(run, r):
    covered = run.metrics_coverage(r, "rllm:prefix_cache_bytes", "rllm:prefix_cache_blocks",
                                   "rllm:prefix_cache_cap_bytes")
    m = run.series("rllm:prefix_cache_bytes")
    cap = run.last("rllm:prefix_cache_cap_bytes")
    blocks = [v for _, v in run.series("rllm:prefix_cache_blocks") if v is not None]
    if not m or cap is None or not any(v is not None for _, v in m):
        r.unjudged("no rllm:prefix_cache_bytes and _cap_bytes in /metrics")
    else:
        top = max(v for _, v in m if v is not None)
        dropped = any(b < a for a, b in zip(blocks, blocks[1:]))
        r.say(f"store peak {top / MIB:.0f} MiB of a cap of {cap / MIB:.0f} ({top / cap * 100 if cap else 0:.1f}%, "
              f"at least {STORE_FULL * 100:.0f}%); dropped old blocks: {'yes' if dropped else 'no'}")
        if covered and (not cap or top < Decimal(str(STORE_FULL)) * int(cap)):
            r.short(f"the store reached {top / MIB:.0f} MiB, less than {STORE_FULL * 100:.0f}% of {cap / MIB:.0f}")
        if covered and not dropped:
            r.short("the store never dropped a block")
    seeded, eligible, notes = restores_seeded(run.requests)
    cut = cuts(run, r)
    fours, _ = batch_runs(run.requests, r)
    r.say(f"restored and seeded {seeded} (agent turns with a rest of {SEED_MIN_CHUNKS} chunks or more: "
          f"{eligible}; {notes}), at least {LEAST_SEEDED}; cut {cut}, at least {LEAST_CUT}; four "
          f"sessions at once {fours}, at least {LEAST_FOUR}")
    between = read_between(run)
    if between:
        r.say(f"{between:.0f} prompts of all streams were read between two chunks of another: a turn among them seeds nothing")
    for got, least, what in ((seeded, LEAST_SEEDED, "restores then seeded"),
                             (fours, LEAST_FOUR, "runs of four sessions")):
        if got < least:
            r.short(f"{got} {what}, at least {least}")
    if covered and cut < LEAST_CUT:
        r.short(f"{cut} cuts, at least {LEAST_CUT}")
    planned = run.info.get("planned_seconds")
    start = run.info.get("t_load_start") or run.t0
    end = run.info.get("t_load_end") or run.t1
    ran = end - start
    r.say(f"the load ran {ran:.0f} s of {planned} ({run.info.get('ended', 'no end written')})")
    if planned and end < start + LEAST_LENGTH * planned:
        r.short(f"the load ran {ran:.0f} s of {planned}")


def read_between(run):
    """How many prompts the engine read between two chunks of another in the run, None without the counter."""
    n = [v for _, v in run.series(front_metrics.BETWEEN) if v is not None]
    return n[-1] - n[0] if n else None


def cut_counts(requests, grew):
    rows = [q for q in requests if q["cancelled"] and q.get("cancel")]
    seed = sum(1 for q in rows if q["cancel"] == "seed")
    # The server counts the clients that left an API form as well: those are no cuts of this rule.
    server = grew[-1] - grew[0] - sum(q["cancelled"] for q in requests if is_form(q)) if grew else 0
    return rows, seed, int(max(0, min(len(rows) - seed, server - seed)))


def cuts(run, r):
    """Rule 1, 100 cuts: the cuts that were measured. Returns how many count.

    What the client measures of a cut is where its answer was: before the first token (`read`) or
    after some tokens (`draw`), and how long after the send. Where the server was in the prompt is
    not measured: the stream of /v1/completions carries no event before the first token, and every
    counter of /metrics is of all prompts together, so "after 1, 2, 3 chunks" is the aim of the cut,
    timed by an estimate, and a cut before the first token may even land while the prompt waits in
    the queue of the engine. "While the band is seeded" cannot be made by a client at all: the
    engine thread hears a cut only between two steps, and the seed lies inside one step (its read).
    Those cuts are not counted.

    A cut counts once the server saw it: the count is at most the growth of
    rllm:requests_cancelled_total over the run, less the cuts aimed at the seed."""
    grew = [v for _, v in run.series("rllm:requests_cancelled_total") if v is not None]
    rows, seed, counted = cut_counts(run.requests, grew)
    by = {}
    for q in rows:
        by.setdefault((q["cancel"], q["cut_phase"]), []).append(q["cut_at"] - q["t"])
    for (aim, phase), after in sorted(by.items()):
        where = {"read": "before the first token", "draw": "after a token"}.get(phase, phase)
        r.say(f"cut aimed at {aim}, {where}: {len(after)}, {min(after):.2f}..{max(after):.2f} s after the send")
    r.say("cut: the chunk that the server read at a cut is not measured (no event before the first token, "
          "/metrics counts every prompt together); a cut before the first token may land in the queue")
    if seed:
        r.say(f"cut aimed at the seed of the band: the case cannot be made (the engine thread hears a cut only "
              f"between steps, the seed is inside one); {seed} such cuts are not counted")
    client = len(rows) - seed
    passed = [v for _, v in run.series(PASSED, why="cancelled") if v is not None]
    if not grew:
        r.unjudged("no rllm:requests_cancelled_total in /metrics: no cut is known to have reached the server")
        return 0
    run.metrics_coverage(r, "rllm:requests_cancelled_total")
    server = grew[-1] - grew[0]
    left = sum(q["cancelled"] for q in run.requests if is_form(q))
    r.say(f"cuts: {client} measured by the client (not aimed at the seed), the server cancelled {server:g} "
          f"(rllm:requests_cancelled_total{f', {left} of them API forms that a client left' if left else ''}), counted {counted}; prompts the front counted as cancelled before the "
          f"band answered: {passed[-1] - passed[0] if passed else '?'}")
    return counted


def restores_seeded(requests):
    """Rule 1, restores then seeded: agent turns that were restored with a rest of SEED_MIN_CHUNKS
    chunks or more, and that made rllm:front_seeded_tokens_total grow between the reads just before
    their send and just after their end. The counter is the server's: a turn counts only when no
    other request that restores (another agent turn, a cut of the stream `cancel` aimed at the seed)
    ran in that span, so that the growth is its own. (count, eligible, what was left out)"""
    eligible = [q for q in requests if q["stream"] == "agent" and successful(q) and (q["cached"] or 0) > 0
                and math.ceil((q["prompt"] - q["cached"]) / CHUNK) >= SEED_MIN_CHUNKS]
    restoring = [q for q in requests if q["stream"] == "agent" or q.get("cancel") == "seed"]
    count = unread = shared = flat = 0
    for q in eligible:
        a, b, s0, s1 = q.get("t_before"), q.get("t_after"), q.get("seeded_before"), q.get("seeded_after")
        if None in (a, b, s0, s1):
            unread += 1
        elif any(o["id"] != q["id"] and o["t"] < b and (o["t_end"] or o["t"]) > a for o in restoring):
            shared += 1
        elif s1 > s0:
            count += 1
        else:
            flat += 1
    notes = (f"seeded tokens grew around {count}, not around {flat}; {shared} beside another request that "
             f"restores and {unread} without the reads of /metrics around them are not counted")
    return count, len(eligible), notes


def rule2(run, r):
    run.metrics_coverage(r, "rllm:requests_failed_total")
    failed = run.series("rllm:requests_failed_total")
    values = [v for _, v in failed if v is not None]
    if not values:
        r.unjudged("no rllm:requests_failed_total in /metrics")
    else:
        r.say(f"requests_failed_total {values[-1]:g} at the end, at most {max(values):g}")
        if max(values) != 0:
            r.miss(f"rllm:requests_failed_total {max(values):g}")
    if not run.requests:
        r.unjudged("no requests")
    requests = [q for q in run.requests if run.before_stop(q["t_end"])]
    if len(requests) < len(run.requests):
        r.say(f"{len(run.requests) - len(requests)} requests that ended after soak.sh stopped the server "
              f"at {run.stop_t - run.t0:.0f} s are not counted")
    shown = [q for q in requests if is_picture(q)]
    if shown:
        r.say(f"{len(shown)} of the requests carry a picture: rule 11 judges their answers")
    formed = sum(map(is_form, requests))
    if formed:
        r.say(f"{formed} of the requests are API forms: rule 12 judges their answers")
    late = sum(map(left_at_the_end, requests))
    if late:
        r.say(f"{late} clients left with every token in hand, before the [DONE]: neither cut nor failed")
    bad = [q for q in requests if not q["cancelled"] and is_text(q) and not left_at_the_end(q) and
           (q["status"] != 200 or q["error"] or not q.get("done") or q["tokens"] != q["max_tokens"]
            or q["reported"] != q["prompt"])]
    r.say(f"{len(requests)} requests, {sum(q['cancelled'] for q in requests)} cut on purpose, "
          f"{len(bad)} that did not answer 200 with every token")
    for q in bad[:5]:
        r.miss(f"request {q['id']} ({q['stream']} {q['kind']}): HTTP {q['status']}, {q['tokens']} of "
               f"{q['max_tokens']} tokens, {q['reported']} of {q['prompt']} read, [DONE] {q.get('done')}, "
               f"{q['error'] or 'no error'}")
    if len(bad) > 5:
        r.miss(f"and {len(bad) - 5} more")
    for e in run.events:
        if e.get("kind") == "error" and run.before_stop(e.get("t")):
            r.miss(f"the stream {e['stream']} failed: {e['error']}")


def rule3(run, r, expect):
    pairs = {}
    for w in run.watch:
        pairs.setdefault(w["pair"], []).append(w)
    if not pairs:
        r.unjudged("no pair of the bit watch")
        return
    by = {}
    others = [q for q in run.requests if q["stream"] != "watch"]
    for pair, tries in sorted(pairs.items()):
        tries.sort(key=lambda w: w["attempt"])
        out = [pair_evidence(w) for w in tries]
        for w, o in zip(tries, out):
            by[o["outcome"]] = by.get(o["outcome"], 0) + 1
            if o["outcome"] in ("differ", "wrong", "failed", "noisy", "busy"):
                r.miss(f"pair {pair} try {w['attempt']}: {o['outcome']}, {o['why']}")
            # Nothing else in the window: no request under way when it opened, none sent in it.
            a, b = w.get("t_open", w.get("t_shut")), w["t_close"]
            inside = [q["id"] for q in others if q["t"] < b and (q["t_end"] or q["t"]) > a]
            if inside:
                r.miss(f"pair {pair} try {w['attempt']}: requests {inside[:5]} ran in the quiet window "
                       f"{a:.1f}..{b:.1f}")
        if out[-1]["outcome"] == "no-pipe":
            if len(out) >= WATCH_TRIES:
                r.miss(f"pair {pair}: {len(out)} tries in a row without evidence of the pipe")
            elif run.info.get("ended") == "done":
                r.miss(f"pair {pair}: no evidence of the pipe and not sent again ({len(out)} tries)")
    lengths = [w["t_close"] - w.get("t_shut", w["t_close"]) for w in run.watch]
    r.say(f"{len(pairs)} pairs, {len(run.watch)} tries: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items()))
          + f"; windows {min(lengths):.1f}..{max(lengths):.1f} s long")
    # 3.4: a pair every watch_every seconds of the load, the slots after its start and before its
    # end. A pair counts when its last try answered the rule: evidence of the pipe, or (a server
    # not expected live) its bits compared.
    every = run.info.get("watch_every")
    # The streams may take minutes to drain after the last slot.
    ran = run.info.get("planned_seconds")
    if not every or every <= 0 or not math.isfinite(every) or not ran or ran <= 0 or not math.isfinite(ran):
        r.unjudged("run.json needs watch_every and planned_seconds to count the slots")
    else:
        expected = math.ceil(Decimal(str(ran)) / Decimal(str(every))) - 1
        answered = sum(1 for tries in pairs.values() if pair_evidence(tries[-1])["outcome"] in ("ok", "unjudged"))
        r.say(f"{answered} pairs answered, {expected} expected: one every {every:g} s of {ran:.0f} s of load")
        if answered < expected:
            r.short(f"{answered} pairs answered, {expected} expected (one every {every:g} s of {ran:.0f} s of load)")
    if expect != "live":
        r.unjudged(f"the front is expected {expect}: the bits were compared, the pipe was not seen")


def front_counts(run, r):
    """The prompts that the server counted against those that were sent. The server subtracts its own warm-up. Each R6 sends one more than it
    times."""
    def check(where, m, sent):
        if sent > known:
            r.unjudged(f"PIPE COUNT {where}: a request got no HTTP status, cannot tell whether it was counted")
            return
        if not m or any(value(m, name) != 0 for name in BUSY):
            r.unjudged(f"PIPE COUNT {where}: no quiet /metrics")
            return
        n = value(m, front_metrics.PROMPTS)
        reasons = [v for (name, _), v in m.items() if name == PASSED]
        if n is None or any(passed(why) not in m for why in front_metrics.REASONS if why not in front_metrics.ADDED):
            r.unjudged(f"PIPE COUNT {where}: missing front_prompts_total or passed_by")
            return
        if n + sum(reasons) != sent:
            r.miss(f"PIPE COUNT {where}: {n:g} through the pipe and {sum(reasons):g} past it, {sent} sent")
        elif where == "end":
            r.say(f"PIPE COUNT end: {n:g} through the pipe and {sum(reasons):g} past it, {sent} sent")

    start, end = (len(run.r6_sent[k]) for k in ("start", "end"))
    if run.r6_missing:
        r.unjudged(f"PIPE COUNT: expected the R6 requests and warm-up in {', '.join(run.r6_missing)}")
        return
    if run.info.get("requests", len(run.requests)) != len(run.requests):
        r.unjudged("PIPE COUNT: requests.jsonl and run.json disagree on the number sent")
        return
    # The send of every prompt that the server read: a request with two answers is there twice, a refused one not at all.
    times = sorted(q["t"] for q in run.requests for _ in range(prompts_of(q)))
    # Only counts before the first lost status are still known, including within a pair.
    unknown = min((q["t"] for q in run.requests if q["status"] is None), default=None)
    known = start + bisect_left(times, unknown) if unknown is not None else math.inf
    by_id = {q["id"]: q for q in run.requests}
    if len(by_id) != len(run.requests):
        r.unjudged("PIPE COUNT: duplicate request ids")
        return
    windows = 0
    for w in run.watch:
        if not w.get("metrics") or not run.before_stop(w["t_close"]):
            continue
        where = f"pair {w['pair']} try {w['attempt']}"
        before = start + bisect_left(times, w["t_open"])
        ids = w.get("requests", [])
        pair = [by_id.get(i, {}) for i in ids]
        if ([q.get("kind") for q in pair] != ["first", "second"]
                or any(q.get("stream") != "watch" or q.get("pair") != w["pair"]
                       or q.get("attempt") != w["attempt"] for q in pair)):
            r.unjudged(f"PIPE COUNT {where}: missing requests of the watch")
            continue
        windows += 1
        for key, extra in (("quiet1", 0), ("quiet2", 0), ("after1", 1), ("after2", 2)):
            check(f"{where} {key}", parsed(w["metrics"].get(key)), before + extra)
    r.say(f"PIPE COUNT: {windows} watch windows")
    last = max([run.t0] + [q["t_end"] for q in run.requests] + [q.get("t") or run.t0 for q in run.r6_sent["end"]])
    if not run.samples or run.stop_t is not None or run.samples[-1]["t"] < last:
        r.unjudged("PIPE COUNT: no final sample after the requests")
        return
    m = run.samples[-1]["m"] or {}
    check("end", m, start + len(times) + end)
    tokens = value(m, "rllm:front_tokens_total")
    past = {why: value(m, "rllm:front_passed_by_tokens_total", why=why) for why in front_metrics.REASONS}
    # A server from before such a reason has no line for it.
    past = {why: n for why, n in past.items() if n is not None or why not in front_metrics.ADDED}
    if tokens is None or None in past.values() or not tokens + sum(past.values()):
        r.say("PIPE SHARES: token shares not measured")
    else:
        total = tokens + sum(past.values())
        r.say(f"PIPE SHARES passed_by shares of {total:g} tokens: " +
              " ".join(f"{why}={n / total:.2%}" for why, n in past.items()))


def rule4(run, r, expect, ratio):
    run.metrics_coverage(r, "rllm:front_prompts_total", "rllm:front_fell_back_total",
                         "rllm:front_deaths_total", "rllm:front_hangs_total")
    states = [(s["t"], front_state(s["metrics"])) for s in run.samples if s.get("metrics")]
    if not states or all(st is None for _, st in states):
        r.unjudged("no rllm:front_state in /metrics")
    else:
        other = [(t, st) for t, st in states if st is not None and st != expect]
        if any(st is None for _, st in states):
            r.unjudged("missing front_state in /metrics")
        r.say(f"front_state {expect} in {sum(st == expect for _, st in states)} of {len(states)} samples")
        for t, st in other[:3]:
            r.miss(f"front_state {st} at {t - run.t0:.0f} s, expected {expect}")
    deaths, hangs = run.last("rllm:front_deaths_total"), run.last("rllm:front_hangs_total")
    if deaths is None or hangs is None:
        r.unjudged("no rllm:front_deaths_total and rllm:front_hangs_total in /metrics")
    else:
        r.say(f"deaths {deaths:g}, hangs {hangs:g}")
        if deaths or hangs:
            r.miss(f"the front died {deaths:g} times, hung {hangs:g} times")
    n = run.last("rllm:front_prompts_total")
    fell, refused = run.last("rllm:front_fell_back_total"), run.last(PASSED, why="refused")
    if n is None or fell is None or refused is None:
        r.unjudged("no rllm:front_prompts_total, _fell_back_total or passed_by{why=\"refused\"} in /metrics")
    else:
        most = min(Decimal(str(FRONT_SHARE)) * int(n),
                   max(FRONT_TIMES_R * Decimal(str(ratio)) * int(n), FRONT_FLOOR))
        r.say(f"fell_back {fell:g} and refused {refused:g} of N={n:g} prompts through the pipe: {fell + refused:g}, "
              f"at most {most:.1f} (1% of N {FRONT_SHARE * n:.1f}, max(2 r N, 3) with r={ratio:g}: "
              f"{max(FRONT_TIMES_R * ratio * n, FRONT_FLOOR):.1f})")
        if fell + refused > most:
            r.miss(f"fell_back and refused {fell + refused:g}, at most {most:.1f}")
    # Information: what the order of reading did.
    between, held = read_between(run), run.last("rllm:prompt_held_up_seconds_max")
    if between is not None:
        r.say(f"prompts read between two chunks of another: {between:.0f} ({front_metrics.BETWEEN})")
    if held is not None:
        r.say(f"the longest that others held one prompt up: {held:.2f} s (rllm:prompt_held_up_seconds_max)")
    if expect != "live":
        r.unjudged(f"the front is expected {expect}: rule 4 is of a live front")
    else:
        front_counts(run, r)


def smi_time(text, offset=None):
    """Seconds since 1970 of a timestamp of nvidia-smi ("2026/12/20 05:51:04.123"), which is the
    local time of the host that took it, without a zone: `offset` is the UTC offset of that host
    ("+0700", cards.txt of soak.sh), or None for the local time of this one. None when `text` is no
    timestamp (a line cut off at the end of a file that is still written, a header)."""
    found = SMI_TIME.match(text.strip())
    if not found:
        return None
    *whole, part = found.groups()
    try:
        d = datetime.datetime(*map(int, whole), int((part or "0").ljust(6, "0")[:6]), tzinfo=zone(offset))
    except ValueError:
        return None
    return d.timestamp()


SMI_TIME = re.compile(r"(\d{4})/(\d\d)/(\d\d) (\d\d):(\d\d):(\d\d)(?:\.(\d+))?$")


@functools.lru_cache(maxsize=None)
def zone(offset):
    return None if offset is None else datetime.datetime.strptime(offset, "%z").tzinfo


def gpu_rows(path, offset):
    """{uuid: [(t, memory MiB, temperature)]} of gpu.csv, the lines of nvidia-smi as it wrote them:
    timestamp, uuid, memory.used, temperature.gpu, ... The time is the one nvidia-smi took the
    sample at, not when its line reached the file (soak.sh)."""
    out = {}
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 4:
            continue
        t = smi_time(f[0], offset)
        if t is None:
            continue
        out.setdefault(f[1], []).append((t, number(f[2]), number(f[3])))
    return out


def density(path, least_rate, most_gap, until=None, offset=None, start=None, most_start=None):
    """Whether a series of nvidia-smi (timestamp first, as -lms writes it) is as dense as it was
    asked: at least `least_rate` lines a second over its span, no gap longer than `most_gap`
    seconds, counting the gap from its last line to `until` (default now: nvidia-smi still writes).
    Count the first gap too when the sampler's start is known. (ok, what to print)"""
    times = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split(",")
        t = smi_time(fields[0], offset)
        if len(fields) == 2 and t is not None and number(fields[1]) is not None:
            times.append(t)
    until = now() if until is None else until
    if len(times) < 2:
        return False, f"{Path(path).name}: {len(times)} lines with a timestamp and memory"
    span = times[-1] - times[0]
    rate = (len(times) - 1) / span if span > 0 else math.inf
    ends = times + [max(until, times[-1])]
    gap = max(b - a for a, b in zip(ends, ends[1:]))
    said = (f"{Path(path).name}: {len(times)} lines over {span:.1f} s, {rate:.1f} a second (at least {least_rate:g}), "
            f"the longest gap {gap:.2f} s (at most {most_gap:g}, up to {until - times[-1]:.2f} s ago)")
    if start is not None:
        first = times[0] - start
        limit = most_gap if most_start is None else most_start
        said += f", first sample after {first:.2f} s (at most {limit:g})"
        if first > limit:
            return False, said
    return rate >= least_rate and gap <= most_gap, said


def smi_offset(run, r):
    """The UTC offset of the host that sampled the cards (cards.txt), or None, which `r` is told."""
    offset = cards(run).get("utc_offset")
    try:
        datetime.datetime.strptime(offset or "", "%z")
        return offset
    except ValueError:
        r.unjudged(f"cards.txt has no utc_offset of the host ({offset!r}): the times of nvidia-smi cannot be read")
        return None


def number(text):
    try:
        n = float(text)
        return n if math.isfinite(n) else None
    except ValueError:
        return None


def cards(run):
    out = {}
    path = run.path / "cards.txt"
    if path.exists():
        for line in path.read_text().split():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k] = v
    return out


def budget(run, given):
    if given is not None:
        return given, "given"
    log = run.path / "server.log"
    if log.exists():
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("front budget:"):
                words = line.replace(",", "").split()
                for a, b in zip(words, words[1:]):
                    if a.isdigit() and b == "MiB":
                        return int(a), "server.log"
    return None, "no line 'front budget:' in server.log"


# What the server says once at its start (Plan::line, crates/rllm-server/src/vision/setup.rs), and what the encoder took when it
# was loaded (card.rs).
ENCODER = re.compile(r"^images: read by an encoder on the (second|main) card \(card \d+[^)]*\)[^:]*: it takes (\d+) MiB "
                     r"\((\d+) MiB of weights, (\d+) MiB of work\)(?:, (\d+) MiB of the (\d+) MiB of --front-reserve-mib are left)?")
ENCODER_TOOK = re.compile(r"^images: the encoder took (\d+) MiB of card")
IMAGES_REFUSED = re.compile(r"^images: refused \((.*)\)")


def encoder(log):
    """What a log says of the image encoder: dict(where="second", "main", "refused" or None without such a line, mib of the second
    card, took, said, wrong). `wrong`: the numbers of the line do not add up, so none of them can be used."""
    out = dict(where=None, mib=0, took=None, said=None, wrong=None)
    if not Path(log).exists():
        return out
    for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
        found = ENCODER.match(line)
        if found and out["where"] is None:
            total, weights, work = map(int, found.group(2, 3, 4))
            out.update(where=found.group(1), said=line)
            # Each number is rounded up to a MiB by itself.
            if not 0 <= weights + work - total <= 1 or not total:
                out["wrong"] = f"{weights} of weights and {work} of work are not {total} MiB"
            if found.group(1) == "second":
                out["mib"] = total
                left, reserve = found.group(5, 6)
                if left is None or int(reserve) - total != int(left):
                    out["wrong"] = f"{reserve} of reserve less {total} are not {left} MiB"
        elif IMAGES_REFUSED.match(line) and out["where"] is None:
            out.update(where="refused", said=line)
        elif (found := ENCODER_TOOK.match(line)) and out["took"] is None:
            out["took"] = int(found.group(1))
    return out


def reads_images(run, a=None):
    """Why the server of the run is known to read images, or None: never from the line of rule 5 itself, whose absence is a
    miss."""
    if getattr(a, "images", None) == "on":
        return "--images on"
    if run.info.get("pictures"):
        return "the load sent pictures"
    if any(value_of_any(s["m"], "rllm:image_encoder_up") is not None for s in run.samples if s["m"]):
        return "/metrics has rllm:image_encoder_up"
    return None


def value_of_any(m, name):
    """The sum of a metric over its labels, None when it is not there."""
    found = [v for k, v in m.items() if k[0] == name]
    return sum(found) if found else None


def main_limit(a):
    """The ceiling of the main card, MiB, and where it comes from: --main-limit-mib, or MAIN_LIMIT_MIB as
    it is when the report runs."""
    given = getattr(a, "main_limit_mib", None)
    return (MAIN_LIMIT_MIB, "the default") if given is None else (given, "--main-limit-mib")


def rule5(run, r, peer_budget, limit_mib=None, images=None):
    limit_mib = MAIN_LIMIT_MIB if limit_mib is None else limit_mib
    c = cards(run)
    if not (run.path / "gpu.csv").exists():
        r.unjudged("no gpu.csv: the cards were not sampled (soak.sh)")
        return
    offset = smi_offset(run, r)
    if offset is None:
        return
    rows = gpu_rows(run.path / "gpu.csv", offset)
    main = rows.get(c.get("main"), [])
    run.coverage(r, "gpu.csv main memory", (t for t, m, _ in main if m is not None), 5)
    used = [m for _, m, _ in main if m is not None]
    if not used:
        r.unjudged(f"no memory of the main card {c.get('main')} in gpu.csv")
    else:
        r.say(f"main card peak {max(used):.0f} MiB, at most {limit_mib:g}")
        if max(used) > limit_mib:
            r.miss(f"the main card held {max(used):.0f} MiB, the limit is {limit_mib:g}")
    if not c.get("peer"):
        r.unjudged("no peer card in cards.txt")
        return
    fine = []
    path = run.path / "peer.txt"
    if path.exists():
        # timestamp, memory.used: as nvidia-smi wrote them.
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            f = [x.strip() for x in line.split(",")]
            t = smi_time(f[0], offset)
            if len(f) == 2 and t is not None and number(f[1]) is not None:
                fine.append((t, float(f[1])))
    coarse = [(t, m) for t, m, _ in rows.get(c["peer"], []) if m is not None]
    run.coverage(r, "gpu.csv peer memory", (t for t, _ in coarse), 5)
    run.coverage(r, "peer.txt", (t for t, _ in fine), 1, rate=8)
    peer = sorted(fine + coarse)
    if not peer:
        r.unjudged(f"no memory of the peer card {c['peer']}")
        return
    top = max(m for _, m in peer)
    limit, source = budget(run, peer_budget)
    ceiling = PEER_LIMIT_MIB
    found = encoder(run.path / "server.log")
    if images and found["where"] not in ("second", "main"):
        r.miss(f"the server reads images ({images}) and " + (f"says '{found['said']}'" if found["said"] else
               "server.log has no line 'images: read by an encoder on ...'") + ": what its encoder takes is not known")
    elif found["wrong"]:
        r.miss(f"the line of the image encoder cannot be believed: {found['wrong']} ({found['said']})")
    elif found["mib"]:
        # The encoder is on this card beside the band, in the reserve that the limit of PEER_LIMIT_MIB leaves free.
        ceiling += found["mib"]
        r.say(f"the image encoder is on the peer card and takes {found['mib']} MiB by the line of the server at its start"
              + (f" ({found['took']} once loaded)" if found["took"] is not None else "")
              + f": added to the limit ({PEER_LIMIT_MIB}) and to the budget of the band ({limit if limit is not None else '?'})")
        limit = None if limit is None else limit + found["mib"]
        source += " and the encoder"
    r.say(f"peer card peak {top:.0f} MiB ({len(fine)} samples of 100 ms), at most {ceiling} and the budget "
          f"{limit if limit is not None else '?'} MiB ({source})")
    if found["mib"] and limit is not None and top <= limit:
        # Measured on 2026-12-25: 13,528 of 13,632 with the encoder, 11,958 of
        # 11,958 without. So the sum is no lower than the peak, by about 100 MiB, and the rule can still miss.
        r.say(f"room under the budget: {limit - top:.0f} MiB")
    if top > ceiling:
        r.miss(f"the peer card held {top:.0f} MiB, the limit is {ceiling}")
    if limit is None:
        r.unjudged(f"the budget of the peer card: {source}")
    elif top > limit:
        r.miss(f"the peer card held {top:.0f} MiB, over its budget of {limit}")
    start, end = run.info.get("t_load_start"), run.info.get("t_load_end")
    if start is None or end is None:
        r.unjudged("idle peer memory needs t_load_start and t_load_end in run.json")
        return
    # An API form is no read of this card: its prompt is too short for the band. The samples beside one stay in, as without them.
    reading = run.reading(is_not_form)
    start += (end - start) * 2 / 3
    idle = [m for t, m in peer if start <= t <= end and not overlaps(reading, t - .05, t + .05)]
    if len(idle) < 20:
        r.unjudged(f"{len(idle)} samples of the peer card in the last third while no prompt was read")
        return
    tenth = max(1, len(idle) // 10)
    rise = statistics.median(idle[-tenth:]) - statistics.median(idle[:tenth])
    r.say(f"peer card while no prompt is read, last third: {statistics.median(idle[:tenth]):.0f} -> "
          f"{statistics.median(idle[-tenth:]):.0f} MiB ({rise:+.0f}, at most +{PEER_RISE_MIB}; medians of the first and "
          f"the last tenth of {len(idle)} samples)")
    if rise > PEER_RISE_MIB:
        r.miss(f"the peer card rose {rise:+.0f} MiB while idle in the last third, at most {PEER_RISE_MIB}")


def host_rows(path):
    """[(t, pid, RssAnon MiB, MemAvailable MiB)] of host.txt."""
    out = []
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        f = line.split()
        if len(f) >= 4 and all(number(x) is not None for x in f[:4]):
            out.append((float(f[0]), f[1], float(f[2]), float(f[3])))
    return out


def host_limit(cap_mib, images):
    """(the most that RssAnon may grow above the loaded server, MiB, how it adds up): the store, what it may take beside its cap,
    and with images what one picture at a time may take."""
    most = cap_mib + STORE_BESIDE_MIB + (PICTURES_HOST_MIB if images else 0)
    parts = f"{cap_mib:.0f} of store + {STORE_BESIDE_MIB} beside it"
    if images:
        parts += (f" + {PICTURES_HOST_MIB} of images ({PICTURES_CACHE_MIB} kept vectors, {PICTURE_DECODE_MIB} to decode the "
                  f"largest one, {PICTURE_HELD_MIB} it holds)")
    return most, parts + f" = {most:.0f} MiB"


def store_cap_mib(flags, images):
    """The cap of the store that these flags of the server give: the last --prefix-cache-gib, as in the server; without one 16
    GiB, or the 7 that rllm-service.sh gives with images."""
    cap = 7 if images else 16
    for i, flag in enumerate(flags):
        if flag == "--prefix-cache-gib":
            cap = int(flags[i + 1])
        elif flag == "--no-prefix-cache":
            cap = 0
    return cap * 1024


def rule6(run, r, a, images=None):
    run.metrics_coverage(r, "rllm:prefix_cache_bytes", "rllm:prefix_cache_blocks")
    host = host_rows(run.path / "host.txt")
    stopped = run.path / "memavailable-stop.txt"
    plan_b = a.host_rule == "b"
    fail = r.unjudged if plan_b else r.miss
    if host is None:
        r.unjudged("no host.txt: the host was not sampled (soak.sh)")
        return
    run.coverage(r, "host.txt", (x[0] for x in host), 5)
    if not host:
        r.unjudged("host.txt holds no sample")
        return
    least = min(x[3] for x in host)
    r.say(f"MemAvailable at least {least:.0f} MiB ({len(host)} samples), soak.sh stops below {MEM_AVAILABLE_STOP_MIB}")
    if stopped.exists() or least < MEM_AVAILABLE_STOP_MIB:
        said = stopped.read_text().strip() if stopped.exists() else f"{least:.0f} MiB in host.txt"
        fail(f"STOPPED: MemAvailable below {MEM_AVAILABLE_STOP_MIB} MiB ({said})"
             + ("; --host-rule b: the run stops without a conclusion" if plan_b else ""))
    loaded_path = run.path / "anon-loaded.txt"
    if not loaded_path.exists():
        fail("no anon-loaded.txt: the memory of the loaded server is not known")
        return
    loaded = float(loaded_path.read_text().split()[0])
    above_1s = [x[2] - loaded for x in host]
    stores = [(t, v, value(s["m"], "rllm:prefix_cache_blocks")) for s, (t, v) in
              zip([s for s in run.samples if s["m"] is not None], run.series("rllm:prefix_cache_bytes"))]
    times = [x[0] for x in host]
    rows = []
    for t, store, blocks in stores:
        if store is None:
            continue
        i = bisect_left(times, t)
        near = [j for j in (i - 1, i) if 0 <= j < len(host)]
        if not near:
            continue
        j = min(near, key=lambda j: abs(times[j] - t))
        if abs(times[j] - t) > 5:
            continue
        above = host[j][2] - loaded
        rows.append(dict(t=t, store=store / MIB, above=above, outside=above - store / MIB, blocks=blocks))
    peak = max(above_1s)
    r.say(f"RssAnon above loaded ({loaded:.0f} MiB): peak {peak:.0f} MiB in the 1 s samples")
    if plan_b:
        r.say("--host-rule b: the host memory is information only, and the run is no evidence for it")
    limit = a.host_limit_mib
    if not plan_b and peak > limit:
        r.miss(f"host memory {peak:.0f} MiB above loaded, the limit is {limit}")
    cap = run.last("rllm:prefix_cache_cap_bytes")
    if not plan_b and cap is not None and math.isfinite(limit):
        most, parts = host_limit(cap / MIB, bool(images))
        r.say(f"the limit {limit:g} MiB; the store of this server allows {parts}")
        if limit > most:
            r.unjudged(f"the limit {limit:g} MiB was made for another store: this server has {parts}")
    full = next((i for i in range(1, len(rows)) if rows[i]["store"] < rows[i - 1]["store"]), None)
    if full is None:
        r.unjudged("the store never dropped anything: the rules of a full store cannot be applied")
        return
    after = rows[full:]
    if len(after) < 6:
        r.unjudged(f"{len(after)} samples of /metrics once the store was full")
        return
    outside = [x["outside"] for x in after]
    middle, last = store_memory.thirds(outside)
    # Not while a picture was under way: the memory that decodes it is gone a second later, and would raise what the store is
    # held to once it is full.
    shown = [(q["t"] - 1, q["t_end"] + 1) for q in run.requests if is_picture(q)]
    before = [x["outside"] for x in rows[:full] if not any(t0 <= x["t"] <= t1 for t0, t1 in shown)]
    if not before:
        r.unjudged("no sample without a picture under way before the store was full: nothing to hold the memory outside it to")
        return
    base = max(before)
    most_blocks, freed = 0, []
    for x in rows:
        most_blocks = max(most_blocks, x["blocks"] or 0)
        freed.append((most_blocks - (x["blocks"] or 0)) * store_memory.BLOCK_BYTES / MIB)
    # Without at least SHIFT_MIB of freed blocks once, the run
    # tested nothing, and the three rules below say nothing either way.
    shift = max(freed[full:])
    r.say(f"the store held at most {most_blocks} blocks and dropped up to {shift:.0f} MiB of them once full "
          f"(at least {store_memory.SHIFT_MIB})")
    if shift < store_memory.SHIFT_MIB:
        r.unjudged(f"the store dropped at most {shift:.0f} MiB of blocks, less than {store_memory.SHIFT_MIB}: the rules of "
                   f"a full store tested nothing; run longer")
        return
    b = store_memory.slope(freed[full:], outside)
    r.say(f"once full ({len(after)} samples): outside the store median {middle:.0f} MiB in the middle third, {last:.0f} "
          f"in the last ({last - middle:+.0f}, at most +{a.host_flat_mib}; at most {base + a.host_level_mib:.0f}: "
          f"{base:.0f} before full and {a.host_level_mib}); slope against freed blocks {b:.2f}, at most "
          f"{a.host_follow_slope}")
    if plan_b:
        r.unjudged("--host-rule b: host memory is information only")
        return
    if last - middle > a.host_flat_mib:
        r.miss(f"outside the store grows {last - middle:+.0f} MiB from the middle to the last third")
    if last > base + a.host_level_mib:
        r.miss(f"outside the store {last:.0f} MiB in the last third, at most {base + a.host_level_mib:.0f}")
    if b > a.host_follow_slope:
        r.miss(f"outside the store follows the freed blocks, slope {b:.2f}")


def quietly(f, *args):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        try:
            return f(*args), buffer.getvalue(), None
        except (ValueError, KeyError, OSError) as e:
            return None, buffer.getvalue(), f"{type(e).__name__}: {e}"


def gate(log, vllm, kv):
    """The hard gate of 3.2 on the last R6: speed.py report --marks, as its own process. (code, output)"""
    command = [sys.executable, "-B", str(Path(__file__).parent / "speed.py"), "report", str(log), "--marks", "--kv", kv]
    for v in vllm:
        command += ["--vllm", str(v)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=600)
    return done.returncode, (done.stdout + done.stderr).strip()


def too_slow(a0, a1):
    """Whether the end is more than R6_SLOWER below the start."""
    return Decimal(str(a1)) < Decimal(str(a0)) * (1 - Decimal(str(R6_SLOWER)))


def failed_nodraft(run):
    """{end: error} of the passes without drafts that raised, from events.jsonl (soak.py run writes one row a pass)."""
    return {e["name"].split()[0]: e["error"] for e in run.events
            if e.get("kind") == "r6" and e.get("error") and e.get("name") in ("start without drafts", "end without drafts")}


def r6_nodraft(run, r, judges):
    """Decode of R6 without drafts (x-rllm-mtp: off), start against end, every case, the same limit as
    the decode lines of rule 7 (r6-start-nodraft.log, r6-end-nodraft.log; soak.py run --r6-nodraft). The
    drafts off, a token a step at every end, so what the answer says does not move the speed. It is
    reported with its own verdict, and it judges rule 7 (`judges`, --decode-nodraft-judges) only when
    that was chosen. Absent at either end it is not judged: said when it does not judge, NOT JUDGED
    when it does, never taken for passed."""
    paths = [run.path / f"r6-{k}-nodraft.log" for k in ("start", "end")]
    failed = failed_nodraft(run)
    if not any(p.exists() for p in paths) and not judges and not failed:
        return

    def unread(why):
        text = f"decode without drafts: not judged, {why}"
        if judges:
            r.unjudged(text + " (--decode-nodraft-judges: it is the judge of the decode)")
        else:
            r.say(text)
    # A pass that raised (the server went, a timeout) leaves a log of the rows before it: not a measure. Said at the
    # end it failed at, with the error; it does not judge, or it makes the rule NOT JUDGED when it is the judge.
    if failed:
        for end, error in failed.items():
            text = f"decode without drafts: the pass failed at the {end}: {error}"
            if judges:
                r.unjudged(text + " (--decode-nodraft-judges: it is the judge of the decode)")
            else:
                r.say(text + ", reported only")
        return
    lacking = [p.name for p in paths if not p.exists()]
    if lacking:
        return unread(f"no {' and no '.join(lacking)} (soak.py run --r6-nodraft)")
    first, _, e1 = quietly(speed.summary, paths[0])
    last, _, e2 = quietly(speed.summary, paths[1])
    if e1 or e2:
        return unread(f"cannot be read: {e1 or e2}")
    # A log that does not say it asked for no drafts is another measure with this name.
    plain = [p.name for p in paths if any(row.get("mtp") != "off" for row in speed.load(p))]
    if plain:
        return unread(f"{', '.join(plain)} has rows that did not ask for x-rllm-mtp: off")
    dry = " DRY" if run.dry else ""
    if judges:
        r.say("decode without drafts JUDGES the decode of rule 7: chosen with --decode-nodraft-judges "
              "(RLLM_SOAK_DECODE_NODRAFT_JUDGES=1), not by default. The decode lines above (drafts on) are unchanged "
              "and printed with their own verdict, and do not count")
    else:
        r.say("decode without drafts is REPORTED with its own verdict and does not judge rule 7. The decode lines above "
              "(drafts on, and the answers of the two R6 differ, so the share of accepted drafts does) are unchanged "
              "and still judged as before. It replaces them only when it is asked to "
              "(soak.py report --decode-nodraft-judges)")
    for name in first:
        a0, a1 = first[name]["decode"], last[name]["decode"]
        change = a1 / a0 - 1
        beyond = too_slow(a0, a1)
        r.say(f"R6{dry} {name} decode without drafts: start {a0:.1f}, end {a1:.1f}, {change * 100:+.1f}% "
              f"(at least -{R6_SLOWER * 100:.0f}%): {'BEYOND the limit' if beyond else 'within the limit'}"
              + ("" if judges else ", reported only"))
        if judges and beyond and not run.dry:
            r.miss(f"R6 {name} decode without drafts {change * 100:+.1f}% from the start")


def rule7(run, r, a):
    start, end = run.path / "r6-start.log", run.path / "r6-end.log"
    have = start.exists() and end.exists()
    judges = bool(getattr(a, "decode_nodraft_judges", False))
    if not have:
        r.unjudged(f"no {'r6-start.log' if not start.exists() else 'r6-end.log'}")
    else:
        first, _, e1 = quietly(speed.summary, start)
        last, _, e2 = quietly(speed.summary, end)
        if e1 or e2:
            r.miss(f"R6 cannot be read: {e1 or e2}")
        else:
            dry = " DRY" if run.dry else ""
            for name in first:
                for field in ("read", "decode") if name in speed.LONG else ("decode",):
                    a0, a1 = first[name][field], last[name][field]
                    change = a1 / a0 - 1
                    r.say(f"R6{dry} {name} {field}: {a0:.1f} at the start, {a1:.1f} at the end ({change * 100:+.1f}%, "
                          f"at least -{R6_SLOWER * 100:.0f}%)")
                    beyond = too_slow(a0, a1)
                    if field == "decode" and judges:
                        # Printed with its own verdict, and not counted: the line without drafts judges.
                        r.say(f"R6{dry} {name} decode (drafts on): {'BEYOND the limit' if beyond else 'within the limit'}, "
                              f"not counted (--decode-nodraft-judges)")
                    elif beyond and not run.dry:
                        r.miss(f"R6 {name} {field} {change * 100:+.1f}% from the start")
        r6_nodraft(run, r, judges)
        elsewhere = getattr(a, "gate_elsewhere", None)
        if run.dry:
            r.unjudged("DRY: speed is printed, not judged")
        elif not a.vllm and elsewhere:
            r.say(f"the hard gate of 3.2 against vLLM is not judged here: {elsewhere} (--gate-elsewhere); "
                  f"R6 at the end against the start and the short prompts are")
        elif not a.vllm:
            r.unjudged("the hard gate of 3.2 needs the vLLM logs of the session (--vllm)")
        else:
            code, said = a.gate(end, a.vllm, a.kv)
            for line in said.splitlines()[-12:]:
                r.say(f"gate: {line}")
            if code:
                r.miss(f"R6 at the end misses the hard gate of 3.2 (speed.py report --marks, exit code {code})")
    start, end = run.info.get("t_load_start"), run.info.get("t_load_end")
    if start is None or end is None:
        r.unjudged("short prompts need t_load_start and t_load_end in run.json")
        return
    shorts = [q for q in run.requests if q["stream"] == "short" and q["status"] == 200 and not q["cancelled"]
              and q["tokens"] and q["events"] > 1 and q["t_last"] > q["t_first"]]
    if not shorts:
        r.unjudged("no short prompts")
        return
    span = min(HOUR_S, (end - start) / 3)

    def rate(q):
        return (q["tokens"] - 1) / (Decimal(str(q["t_last"])) - Decimal(str(q["t_first"])))

    head = [rate(q) for q in shorts if start <= q["t"] < start + span]
    tail = [rate(q) for q in shorts if end - span <= q["t"] <= end]
    if not head or not tail:
        r.unjudged("no short prompts in the first or the last hour")
        return
    h, t = statistics.median(head), statistics.median(tail)
    dry = " DRY" if run.dry else ""
    off = [q for q in shorts if q.get("mtp") == "off"]
    if off:
        # Information: they count like the others, a share of the same size in both windows.
        n_head = sum(1 for q in off if start <= q["t"] < start + span)
        n_tail = sum(1 for q in off if end - span <= q["t"] <= end)
        r.say(f"short prompts with x-rllm-mtp: off (no drafts), counted with the others: {n_head} of {len(head)} "
              f"in the first {span / 60:.0f} min, {n_tail} of {len(tail)} in the last")
    r.say(f"short prompts{dry}: {h:.1f} tok/s in the first {span / 60:.0f} min, {t:.1f} in the last "
          f"({(t / h - 1) * 100:+.1f}%, at least {SHORT_KEEPS * 100:.0f}% of the first)")
    if t < Decimal(str(SHORT_KEEPS)) * h and not run.dry:
        r.miss(f"the short prompts draw {t:.1f} tok/s in the last hour, {h:.1f} in the first")


def rule8(run, r, timeout_ms):
    # Of text, as before pictures were in the load: the seconds that a picture is decoded and encoded are no read, and would
    # thin out the gaps. The gaps beside a picture are judged by themselves below.
    reading = run.reading(is_text)
    shown = run.reading(is_picture)
    gaps, beside = [], []
    missing = []
    for q in run.requests:
        if not is_text(q):
            continue
        row = run.stamps.get(q["id"])
        if not q.get("events") and not q.get("tokens") and q.get("t_first") is None:
            continue
        ms = row.get("ms") if row else None
        if (not ms or len(ms) != q.get("events") or row.get("t0") != q["t"]
                or any(not math.isfinite(x) or x < 0 for x in ms) or any(b < a for a, b in zip(ms, ms[1:]))):
            missing.append(q["id"])
            continue
        # The offsets are logged to 0.01 ms. Subtract them before adding the Unix time.
        for a, b in zip(ms, ms[1:]):
            start = q["t"] + a / 1e3
            if overlaps(reading, start, q["t"] + b / 1e3):
                gaps.append((start, round(b - a, 2)))
            if overlaps(shown, start, q["t"] + b / 1e3):
                beside.append(round(b - a, 2))
    if missing:
        r.unjudged(f"missing or incomplete token stamps for {len(missing)} requests, first request {missing[0]}")
    if not gaps:
        r.unjudged("no gap between tokens while another session read")
        return
    # The limit of what the client sees: /v1/completions sends nothing before the first token, so
    # when the server began to read a prompt is not known, only its send. The engine reads a chunk
    # of some prompt in every step while one is there to read, whichever it is (engine.rs), so the
    # union of send..first token is the time some prompt read, but for the waits of a prompt for
    # room in the KV or for a slot, and the parse and the template before; those count as reading.
    r.say("reading is taken from the send of a prompt to its first token or cut, the client knows no more: "
          "it holds the read of the server, and its waits in the queue for room or a slot as well")
    step = statistics.median(g for _, g in gaps)
    most = Decimal(str(timeout_ms)) + Decimal(str(round(GAP_STEPS * step, 2)))
    hours = {}
    for t, g in gaps:
        hours.setdefault(int((t - run.t0) // HOUR_S), []).append(g)
    for h, values in sorted(hours.items()):
        values.sort()
        p95 = values[95 * (len(values) - 1) // 100]
        r.say(f"hour {h + 1}: p95 {p95:.0f} ms of {len(values)} gaps while another session read, at most {GAP_P95_MS}")
        if p95 > GAP_P95_MS:
            r.miss(f"hour {h + 1}: p95 gap {p95:.0f} ms, at most {GAP_P95_MS}")
    top = max(g for _, g in gaps)
    r.say(f"longest gap {top:.0f} ms, at most {most:.0f} (the wait of the server {timeout_ms} ms and {GAP_STEPS} steps "
          f"of {step:.0f} ms, the median gap while another session read)")
    if Decimal(str(top)) > most:
        r.miss(f"a gap of {top:.0f} ms, at most {most:.0f}")
    if beside:
        beside.sort()
        p95, top = beside[95 * (len(beside) - 1) // 100], beside[-1]
        r.say(f"while a picture was under way: p95 {p95:.0f} ms of {len(beside)} gaps, at most {GAP_P95_MS}; longest {top:.0f} ms, "
              f"at most {most:.0f}")
        if p95 > GAP_P95_MS or Decimal(str(top)) > most:
            r.miss(f"gaps while a picture was under way: p95 {p95:.0f} ms, at most {GAP_P95_MS}; longest {top:.0f} ms, at most "
                   f"{most:.0f}")
    elif any(map(is_picture, run.requests)):
        r.unjudged("no gap between tokens while a picture was under way")


def rule9(run, r):
    c = cards(run)
    if not (run.path / "gpu.csv").exists():
        r.unjudged("no gpu.csv: the cards were not sampled (soak.sh)")
        return
    offset = smi_offset(run, r)
    if offset is None:
        return
    rows = gpu_rows(run.path / "gpu.csv", offset)
    for role in ("main", "peer"):
        uuid = c.get(role)
        if not uuid:
            if role == "main":
                r.miss("no main card in cards.txt")
            else:
                r.unjudged("no peer card in cards.txt")
            continue
        run.coverage(r, f"gpu.csv {role}", (t for t, _, _ in rows.get(uuid, [])), 5)
        times = [run.t0] + sorted(t for t, _, temp in rows.get(uuid, []) if temp is not None
                                  and run.t0 <= t <= run.t1) + [run.t1]
        worst = max(b - a for a, b in zip(times, times[1:]))
        temps = [temp for _, _, temp in rows.get(uuid, []) if temp is not None]
        r.say(f"{role} card: {len(temps)} temperatures" + (f", {min(temps):.0f}..{max(temps):.0f} C" if temps else "")
              + f", the longest time without one {worst:.0f} s (at most {TEMP_GAP_S})")
        if worst > TEMP_GAP_S:
            r.miss(f"no temperature of the {role} card for {worst:.0f} s")


def rule10(run, r):
    run.metrics_coverage(r)
    samples = [s for s in run.samples if run.before_stop(s["t"])]
    if len(samples) < len(run.samples):
        r.say(f"{len(run.samples) - len(samples)} samples after soak.sh stopped the server are not counted")
    samples = [s for s in samples if s.get("health") is not None or s.get("health_error")]
    run.coverage(r, "/health", (s["t"] for s in samples), 5 * SAMPLE_EVERY_S)
    codes = [s.get("health") for s in samples]
    if not codes:
        r.unjudged("no samples of /health")
    else:
        bad = [(s["t"], s.get("health"), s.get("health_error")) for s in samples if s.get("health") != 200]
        bodies = sorted({s.get("health_body") or "" for s in samples})
        r.say(f"/health 200 in {len(codes) - len(bad)} of {len(codes)} samples; bodies {bodies[:3]}")
        for t, code, e in bad[:3]:
            r.miss(f"/health {code} at {t - run.t0:.0f} s{f' ({e})' if e else ''}")
    # A restart starts every counter again from 0.
    fell = []
    for name in sorted({k for s in run.samples if s["m"] for k in s["m"] if k[0].endswith("_total")}):
        values = [s["m"].get(name) for s in run.samples if s["m"] and s["m"].get(name) is not None]
        if any(b < a for a, b in zip(values, values[1:])):
            fell.append(name[0] + (str(dict(name[1])) if name[1] else ""))
    if fell:
        r.miss(f"counters fell, as after a restart: {fell[:4]}")
    host = host_rows(run.path / "host.txt")
    if host:
        run.coverage(r, "host.txt", (x[0] for x in host), 5)
        # soak.sh writes 0 when the process is gone; it stops the server only after run.json's t_end.
        end = run.info.get("t_end") or run.t1
        pids = sorted({x[1] for x in host if x[1] != "0"})
        gone = [x[0] for x in host if x[1] == "0" and x[0] <= end and run.before_stop(x[0])]
        r.say(f"server process {pids}")
        if len(pids) != 1:
            r.miss(f"the server process changed: {pids}")
        if gone:
            r.miss(f"no server process in {len(gone)} samples of host.txt, the first at {gone[0] - run.t0:.0f} s")
    else:
        r.unjudged("no host.txt: the process of the server was not followed (soak.sh)")
    xid = run.path / "xid.txt"
    said = dict(line.split("=", 1) for line in xid.read_text().split() if "=" in line) if xid.exists() else {}
    if said.get("readable") == "1":
        new = int(said.get("end", 0)) - int(said.get("start", 0))
        if new < 0:
            # dmesg keeps a ring: lines of the start were dropped, so the count says nothing.
            r.say(f"Xid: not checked (the kernel log lost lines: {said.get('start')} at the start, "
                  f"{said.get('end')} at the end)")
        else:
            r.say(f"Xid in the kernel log ({said.get('source', 'dmesg')}): {new} new")
        if new > 0:
            r.miss(f"{new} Xid errors in the kernel log")
    else:
        r.say("Xid: not checked (the kernel log could not be read)")


def longest_without(times, a, b):
    """(seconds, where it starts) of the longest time from a to b without one of `times`, the two ends included."""
    edges = [a, *sorted(t for t in times if a <= t <= b), b]
    x, y = max(zip(edges, edges[1:]), key=lambda pair: pair[1] - pair[0])
    return y - x, x


def rule11(run, r, images):
    """Pictures. Only in a report about a server that
    reads images, or a load that sent some."""
    r.say(f"the server reads images: {images}")
    rows = [q for q in run.requests if is_picture(q) and run.before_stop(q["t_end"])]
    if not rows:
        r.unjudged("the load sent no picture (soak.py run --pictures, RLLM_SOAK_PICTURES=1)")
        return
    turns, good = {}, {size: 0 for size in pictures.SIZES}
    faults = []
    for q in rows:
        turns.setdefault(q["turn"], {})[q["ask"]] = q
        why = pictures.fault(q)
        if why:
            faults.append((q, why))
        else:
            good[q["size"]] += 1
    r.say(f"{len(rows)} picture requests in {len(turns)} turns, " + ", ".join(
        f"{sum(q['api'] == api for q in rows)} through {path}" for api, path in (("chat", pictures.CHAT), ("messages", pictures.MESSAGES)))
        + f"; right: {', '.join(f'{n} {size}' for size, n in good.items())}; wrong or failed: {len(faults)}")
    for q, why in faults[:5]:
        r.miss(f"request {q['id']} ({q['kind']}, turn {q['turn']}): {why}")
    if len(faults) > 5:
        r.miss(f"and {len(faults) - 5} more")
    asked = {(q["size"], q["api"], q["side"]) for q in rows}
    never = [" ".join(kind) for kind in pictures.KINDS if kind not in asked]
    if never:
        r.miss(f"never asked: {', '.join(never)}")
    start, end = run.info.get("t_load_start"), run.info.get("t_load_end")
    if start is None or end is None or end <= start:
        r.unjudged("when the pictures were asked needs t_load_start and t_load_end in run.json")
    else:
        end = end if run.stop_t is None else max(start, min(end, run.stop_t))
        gap, at = longest_without([q["t"] for q in rows], start, end)
        r.say(f"longest time of the load without a picture: {gap:.0f} s, from {at - start:.0f} s of it on, at most {PICTURE_GAP_S}")
        if gap > PICTURE_GAP_S:
            r.miss(f"no picture was asked for {gap:.0f} s of the load, from {at - start:.0f} s on, at most {PICTURE_GAP_S}")
    # Information: what a picture costs whoever sends it, send to whole answer. A picture asked again is not encoded again, and one
    # that fills a block of the store is not read again either.
    for size in pictures.SIZES:
        for what, asks in (("first asked", ("new", "other")), ("asked again", ("again",))):
            took = [q["t_end"] - q["t"] for q in rows if q["size"] == size and q["ask"] in asks and q["status"] == 200]
            if took:
                r.say(f"time of a {size} picture, {what}: median {statistics.median(took):.2f} s, longest {max(took):.2f} s "
                      f"({len(took)} requests)")
    # The swapped pictures, with the store on: B was asked right after A, with the words and the size of A, while the store held the blocks of A, as
    # `again` shows by the tokens that came back.
    wrong = {q["id"] for q, _ in faults}
    kept = [q for q in rows if q["ask"] == "again" and q["cached"] and q["id"] not in wrong]
    pairs = [t for t in turns.values() if set(t) == set(pictures.ASKS) and t["again"]["cached"]]
    followed = [t for t in pairs if not {t["new"]["id"], t["again"]["id"], t["other"]["id"]} & wrong]
    could = sum(1 for q in rows if q["ask"] == "again" and q["picture_tokens"] >= pictures.BLOCK)
    r.say(f"asked again and restored from the store: {len(kept)} of {could} whose picture fills a block of {pictures.BLOCK} tokens")
    r.say(f"SWAPPED PICTURES: another picture of the same words and size while the store held the first: {len(followed)} of {len(pairs)} "
          f"answered by the new picture, and no token of it from the store")
    for got, least, what in (*((n, LEAST_PICTURES, f"{size} pictures answered right") for size, n in good.items()),
                             (len(kept), LEAST_PICTURES_KEPT, "pictures restored from the store"),
                             (len(followed), LEAST_PICTURE_PAIRS, "swapped pictures")):
        if got < least:
            r.short(f"{got} {what}, at least {least}")
    # The encoder, by its own counters.
    samples = [s for s in run.samples if s["m"] and run.before_stop(s["t"])]
    ups = [value_of_any(s["m"], "rllm:image_encoder_up") for s in samples]
    # A /metrics that could not be read is a gap too, as one without the line is.
    until = run.t1 if run.stop_t is None else min(run.t1, run.stop_t)
    gap, at = longest_without([s["t"] for s, u in zip(samples, ups) if u is not None], run.t0, until)
    said = f"no rllm:image_encoder_up for {gap:.0f} s, from {at - run.t0:.0f} s on"
    if gap > PICTURE_GAP_S:
        r.miss(f"{said}, at most {PICTURE_GAP_S}")
    elif gap > 5 * SAMPLE_EVERY_S:
        r.unjudged(f"{said}, at most {5 * SAMPLE_EVERY_S}")
    if not ups or None in ups:
        r.unjudged(f"no rllm:image_encoder_up in {sum(u is None for u in ups)} of {len(ups)} samples of /metrics")
        return
    last = {name: value_of_any(samples[-1]["m"], f"rllm:{name}") for name in (
        "image_encoder_loads_total", "image_failures_total", "images_encoded_total", "image_cache_hits_total")}
    drawn = sum(1 for q in rows if q["ask"] != "again" and q["status"] == 200)
    r.say(f"encoder up in {sum(u == 1 for u in ups)} of {len(ups)} samples; " + ", ".join(
        f"{name} {v if v is None else format(v, 'g')}" for name, v in last.items()) + f"; {drawn} different pictures answered")
    if any(u != 1 for u in ups):
        r.miss(f"the encoder was not up in {sum(u != 1 for u in ups)} samples")
    if None in last.values():
        r.unjudged(f"/metrics lacks {', '.join(k for k, v in last.items() if v is None)}")
        return
    if last["image_encoder_loads_total"] != 1:
        r.miss(f"the encoder was loaded {last['image_encoder_loads_total']:g} times, not once")
    if last["image_failures_total"]:
        r.miss(f"rllm:image_failures_total {last['image_failures_total']:g}")
    again = sum(1 for q in rows if q["ask"] == "again" and q["status"] == 200)
    if again and not last["image_cache_hits_total"]:
        r.miss(f"the cache of vectors gave nothing: rllm:image_cache_hits_total 0, {again} pictures were asked again")
    if last["images_encoded_total"] < drawn:
        r.miss(f"{last['images_encoded_total']:g} pictures encoded, {drawn} different ones answered")


def rule12(run, r):
    """API forms. Only in a report about a load that sent some (run.json)."""
    rows = [q for q in run.requests if is_form(q) and run.before_stop(q["t_end"])]
    faults, kinds = [], {kind: [] for kind in apiforms.KINDS}
    for q in rows:
        why = apiforms.fault(q)
        if why:
            faults.append((q, why))
        else:
            kinds[q["kind"]].append(q)
    r.say(f"{len(rows)} API forms of {len(kinds)} kinds, {len(faults)} with a fault, "
          f"{sum(apiforms.cut(q) for good in kinds.values() for q in good)} that say they ran into their limit of tokens")
    for q, why in faults[:5]:
        r.miss(f"request {q['id']} ({q['kind']}): {why}")
    if len(faults) > 5:
        r.miss(f"and {len(faults) - 5} more")
    asked = {q["kind"] for q in rows}
    never = [kind for kind in kinds if kind not in asked]
    if never:
        r.miss(f"never asked: {', '.join(never)}")
    start, end = run.info.get("t_load_start"), run.info.get("t_load_end")
    if start is None or end is None or end <= start:
        r.unjudged("when the API forms were asked needs t_load_start and t_load_end in run.json")
    else:
        end = end if run.stop_t is None else max(start, min(end, run.stop_t))
        gap, at = longest_without([q["t"] for q in rows], start, end)
        r.say(f"longest time of the load without an API form: {gap:.0f} s, from {at - start:.0f} s of it on, at most {FORM_GAP_S}")
        if gap > FORM_GAP_S:
            r.miss(f"no API form was asked for {gap:.0f} s of the load, from {at - start:.0f} s on, at most {FORM_GAP_S}")
    told, wrong = 0, []
    for kind, good in kinds.items():
        full = [q for q in good if apiforms.full(q)]
        said = [(q, held) for q in good if (held := apiforms.right(q)) is not None]
        told += len(said)
        wrong += [q for q, held in said if not held]
        if good:
            took = [q["t_end"] - q["t"] for q in good]
            r.say(f"{kind}: {len(full)} of {sum(q['kind'] == kind for q in rows)} answered in full" + (
                f", {sum(held for _, held in said)} of {len(said)} right" if said else "")
                + f"; median {statistics.median(took):.2f} s, longest {max(took):.2f} s")
        if kind in asked and len(full) < LEAST_FORMS:
            r.short(f"{len(full)} {kind} answered in full, at least {LEAST_FORMS}")
    if told:
        most = max(FORM_SLIPS, math.floor(told * (1 - FORM_RIGHT) + 1e-9))
        r.say(f"answers that hold what the prompt gave: {told - len(wrong)} of {told} ({(1 - len(wrong) / told) * 100:.1f}%), at least "
              f"{FORM_RIGHT * 100:.0f}% (or all but {FORM_SLIPS}): to copy is the work of the model, which may slip; the form is not")
        if len(wrong) > most:
            by = {kind: n for kind in kinds if (n := sum(q["kind"] == kind for q in wrong))}
            r.miss(f"{len(wrong)} of {told} answers do not hold what the prompt gave, at most {most}: "
                   + ", ".join(f"{n} {kind}" for kind, n in by.items()) + f"; the first is request {wrong[0]['id']}")
    # The server, by its own counters. The first two are there from their first request on.
    samples = [s for s in run.samples if s["m"] and run.before_stop(s["t"])]
    if not samples:
        r.unjudged("no /metrics: the counters of the API forms were not read")
        return
    last = samples[-1]
    # Two seconds for the server to hear of a client that left.
    ended = [q for q in rows if q["t_end"] <= last["t"] - 2 and q["status"] == 200]
    count = {name: value_of_any(last["m"], f"rllm:{name}") for name in (
        "formed_requests_total", "extras_requests_total", "requests_cancelled_total", "form_ways_lost_total", "form_cuts_total")}
    need = dict(formed_requests_total=sum(q["answers"] for q in ended if q["kind"] in apiforms.FORMED),
                extras_requests_total=sum(q["answers"] for q in ended if q["kind"] in apiforms.EXTRAS),
                requests_cancelled_total=sum(q["cancelled"] for q in ended))
    r.say("counters: " + ", ".join(f"{name} {v or 0:g}" + (f" (at least {need[name]})" if name in need else "") for name, v in count.items()))
    for name, least in need.items():
        if (count[name] or 0) < least:
            r.miss(f"rllm:{name} {count[name] or 0:g}, the client sent {least}")


RULES = ("Enough load", "No request fails", "Bits", "The front", "Card memory", "Host memory", "Speed",
         "Gaps between tokens", "Temperature", "The server does not restart")


def report(path, a):
    """The rules of 3.4. Returns (rules, exit code)."""
    run = Run(path)
    expect = a.expect or run.info.get("expect", "live")
    rules = [Rule(n, t) for n, t in enumerate(RULES, 1)]
    images = reads_images(run, a)
    rule1(run, rules[0])
    rule2(run, rules[1])
    rule3(run, rules[2], expect)
    rule4(run, rules[3], expect, a.r)
    limit, source = main_limit(a)
    rule5(run, rules[4], a.peer_budget_mib, limit, images)
    rule6(run, rules[5], a, images)
    rule7(run, rules[6], a)
    rule8(run, rules[7], a.front_timeout_ms)
    rule9(run, rules[8])
    rule10(run, rules[9])
    if images:
        rules.append(Rule(11, "Pictures"))
        rule11(run, rules[10], images)
    if run.info.get("api_forms"):
        rules.append(Rule(12, "API forms"))
        rule12(run, rules[-1])
    print(f"SOAK REPORT {path}: {len(run.requests)} requests, {len(run.samples)} samples of /metrics, "
          f"{len(run.watch)} tries of the bit watch, {run.t1 - run.t0:.0f} s, expected front {expect}, "
          f"ended {run.info.get('ended', '?')}")
    for rule in rules:
        rule.end()
        for line in rule.lines:
            print(f"SOAK {rule.n} {line}")
        print(f"SOAK RULE {rule.n} {rule.state}: {rule.title}" + (f": {'; '.join(rule.why)}" if rule.why else ""))
    states = [rule.state for rule in rules]
    code = 1 if "MISSED" in states else 3 if "NOT ENOUGH LOAD" in states else 4 if "NOT JUDGED" in states else 0
    if run.mixed:
        print("MIXED: dry and real rows")
        code = 1
    if run.invalid:
        print("SOAK SESSION: " + "; ".join(run.invalid))
        code = 1
    # A dry run, or one planned shorter than the soak, is no evidence whatever its rules say: a code
    # of its own, not that of a real run without a conclusion. Only a miss is still a miss.
    planned = run.info.get("planned_seconds")
    short = not isinstance(planned, (int, float)) or not math.isfinite(planned) or planned < SOAK_SECONDS
    every = run.info.get("watch_every")
    sparse = not isinstance(every, (int, float)) or not 0 < every <= WATCH_EVERY_S
    planned = f"{planned:g}" if isinstance(planned, (int, float)) else planned
    if code != 1 and (run.dry or short or sparse):
        code = 5
    reason = ("a dry run" if run.dry else f"planned {planned} s, the soak is {SOAK_SECONDS}" if short
              else f"watch every {every} s, required at most {WATCH_EVERY_S} s")
    word = {0: "OK", 1: "MISSED", 3: "NOT ENOUGH LOAD: run again, no conclusion", 4: "NOT JUDGED: no conclusion",
            5: "NOT EVIDENCE: " + reason}[code]
    print(f"SOAK VERDICT {word} ({', '.join(f'{rule.n} {rule.state}' for rule in rules)}); "
          f"main card at most {limit:g} MiB ({source})")
    if run.dry:
        print("DRY RUN: not evidence")
    elif short:
        print(f"SHORT RUN: not evidence (planned {planned} s, the soak is {SOAK_SECONDS} s)")
    return rules, code


# ---- After a short run (`short`): which reasons of a rule that is not OK do not stop the longer run, each by its words and
# its size. Everything else stops it. The 24 hours are held to every rule in full.
#
# Too little load: only a count that is under its minimum and not 0 (0: that part of the load, or of the server, did not work), and
# for the bit watch at least half of its pairs (a pair that runs past the next slot skips it).
# Rule 7, the lines of R6: speed at most 10% down, five times what the rule allows. The ends lie an hour apart on a card that gets warm; the largest
# change between the two ends of the soak of 2026-12-24 was 5.8%, by the drafts alone.
# Rule 7, the short prompts: not judged here, at any size. In a short run their two windows are 5 minutes long and hold whatever
# the other streams did just then. In the 24 hours of 2026-12-24, which passed, 17.1% of the pairs of such windows 10 minutes apart
# drop by 10% or more, and 10.8% by 14% or more [measured]. A bound that stops one good run in a hundred lies in
# a tail that those two numbers do not give. What is lost: a loss of speed under the load alone. R6 asks the same prompts alone.
# The 24 hours judge that line as ever, by windows of an hour.
# Rule 6: caches and heaps still fill in the first minutes after the store is full [assumed, not measured], so a short run may show
# more of a rise than the rule allows for 24 hours. It may be one more LEVEL of the rule, 512 MiB: a growth of at most that from the
# middle to the last third (the 24 hours of 2026-12-24 rose by 257 MiB in all, from before the store was full to the end), and a
# level of at most that over its limit, which stays under the 1,536 and 960 MiB that the limit of the host leaves beside the store.
# The slope against the freed blocks at most 0.75, halfway from the rule (0.5) to the fault it is there for (1.00, measured on the
# server before the fix: every block that the store drops stays).
SHORT_SLOWER = 10.0
SHORT_LEVEL_MIB = 512
SHORT_SLOPE = 0.75


def _some(m):
    return int(m[1]) > 0


def _slow(m):
    return float(m[1]) >= -SHORT_SLOWER


SHORT_LETS_GO = {
    1: ((r"(\d+) (?:restores then seeded|runs of four sessions|cuts), at least \d+", _some),),
    3: ((r"(\d+) pairs answered, (\d+) expected \(one every [\d.]+ s of [\d.]+ s of load\)",
         lambda m: _some(m) and 2 * int(m[1]) >= int(m[2])),),
    6: ((r"(\d+) samples of /metrics once the store was full", _some),
        (r"the store dropped at most (\d+) MiB of blocks, less than \d+: the rules of a full store tested nothing, "
         r"run longer", _some),
        (r"outside the store grows ([-+]\d+) MiB from the middle to the last third", lambda m: int(m[1]) <= SHORT_LEVEL_MIB),
        (r"outside the store (-?\d+) MiB in the last third, at most (-?\d+)", lambda m: int(m[1]) <= int(m[2]) + SHORT_LEVEL_MIB),
        (r"outside the store follows the freed blocks, slope (-?[\d.]+)", lambda m: float(m[1]) <= SHORT_SLOPE)),
    7: ((r"R6 \S+ (?:read|decode)(?: without drafts)? ([-+][\d.]+)% from the start", _slow),
        (r"the short prompts draw [\d.]+ tok/s in the last hour, [\d.]+ in the first", lambda m: True)),
    11: ((r"(\d+) (?:\w+ pictures answered right|pictures restored from the store|swapped pictures), at least \d+", _some),),
    12: ((r"(\d+) [a-z-]+ answered in full, at least \d+", _some),)}
# Always printed, whatever the short run says: what its OK does not mean.
SHORT_SAYS_NOT = (
    "SHORT DOES NOT JUDGE: whether there is enough load (rules 1, 3, 11, 12: their minimum counts are for 6 hours); whether memory outside "
    f"the store creeps (rule 6: here only a rise of more than {SHORT_LEVEL_MIB} MiB stops) and whether the speed holds (rule 7: here only a loss of "
    f"more than {SHORT_SLOWER:.0f}% in R6 stops), because its two ends lie an hour apart and not a day; the speed of the short prompts under "
    "the load (rule 7: printed only), because windows of 5 minutes differ by 10% in one pair of six on a server that is right; anything that needs hours to show "
    "(leaks, heat, rare hangs)")


def rule_lines(text):
    """{rule: (state, its reasons)} of the lines SOAK RULE of a report."""
    return {int(n): (state, why or "") for n, state, why in
            re.findall(r"(?m)^SOAK RULE (\d+) ([A-Z ]+): [^:\r\n]+(?:: ([^\r\n]*))?\r?$", text)}


def lets_go(n, why):
    """Whether every reason of rule n is one that a short run may have. A reason that is not known word by word is not."""
    # The one reason with a "; " of its own.
    reasons = why.replace("; run longer", ", run longer").split("; ")
    return all(any((m := re.fullmatch(words, reason)) and small(m) for words, small in SHORT_LETS_GO.get(n, ())) for reason in reasons)


def short_verdict(text, rules=12):
    """Whether a longer run may follow a short one, by the lines SOAK RULE of its report: [(True or False, what to print)].
    Every rule has to be there; OK is right; anything else only where lets_go says so of every reason."""
    said = rule_lines(text)
    out = []
    for n in range(1, rules + 1):
        if n not in said:
            out.append((False, f"rule {n} is not in the report"))
        elif said[n][0] != "OK":
            state, why = said[n]
            out.append((lets_go(n, why), f"rule {n} {state}: {why[:300]}"))
    if not re.search(r"(?m)^SOAK VERDICT ", text):
        out.append((False, "no SOAK VERDICT"))
    return out


# ---- A finished directory, judged again


def report_arguments(path):
    """The arguments that soak.sh gave its report, from the line it printed ("--- soak.py report ...", soak.out): the same limits
    again, none typed in here. The words are not quoted there, and one value has blanks (--gate-elsewhere)."""
    for name in ("soak.out", "soak.log"):
        file = path / name
        text = file.read_text(encoding="utf-8", errors="replace") if file.exists() else ""
        found = re.search(r"(?m)^--- soak\.py report (--[^\r\n]*)", text)
        if found:
            out = []
            for option in re.split(r" (?=--[a-z])", found[1]):
                name, _, given = option.partition(" ")
                out += [name, given] if given else [name]
            return out
    return None


def files_of(path):
    """{file: (bytes, SHA-256)} of a directory."""
    out = {}
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        digest_of = hashlib.sha256()
        with file.open("rb") as f:
            while piece := f.read(1 << 20):
                digest_of.update(piece)
        out[str(file.relative_to(path))] = (file.stat().st_size, digest_of.hexdigest())
    return out


def judge_again(path, session_file=None):
    """The report of a finished directory by the rules of this file, under the arguments of the report that it had, and the two
    verdicts side by side. Reads only: the files are hashed before and after. The exit code is that of the new report, 2 when it
    cannot be made, 1 when a file changed."""
    given = report_arguments(path)
    if given is None:
        print(f"AGAIN NO DATA: no line '--- soak.py report' in {path / 'soak.out'}: the limits it was judged by are not known")
        return 2
    before = files_of(path)
    old_log = next((path / name for name in ("c-report.out", "report.log") if (path / name).exists()), None)
    old = old_log.read_text(encoding="utf-8", errors="replace") if old_log else ""
    session = json.loads((path / "run.json").read_text()).get("session") or ""
    files = [Path(session_file)] if session_file else [path / f"{session}.txt", Path.home() / "rllm/sessions" / f"{session}.txt"]
    held = next((x for x in files if x.is_file()), None)
    if session_file and held is None:
        print(f"AGAIN NO DATA: no session file {session_file}")
        return 2
    keep = {k: os.environ.pop(k, None) for k in ("RLLM_SESSION", "RLLM_SESSION_FILE")}
    buffer = io.StringIO()
    try:
        if held:
            os.environ["RLLM_SESSION_FILE"] = str(held)
        with contextlib.redirect_stdout(buffer):
            code = main(["report", str(path), *given])
    except SystemExit:
        code = 2
    finally:
        os.environ.pop("RLLM_SESSION_FILE", None)
        os.environ.update({k: v for k, v in keep.items() if v is not None})
    new = buffer.getvalue()
    print(new, end="")
    print(f"AGAIN {path}, by {Path(__file__).name} {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]}, with the arguments of "
          f"its first report: {' '.join(given)}")
    print(f"AGAIN held to the session file {held}" if held else
          "AGAIN NOT HELD TO A SESSION FILE: none was found, so the times of the rows are not checked against the session (--session-file)")
    was, now_said = rule_lines(old), rule_lines(new)
    changed = []
    print(f"AGAIN {'rule':<5}{'old':<17}new" + ("" if old_log else "   (no c-report.out or report.log: the old verdict is not known)"))
    for n in sorted({*was, *now_said}):
        (a, a_why), (b, b_why) = was.get(n, ("-", "")), now_said.get(n, ("-", ""))
        print(f"AGAIN {n:<5}{a:<17}{b}")
        if (a, a_why) != (b, b_why):
            changed.append(n)
            print(f"AGAIN      old: {a_why[:400] or 'no reason'}\nAGAIN      new: {b_why[:400] or 'no reason'}")
    for name, text in (("OLD", old), ("NEW", new)):
        lines = re.findall(r"(?m)^SOAK (?:VERDICT|NO DATA) .*$", text)
        print(f"AGAIN {name} {lines[-1].strip() if lines else 'no verdict'}")
    print("AGAIN the two differ in rule " + ", ".join(map(str, changed)) if changed else "AGAIN the two say the same of every rule")
    after = files_of(path)
    if after != before:
        wrong = sorted(k for k in {*before, *after} if before.get(k) != after.get(k))
        print(f"AGAIN MISSED: files changed while they were judged: {', '.join(wrong[:5])}")
        return 1
    print(f"AGAIN {len(before)} files read, none changed")
    return code


# ======================================================================= main


def main(argv=None):
    parser = argparse.ArgumentParser(prog="soak.py")
    modes = parser.add_subparsers(dest="mode", required=True)
    p = modes.add_parser("prompts")
    p.add_argument("dir", type=Path)
    p.add_argument("--synthetic", type=Path, help="a directory with speed.json and batch_speed.json")
    p.add_argument("--sample", type=Path, help="the request of tools/capture/samples for the agent head")
    g = modes.add_parser("run")
    g.add_argument("dir", type=Path)
    g.add_argument("--cases", type=Path, required=True)
    g.add_argument("--expect", required=True, help="the state of the front the server must report: live, off, ...")
    g.add_argument("--seconds", type=float, required=True)
    g.add_argument("--scale", type=float, default=1.0, help="how much faster than the chosen rates the streams send")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--url", default="http://127.0.0.1:18082")
    g.add_argument("--watch-every", type=float, default=WATCH_EVERY_S)
    g.add_argument("--no-r6", action="store_true")
    g.add_argument("--dry", action="store_true")
    g.add_argument("--mtp-off-every", type=int, default=0,
                   help="every N-th short prompt carries x-rllm-mtp: off, by its turn; 0 (default): none")
    g.add_argument("--watch-mtp", choices=("off",), help="the sentences of the bit watch carry x-rllm-mtp: off")
    g.add_argument("--r6-nodraft", action="store_true",
                   help="each R6 gets a second pass on the same cases, every request with x-rllm-mtp: off "
                        "(r6-start-nodraft.log, r6-end-nodraft.log); default: no second pass")
    g.add_argument("--pictures", action="store_true",
                   help="a stream of requests with pictures whose answers are known, and every kind of them once before the "
                        "first R6; default: none")
    g.add_argument("--api-forms", action="store_true",
                   help="a stream of requests for JSON, forced calls, /v1/responses, logprobs, penalties and the like, and every kind of "
                        "them once before the first R6; default: none")
    v = modes.add_parser("short", help="whether a longer run may follow a short one, by the output of its report")
    v.add_argument("log", type=Path)
    j = modes.add_parser("again", help="judge a finished directory (or a copy of it) by the rules of this file, with the arguments of "
                         "its first report, and print the old and the new verdict side by side; writes nothing")
    j.add_argument("dir", type=Path)
    j.add_argument("--session-file", type=Path, help="default: SESSION.txt in DIR, else in ~/rllm/sessions")
    e = modes.add_parser("encoder", help="what a server log says of the image encoder: where=second|main|refused|none mib=N")
    e.add_argument("log", type=Path)
    h = modes.add_parser("host-limit", help="rule 6: the limit above loaded, MiB, for the store that these flags of the server give")
    h.add_argument("--images", action="store_true")
    d = modes.add_parser("samples", help="whether a series of nvidia-smi -lms is dense enough (server.sh)")
    d.add_argument("file", type=Path)
    d.add_argument("--start", type=float, help="when the sampler started, seconds since 1970")
    d.add_argument("--most-start", type=float, default=5, help="seconds to the first valid sample, at most")
    d.add_argument("--least-rate", type=float, required=True, help="lines a second over its span, at least")
    d.add_argument("--most-gap", type=float, required=True, help="seconds between two lines, or since the last, at most")
    s = modes.add_parser("report")
    s.add_argument("dir", type=Path)
    # Fixed before the run (rule 4): no default.
    s.add_argument("--r", type=float, required=True, help="rule 4: (fell_back + refused) / N of an earlier run of the server")
    # Fixed before the run (rule 6): no default.
    s.add_argument("--host-rule", choices=("a", "b"), required=True, help="rule 6: a judges the memory of the host, b only reports it")
    s.add_argument("--host-limit-mib", type=float)
    s.add_argument("--host-flat-mib", type=float)
    s.add_argument("--host-level-mib", type=float)
    s.add_argument("--host-follow-slope", type=float)
    s.add_argument("--vllm", type=Path, action="append", default=[])
    s.add_argument("--kv", choices=("fp8", "bf16", "fp4", "fp4b"), default="fp8")
    s.add_argument("--front-timeout-ms", type=float, default=FRONT_TIMEOUT_MS)
    s.add_argument("--peer-budget-mib", type=float)
    s.add_argument("--expect", help="default: what run.json says")
    # Only by name: no limit is changed by leaving something out.
    s.add_argument("--main-limit-mib", type=float, help=f"rule 5: the ceiling of the main card, default {MAIN_LIMIT_MIB}")
    s.add_argument("--gate-elsewhere", metavar="WHY",
                   help="rule 7: the hard gate against vLLM was judged in another session, and why; not with --vllm")
    s.add_argument("--images", choices=("on",), help="the server was started to read images: rule 5 needs its line about the "
                   "encoder, rule 11 the pictures. Default: known from the load and from /metrics")
    s.add_argument("--decode-nodraft-judges", action="store_true",
                   help="rule 7: the decode lines of R6 without drafts (r6-*-nodraft.log) judge the decode, the "
                        "lines with drafts are printed with their own verdict and do not count; default: the "
                        "lines with drafts judge, the ones without are reported only")
    # The flags of the server are not flags of this program: host-limit takes whatever is left.
    a, flags = parser.parse_known_args(argv)
    if flags and a.mode != "host-limit":
        parser.error(f"unrecognized arguments: {' '.join(flags)}")
    if a.mode == "host-limit":
        try:
            most, parts = host_limit(store_cap_mib(flags, a.images), a.images)
        except (ValueError, IndexError):
            parser.error(f"--prefix-cache-gib takes a whole number of GiB: {' '.join(flags)}")
        print(f"{most} {parts}")
        return 0
    if a.mode == "short":
        verdict = short_verdict(a.log.read_text(encoding="utf-8", errors="replace")) if a.log.is_file() else [(False, f"no {a.log}")]
        for fine, text in verdict:
            print(f"{'SHORT lets go' if fine else 'NOT OK'} {text}")
        print(SHORT_SAYS_NOT)
        return 0 if all(fine for fine, _ in verdict) else 1
    if a.mode == "again":
        try:
            return judge_again(a.dir, a.session_file)
        except (OSError, ValueError, KeyError) as e:
            print(f"AGAIN NO DATA: {type(e).__name__}: {e}")
            return 2
    if a.mode == "encoder":
        found = encoder(a.log)
        print(f"where={found['where'] or 'none'} mib={found['mib']}")
        if found["wrong"]:
            print(f"the line cannot be believed: {found['wrong']}", file=sys.stderr)
        return 1 if found["wrong"] else 0
    if a.mode == "run" and a.mtp_off_every < 0:
        parser.error("--mtp-off-every is 0 (none) or more")
    if a.mode == "report":
        if a.main_limit_mib is not None and not (math.isfinite(a.main_limit_mib) and a.main_limit_mib > 0):
            parser.error("--main-limit-mib is a number of MiB above 0")
        if a.gate_elsewhere is not None and (a.vllm or not a.gate_elsewhere.strip()):
            parser.error("--gate-elsewhere says why the hard gate is judged in another session, and goes without --vllm")
    if a.mode == "prompts":
        prompts(a.dir, a.synthetic, a.sample)
        return 0
    if a.mode == "run":
        a.dir.mkdir(parents=True, exist_ok=True)
        return Load(a).run(a.seconds, r6=not a.no_r6)
    if a.mode == "samples":
        # The local time of this host: server.sh asks on the host that runs nvidia-smi.
        ok, said = (density(a.file, a.least_rate, a.most_gap, start=a.start, most_start=a.most_start)
                    if a.file.exists() else (False, f"no {a.file}"))
        print(f"SAMPLES {said}")
        return 0 if ok else 1
    names = ("host_limit_mib", "host_flat_mib", "host_level_mib", "host_follow_slope")
    if a.host_rule == "a" and any(getattr(a, n) is None for n in names):
        parser.error("--host-rule a needs --host-limit-mib, --host-flat-mib, --host-level-mib and --host-follow-slope, "
                     "fixed before the run")
    for n in names:
        if getattr(a, n) is None:
            setattr(a, n, math.inf)
    a.gate = gate
    try:
        return report(a.dir, a)[1]
    except (OSError, ValueError, KeyError) as e:
        print(f"SOAK NO DATA: {type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
