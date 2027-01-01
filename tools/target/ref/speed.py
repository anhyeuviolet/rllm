"""R6, the speed of single requests: code, explain, story (short prompts) and three long documents of 88K, 220K and 255K
tokens. Every engine gets the same token IDs.

python speed.py prompts CASES.json                          # in the reference image
python speed.py http CASES.json [--url URL] [--engine NAME] [--answers DIR] [--front on|off] [--cold [--cold-first N]] [--mtp off] [--sent FILE]
python speed.py report LOG --vllm LOG [--vllm LOG] --marks [PREVIOUS_LOG] [--kv bf16|fp8] [--session-file FILE]
                                                            # two cards: the hard marks, misses fail
python speed.py report LOG --one-card-before LOG [--kv bf16|fp8]   # one card: the floors only
python speed.py report LOG --against-fp8 FP8_LOG [--against-fp8 FP8_LOG] [--kv fp4|fp4b] [--session-file FILE]
                                                            # 4-bit KV: 98% of FP8 of the same session
python speed.py compare LOG [PREVIOUS_LOG]                  # any engine: no 5% slower
python speed.py pairs CASES.json [--url URL] [--engine NAME] [--answers DIR] [--sent FILE]
python speed.py pair-report LOG --alone LOG                 # what the second card saves
python speed.py hit-prompts HIT.json                        # in the reference image
python speed.py hit HIT.json [--url URL] [--engine NAME] [--sent FILE] [--pid PID]
python speed.py hit-report LOG [--one-card]                 # a kept prefix, then the rest
python speed.py hit-compare ONE_CARD_LOG TWO_CARD_LOG       # the answers of both

A wrong passcode does not stop a run: its row says so, and `report` and `compare` fail at their end.

The long cases ignore end tokens, so every engine generates as many tokens after them. Before
2026-12-17 `long` ended by itself after at most 60 tokens. A log from then shares the short cases
only, and the 5% rule of `long` starts again with the first log after it.

A server with a second card reads the first layers of a long prompt there, "through the pipe":

- `--front off` sends the header X-Rllm-Front: off, which reads the request on one card in a server
  with a second card. `--sent FILE` adds a line for every request to FILE: the header, the tokens of
  the prompt and how many of them were cached, for front_metrics.py, which holds them against the counters.
- `--marks` judges with hard marks: reading 88K above READ_TARGET and above vLLM, 220K
  and 255K above vLLM. A miss fails. It needs --vllm.
- `--cold` keeps every long prompt cold in a server that keeps prefixes. The token count must stay
  that of the cases (LONG, and the vLLM logs), so no marker is added: two neighbouring tokens inside
  the first block of 2,048 change places, another pair for every send of the run, the warm-up
  included. The first block differs, the whole chain of blocks after it does too, and no send can
  find another. Every send must still report zero cached tokens, as without --cold. Each row then
  has `prefix_cache_bytes` from /metrics after it. `--cold-first N` (default 1) is the variant of
  the first long send: a second R6 of the same server (the end of the soak, soak.py) starts past the
  variants of the first, so that it finds none of them kept. A run takes one variant per long send:
  15 with the cases of today (five sends of each long case), one more when the first case, sent once
  to warm up, is long.
- `pairs` reads each long case in pairs, the pipe on and off in one server process, in the order
  A B B A, with the seed of the pair: both answers must be the same. `pair-report` gives the saving
  and labels a drifted base: when the reads with the pipe off inside the pairs are more than 1%
  slower than a separate run on one card (--alone, an R6 log of the same day), the saving is taken
  against the faster of the two.
- `hit` is "hit then continue". For each group a first request leaves a snapshot at exactly
  `hit` tokens (prefix of `hit` tokens, then fewer than 2,048 more). Then every request is that
  prefix and a tail of its own that differs from every other tail inside the first block after the
  prefix, so it finds exactly `hit` tokens: the store keeps snapshots at multiples of 2,048 only
  (snapshot_marks in crates/rllm-runtime/src/prefix.rs). Ten tails per rest, the pipe on and off in
  the order A B B A. In every group every request with the pipe on is
  then sent again with it off; it finds its own snapshot at the last block below its length, and
  its answer must be the same: the text, the piece of every streamed event, 16 tokens, never empty.
  That snapshot was written by the read through the pipe, so the resend checks the last block, not
  the whole rest: `hit-compare` holds every answer to that of the same request in a server on one
  card. `hit-report` checks every cached count against the planned one, wants the pipe faster in
  the main groups, and finds the threshold R in the sweep: it is the fewest
  chunks of the rest from which on the pipe is at least 2% faster, at that size and every larger.
  With --one-card (a server without a second card) the times and R are printed, not judged.
  `--pid` is the server's process as the host sees it: every row then has `after`, what the server
  held after the send (time, RssAnon, the bytes of the store, finished requests, seeded tokens and
  prompts through the pipe), for host_memory.py.

How a report judges:

- There are two ways. `--marks` is the server on two cards: reading 88K
  above READ_TARGET and above vLLM, 220K and 255K above vLLM, decoding of the short cases at 138
  and of 220K and 255K at vLLM. Without a log of vLLM that fails. Without `--marks` it is the server
  on one card: no more than 5% slower than the last R6 on one card in the same KV format
  (`--one-card-before`, or PREVIOUS_LOG; one of them is needed) and no lower than 95% of READ_88K,
  with the line ONE CARD. Use `compare` for incomplete historical logs.
  vLLM is not needed there.
- `--vllm` may come more than once (the two runs of vLLM in a session): each size takes the faster
  number, prints both, and says "vLLM drifted" when they part by more than 2%.
- Every row of `http` and `pairs` carries `session` (RLLM_SESSION), `t` (time.time() when it is
  written) and `dry` (a case of a dry run). With `--vllm` every row of every log must carry the
  session of a session file (`--session-file`, default RLLM_SESSION_FILE) and a
  `t` from its SESSION_START to the time of judging, or to its SESSION_DONE when it has one.
- `--against-fp8` judges a run in fp4 or fp4b and nothing else: decoding
  of every case and prompt reading each at least KV_LEAST of the medians of R6 in FP8. Prompts of up to
  SHORT_PROMPT tokens go through kernels of their own and have a line of their own, which counts too. Both
  logs have to be of the session of the session file, of the same prompts, and of the same `setup`: the
  card, the state of the second card and every flag of the server but --kv-format, as `http --setup`
  writes them into each row. Given twice, the faster FP8 counts. It takes no other baseline and none of the
  marks, and a run in FP8 or BF16 is refused.
- RLLM_SIZE=dry makes `prompts` write the small cases of a dry run (LONG_DRY, DRY_TOKENS), each with
  `dry`. A report of dry rows judges no speed: every speed is a line DRY, the data is still checked
  (samples, lengths, passcodes, session), the last line is DRY RUN: not evidence, and the code is 0
  when the data is right. Dry and real rows together are MIXED; `--marks` refuses dry rows.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

SHORT = ("code", "explain", "story")
# Lines of the document, then tokens of the whole prompt.
LONG = {"long": (2500, 87893), "long_220k": (6200, 219613), "long_255k": (7200, 255203)}
LONG_TOKENS = 500
PASSCODE = "4729-XANH"
# The passcode has to come at once. What follows the answer is only there to be timed.
PASSCODE_WITHIN = 200
# The dry run: the same cases, small. Lines and
# tokens of 4, 5 and 6 chunks of 2,048, each about 1,000 tokens from a boundary of two chunks, so
# that every long prompt goes through the pipe. Counted with the tokenizer of the checkpoint
# (its tiktoken.model and pretokenize_regex; the chat template adds 23 tokens, as LONG has it).
LONG_DRY = {"long": (210, 7163), "long_220k": (269, 9214), "long_255k": (329, 11273)}
DRY_TOKENS = 256
SIZE_ENV = "RLLM_SIZE"
# Reading the 88,000 tokens of `long`, tok/s, more than 5% below what rllm read last in the same KV
# format fails: the medians recorded on an RTX PRO 5000 here. On
# two cards the target is above READ_TARGET and above vLLM of the same session (--marks); on one
# card the targets of the project are not judged.
READ_88K = {"bf16": 14425, "fp8": 13873}
# The 4-bit formats have no speed of their own yet: `--against-fp8` holds them to FP8 of the same session.
# Without it no floor is judged.
KV_4BIT = ("fp4", "fp4b")
KV_FORMATS = (*READ_88K, *KV_4BIT)
KV_LEAST = .98
# What sparse_attention and its rows read (attention.cu), and not the kernels of longer contexts.
SHORT_PROMPT = 256
DEFAULT_KV = "bf16"
READ_TARGET = 16500
# Two runs of vLLM that part by more than this at a size drifted.
VLLM_DRIFT = .02
ONE_CARD = "ONE CARD: the targets of the project are not judged on one card"
DRY_END = "DRY RUN: not evidence"
MIXED = "MIXED: dry and real rows"

# The block of the prefix store, tokens.
BLOCK = 2048
FRONT_HEADER = "X-Rllm-Front"
# `off` answers one token a step without drafts, bit for bit as plain decoding (rllm-server).
MTP_HEADER = "x-rllm-mtp"
# The key of a server that has one (the service, tools/target/rllm-service.sh): from the environment, by
# this name, and nowhere else (tools/api/client.py does the same).
KEY_ENV = "NINFER_KEY"
# The name that the server was given with --model, as rllm-service.sh reads it: another name is a 404.
MODEL_ENV = "RLLM_MODEL"
MODEL = "qwen4-35b-a3b"


def key_headers():
    """The header of the key in NINFER_KEY, or none without one. A key with a control character is refused
    without its value: http.client would put the whole header into the text of its error."""
    value = (os.environ.get(KEY_ENV) or "").strip()
    if not value:
        return {}
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise SystemExit(f"{KEY_ENV} contains a control character; fix the variable (the value is not shown)")
    return {"Authorization": "Bearer " + value}


def model_name():
    """The name of the model in RLLM_MODEL, or the default of the server without one."""
    value = os.environ.get(MODEL_ENV) or MODEL
    if not re.fullmatch(r"[A-Za-z0-9._-]+", value):
        raise SystemExit(f"{MODEL_ENV} is letters, digits, dot, dash and underscore, not {value!r}")
    return value


# Where --cold starts to look for a pair to swap: past the head of the chat template.
COLD_FROM = 16
# The saving of two cards that rllm-front measured inside one process, percent of a read on one
# card: printed beside the saving over HTTP.
IN_PROCESS = {"long": 27.9, "long_220k": 29.5, "long_255k": 30.1}
# A base more than this much slower than a separate run has drifted.
DRIFT = .01
# A B B A.
ORDER = ("on", "off", "off", "on")
PAIRS = 5
# Groups of `hit`: name, tokens that every request finds, the rests after them, and whether it is
# the sweep of R rather than one of the three main groups. 8K, 100K and 200K are 4, 50 and
# 100 blocks. The answers of every group are checked.
HIT_GROUPS = (
    ("hit8k", 4 * BLOCK, (40 * BLOCK,), False),
    ("hit100k", 50 * BLOCK, (10 * BLOCK,), False),
    ("hit200k", 100 * BLOCK, (4 * BLOCK,), False),
    ("sweep100k", 50 * BLOCK, tuple(c * BLOCK for c in (3, 4, 6, 8)), True),
)
# What /metrics says after every send of `hit`, for the memory of the server against its sends.
AFTER_SEND = {"store": "rllm:prefix_cache_bytes", "finished": "rllm:requests_finished_total",
              "seeded": "rllm:front_seeded_tokens_total", "piped": "rllm:front_prompts_total",
              "blocks": "rllm:prefix_cache_blocks", "snapshots": "rllm:prefix_cache_snapshots"}
# Rounds of the sweep of `hit`, each with ten new tails a rest: more of them take the store
# well past its cap. The first round is the same whatever their number.
SWEEP_ROUNDS_ENV = "RLLM_HIT_SWEEP_ROUNDS"
# The most rounds whose seeds are all different (tail_seed): the later rounds of a rest take 100
# seeds, 2 * PAIRS a round after the first.
SWEEP_ROUNDS_MAX = 1 + 100 // (2 * PAIRS)


def tail_seed(g, r, j):
    """The seed of the document of tail `j` of rest `r` of group `g` of `hit`. The first round
    (j < 2 * PAIRS) has seeds of its own; the later ones meet none of them, nor each other while there are at
    most SWEEP_ROUNDS_MAX rounds and fewer than 10 rests a group."""
    return 1000 + 100 * g + 10 * r + j if j < 2 * PAIRS else 100_000 + 1000 * g + 100 * r + j
# Tokens of the first request of a group: the prefix and fewer than a block more, so that its last
# snapshot is the prefix.
PRIME = 1024
HIT_TOKENS = 16
# The pipe has to be this much faster for the threshold R.
THRESHOLD_GAIN = .02


def document(n):
    lines = [f"Dòng {i}: kho hàng số {i % 97} ghi nhận {i * 7 % 1000} thùng sơn chống thấm, "
             f"người kiểm là nhân viên mã NV{i % 53}." for i in range(n)]
    i = n * 2 // 3
    lines[i] = f"Dòng {i}: MẬT MÃ KÉT SẮT LÀ {PASSCODE}."
    return "\n".join(lines) + "\n\nMật mã két sắt là gì? Trả lời một dòng."


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("/ckpt", trust_remote_code=True)


def dry_size():
    """Whether RLLM_SIZE asks for the small cases of a dry run."""
    size = os.environ.get(SIZE_ENV, "")
    if size not in ("", "dry"):
        raise ValueError(f"{SIZE_ENV}={size}: dry, or nothing")
    return size == "dry"


def lengths(dry):
    """{name: (lines, tokens)} of the long cases, and the tokens they generate."""
    return (LONG_DRY, DRY_TOKENS) if dry else (LONG, LONG_TOKENS)


def stamp(row, case):
    """The session (RLLM_SESSION), the time of the row, and whether it is of a dry run."""
    session = os.environ.get("RLLM_SESSION")
    if session:
        row["session"] = session
    row["t"] = time.time()
    if case.get("dry"):
        row["dry"] = True
    return row


def prompts(path, tok=None):
    dry = dry_size()
    table, generate = lengths(dry)
    tok = tok or tokenizer()
    texts = {
        "code": "Viết hàm Python kiểm tra số nguyên tố bằng Miller-Rabin, có chú thích tiếng Việt.",
        "explain": "Giải thích ngắn gọn bằng tiếng Việt: vì sao bầu trời có màu xanh?",
        "story": "Viết một đoạn văn 400 chữ tiếng Việt kể về một buổi sáng ở chợ quê.",
    }
    texts.update((name, document(lines)) for name, (lines, _) in table.items())
    cases = []
    for name, text in texts.items():
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                      enable_thinking=False, tokenize=True, return_dict=False)
        case = {"name": name, "prompt": list(ids), "max_tokens": 1500}
        if name in table:
            case.update(max_tokens=generate, ignore_end=True, passcode=PASSCODE,
                        passcode_within=PASSCODE_WITHIN)
            if len(ids) != table[name][1]:
                raise ValueError(f"unexpected length of {name}: {len(ids)}")
        if dry:
            case["dry"] = True
        cases.append(case)
        print(name, len(ids))
    path.write_text(json.dumps(cases))


def cold(prompt, variant):
    """The prompt with the `variant`-th pair of unequal neighbours from COLD_FROM on swapped, a pair
    inside the first block. As many tokens, the same ones, and another first block for every
    variant from 1 on."""
    found = 0
    for at in range(COLD_FROM, min(BLOCK, len(prompt)) - 1, 2):
        if prompt[at] != prompt[at + 1]:
            found += 1
            if found == variant:
                out = list(prompt)
                out[at], out[at + 1] = out[at + 1], out[at]
                return out
    raise ValueError(f"the first block has fewer than {variant} pairs to swap")


def cached_of(usage):
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0


def answer_of(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def note(sent, tool, front, usage, mtp=None):
    """One line of --sent: what a request asked of the pipe, and what the server read. `mtp` (the
    value of x-rllm-mtp) is a field of the line only when it was sent."""
    if sent is not None and usage:
        row = dict(tool=tool, front=front or "on", prompt=usage["prompt_tokens"], cached=cached_of(usage))
        if mtp:
            row["mtp"] = mtp
        with open(sent, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def send(url, prompt, seed, max_tokens, ignore_end=False, front=None, pieces=None, mtp=None):
    """The text of one answer, its usage, and the times of the start, the first and the last token.
    `pieces`, a list, gets the text of every streamed event, about a token each. `mtp`: the value of
    the header x-rllm-mtp, `off` for one token a step without drafts."""
    body = dict(model=model_name(), prompt=prompt, max_tokens=max_tokens,
                seed=seed, stream=True, stream_options={"include_usage": True},
                temperature=1., top_k=20, top_p=.95, min_p=.05)
    if ignore_end:
        body["ignore_eos"] = True
    headers = {"Content-Type": "application/json", **key_headers()}
    if front == "off":
        headers[FRONT_HEADER] = "off"
    if mtp:
        headers[MTP_HEADER] = mtp
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(), headers=headers)
    first = last = usage = None
    text = ""
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            if event["choices"]:
                last = time.perf_counter()
                first = first or last
                text += event["choices"][0]["text"]
                if pieces is not None:
                    pieces.append(event["choices"][0]["text"])
    return text, usage, start, first, last


def request(url, case, seed, max_tokens, front=None, prompt=None, sent=None, tool="r6", **more):
    """As `send`, for a case of R6. Fails on another length or a cached token. `more` is `mtp`, which
    goes on only when it is given."""
    prompt = case["prompt"] if prompt is None else prompt
    text, usage, start, first, last = send(url, prompt, seed, max_tokens, case.get("ignore_end"), front, **more)
    note(sent, tool, front, usage, **more)
    if usage["prompt_tokens"] != len(prompt) or cached_of(usage):
        raise ValueError("input length or prefix cache hit")
    if case.get("ignore_end") and usage["completion_tokens"] != max_tokens:
        raise ValueError(f"{usage['completion_tokens']} tokens instead of {max_tokens}")
    return text, usage, start, first, last


def metric(url, name):
    """One metric of /metrics, summed over its labels, or None."""
    return metrics(url, [name])[name]


def metrics(url, names):
    """{name: value} of /metrics, each summed over its labels, None for one that is not there, and
    for all of them when /metrics cannot be read. One request for all."""
    found = dict.fromkeys(names)
    try:
        with urllib.request.urlopen(url + "/metrics", timeout=10) as r:
            text = r.read().decode()
    except OSError:
        return found
    for line in text.splitlines():
        if line and not line.startswith("#"):
            head, _, value = line.rpartition(" ")
            name = head.split("{")[0]
            if name in found:
                found[name] = (found[name] or 0) + float(value)
    return found


def rss_mib(pid):
    """RssAnon of a process, MiB, or None: the memory of the server that is not a file."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def http(path, url, engine, answers, front=None, cold_prompts=False, sent=None, cold_first=1, mtp=None, setup=None):
    """R6 against a server. `cold_first`: the cold variant of the first long send, the warm-up
    included; a second R6 of one server that keeps prefixes starts past the variants of the first.
    `mtp`: x-rllm-mtp on every request, the warm-up too, and `mtp` in every row and line of `sent`.
    `setup`: what the server runs on and with, but for its KV format, in every row for --against-fp8."""
    if cold_first < 1:
        raise ValueError(f"the first cold variant is 1 or more, not {cold_first}")
    # Only when asked: the keyword goes to `request` then, as it never did before.
    more = dict(mtp=mtp) if mtp else {}
    cases = json.loads(path.read_text())
    # server.sh and soak.py keep the request log beside the server log.
    kv = server_kv(Path(sent or path)) if engine == "rllm" else None
    variant = cold_first - 1

    def prompt_of(case):
        nonlocal variant
        if not cold_prompts or len(case["prompt"]) <= BLOCK:
            return case["prompt"], None
        variant += 1
        return cold(case["prompt"], variant), variant

    request(url, cases[0], 0, 8, front, prompt_of(cases[0])[0], sent, **more)
    for case in cases:
        for seed in range(5):
            prompt, kept_cold = prompt_of(case)
            text, usage, start, first, last = request(url, case, seed, case["max_tokens"], front, prompt, sent, **more)
            if answers:
                (answers / f"{case['name']}-{seed}.txt").write_text(text, encoding="utf-8")
            passcode_ok = case["passcode"] in text[:case["passcode_within"]] if "passcode" in case else None
            n, k = len(case["prompt"]), usage["completion_tokens"]
            row = dict(engine=engine, name=case["name"], seed=seed, prompt=n, tokens=k,
                       ttft=first-start, read=n/(first-start), decode=(k-1)/(last-first),
                       passcode_ok=passcode_ok)
            if kv:
                row["kv"] = kv
            if setup:
                row["setup"] = setup
            if front:
                row["front"] = front
            if mtp:
                row["mtp"] = mtp
            if cold_prompts:
                row.update(cold=kept_cold, cached=cached_of(usage),
                           prefix_cache_bytes=metric(url, "rllm:prefix_cache_bytes"))
            print("R6", json.dumps(stamp(row, case)), flush=True)


def pairs(path, url, engine, answers, sent=None, repeat=PAIRS):
    """The long cases, each `repeat` pairs of the pipe on and off, A B B A."""
    cases = json.loads(path.read_text())
    request(url, cases[0], 0, 8, sent=sent)
    for case in cases:
        if case["name"] not in LONG:
            continue
        for pair in range(repeat):
            for front in ORDER[2 * (pair % 2):][:2]:
                text, usage, start, first, last = request(url, case, pair, case["max_tokens"], front, sent=sent)
                if answers:
                    (answers / f"{case['name']}-{pair}-{front}.txt").write_text(text, encoding="utf-8")
                n, k = len(case["prompt"]), usage["completion_tokens"]
                print("R6", json.dumps(stamp(dict(engine=engine, name=case["name"], seed=pair, pair=pair, front=front,
                                                  prompt=n, tokens=k, ttft=first-start, read=n/(first-start),
                                                  decode=(k-1)/(last-first), answer=answer_of(text)), case)), flush=True)


def load(path):
    return [json.loads(s[3:]) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.startswith("R6 ")]


def server_kv(path):
    server = path.with_name("server.log")
    if server.is_file():
        with server.open(encoding="utf-8") as lines:
            formats = {line.split(", keys and values in ")[1].strip() for line in lines
                       if line.startswith("ready on ") and ", keys and values in " in line}
        if len(formats) > 1:
            raise ValueError(f"mixed KV formats in {server}")
        return next(iter(formats), None)


def recorded_kv(path, marks=False):
    """rllm-speed writes KV FORMAT in run.log. For HTTP the server says it in server.log,
    which may be missing when only r6.log was kept."""
    formats = set()
    missing = recorded = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("KV FORMAT "):
            formats.add(line[len("KV FORMAT "):].strip())
        elif line.startswith("R6 "):
            row = json.loads(line[3:])
            if row.get("engine") != "rllm":
                raise ValueError(f"{path}: expected rllm in every row, got {row.get('engine')!r}")
            fields = [str(row[k]) for k in ("kv", "kv_format") if row.get(k) is not None]
            missing |= not fields
            recorded |= bool(fields)
            formats.update(fields)
    if missing and (marks or recorded):
        raise ValueError(f"{path}: a row has no KV format")
    if path.name in ("r6.log", "r6-end.log", "r6-start.log"):
        server = server_kv(path)
        if server:
            formats.add(server)
    if len(formats) > 1 or not formats.issubset(KV_FORMATS):
        raise ValueError(f"KV format mismatch: invalid or mixed KV formats for {path}: {sorted(formats)}")
    return next(iter(formats), None)


def check_kv(log, befores, asked, marks):
    """Check every baseline before judging any speed."""
    kv = recorded_kv(log, marks)
    if not kv:
        raise ValueError(f"KV format was not recorded in {log}")
    if asked and kv != asked:
        raise ValueError(f"KV format mismatch: {log} used {kv}, --kv says {asked}")
    for before in befores:
        previous = recorded_kv(before)
        if previous is None:
            raise ValueError(f"KV format was not recorded in {before}: one-card floor not judged")
        if previous != kv:
            raise ValueError(f"KV format mismatch: current run {kv}, previous log {before} used {previous}")
    return kv


class Mixed(ValueError):
    """Dry rows and real ones in the logs that are judged together."""

    def __init__(self, where):
        super().__init__(f"{MIXED} ({where})")


def dryness(*paths):
    """Whether the rows of these logs are of a dry run: all of them, or none (Mixed). A log without
    rows says nothing."""
    kinds = {bool(r.get("dry")) for p in paths for r in load(p)}
    if len(kinds) > 1:
        raise Mixed(", ".join(map(str, paths)))
    return kinds == {True}


def wrong_passcodes(path):
    """Cases and seeds whose answer lacks it. A row that does not say counts as wrong."""
    return [f"{r['name']} seed {r['seed']}" for r in load(path) if r["name"] in LONG and not r.get("passcode_ok")]


def summary(path, need=(*SHORT, *LONG), say_dry=False, label=""):
    """Medians by case. A log may lack the cases that are not in `need`. The lengths are those of
    its rows: LONG_DRY and DRY_TOKENS for dry rows. With `say_dry` (a dry run) every number is a
    line DRY; `label` names the engine there."""
    rows = load(path)
    table, generate = lengths(dryness(path))
    medians = {}
    for name in (*SHORT, *LONG):
        group = [r for r in rows if r["name"] == name]
        if not group and name not in need:
            continue
        if sorted(r["seed"] for r in group) != list(range(5)):
            raise ValueError(f"missing or duplicate samples for {name} in {path}")
        if name in LONG and any(r["prompt"] != table[name][1] for r in group):
            raise ValueError(f"another prompt for {name} in {path}")
        # With end tokens ignored every answer is as long. Older logs are not like that.
        medians[name] = {"full": all(r["tokens"] == generate for r in group)}
        for field in ("ttft", "read", "decode"):
            values = [r[field] for r in group]
            if not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError("bad timing")
            median = medians[name][field] = statistics.median(values)
            if not say_dry:
                print(f"{name} {field} median={median:.4f} range={min(values):.4f}..{max(values):.4f}")
            elif field == "ttft":
                print(f"DRY {name} ttft {median:.4f} s{label}")
            else:
                print(f"DRY {name} {field} {median:.1f} tok/s{label} (range {min(values):.1f}..{max(values):.1f})")
        recorded = {r["seed"]: round(r["record_ms"], 1) for r in group if r.get("record_ms")}
        if recorded:
            print(f"{name} recording of decode graphs, part of the decode time: ms by seed {recorded}")
        kept = [r["prefix_cache_bytes"] for r in group if r.get("prefix_cache_bytes") is not None]
        if kept:
            print(f"{name} prefix_cache_bytes after each send: {kept}")
    return medians


def utc(text):
    """Unix seconds of a time of the session file, 2026-12-19T10:15:00Z: UTC, whatever the zone here."""
    return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc).timestamp()


def session_file(path):
    """(name, start, done) of a session file: the
    name is that of the file, the times are Unix seconds, `done` is None while the session runs."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    start = [s.split()[1] for s in lines if s.startswith("SESSION_START ")]
    done = [s.split()[-1] for s in lines if s.startswith("SESSION_DONE ")]
    if len(start) != 1 or len(done) > 1:
        raise ValueError(f"{path}: {len(start)} lines SESSION_START and {len(done)} SESSION_DONE, not 1 and at most 1")
    return Path(path).stem, utc(start[0]), utc(done[0]) if done else None


def same_session(logs, path, now=None, rows_of=None):
    """What is wrong with the rows of `logs` ([(label, path)]) against the session file at `path`:
    a row without `session` or `t`, another session, a time before SESSION_START or after the end,
    which is SESSION_DONE (its second included) or, while the session runs, the time of judging."""
    if path is None:
        return ["no session file (--session-file, RLLM_SESSION_FILE): the logs cannot be held to one session"]
    try:
        name, start, done = session_file(path)
    except (OSError, ValueError) as e:
        return [f"the session file: {e}"]
    now = time.time() if now is None else now
    end = done + 1 if done is not None else now
    if done is None:
        print(f"SESSION {name}: rows from {start:.0f} to {end}, the time of judging (the session is still open)")
    else:
        print(f"SESSION {name}: rows from {start:.0f} to {end:.0f}, its SESSION_DONE")
    wrong = []
    asked = os.environ.get("RLLM_SESSION")
    if asked and asked != name:
        wrong.append(f"RLLM_SESSION is {asked}, the session file is that of {name}")
    for label, log in logs:
        rows = (rows_of or load)(log)
        if not rows:
            wrong.append(f"{label}: no rows in {log}")
            continue
        without = sum("session" not in r for r in rows)
        if without:
            wrong.append(f"{label}: {without} of {len(rows)} rows without a session")
        others = sorted({r["session"] for r in rows if "session" in r} - {name})
        if others:
            wrong.append(f"{label}: rows of another session {others}, not {name}")
        times = [r["t"] for r in rows if isinstance(r.get("t"), (int, float))]
        if len(times) != len(rows):
            wrong.append(f"{label}: {len(rows) - len(times)} of {len(rows)} rows without a time")
        early, late = sum(t < start for t in times), sum(t > end for t in times)
        if early:
            wrong.append(f"{label}: {early} rows before the SESSION_START of {name}")
        if late:
            wrong.append(f"{label}: {late} rows after " + ("its SESSION_DONE" if done is not None else "the time of judging"))
    return wrong


def stamped(logs, rows_of=None):
    """Dry rows without a session file: each still has to carry its session and its time."""
    wrong = []
    for label, log in logs:
        rows = (rows_of or load)(log)
        missing = sum("session" not in r or "t" not in r for r in rows)
        if missing:
            wrong.append(f"{label}: {missing} of {len(rows)} rows without a session or a time")
    return wrong


def faster(logs, say_dry=False, of="vLLM"):
    """The medians of several logs of vLLM, or of FP8: at every case and field the faster number. At the
    long cases both are printed, and "vLLM drifted" when they part by more than VLLM_DRIFT."""
    if len(logs) == 1:
        return logs[0][1]
    head = "DRY " if say_dry else ""
    merged = {}
    for name in logs[0][1]:
        merged[name] = {"full": all(m[name]["full"] for _, m in logs)}
        for field in ("ttft", "read", "decode"):
            values = [m[name][field] for _, m in logs]
            best = merged[name][field] = min(values) if field == "ttft" else max(values)
            if name in LONG and field != "ttft":
                drift = max(values) / min(values) - 1
                print(f"{head}{of.upper()} {name} {field}: " + " / ".join(f"{v:.1f}" for v in values)
                      + f" tok/s, the faster {best:.1f}" + (f"; {of} drifted, {drift * 100:.1f}% apart" if drift > VLLM_DRIFT else ""))
    return merged


def slower(actual, previous):
    """What fell by more than 5% among the cases that both logs measured alike."""
    found = []
    for name, now in actual.items():
        before = previous.get(name)
        if before is None or (name in LONG and not (before["full"] and now["full"])):
            print(f"{name}: not compared, the previous log has no answers of the same length")
            continue
        fields = ("read", "decode") if name in LONG else ("decode",)
        found += [f"{name} {f}" for f in fields if now[f] < .95 * before[f]]
    return found


def short_answers(actual):
    """The long cases whose answers are not all as long as asked: a fault of the data, never of speed."""
    return [f"{name} length" for name in LONG if not actual[name]["full"]]


def floor_88k(actual, kv):
    read = actual["long"]["read"]
    if kv not in READ_88K:
        print(f"long read {read:.1f}: no floor is recorded for {kv}")
        return []
    return [f"long read {read:.1f}, more than 5% below the {READ_88K[kv]} of {kv}"] if read < .95 * READ_88K[kv] else []


def missed_hard(actual, vllm, kv="fp8", head=""):
    """Two cards (--marks): the floor of READ_88K, decoding of the short cases at 138, reading 88K
    above READ_TARGET and above vLLM, 220K and 255K above vLLM in reading and decoding. vLLM is the
    faster of its logs. Without one it fails; nothing is a gap."""
    found = [f"{name} decode" for name in SHORT if actual[name]["decode"] < 138] + floor_88k(actual, kv)
    read = actual["long"]["read"]
    if read <= READ_TARGET:
        found.append(f"long read {read:.1f}, the mark is above {READ_TARGET}")
    if vllm is None:
        return found + ["the hard marks need a log of vLLM"]
    for name in LONG:
        ours, mark = actual[name]["read"], vllm[name]["read"]
        print(f"{head}MARK {name} read: rllm {ours:.1f} tok/s, vLLM {mark:.1f} tok/s, {(ours / mark - 1) * 100:+.1f}%"
              + (f", target {READ_TARGET}" if name == "long" else ""))
        if ours <= mark:
            found.append(f"{name} read {ours:.1f}, the mark is above vLLM {mark:.1f}")
    for name in ("long_220k", "long_255k"):
        if actual[name]["decode"] < vllm[name]["decode"]:
            found.append(f"{name} decode, vLLM {vllm[name]['decode']:.1f}")
    return found


def one_setup(logs):
    """What is wrong with the rows of `logs` ([(label, path)]) for a comparison of the format alone: a row
    that does not say its setup, two setups, or other prompts."""
    wrong, setups, prompts_ = [], {}, {}
    for label, log in logs:
        rows = load(log)
        said = {r.get("setup") for r in rows}
        if None in said or not said:
            wrong.append(f"{label}: rows without a setup, so nobody knows on which card and with which flags (http --setup)")
        for s in said - {None}:
            setups.setdefault(s, []).append(label)
        asked = tuple(sorted((r["name"], r["seed"], r["prompt"], r.get("cold") or 0, r.get("mtp") or "") for r in rows))
        prompts_.setdefault(asked, []).append(label)
    if len(setups) > 1:
        wrong.append("not the same setup: " + "; ".join(f"{', '.join(who)}: {s}" for s, who in setups.items()))
    if len(prompts_) > 1:
        wrong.append("not the same prompts: " + " / ".join(", ".join(who) for who in prompts_.values()))
    return wrong


def held_to_fp8(actual, base, prompts_of, kv):
    """The lines of --against-fp8. Returns what is below KV_LEAST of FP8."""
    found = []

    def held(what, now, before, unit="tok/s", more=""):
        fine = now >= KV_LEAST * before
        print(f"KV SPEED {kv} {what}: {now:.1f} {unit}, FP8 {before:.1f}, {now / before:.1%}{more}, "
              f"at least {KV_LEAST:.0%}: {'OK' if fine else 'MISSED'}")
        if not fine:
            found.append(f"{what} {now / before:.1%}")

    for name in (*SHORT, *LONG):
        held(f"{name} decode", actual[name]["decode"], base[name]["decode"])
    short = [n for n in (*SHORT, *LONG) if prompts_of[n] <= SHORT_PROMPT]
    for name in (*SHORT, *LONG):
        if name not in short:
            held(f"{name} read", actual[name]["read"], base[name]["read"])
    if short:
        # Together: one of them is a few milliseconds.
        tokens = sum(prompts_of[n] for n in short)
        now, before = (sum(m[n]["ttft"] for n in short) for m in (actual, base))
        held(f"read of prompts of up to {SHORT_PROMPT} tokens", tokens / now, tokens / before,
             more=f" ({', '.join(f'{n} {prompts_of[n]}' for n in short)} tokens: {now * 1e3:.1f} ms, FP8 {before * 1e3:.1f} ms)")
    return found


def against_fp8(args):
    """`report --against-fp8`: the rule for a run in 4 bits. Ends as `judge_logs` does."""
    if args.marks or args.vllm or args.one_card_before or args.previous:
        sys.exit("--against-fp8 is a judge of its own: no --marks, --vllm, --one-card-before or PREVIOUS_LOG with it")
    logs = [("rllm", args.log)] + [(f"FP8 {i}", p) for i, p in enumerate(args.against_fp8, 1)]
    failed, dry = [], False
    try:
        dry = dryness(*(p for _, p in logs))
        kv = recorded_kv(args.log, marks=True)
        if kv not in KV_4BIT:
            raise ValueError(f"--against-fp8 judges a run in {' or '.join(KV_4BIT)}, and {args.log} is one in {kv}")
        if args.kv and kv != args.kv:
            raise ValueError(f"KV format mismatch: {args.log} used {kv}, --kv says {args.kv}")
        for _, log in logs[1:]:
            of = recorded_kv(log, marks=True)
            if of != "fp8":
                raise ValueError(f"--against-fp8 needs a log of FP8, and {log} is one in {of}")
        failed += (stamped(logs) if dry and not args.session_file else same_session(logs, args.session_file))
        failed += one_setup(logs)
        medians = []
        for label, log in logs:
            print(f"{label} log {log}:")
            medians.append(summary(log, say_dry=dry, label=f", {label}"))
            failed += [f"{label}: {w}" for w in short_answers(medians[-1])]
            failed += [f"{label}: wrong passcode, {w}" for w in wrong_passcodes(log)]
        base = faster([(p, m) for (_, p), m in zip(logs[1:], medians[1:])], dry, "FP8")
        # `summary` found every case, and the long ones at one length.
        prompts_of = {r["name"]: r["prompt"] for r in load(args.log)}
        slow = held_to_fp8(medians[0], base, prompts_of, kv)
        if dry:
            dry_lines(f"{s} of FP8" for s in slow)
        elif slow:
            failed.append(f"KV SPEED MISSED {kv}: below {KV_LEAST:.0%} of FP8 in {', '.join(slow)}")
    except (ValueError, OSError) as e:
        failed.append(str(e))
    if dry:
        for f in failed:
            print(f"DRY RUN DATA WRONG: {f}")
        print(DRY_END)
        sys.exit(1 if failed else None)
    if failed:
        sys.exit("\n".join([*failed, f"KV SPEED NOT ACCEPTED {args.log}"]))
    print(f"KV SPEED OK {kv}: decoding and reading at least {KV_LEAST:.0%} of FP8 of the same session")


def dry_lines(found):
    """What the speed of a dry run would have missed: printed, never judged."""
    for f in found:
        print(f"DRY {f} (not judged: a dry run)")


def pair_report(path, alone):
    """Reading in pairs, with and without the pipe. Returns what is wrong: rows that are missing, or answers that differ."""
    rows, wrong = load(path), []
    print("separate run on one card:")
    base = summary(alone, need=tuple(LONG))
    for name, (_, tokens) in LONG.items():
        by = {f: [r for r in rows if r["name"] == name and r.get("front") == f] for f in ("on", "off")}
        if any(sorted(r["pair"] for r in by[f]) != list(range(len(by["on"]))) for f in by) or len(by["on"]) < 3:
            wrong.append(f"{name}: {len(by['on'])} reads with the pipe and {len(by['off'])} without, or a pair twice")
            continue
        if any(r["prompt"] != tokens for f in by for r in by[f]):
            wrong.append(f"{name}: another prompt")
            continue
        answers = {(r["pair"], r["front"]): r.get("answer") for f in by for r in by[f]}
        differ = [p for p in range(len(by["on"])) if answers[p, "on"] != answers[p, "off"] or answers[p, "on"] is None]
        if differ:
            wrong.append(f"{name}: the answers with and without the pipe differ in pairs {differ}")
        on, off = (statistics.median(r["ttft"] for r in by[f]) * 1e3 for f in ("on", "off"))
        separate = base[name]["ttft"] * 1e3
        drift = off > (1 + DRIFT) * separate
        # The worse saving when the base drifted: against the faster of the two reads on one card.
        used = min(off, separate) - on if drift else off - on
        print(f"PAIR {name} tokens={tokens} on_ms={on:.1f} off_ms={off:.1f} alone_ms={separate:.1f} "
              f"saving_ms={off - on:.1f} saving_pct={(off - on) / off * 100:.1f} used_ms={used:.1f} "
              f"used_pct={used / (on + used) * 100:.1f} drift={int(drift)} in_process_pct={IN_PROCESS[name]} "
              f"on_tok_s={tokens / on * 1e3:.0f}")
        if drift:
            print(f"PAIR DRIFT {name}: the reads without the pipe inside the pairs took {off:.1f} ms, the "
                  f"separate run {separate:.1f} ms, more than {DRIFT * 100:g}% less; the saving is taken against it")
    return wrong


def hit_document(s, n):
    return "\n".join(f"Hồ sơ {s}, mục {i}: lô hàng {(i * 13 + s) % 89} gồm {(i * 7 + s * 3) % 500} thùng "
                     f"sơn lót, kiểm bởi KT{(i + s) % 41}." for i in range(n))


def ids_of(tok, text):
    return list(tok(text, add_special_tokens=False)["input_ids"])


def long_ids(tok, s, need, first=""):
    """`need` tokens of the text `first` and a document of its own."""
    lines = need // 16 + 64
    while True:
        got = ids_of(tok, first + hit_document(s, lines))
        if len(got) >= need:
            return got[:need]
        lines *= 2


def hit_prompts(path, tok=None):
    """The groups of `hit`, as token IDs: the prefix, the first request's end, and the tails."""
    sweep_rounds = int(os.environ.get(SWEEP_ROUNDS_ENV, "1"))
    if not 1 <= sweep_rounds <= SWEEP_ROUNDS_MAX:
        raise ValueError(f"{SWEEP_ROUNDS_ENV}={sweep_rounds}: from 1 to {SWEEP_ROUNDS_MAX}, past that two tails "
                         f"of the sweep would have the same seed")
    tok = tok or tokenizer()
    mark = "@@ND@@"
    head = tok.apply_chat_template([{"role": "user", "content": mark}], add_generation_prompt=True,
                                   enable_thinking=False, tokenize=False)
    before, after = (ids_of(tok, part) for part in head.split(mark))
    ask = "\n\nTóm tắt phụ lục cuối trong một câu."
    groups, firsts = [], set()
    for g, (name, hit, rests, sweep) in enumerate(HIT_GROUPS):
        s = 100 + g
        rounds = sweep_rounds if sweep else 1
        prefix = before + long_ids(tok, s, hit - len(before))
        prime = long_ids(tok, 500 + s, PRIME - len(after), first=f"\n\nMở đầu của hồ sơ {s}.\n") + after
        runs = []
        for r, rest in enumerate(rests):
            tails = []
            for j in range(2 * PAIRS * rounds):
                body = long_ids(tok, tail_seed(g, r, j), rest - len(after) - len(ids_of(tok, ask)),
                                first=f"\n\nPhụ lục {j} của phần {r}:\n")
                tails.append(body + ids_of(tok, ask) + after)
                if len(tails[-1]) != rest:
                    raise ValueError(f"{name}: a tail of {len(tails[-1])} tokens, not {rest}")
            runs.append(dict(rest=rest, tails=tails))
        # Every request finds the prefix and nothing more: its first block after the prefix is its own.
        starts = [tuple(prime[:BLOCK])] + [tuple(t[:BLOCK]) for run in runs for t in run["tails"]]
        if len(set(starts)) != len(starts) or tuple(prefix[:BLOCK]) in firsts:
            raise ValueError(f"{name}: two requests share the block after the prefix, or two groups the first")
        firsts.add(tuple(prefix[:BLOCK]))
        if len(prefix) != hit:
            raise ValueError(f"{name}: a prefix of {len(prefix)} tokens")
        groups.append(dict(name=name, hit=hit, sweep=sweep, answers=True, prefix=prefix, prime=prime, runs=runs,
                           rounds=rounds))
        print(name, hit, [r["rest"] for r in runs], f"rounds={rounds}")
    path.write_text(json.dumps(groups))


def last_block(n):
    """Where the store keeps the state of a prompt of n tokens."""
    return (n - 1) // BLOCK * BLOCK


def hit(path, url, engine, sent=None, pid=None):
    """Returns the requests that found another number of tokens than planned. With `pid`, the
    server's process as the host sees it, every row also says what the server held after it
    (`after`): the time, its RssAnon, the bytes of the store, and the counters of finished requests,
    of seeded tokens and of prompts through the pipe."""
    wrong = []

    def ask(group, rest, kind, tail, front, prompt, planned):
        pieces = []
        text, usage, start, first, last = send(url, prompt, tail, HIT_TOKENS, True, front, pieces)
        note(sent, "hit", front, usage)
        cached = cached_of(usage)
        row = dict(engine=engine, group=group["name"], answers=group["answers"], sweep=group.get("sweep", False),
                   rounds=group.get("rounds", 1),
                   hit=group["hit"], rest=rest, kind=kind, tail=tail, front=front, prompt=len(prompt),
                   reported=usage["prompt_tokens"], cached=cached, planned=planned, ttft=first - start,
                   answer=answer_of(text), tokens=usage["completion_tokens"], text=text,
                   pieces=answer_of(json.dumps(pieces)), events=len(pieces))
        if pid is not None:
            row["after"] = dict(t=time.time(), rss_mib=rss_mib(pid),
                                **{k: v for k, v in zip(AFTER_SEND, metrics(url, list(AFTER_SEND.values())).values())})
        print("HIT", json.dumps(row, ensure_ascii=False), flush=True)
        if cached != planned or usage["prompt_tokens"] != len(prompt):
            wrong.append(f"{group['name']} rest {rest} {kind} {tail} ({front}): {usage['prompt_tokens']} tokens, "
                         f"{cached} cached, planned {len(prompt)} and {planned}")
        return row

    for group in json.loads(path.read_text()):
        prefix = group["prefix"]
        ask(group, 0, "prime", 0, "on", prefix + group["prime"], 0)
        for run in group["runs"]:
            for i, tail in enumerate(run["tails"]):
                front = ORDER[i % len(ORDER)]
                prompt = prefix + tail
                ask(group, run["rest"], "timed", i, front, prompt, group["hit"])
                # At once, while the snapshot that this read left is the newest in the store: the
                # store drops the least recently used first, and ten long tails fill 16 GiB.
                if front == "on" and group["answers"]:
                    ask(group, run["rest"], "again", i, "off", prompt, last_block(len(prompt)))
    return wrong


def load_hits(path):
    return [json.loads(s[4:]) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.startswith("HIT ")]


def is_sweep(row):
    """Whether a row is of the sweep of R. Old logs say it by not checking its answers."""
    return row.get("sweep", not row["answers"])


def empty(row):
    """What is wrong with the answer of a row: no text, or not HIT_TOKENS tokens. Rows of old logs have
    only the hash of the text."""
    if row["answer"] == answer_of(""):
        return "no text"
    if "tokens" in row and row["tokens"] != HIT_TOKENS:
        return f"{row['tokens']} tokens, not {HIT_TOKENS}"
    return None


def hit_report(path, one_card=False):
    """The judge of `hit`. Returns what is wrong. With `one_card` (a server without a second card, where
    the header asks nothing) the times and R are printed and not judged; counts and answers are."""
    rows, wrong = load_hits(path), []
    if not rows:
        return [f"no rows in {path}"]
    for r in rows:
        if r["cached"] != r["planned"] or r["reported"] != r["prompt"]:
            wrong.append(f"{r['group']} rest {r['rest']} {r['kind']} {r['tail']} ({r['front']}): {r['cached']} "
                         f"cached of {r['reported']}, planned {r['planned']} of {r['prompt']}")
        if r["answers"] and r["kind"] != "prime" and empty(r):
            wrong.append(f"{r['group']} rest {r['rest']} {r['kind']} {r['tail']} ({r['front']}): {empty(r)}")
    groups = {}
    for r in rows:
        if r["kind"] != "prime":
            groups.setdefault((r["group"], r["rest"]), []).append(r)
    primes = {r["group"] for r in rows if r["kind"] == "prime"}
    sweep = {}
    for (group, rest), found in groups.items():
        if group not in primes:
            wrong.append(f"{group}: no first request")
        timed = [r for r in found if r["kind"] == "timed"]
        by = {f: [r["ttft"] * 1e3 for r in timed if r["front"] == f] for f in ("on", "off")}
        pairs = PAIRS * found[0].get("rounds", 1)
        if len(by["on"]) != pairs or len(by["off"]) != pairs or len({r["tail"] for r in timed}) != len(timed):
            wrong.append(f"{group} rest {rest}: {len(by['on'])} and {len(by['off'])} timed requests, or a tail twice")
            continue
        on, off = statistics.median(by["on"]), statistics.median(by["off"])
        gain = 1 - on / off
        chunks = math.ceil(rest / BLOCK)
        print(f"HIT {group} hit={found[0]['hit']} rest={rest} chunks={chunks} on_ms={on:.1f} off_ms={off:.1f} "
              f"gain_pct={gain * 100:.1f} on_range={min(by['on']):.1f}..{max(by['on']):.1f} "
              f"off_range={min(by['off']):.1f}..{max(by['off']):.1f}")
        if is_sweep(found[0]):
            sweep[chunks] = gain
        elif on >= off and not one_card:
            wrong.append(f"{group} rest {rest}: the pipe took {on:.1f} ms, {off:.1f} without it")
        if not found[0]["answers"]:
            continue
        # The text, and where the stream has them the pieces of every event, about a token each.
        answers = {r["tail"]: (r["answer"], r.get("pieces")) for r in timed if r["front"] == "on"}
        again = {r["tail"]: (r["answer"], r.get("pieces")) for r in found if r["kind"] == "again"}
        if set(again) != set(answers):
            wrong.append(f"{group} rest {rest}: sent again {sorted(again)}, with the pipe {sorted(answers)}")
        differ = sorted(t for t in answers if t in again and again[t] != answers[t])
        if differ:
            wrong.append(f"{group} rest {rest}: other answers without the pipe for tails {differ}")
        else:
            print(f"HIT ANSWERS {group} rest={rest}: {len(answers)} with the pipe, each the same sent again without it")
    if sweep and one_card:
        print("HIT THRESHOLD not judged: one card, the header turns off no pipe ("
              + ", ".join(f"{c}: {sweep[c] * 100:+.1f}%" for c in sorted(sweep)) + ")")
    elif sweep:
        passing = [c for c in sorted(sweep) if all(sweep[d] >= THRESHOLD_GAIN for d in sweep if d >= c)]
        said = ", ".join(f"{c}: {sweep[c] * 100:+.1f}%" for c in sorted(sweep))
        if passing:
            print(f"HIT THRESHOLD R={passing[0]} chunks (gain by chunks of the rest: {said})")
        else:
            print(f"HIT THRESHOLD NONE: no rest of the sweep gains {THRESHOLD_GAIN * 100:g}% ({said}): seeding "
                  "stays off by default")
    return wrong


def hit_compare(one, two):
    """Every answer of `hit` on two cards against the same request on one card: two runs of the
    same file of cases, each in a server of its own. On one card every request reads from the very
    point it found in the store, as the read through the pipe did; the again-sent request of `hit`
    only reads the last block after a snapshot that the pipe wrote. Returns what is wrong."""
    rows = [{(r["group"], r["rest"], r["kind"], r["tail"]): r for r in load_hits(p)} for p in (one, two)]
    wrong = []
    if not rows[0] or rows[0].keys() != rows[1].keys():
        return [f"other requests: {len(rows[0])} rows on one card, {len(rows[1])} on two"]
    same = {"on": 0, "off": 0}
    for key, a in rows[0].items():
        b = rows[1][key]
        name = " ".join(map(str, key))
        if a["kind"] == "prime":
            continue
        for r, where in ((a, "one card"), (b, "two cards")):
            if empty(r) or "tokens" not in r:
                wrong.append(f"{name} on {where}: {empty(r) or 'no count of tokens'}")
        if (a["cached"], a["prompt"]) != (b["cached"], b["prompt"]):
            wrong.append(f"{name}: {a['cached']} of {a['prompt']} cached on one card, {b['cached']} of {b['prompt']} on two")
        elif (a["answer"], a.get("pieces")) != (b["answer"], b.get("pieces")):
            wrong.append(f"{name} ({b['front']}): other answers, {a.get('text')!r} on one card, {b.get('text')!r} on two")
        else:
            same[b["front"]] += 1
    print(f"HIT SAME AS ONE CARD: {same['on']} requests with the pipe and {same['off']} without it give the answer "
          f"of one card, of {len(rows[0]) - sum(r['kind'] == 'prime' for r in rows[0].values())}")
    return wrong


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("prompts").add_argument("cases", type=Path)
    modes.add_parser("hit-prompts").add_argument("cases", type=Path)
    for mode in ("http", "pairs", "hit"):
        server = modes.add_parser(mode)
        server.add_argument("cases", type=Path)
        server.add_argument("--url", default="http://127.0.0.1:8082")
        server.add_argument("--engine", default="vllm")
        server.add_argument("--sent", type=Path)
        if mode != "hit":
            server.add_argument("--answers", type=Path)
        if mode == "http":
            server.add_argument("--front", choices=("on", "off"))
            server.add_argument("--cold", action="store_true")
            server.add_argument("--cold-first", type=int, default=1)
            server.add_argument("--mtp", choices=("off",), help="x-rllm-mtp: off on every request (no drafts)")
            server.add_argument("--setup", help="the card and the flags of the server but its KV format, for --against-fp8")
        if mode == "hit":
            server.add_argument("--pid", type=int)
    for mode in ("report", "compare"):
        logs = modes.add_parser(mode)
        logs.add_argument("log", type=Path)
        logs.add_argument("previous", type=Path, nargs="?")
        if mode == "report":
            logs.add_argument("--vllm", type=Path, action="append")
            logs.add_argument("--marks", action="store_true")
            logs.add_argument("--one-card-before", type=Path)
            logs.add_argument("--session-file", type=Path,
                              default=Path(os.environ["RLLM_SESSION_FILE"]) if os.environ.get("RLLM_SESSION_FILE") else None)
            logs.add_argument("--kv", choices=sorted(KV_FORMATS))
            logs.add_argument("--against-fp8", type=Path, action="append",
                              help="judge a run in fp4 or fp4b against R6 in FP8 of the same session, and nothing else")
    paired = modes.add_parser("pair-report")
    paired.add_argument("log", type=Path)
    paired.add_argument("--alone", type=Path, required=True)
    report = modes.add_parser("hit-report")
    report.add_argument("log", type=Path)
    report.add_argument("--one-card", action="store_true")
    both = modes.add_parser("hit-compare")
    both.add_argument("one", type=Path)
    both.add_argument("two", type=Path)
    args = parser.parse_args()
    if args.mode == "prompts":
        prompts(args.cases)
    elif args.mode == "hit-prompts":
        hit_prompts(args.cases)
    elif args.mode == "http":
        http(args.cases, args.url.rstrip("/"), args.engine, args.answers, args.front, args.cold, args.sent,
             args.cold_first, args.mtp, args.setup)
    elif args.mode == "pairs":
        pairs(args.cases, args.url.rstrip("/"), args.engine, args.answers, args.sent)
    elif args.mode == "hit":
        wrong = hit(args.cases, args.url.rstrip("/"), args.engine, args.sent, args.pid)
        if wrong:
            sys.exit("cached tokens other than planned:\n  " + "\n  ".join(wrong))
    elif args.mode == "hit-compare":
        wrong = hit_compare(args.one, args.two)
        if wrong:
            sys.exit("HIT COMPARE MISSED: " + "; ".join(wrong))
    elif args.mode == "pair-report":
        wrong = pair_report(args.log, args.alone)
        if wrong:
            sys.exit("PAIR DIFFER: " + "; ".join(wrong))
    elif args.mode == "hit-report":
        wrong = hit_report(args.log, args.one_card)
        if wrong:
            sys.exit("HIT MISSED: " + "; ".join(wrong))
    elif args.mode == "report" and args.against_fp8:
        against_fp8(args)
    else:
        judge_logs(args)


def judge_logs(args):
    """`report` and `compare`. A dry run ends with DRY_END and the code 1 only for a fault of the data;
    a real one ends with what failed, as the message of the exit."""
    report = args.mode == "report"
    vllm_logs = (args.vllm or []) if report else []
    try:
        dry = dryness(args.log, *vllm_logs)
    except Mixed as e:
        sys.exit(str(e))
    if dry and report and args.marks:
        sys.exit("dry rows are not evidence: --marks judges real runs only")
    failed = []

    def regression(found, against):
        if not found:
            return
        if dry:
            dry_lines(f"{f} more than 5% below {against}" for f in found)
        else:
            failed.append(f"R6 regression exceeds 5%: {', '.join(found)}")

    try:
        # Earlier logs are real in a dry run too: only printed, never MIXED.
        befores = [args.previous] if args.previous else []
        if report:
            if args.one_card_before:
                befores.append(args.one_card_before)
            kv = args.kv or DEFAULT_KV
            if not dry and (args.marks or befores):
                kv = check_kv(args.log, befores, args.kv, args.marks)
        actual = summary(args.log, say_dry=dry)
        wrong = wrong_passcodes(args.log)
        if wrong:
            failed.append(f"Wrong passcode: {', '.join(wrong)}")
        # `compare` reads every older log as before, also those whose long answers ended early.
        if report or dry:
            failed += short_answers(actual)
        for before in befores:
            print(f"previous log {before}:")
            if report and not dry and not args.marks:
                if dryness(before):
                    raise Mixed(before)
                previous = summary(before)
                lengths_wrong = short_answers(previous)
                rows = load(args.log) + load(before)
                for name in SHORT:
                    group = [r for r in rows if r["name"] == name]
                    prompts = {r.get("prompt") for r in group}
                    if len(prompts) != 1 or not all(r.get("prompt", 0) > 0 and r["tokens"] > 1 for r in group):
                        lengths_wrong.append(f"{name} length")
                if lengths_wrong:
                    raise ValueError(f"one-card floor not judged: {before}: {', '.join(lengths_wrong)}")
            else:
                previous = summary(before, need=(*SHORT, "long"), say_dry=dry)
            regression(slower(actual, previous), before)
        if report:
            vllm = None
            if vllm_logs:
                merged = []
                for log in vllm_logs:
                    engines = sorted({str(r.get("engine")) for r in load(log)})
                    if engines == ["vllm"]:
                        print(f"vLLM log {log}:")
                        merged.append((log, summary(log, say_dry=dry, label=", vLLM")))
                    else:
                        failed.append(f"{log} is not a log of vLLM without MTP, its engine is {engines}")
                if len(merged) == len(vllm_logs):
                    vllm = faster(merged, dry)
                # One card does not use vLLM, so nothing ties it to the session there.
                if args.marks or dry:
                    failed += same_session([("rllm", args.log)] + [("vLLM", p) for p in vllm_logs], args.session_file)
            elif dry:
                failed += (same_session([("rllm", args.log)], args.session_file) if args.session_file
                           else stamped([("rllm", args.log)]))
            if dry:
                dry_lines(missed_hard(actual, vllm, kv, head="DRY "))
            elif args.marks:
                found = missed_hard(actual, vllm, kv)
                if found:
                    failed.append(f"Speed targets missed: {', '.join(found)}")
            else:
                print(ONE_CARD)
                if vllm_logs:
                    print("one card: the logs of vLLM are not used")
                if not befores:
                    failed.append("one card: no R6 log of one card to hold this one to (--one-card-before)")
                found = floor_88k(actual, kv)
                if found:
                    failed.append(f"Speed floor missed: {', '.join(found)}")
    except ValueError as e:
        failed.append(str(e))
    if dry:
        for f in failed:
            print(f"DRY RUN DATA WRONG: {f}")
        print(DRY_END)
        sys.exit(1 if failed else None)
    if failed:
        sys.exit("\n".join(failed))


if __name__ == "__main__":
    main()
