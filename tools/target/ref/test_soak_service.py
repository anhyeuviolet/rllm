"""The soak of the service: soak.sh with RLLM_SOAK_SERVICE=1 drives the real rllm-service.sh and
runtime/entrypoint.sh, with stand-ins for docker, nvidia-smi and the server (no docker, no card); the options
--main-limit-mib, --gate-elsewhere, --mtp-off-every, --watch-mtp, --r6-nodraft and --decode-nodraft-judges of soak.py
(the second pass of each R6 without drafts, and which decode judges rule 7). The parts with stand-ins need Linux
(or WSL); the rest runs anywhere:

    python3 -B tools/target/ref/test_soak_service.py

The stand-in for docker is the one of test_service_shell.py, with what soak.sh asks besides: the pid of the init of
the container (the supervisor of the stand-in, under which the real entrypoint.sh runs the server), `logs -f`, `wait`,
`kill` and the label of the session. The stand-in server is a Python file called rllm-server, so that its
/proc/PID/comm is the one of the real one.
"""
import argparse
import contextlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent
sys.path.insert(0, str(HERE))
import soak  # noqa: E402
import speed  # noqa: E402
import test_service_shell as service  # noqa: E402
import test_soak  # noqa: E402

MAIN, PEER = "GPU-11111111-main", "GPU-22222222-peer"
MTP_FLAGS = ["--mtp", "--kv-pages", "4110", "--min-capacity", "786432", "--workspace-mib", "512"]
NEEDS = ("bash", "flock", "setsid", "timeout", "pgrep", "pkill", "tar", "sha256sum")
ON_LINUX = sys.platform.startswith("linux") and all(shutil.which(n) for n in NEEDS)

# docker: what soak.sh asks besides the service script, the rest goes to the stand-in of test_service_shell.py.
DOCKER = r'''#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
from pathlib import Path
S = Path(os.environ["STUB_STATE"])
C = S / "c"
args = sys.argv[1:]
inner = [sys.executable, str(S / "docker-service")]


def read(name, what, default=None):
    try:
        return (C / name / what).read_text().strip()
    except OSError:
        return default


def say(*words):
    with open(S / "docker.log", "a") as log:
        print("docker", *words, file=log)


def init_of(name):
    """The init of the container: the parent of what the stand-in started in it, its entrypoint."""
    pid = read(name, "pid")
    if read(name, "running") != "true" or not pid:
        return 0
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return 0


sub = args[0] if args else ""
fmt = args[args.index("-f") + 1] if "-f" in args else ""
if sub == "compose":
    code = subprocess.call(inner + args)
    if code == 0 and (C / "tiny-rllm").is_dir():
        (C / "tiny-rllm" / "session").write_text(os.environ.get("RLLM_SESSION", ""))
    sys.exit(code)
if (sub == "inspect" or args[:2] == ["container", "inspect"]) and fmt in ("{{.State.Pid}}",) or "rllm.session" in fmt:
    say(*args)
    name = args[-1]
    if not (C / name).is_dir():
        sys.exit(f"Error: No such container: {name}")
    print(init_of(name) if fmt == "{{.State.Pid}}" else read(name, "session", ""))
    sys.exit(0)
if sub == "logs" and "-f" in args:
    # As docker: all of the log from the start of the container, then what comes, until it ends. The file stays open,
    # so that what the server wrote last is read even when rm removes the container right after.
    say(*args)
    name, log = args[-1], None
    while True:
        alive = (C / name).is_dir() and read(name, "running") == "true"
        if log is None:
            try:
                log = open(C / name / "log", "rb")
            except OSError:
                pass
        more = log.read() if log else b""
        if more:
            sys.stdout.buffer.write(more)
            sys.stdout.flush()
        elif not alive:
            break
        time.sleep(0.1)
    sys.exit(0)
if sub == "wait":
    # As docker: at the first end of the container, also one that its restart policy starts again.
    say(*args)
    name, code = args[-1], None
    stamp = lambda: (C / name / "code").stat().st_mtime_ns if (C / name / "code").exists() else None  # noqa: E731
    began = stamp()
    while (C / name).is_dir():
        code = read(name, "code", code)
        if read(name, "started") and (read(name, "running") == "false" or stamp() != began):
            code = read(name, "code", code)
            break
        time.sleep(0.05)
    print(code if code is not None else 137)
    sys.exit(0)
if sub == "kill":
    say(*args)
    for name in args[1:]:
        if not (C / name).is_dir():
            continue
        (C / name / "stopped").write_text("1")
        pid = read(name, "pid", "0")
        subprocess.run(["pkill", "-KILL", "-P", pid])
        try:
            os.kill(int(pid), signal.SIGKILL)
        except (OSError, ValueError):
            pass
        for _ in range(100):
            if read(name, "running") != "true":
                break
            time.sleep(0.05)
    sys.exit(0)
if sub == "run" and any(a.startswith("rllm-ref:") for a in args):
    say(*args)
    sys.exit(0)
os.execv(sys.executable, inner + args)
'''

NVIDIA_SMI = r'''#!/usr/bin/env python3
"""Two cards. $STUB_STATE/apps/<pid> names the cards a server is on; only those of living processes count."""
import os, sys, time
from pathlib import Path
S, args = Path(os.environ["STUB_STATE"]), sys.argv[1:]
MAIN, PEER = "GPU-11111111-main", "GPU-22222222-peer"
cards = args[args.index("-i") + 1].split(",") if "-i" in args else [MAIN, PEER]
query = next((a for a in args if a.startswith("--query")), "")


def living():
    out = []
    for f in sorted((S / "apps").iterdir()):
        try:
            os.kill(int(f.name), 0)
        except OSError:
            continue
        out.append((f.name, f.read_text().split()))
    return out


def used(card):
    on = any(card in held for _, held in living())
    if card == MAIN:
        return int(os.environ.get("FAKE_MAIN_MIB", "47000")) if on else 2
    return 11000 if on else 300


def stamp():
    t = time.time()
    return time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(t)) + f".{int(t % 1 * 1000):03d}"


if "name,uuid" in query:
    print(f"NVIDIA RTX PRO 5000 Blackwell, {MAIN}\nNVIDIA GeForce RTX 5070 Ti, {PEER}")
elif query == "--query-gpu=uuid":
    print(f"{MAIN}\n{PEER}")
elif "compute-apps" in query:
    for pid, held in living():
        if cards[0] in held:
            print(pid if query.endswith("=pid") else f"{cards[0]}, {pid}, 100 MiB, rllm-server")
elif "-lms" in args:
    every = int(args[args.index("-lms") + 1]) / 1000
    while True:
        lines = "".join(f"{stamp()}, {used(c)}\n" if query == "--query-gpu=timestamp,memory.used"
                        else f"{stamp()}, {c}, {used(c)}, 50, 2000, 300.00, 0x0\n" for c in cards)
        sys.stdout.write(lines)
        sys.stdout.flush()
        time.sleep(every)
elif "reasons" in query:
    print("0x0")
elif "temperature.gpu,clocks.sm" in query:
    print(f"{MAIN}, 50, 2000, {used(MAIN)}\n{PEER}, 40, 2000, {used(PEER)}")
else:
    print("RTX PRO 5000, 2 MiB, 40")
'''

# rllm-server as far as soak.py asks it, behind the key of the service. FAKE_SLICE: tokens an event, as a server
# that drafts sends them (one with x-rllm-mtp: off).
SERVER = r'''
import http.server, json, os, signal, sys, threading, time
from pathlib import Path
S, E, args = Path(os.environ["STUB_STATE"]), os.environ, sys.argv[1:]
MAIN, PEER = "GPU-11111111-main", "GPU-22222222-peer"
key = E.get("NINFER_KEY")
(S / "server.pid").write_text(str(os.getpid()))
(S / "server.argv").write_text(json.dumps(args))
# Only for the test, which looks for the key everywhere else.
(S / "server.key").write_text(key or "")
(S / "apps" / str(os.getpid())).write_text(f"{MAIN} {PEER}")
port = int(args[args.index("--listen") + 1].rsplit(":", 1)[1])
STATES = ("live", "off", "absent", "busy", "too_small", "failed", "dead", "hung", "reviving")
REASONS = ("short", "restored_short", "refused", "dead", "off", "cancelled", "reviving", "between")
lock, counts = threading.Lock(), dict(off=0, refused=0)
sys.path.insert(0, E["STUB_REF"])
import stub_apiforms
forms = stub_apiforms.Forms(E.get("FAKE_FORMS", "right"))


def say(line):
    print(line, flush=True)


eyes = None
if "--no-vision" not in args:
    import stub_pictures
    eyes = stub_pictures.Eyes(E.get("FAKE_EYES", "right"))
say(f'front select: state=live chosen={PEER} main={MAIN} reserve_mib=2700 need_mib=11000 | card={PEER} why=chosen')
say("front budget: the second card is expected to take 12000 MiB")
if eyes is None:
    say("images: refused (--no-vision)")
elif not E.get("FAKE_NO_ENCODER_LINE"):
    say("images: read by an encoder on the second card (card 1) while its front is up: it takes 1674 MiB (852 MiB of weights, "
        "822 MiB of work), 1026 MiB of the 2700 MiB of --front-reserve-mib are left")


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *_):
        pass

    def reply(self, status, body):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        mtp = self.headers.get("x-rllm-mtp")
        if stub_apiforms.is_form(self.path, body):
            if not key or self.headers.get("Authorization") != "Bearer " + key:
                return self.reply(401, b'{"error":{"message":"Unauthorized"}}')
            return forms.serve(self, self.path, body)
        if "messages" in body:
            if eyes is None or not key or self.headers.get("Authorization") != "Bearer " + key:
                return self.reply(400 if eyes is None else 401, b'{"error":{"message":"image"}}')
            status, answer = eyes.reply(self.path, body)
            return self.reply(status, json.dumps(answer).encode())
        with lock, open(S / "requests.jsonl", "a") as f:
            ok = bool(key) and self.headers.get("Authorization") == "Bearer " + key
            f.write(json.dumps(dict(ok=ok, mtp=mtp, front=self.headers.get("X-Rllm-Front"), prompt=len(body["prompt"]),
                                    max_tokens=body["max_tokens"], temperature=body.get("temperature"))) + "\n")
            if not ok:
                counts["refused"] += 1
            elif mtp == "off":
                counts["off"] += 1
        if not ok:
            return self.reply(401, b'{"error":"Unauthorized"}')
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        tokens = body["max_tokens"]
        size = 1 if mtp == "off" else int(E.get("FAKE_SLICE", "1"))
        usage = dict(prompt_tokens=len(body["prompt"]), completion_tokens=tokens)
        try:
            for at in range(0, tokens, size):
                piece = "x" * min(size, tokens - at)
                self.wfile.write(b'data: {"choices":[{"text":"%s"}]}\n\n' % piece.encode())
            self.wfile.write(b"data: " + json.dumps(dict(choices=[], usage=usage)).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
        except ConnectionError:
            pass

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, b'{"front":"live"}')
        if self.path != "/metrics":
            return self.reply(404, b"")
        every = 'engine="0",model_name="m"'
        lines = [f'rllm:front_state{{{every},state="{s}"}} {int(s == "live")}' for s in STATES]
        lines += [f"rllm:front_up{{{every}}} 1", f"rllm:front_prompts_total{{{every}}} 0",
                  f"rllm:front_tokens_total{{{every}}} 0"]
        lines += [f'rllm:front_passed_by_total{{{every},why="{w}"}} 0' for w in REASONS]
        lines += [f"vllm:num_requests_running{{{every}}} 0", f"vllm:num_requests_waiting{{{every}}} 0"]
        lines += [f"rllm:requests_{n}_total{{{every}}} 0" for n in ("finished", "failed", "cancelled")]
        lines += [f"rllm:mtp_requests_off_total{{{every}}} {counts['off']}",
                  f'rllm:mtp_stall_episodes_total{{{every},kind="run"}} 0',
                  f'rllm:mtp_stall_episodes_total{{{every},kind="share"}} 0',
                  f"rllm:mtp_stall_rounds{{{every}}} 3", f"rllm:mtp_stall_longest_rounds{{{every}}} 40",
                  f"rllm:mtp_stall_share{{{every}}} 0.01"]
        lines += forms.metrics(every)
        if eyes is not None:
            lines += eyes.metrics(every)
        self.reply(200, ("\n".join(lines) + "\n").encode())


with open(S / "starts", "a") as f:
    print(os.getpid(), file=f)
if E.get("STUB_KILL_AFTER") and len((S / "starts").read_text().split()) == 1:
    # The first server dies in the load, as kill -9 would end it.
    threading.Timer(float(E["STUB_KILL_AFTER"]), lambda: os._exit(137)).start()
http.server.ThreadingHTTPServer.allow_reuse_address = True
server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
say(f"ready on 127.0.0.1:{port}, keys and values in fp8")
server.serve_forever()
say("MTP SCALES pace 1.000, draft scale 1.000, plain scale 1.000, hold 128 rounds")
say("MTP STALLS 0 runs of more than 1024 rounds in a row outside a read, the longest 40 rounds, 3 now")
os.remove(S / "apps" / str(os.getpid()))
sys.exit(int(E.get("FAKE_EXIT", "0")))
'''

# python3: one line of arguments a call, then the real one.
PYTHON = r'''#!/usr/bin/env bash
printf '%s\n' "$*" >> "$STUB_STATE/python.log"
exec /usr/bin/python3 "$@"
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cases(root):
    """soak.json and its friends, from synthetic IDs (soak.py prompts --synthetic), as test_server_shell.py makes them."""
    src, out = root / "ids", root / "cases"
    src.mkdir(exist_ok=True)
    rows = [dict(name=n, prompt=[7 + i % 50 for i in range(40)], max_tokens=1500) for n in speed.SHORT]
    rows += [dict(name=n, prompt=[(i * 7919) % 150_000 for i in range(tokens)], max_tokens=1024)
             for n, (_, tokens) in speed.LONG.items()]
    (src / "speed.json").write_text(json.dumps(rows))
    (src / "batch_speed.json").write_text(json.dumps([dict(prompts=[[(i * 31 + s) % 150_000 for i in range(5000)]
                                                                     for s in range(4)])]))
    with contextlib.redirect_stdout(io.StringIO()):
        soak.prompts(out, synthetic=src)
    return out


# ============================================================================ soak.py, everywhere


class Report(unittest.TestCase):
    """--main-limit-mib and --gate-elsewhere of soak.py report, on the fixture of test_soak.py."""

    def test_the_main_limit_is_the_old_one_unless_given(self):
        s = test_soak.Soak()
        s.gpu[test_soak.MAIN][500][1] = 47_000
        rules, code = s.report()
        self.assertEqual(rules[5].state, "MISSED")
        self.assertIn("the main card held 47000 MiB, the limit is 46592", rules[5].why[0])
        self.assertIn("main card peak 47000 MiB, at most 46592", rules[5].lines[0])
        self.assertRegex(s.out, r"(?m)^SOAK VERDICT MISSED .*; main card at most 46592 MiB \(the default\)$")
        rules, code = s.report(main_limit_mib=48_140)
        self.assertEqual(rules[5].state, "OK", rules[5].why)
        self.assertEqual(code, 0, s.out)
        self.assertIn("main card peak 47000 MiB, at most 48140", rules[5].lines[0])
        self.assertRegex(s.out, r"(?m)^SOAK VERDICT OK .*; main card at most 48140 MiB \(--main-limit-mib\)$")
        s.gpu[test_soak.MAIN][500][1] = 48_141
        rules, code = s.report(main_limit_mib=48_140)
        self.assertEqual(rules[5].state, "MISSED")
        self.assertIn("the main card held 48141 MiB, the limit is 48140", rules[5].why[0])

    def test_the_constant_is_read_when_the_report_runs(self):
        s = test_soak.Soak()
        s.gpu[test_soak.MAIN][500][1] = 46_000
        with patch.object(soak, "MAIN_LIMIT_MIB", 45_000):
            rules, _ = s.report()
        self.assertEqual(rules[5].state, "MISSED")
        self.assertIn("at most 45000", rules[5].lines[0])

    def test_the_options_of_the_command_line(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            test_soak.Soak().write(path)
            seen = []
            real = soak.report

            def report(p, a):
                seen.append(a)
                return real(p, a)
            env = dict(RLLM_SESSION_FILE=str(path / "soak-test.txt"), RLLM_SESSION="soak-test")
            with patch.dict(os.environ, env), patch.object(soak, "report", report), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                soak.main(["report", folder, "--r", "0.002", "--host-rule", "b"])
                soak.main(["report", folder, "--r", "0.002", "--host-rule", "b", "--main-limit-mib", "48140",
                           "--gate-elsewhere", "another session"])
            self.assertIsNone(seen[0].main_limit_mib)
            self.assertIsNone(seen[0].gate_elsewhere)
            self.assertEqual(seen[1].main_limit_mib, 48140)
            self.assertEqual(seen[1].gate_elsewhere, "another session")
            # Which decode judges rule 7 is off unless it is asked for by name.
            self.assertIs(seen[0].decode_nodraft_judges, False)
            self.assertIs(seen[1].decode_nodraft_judges, False)
            with patch.dict(os.environ, env), patch.object(soak, "report", report), \
                    contextlib.redirect_stdout(io.StringIO()):
                soak.main(["report", folder, "--r", "0.002", "--host-rule", "b", "--decode-nodraft-judges"])
            self.assertIs(seen[2].decode_nodraft_judges, True)
            self.assertIn("main card at most 46592 MiB (the default)", out.getvalue())
            self.assertIn("main card at most 48140 MiB (--main-limit-mib)", out.getvalue())
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                soak.main(["report", folder, "--r", "0", "--host-rule", "b", "--vllm", "x.log", "--gate-elsewhere", "y"])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                soak.main(["report", folder, "--r", "0", "--host-rule", "b", "--main-limit-mib", "0"])

    def test_the_gate_judged_elsewhere_is_said_and_not_left_unjudged(self):
        s = test_soak.Soak()
        rules, code = s.report(vllm=[])
        self.assertEqual(rules[7].state, "NOT JUDGED")
        self.assertEqual(code, 4)
        rules, code = s.report(vllm=[], gate_elsewhere="the vLLM session of 22/12")
        self.assertEqual(rules[7].state, "OK", rules[7].why)
        self.assertEqual(code, 0, s.out)
        self.assertIn("the hard gate of 3.2 against vLLM is not judged here: the vLLM session of 22/12", " ".join(rules[7].lines))
        # The short prompts without drafts are counted with the others, and said.
        shorts = [q for q in s.requests if q["stream"] == "short"]
        for q in shorts[7::8]:
            q["mtp"] = "off"
        rules, code = s.report(vllm=[], gate_elsewhere="elsewhere")
        self.assertEqual((rules[7].state, code), ("OK", 0), rules[7].why)
        self.assertRegex(" ".join(rules[7].lines), r"short prompts with x-rllm-mtp: off \(no drafts\), counted with the "
                                                    r"others: [1-9]\d* of \d+ in the first")
        # Still judged: R6 at the end against the start.
        s.r6["end"] = test_soak.r6_rows(read=18000 * .95)
        rules, code = s.report(vllm=[], gate_elsewhere="elsewhere")
        self.assertEqual(rules[7].state, "MISSED")


class Rule3WithDrafts(unittest.TestCase):
    """With drafts a sentence of 128 tokens comes in fewer events, and the bit watch takes that for a sentence that
    did not answer: rule 3 is not changed for it."""

    def pair(self, size):
        s = test_soak.Soak()
        row = s.watch[0]
        pieces = ["".join(f"t{i} " for i in range(at, min(at + size, 128))) for at in range(0, 128, size)]
        for name in ("first", "second"):
            row[name] = dict(row[name], pieces=pieces, text="".join(pieces))
        return soak.pair_evidence(row)

    def test_a_sentence_in_slices_of_four_is_failed(self):
        self.assertEqual(self.pair(1)["outcome"], "ok")
        verdict = self.pair(4)
        self.assertEqual(verdict["outcome"], "failed")
        self.assertIn("32 events", verdict["why"])


# ============================================================================ the load, with a stand-in server


class LoadHeaders(unittest.TestCase):
    """soak.py run: the key, x-rllm-mtp: off on one short request in eight, the bit watch without drafts."""

    def setUp(self):
        import http.server
        import threading
        self.seen, lock = [], threading.Lock()
        # keep: a server that keeps prefixes, as the real one does: a long prompt whose first block it has seen
        # reports cached tokens (what speed.request fails on).
        self.keep, self.heads = False, set()
        test = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                cached = 0
                with lock:
                    test.seen.append(dict(auth=self.headers.get("Authorization"), mtp=self.headers.get("x-rllm-mtp"),
                                          temperature=body.get("temperature"), prompt=len(body["prompt"])))
                    if test.keep and len(body["prompt"]) > speed.BLOCK:
                        head = tuple(body["prompt"][:speed.BLOCK])
                        cached = speed.BLOCK if head in test.heads else 0
                        test.heads.add(head)
                self.send_response(200)
                self.end_headers()
                usage = dict(prompt_tokens=len(body["prompt"]), completion_tokens=body["max_tokens"])
                if cached:
                    usage["prompt_tokens_details"] = dict(cached_tokens=cached)
                self.wfile.write(b'data: {"choices":[{"text":"x"}]}\n\n' * body["max_tokens"])
                self.wfile.write(b"data: " + json.dumps(dict(choices=[], usage=usage)).encode() + b"\n\ndata: [DONE]\n\n")

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.root = Path(tempfile.mkdtemp(prefix="soak-service-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.cases = cases(self.root)

    def load(self, *more, out="out"):
        """A Load of the arguments of `soak.py run`, as main() makes them."""
        args = ["run", str(self.root / out), "--cases", str(self.cases), "--expect", "live", "--seconds", "1",
                "--url", self.url, *more]
        seen, real = {}, soak.Load

        class Capture:
            def __init__(self, a):
                seen["a"] = a

            def run(self, *_a, **_k):
                return 0
        with patch.object(soak, "Load", Capture), contextlib.redirect_stdout(io.StringIO()):
            soak.main(args)
        load = real(seen["a"])
        load.stop.set()
        return load

    def short(self, load, n):
        """n turns of the short stream, one at a time."""
        load.stop.clear()
        calls = [0]
        real = load.sleep

        def sleep(s):
            calls[0] += 1
            if calls[0] >= n:
                load.stop.set()
            real(0)
        load.sleep = sleep
        load.short_stream()
        return list(load.requests.rows())

    def test_without_the_option_nothing_changes(self):
        load = self.load()
        self.assertEqual((load.mtp_off_every, load.watch_mtp), (0, None))
        with patch.dict(os.environ, NINFER_KEY=""):
            rows = self.short(load, 16)
        self.assertEqual(len(rows), 16)
        self.assertFalse(any("mtp" in r for r in rows))
        self.assertTrue(all(s["mtp"] is None and s["auth"] is None for s in self.seen))

    def test_one_short_request_in_eight_asks_for_no_drafts_with_the_key(self):
        load = self.load("--mtp-off-every", "8")
        with patch.dict(os.environ, NINFER_KEY="the-key-of-the-soak"):
            rows = self.short(load, 24)
        offs = [r for r in rows if r.get("mtp") == "off"]
        self.assertEqual([r["id"] for r in offs], [8, 16, 24])
        # Every short prompt in turn (3 and 8 share no factor), and the seeds stay those of the stream.
        self.assertEqual({r["kind"] for r in offs}, set(speed.SHORT))
        plain = self.load(out="plain")
        with patch.dict(os.environ, NINFER_KEY="the-key-of-the-soak"):
            same = self.short(plain, 24)
        self.assertEqual([r["seed"] for r in rows], [r["seed"] for r in same])
        sent = self.seen[:24]
        self.assertEqual([s["mtp"] for s in sent], [("off" if i % 8 == 7 else None) for i in range(24)])
        self.assertTrue(all(s["auth"] == "Bearer the-key-of-the-soak" for s in self.seen))
        # Counted like any other request: a row of requests.jsonl in the stream short.
        self.assertTrue(all(r["stream"] == "short" and r["status"] == 200 for r in offs))
        self.assertNotIn("the-key-of-the-soak", (self.root / "out" / "requests.jsonl").read_text())

    def test_the_key_is_never_in_an_error(self):
        with patch.dict(os.environ, NINFER_KEY="the-key\nof-it"), self.assertRaises(SystemExit) as caught:
            speed.key_headers()
        self.assertNotIn("the-key", str(caught.exception))
        with patch.dict(os.environ, NINFER_KEY="s3cret"):
            self.assertEqual(soak.scrub("ValueError: header Bearer s3cret"), "ValueError: header Bearer ***")
        with patch.dict(os.environ, NINFER_KEY=""):
            self.assertEqual(speed.key_headers(), {})
            self.assertEqual(soak.scrub("text"), "text")

    def test_the_bit_watch_without_drafts_only_when_asked(self):
        for more, want in (((), None), (("--watch-mtp", "off"), "off")):
            self.seen.clear()
            load = self.load(*more)
            load.stop.clear()
            m = 'vllm:num_requests_running{x="1"} 0\nvllm:num_requests_waiting{x="1"} 0\n'
            with patch.object(soak, "text_of", lambda *_a, **_k: m), patch.object(soak, "idle_metrics", lambda *_: m), \
                    patch.object(soak, "quiet_window", lambda *_: True), patch.object(soak, "QUIET_GAP_S", 0):
                load.watch_once(1, 1, time.time())
            self.assertEqual([s["temperature"] for s in self.seen], [0, 0])
            self.assertEqual([s["mtp"] for s in self.seen], [want, want], more)

    def r6(self, load):
        """R6 at the start and at the end against the stand-in, as `run` does them."""
        with patch.dict(os.environ, RLLM_SESSION="soak-s", NINFER_KEY="the-key-of-the-soak"), \
                contextlib.redirect_stdout(io.StringIO()):
            load.r6("start")
            load.r6_end()

    def test_the_second_pass_of_each_r6_asks_for_no_drafts_and_takes_variants_of_its_own(self):
        self.keep = True
        load = self.load("--r6-nodraft")
        self.assertTrue(load.r6_nodraft)
        self.r6(load)
        out = self.root / "out"
        # The header reaches the server: the 31 requests of the second pass of each R6 (30 timed and the warm-up) and
        # none of the 31 of the first, in the order of the passes. A server that keeps prefixes found no cached token.
        self.assertEqual([s["mtp"] for s in self.seen], ([None] * 31 + ["off"] * 31) * 2)
        self.assertTrue(all(s["auth"] == "Bearer the-key-of-the-soak" for s in self.seen))
        self.assertEqual(load.errors, [])
        cold = {}
        for name in ("start", "end"):
            plain, later = (speed.load(out / f"r6-{name}{x}.log") for x in ("", "-nodraft"))
            self.assertEqual((len(plain), len(later)), (30, 30))
            self.assertEqual({r.get("mtp") for r in plain}, {None})
            self.assertEqual({r.get("mtp") for r in later}, {"off"})
            # The same cases, in the same order, the same seeds.
            self.assertEqual([(r["name"], r["seed"]) for r in plain], [(r["name"], r["seed"]) for r in later])
            cold[name] = [[r["cold"] for r in rows if r["name"] in speed.LONG] for rows in (plain, later)]
            self.assertTrue(all(r["cached"] == 0 for r in plain + later if "cached" in r))
            # One sent file for both passes, 31 lines each, the second with the header, all tagged by the load.
            sent = soak.jsonl(out / f"r6-{name}-sent.jsonl")
            self.assertEqual([x.get("mtp") for x in sent], [None] * 31 + ["off"] * 31)
            self.assertTrue(all(x["session"] == "soak-s" and x["dry"] is True and isinstance(x["t"], float) for x in sent))
        # The first passes keep the variants they always had (1..15, 16..30); the second passes come after both: 31..45
        # at the start, 46..60 at the end.
        self.assertEqual(cold["start"], [list(range(1, 16)), list(range(31, 46))])
        self.assertEqual(cold["end"], [list(range(16, 31)), list(range(46, 61))])
        # The events say each pass.
        passes = [e["name"] for e in soak.jsonl(out / "events.jsonl") if e["kind"] == "r6"]
        self.assertEqual(passes, ["start", "start without drafts", "end", "end without drafts"])

    def test_without_the_option_an_r6_is_one_pass_as_it_was(self):
        self.keep = True
        load = self.load()
        self.assertFalse(load.r6_nodraft)
        self.r6(load)
        out = self.root / "out"
        self.assertEqual([s["mtp"] for s in self.seen], [None] * 62)
        self.assertEqual(sorted(p.name for p in out.glob("r6-*")),
                         ["r6-end-sent.jsonl", "r6-end.log", "r6-start-sent.jsonl", "r6-start.log"])
        self.assertEqual([x.get("mtp") for x in soak.jsonl(out / "r6-start-sent.jsonl")], [None] * 31)

    def test_a_second_pass_that_raised_leaves_every_sent_row_tagged_with_the_session(self):
        # The second pass dies after some of its requests were sent: the rows of both passes have their tags (the
        # session, the time), or the report would call the whole run invalid.
        for end, first in (("start", 1), ("end", 16)):
            shutil.rmtree(self.root / "out", ignore_errors=True)
            load = self.load("--r6-nodraft")
            calls = []

            def http(cases, url, engine, key, sent=None, cold_first=1, mtp=None, **kwargs):
                calls.append(mtp)
                for i in range(4 if mtp else 31):
                    speed.note(sent, "r6", None, dict(prompt_tokens=40), mtp=mtp)
                if mtp:
                    raise TimeoutError("timed out")
            with patch.object(speed, "http", http), patch.dict(os.environ, RLLM_SESSION="soak-s"), \
                    contextlib.redirect_stdout(io.StringIO()):
                (load.r6("start") if end == "start" else load.r6_end())
            self.assertEqual(calls, [None, "off"])
            self.assertEqual(load.errors, [f"R6 {end} without drafts: TimeoutError: timed out"])
            rows = soak.jsonl(self.root / "out" / f"r6-{end}-sent.jsonl")
            self.assertEqual([r.get("mtp") for r in rows], [None] * 31 + ["off"] * 4)
            self.assertTrue(all(r["session"] == "soak-s" and isinstance(r["t"], float) for r in rows), rows[:2])
            events = soak.jsonl(self.root / "out" / "events.jsonl")
            self.assertEqual([(e["name"], e["error"]) for e in events if e["kind"] == "r6"],
                             [(end, None), (f"{end} without drafts", "TimeoutError: timed out")])

    def test_a_first_pass_that_failed_is_not_followed_by_a_second(self):
        load = self.load("--r6-nodraft")
        calls = []

        def http(*args, **kwargs):
            calls.append(kwargs.get("mtp"))
            raise ConnectionResetError("the server went")
        with patch.object(speed, "http", http), patch.dict(os.environ, RLLM_SESSION="soak-s"), \
                contextlib.redirect_stdout(io.StringIO()):
            load.r6("start")
        self.assertEqual(calls, [None])
        self.assertEqual(load.errors, ["R6 start: ConnectionResetError: the server went"])
        self.assertFalse((self.root / "out" / "r6-start-nodraft.log").exists())


# ============================================================================ soak.sh with stand-ins


@unittest.skipUnless(ON_LINUX, "bash, flock, setsid and the rest of a Linux host")
class Stage(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="soak-service-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.addCleanup(lambda: subprocess.run(["pkill", "-KILL", "-f", str(self.root)], check=False))
        self.home, self.bin, self.state = self.root / "home", self.root / "bin", self.root / "state"
        for d in (self.home / "rllm", self.bin, self.state / "apps", self.root / "ckpt", self.root / "manifest"):
            d.mkdir(parents=True)
        (self.root / "ckpt" / "config.json").write_text("{}")
        for name, text in (("docker", DOCKER), ("nvidia-smi", NVIDIA_SMI), ("python3", PYTHON)):
            (self.bin / name).write_text(text)
            (self.bin / name).chmod(0o755)
        (self.state / "docker-service").write_text(service.DOCKER)
        # The image: the entrypoint of the runtime, and the server under its own name.
        opt = self.state / "opt"
        opt.mkdir()
        shutil.copy(TARGET / "runtime" / "entrypoint.sh", opt)
        (opt / "rllm-server").write_text(f"#!{os.path.realpath(sys.executable)} -B\n" + SERVER)
        (opt / "rllm-server").chmod(0o755)
        done = subprocess.run(["sha256sum", str(opt / "rllm-server")], capture_output=True, text=True, check=True)
        (opt / "binary.sha256").write_text(done.stdout.split()[0] + "\n")
        self.session = self.home / "rllm" / "sessions" / "rllm-test-1.txt"
        self.session.parent.mkdir(parents=True)
        self.session.write_text("SESSION_START 2026-12-23T00:00:00Z\n")
        self.meminfo = self.root / "meminfo"
        self.meminfo.write_text("MemTotal: 131072000 kB\nMemAvailable: 100000000 kB\n")

    def env(self, **more):
        env = {"HOME": str(self.home), "PATH": f"{self.bin}:/usr/local/bin:/usr/bin:/bin", "STUB_STATE": str(self.state),
               "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8", "RLLM_SESSION": "rllm-test-1", "STUB_REF": str(HERE),
               "RLLM_SESSION_FILE": str(self.session), "PEER_UUID": PEER, "PRIMARY_UUID": MAIN}
        env.update({k: str(v) for k, v in more.items()})
        return env

    def docker_log(self):
        file = self.state / "docker.log"
        return file.read_text() if file.exists() else ""


class ServiceSoak(Stage):
    def soak(self, timeout=180, **more):
        env = self.env(**dict(dict(RLLM_SOAK_SERVICE=1, RLLM_SOAK_R=0, RLLM_SOAK_HOST_RULE="b", RLLM_PORT=free_port(),
                                   RLLM_CKPT=self.root / "ckpt", RLLM_MANIFEST_DIR=self.root / "manifest",
                                   RLLM_SOAK_SECONDS=4, RLLM_SOAK_MEMINFO=self.meminfo, RLLM_SOAK_CASES=cases(self.root),
                                   RLLM_SOAK_MAIN_LIMIT_MIB=48140), **more))
        done = subprocess.run(["bash", str(TARGET / "soak.sh"), MAIN], capture_output=True, text=True, timeout=timeout,
                              env=env)
        done.said = done.stdout + done.stderr
        said = re.search(r"(?m)^Soak results: (\S+)$", done.stdout)
        done.dir = Path(said.group(1)) if said else None
        return done

    def test_the_service_is_started_and_stopped_by_its_script_and_judged(self):
        # The pauses of the load 40 times shorter: enough short prompts in 4 s for some without drafts.
        done = self.soak(RLLM_SOAK_SCALE=40)
        said, out, docker = done.said, done.dir, self.docker_log()
        self.assertIsNotNone(out, said)
        # Up and down through rllm-service.sh: compose makes it, start, then stop and rm; nothing is left.
        self.assertIn("UP tiny-rllm on 127.0.0.1:", said)
        self.assertIn("DOWN tiny-rllm", said)
        order = [line for line in docker.splitlines() if re.match(r"docker (compose|start|stop|rm|kill) ", line)]
        self.assertEqual([line.split()[1] for line in order], ["compose", "start", "stop", "rm"], order)
        self.assertFalse((self.state / "c" / "tiny-rllm").exists())
        self.assertFalse((self.home / "rllm" / "service" / "up-key.env").exists())
        # The flags of the service: self-check on, the MTP layer, the cards, nothing of a test.
        argv = json.loads((self.state / "server.argv").read_text())
        self.assertEqual(argv[argv.index("--gpu") + 1], MAIN)
        self.assertEqual(argv[argv.index("--drain") + 1], "30")
        self.assertEqual(argv[argv.index("--drain") + 2:], MTP_FLAGS)
        self.assertNotIn("--no-self-check", argv)
        self.assertIn("the server chose GPU-22222222-peer as its peer card; expected state live", said)
        # The pid is the one of rllm-server itself, not of the init or the entrypoint above it.
        pid = (self.state / "server.pid").read_text().strip()
        host = (out / "host.txt").read_text().split("\n")
        # 0 once the server has gone, after the stop, as in the soak of a server that was built here.
        pids = [line.split()[1] for line in host if line.strip()]
        self.assertEqual(pids[0], pid, host[:3])
        self.assertEqual(set(pids) - {"0"}, {pid}, host[:3])
        self.assertIn(f"the server process: pid {pid} (rllm-server), under the init of the container", said)
        self.assertRegex((out / "server-pid.txt").read_text(), rf"^init \d+ > bash \d+ > rllm-server {pid}$")
        # The key: every request had it, and it is nowhere else.
        key = (self.state / "server.key").read_text()
        self.assertRegex(key, r"^[0-9a-f]{48}$")
        requests = [json.loads(x) for x in (self.state / "requests.jsonl").read_text().splitlines()]
        self.assertGreater(len(requests), 30)
        self.assertTrue(all(r["ok"] for r in requests), [r for r in requests if not r["ok"]][:3])
        places = {"the output": said, "docker.log": docker, "python.log": (self.state / "python.log").read_text()}
        for f in out.rglob("*"):
            if f.is_file():
                places[str(f.relative_to(out))] = f.read_text(errors="replace")
        self.assertEqual([name for name, text in places.items() if key in text], [])
        # One short request in eight asked for no drafts, and they are rows like any other.
        rows = [json.loads(x) for x in (out / "requests.jsonl").read_text().splitlines()]
        offs = [r for r in rows if r.get("mtp") == "off"]
        shorts = [r for r in rows if r["stream"] == "short"]
        self.assertGreaterEqual(len(offs), 1, len(shorts))
        self.assertEqual(len(offs), len(shorts) // 8, (len(offs), len(shorts)))
        self.assertTrue(all(r["stream"] == "short" and r["status"] == 200 and r["done"] for r in offs))
        # And the second pass of each R6 (31 requests at the start and 31 at the end, the warm-up of each too) went out
        # with the header as well: the stand-in saw it on every one of them.
        self.assertEqual(sum(1 for r in requests if r["mtp"] == "off"), len(offs) + 62)
        self.assertIn("--mtp-off-every 8", (self.state / "python.log").read_text())
        self.assertIn("--r6-nodraft", (self.state / "python.log").read_text())
        for which in ("start", "end"):
            self.assertEqual(len(speed.load(out / f"r6-{which}-nodraft.log")), 30)
            sent = [json.loads(x) for x in (out / f"r6-{which}-sent.jsonl").read_text().splitlines()]
            self.assertEqual([x.get("mtp") for x in sent], [None] * 31 + ["off"] * 31)
        self.assertTrue(json.loads((out / "run.json").read_text())["r6_nodraft"])
        # The end: /metrics with the lines of MTP, the lines of the log, the stop and the cards.
        self.assertRegex(said, r"(?m)^rllm:mtp_stall_episodes_total\{.*kind=\"run\"\} 0$")
        self.assertRegex(said, r"(?m)^rllm:mtp_stall_share\{.*\} 0\.01$")
        self.assertRegex(said, rf"(?m)^rllm:mtp_requests_off_total\{{.*\}} {len(offs) + 62}$")
        self.assertRegex(said, r"(?m)^rllm:requests_failed_total\{.*\} 0$")
        self.assertRegex(said, r"(?m)^MTP SCALES pace 1\.000")
        self.assertRegex(said, r"(?m)^MTP STALLS 0 runs")
        self.assertRegex(said, r"the server ended with 0 after \d+ s \(rllm-service\.sh down\), restarts 0")
        self.assertNotRegex(said, r"(?m)^MISSED ")
        # The report: the main card at the limit given, the gate of vLLM as soak.sh was told.
        report = (out / "report.log").read_text()
        self.assertIn("--main-limit-mib 48140", said)
        self.assertIn("SOAK 5 main card peak 47000 MiB, at most 48140", report)
        self.assertRegex(report, r"(?m)^SOAK VERDICT .*; main card at most 48140 MiB \(--main-limit-mib\)$")
        # The cases of the stand-in are synthetic, so the run is dry and rule 7 only prints its speeds; without
        # RLLM_SOAK_GATE_ELSEWHERE soak.sh does not say the gate is elsewhere.
        self.assertRegex(said, r"(?m)^--- soak.py report ")
        self.assertNotIn("--gate-elsewhere", said)
        # The decode without drafts is reported beside the decode with drafts, and does not judge unless asked.
        self.assertNotRegex(said, r"(?m)^--- soak.py report .*--decode-nodraft-judges")
        self.assertRegex(report, r"(?m)^SOAK 7 R6 DRY long decode without drafts: start \d+\.\d, end \d+\.\d, [-+]\d+\.\d% "
                                 r"\(at least -2%\): (within|BEYOND) the limit, reported only$")
        self.assertIn("unchanged and still judged as before", report)

    def test_answers_in_slices_of_four_break_only_the_bit_watch(self):
        """A server that drafts sends up to four tokens an event. Of the rules only rule 3 reads events as tokens (its
        sentences are then "failed"); with RLLM_SOAK_WATCH_MTP=off they come one a token again and get past that."""
        for watch, outcomes in (("", {"failed"}), ("off", None)):
            done = self.soak(FAKE_SLICE=4, RLLM_SOAK_SCALE=40, RLLM_SOAK_SECONDS=12, RLLM_SOAK_WATCH_EVERY=4,
                             RLLM_SOAK_WATCH_MTP=watch)
            report = (done.dir / "report.log").read_text()
            rows = [json.loads(x) for x in (done.dir / "requests.jsonl").read_text().splitlines()]
            shorts = [r for r in rows if r["stream"] == "short" and r["done"]]
            self.assertTrue(shorts, done.said[-2000:])
            for r in shorts:
                self.assertEqual(r["events"], r["tokens"] if r.get("mtp") == "off" else r["tokens"] // 4, r)
            for n in (2, 8, 10):
                self.assertRegex(report, rf"(?m)^SOAK RULE {n} OK", n)
            pairs = [json.loads(x) for x in (done.dir / "watch.jsonl").read_text().splitlines()]
            pairs = [p for p in pairs if p.get("outcome") != "noisy"]
            self.assertTrue(pairs, report)
            seen = {p["outcome"] for p in pairs}
            if outcomes:
                self.assertEqual(seen, outcomes)
                self.assertIn("32 events", pairs[0]["why"])
            else:
                # The stand-in has no counters of the front to show the bits by, so the pair is judged on them; it
                # is past the check of the events.
                self.assertNotIn("failed", seen)
            self.assertEqual(sum(1 for r in rows if r["stream"] == "watch" and r.get("mtp") == "off"),
                             2 * len(pairs) if watch else 0)

    def test_the_limit_and_the_gate_reach_the_report_only_by_name(self):
        done = self.soak(RLLM_SOAK_MAIN_LIMIT_MIB="", RLLM_SOAK_GATE_ELSEWHERE="the vLLM session before",
                         RLLM_SERVER_FLAGS="--front-timeout-ms 250", RLLM_MTP="off")
        report = (done.dir / "report.log").read_text()
        self.assertIn("SOAK 5 main card peak 47000 MiB, at most 46592", report)
        self.assertRegex(report, r"(?m)^SOAK VERDICT MISSED .*main card at most 46592 MiB \(the default\)$")
        # A dry run (synthetic cases): rule 7 prints and judges nothing, the gate reaches the report by its option.
        self.assertRegex(done.said, r"(?m)^--- soak.py report .*--front-timeout-ms 250 --gate-elsewhere the vLLM session before$")
        self.assertNotIn("--main-limit-mib", done.said)
        argv = json.loads((self.state / "server.argv").read_text())
        self.assertEqual(argv[argv.index("--drain") + 2:], ["--front-timeout-ms", "250"])

    def test_the_decode_without_drafts_judges_only_when_asked_by_name(self):
        done = self.soak(RLLM_SOAK_DECODE_NODRAFT_JUDGES=1)
        report = (done.dir / "report.log").read_text()
        self.assertRegex(done.said, r"(?m)^--- soak.py report .* --decode-nodraft-judges$")
        self.assertIn("JUDGES the decode of rule 7: chosen with --decode-nodraft-judges", report)
        self.assertRegex(report, r"(?m)^SOAK 7 R6 DRY long decode \(drafts on\): (within|BEYOND) the limit, not counted")
        self.assertNotIn("reported only", report)
        self.assertEqual(len(speed.load(done.dir / "r6-end-nodraft.log")), 30)
        # 0 is the same as nothing.
        done = self.soak(RLLM_SOAK_DECODE_NODRAFT_JUDGES=0)
        self.assertNotRegex(done.said, r"(?m)^--- soak.py report .*--decode-nodraft-judges")
        self.assertIn("reported only", (done.dir / "report.log").read_text())

    def test_a_service_that_reads_images_is_soaked_with_pictures(self):
        served = dict(RLLM_VISION="on", RLLM_MEMORY="54g", RLLM_SERVER_FLAGS="--prefix-cache-gib 13", RLLM_SOAK_SCALE=40)
        done = self.soak(**served)
        report = (done.dir / "report.log").read_text()
        argv = json.loads((self.state / "server.argv").read_text())
        self.assertEqual(argv[argv.index("--gpu") + 2:], ["--prefix-cache-gib", "7", "--drain", "30", *MTP_FLAGS, "--prefix-cache-gib", "13"])
        self.assertIn("--pictures", (self.state / "python.log").read_text())
        self.assertRegex(done.said, r"(?m)^--- soak.py report .*--images on")
        rows = [json.loads(x) for x in (done.dir / "requests.jsonl").read_text().splitlines()]
        shown = [r for r in rows if r["stream"] == "picture"]
        self.assertGreater(len(shown), 36)
        self.assertEqual([r["id"] for r in shown if soak.pictures.fault(r)], [])
        # The line of the server at its start, and what it adds: 12,000 and 1,674; 13,141 and 1,674.
        self.assertRegex(done.said, r"(?m)^images: read by an encoder on the second card")
        self.assertRegex(report, r"SOAK 5 peer card peak \d+ MiB .*, at most 14815 and the budget 13674 MiB \(server.log and the encoder\)")
        self.assertRegex(report, r"(?m)^SOAK RULE 5 (OK|NOT JUDGED)")
        self.assertRegex(report, r"(?m)^SOAK RULE 11 NOT ENOUGH LOAD: Pictures: ")
        self.assertRegex(done.said, r"(?m)^rllm:image_encoder_up\{.*\} 1$")
        self.assertNotRegex(done.said, r"(?m)^MISSED ")
        self.assertTrue((done.dir / "container.txt").read_text().strip())
        key = (self.state / "server.key").read_text()
        self.assertNotIn(key, "".join(f.read_text(errors="replace") for f in done.dir.rglob("*") if f.is_file()) + done.said)

    def test_a_server_that_answers_wrong_or_says_nothing_of_its_encoder_is_missed(self):
        served = dict(RLLM_VISION="on", RLLM_MEMORY="54g", RLLM_SERVER_FLAGS="--prefix-cache-gib 13")
        for more, said in ((dict(FAKE_EYES="stale"), r"(?m)^SOAK RULE 11 MISSED: .*\(.*-other, turn \d+\): the \w+ half is \w+, the answer is"),
                           (dict(FAKE_NO_ENCODER_LINE=1), r"(?m)^SOAK RULE 5 MISSED: .*\(--images on\) and server.log has no line 'images: read")):
            done = self.soak(**served, **more)
            self.assertRegex((done.dir / "report.log").read_text(), said)
            self.assertEqual(done.returncode, 1, done.said[-2000:])

    def test_pictures_are_left_out_by_name_and_then_not_judged(self):
        done = self.soak(RLLM_VISION="on", RLLM_SOAK_PICTURES=0)
        self.assertNotIn("--pictures", (self.state / "python.log").read_text())
        self.assertRegex((done.dir / "report.log").read_text(), r"(?m)^SOAK RULE 11 NOT JUDGED: Pictures: the load sent no picture")
        done = self.soak(RLLM_SOAK_PICTURES="yes")
        self.assertEqual(done.returncode, 2, done.said)
        # Without images there is no rule 11 and nothing about them in the report.
        done = self.soak()
        self.assertNotIn("SOAK RULE 11", (done.dir / "report.log").read_text())
        self.assertNotIn("--images", re.search(r"(?m)^--- soak.py report .*$", done.said).group(0))

    def test_the_service_is_soaked_with_api_forms_and_a_wrong_answer_is_missed(self):
        done = self.soak(RLLM_SOAK_SCALE=40)
        report = (done.dir / "report.log").read_text()
        self.assertIn("--api-forms", (self.state / "python.log").read_text())
        rows = [json.loads(x) for x in (done.dir / "requests.jsonl").read_text().splitlines()]
        forms = [r for r in rows if r["stream"] == "form"]
        self.assertGreater(len(forms), 13)
        self.assertEqual([(r["kind"], why) for r in forms if (why := soak.apiforms.fault(r))], [])
        self.assertRegex(done.said, r"(?m)^SOAK FORMS before the load: 13 of 13 kinds asked, 0 with a fault$")
        self.assertRegex(report, r"(?m)^SOAK 2 \d+ of the requests are API forms: rule 12 judges their answers$")
        self.assertRegex(report, r"(?m)^SOAK 12 counters: formed_requests_total [1-9]\d* \(at least \d+\), extras_requests_total [1-9]")
        self.assertRegex(report, r"(?m)^SOAK RULE 12 ")
        self.assertNotRegex(report, r"(?m)^SOAK RULE 12 .*request \d+ \(")
        done = self.soak(FAKE_FORMS="field")
        self.assertRegex((done.dir / "report.log").read_text(), r"(?m)^SOAK RULE 12 MISSED: .*request \d+ \(\S+\): the (answer|arguments) lacks")
        self.assertEqual(done.returncode, 1, done.said[-2000:])

    def test_api_forms_are_left_out_by_name_and_with_the_flags_that_turn_them_off(self):
        for more in (dict(RLLM_SOAK_API_FORMS=0), dict(RLLM_SERVER_FLAGS="--no-constrain"), dict(RLLM_SERVER_FLAGS="--no-extras")):
            done = self.soak(**more)
            log = self.state / "python.log"
            self.assertNotIn("--api-forms", log.read_text(), more)
            log.unlink()
            self.assertNotIn("SOAK RULE 12", (done.dir / "report.log").read_text(), more)
        done = self.soak(RLLM_SOAK_API_FORMS="yes")
        self.assertEqual(done.returncode, 2, done.said)

    def test_without_the_second_pass_an_r6_is_one_pass_and_nothing_judges_by_it(self):
        done = self.soak(RLLM_SOAK_R6_NODRAFT=0)
        out = done.dir
        self.assertNotIn("--r6-nodraft", (self.state / "python.log").read_text())
        self.assertEqual(sorted(p.name for p in out.glob("r6-*")),
                         ["r6-end-sent.jsonl", "r6-end.log", "r6-start-sent.jsonl", "r6-start.log"])
        requests = [json.loads(x) for x in (self.state / "requests.jsonl").read_text().splitlines()]
        rows = [json.loads(x) for x in (out / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(sum(1 for r in requests if r["mtp"] == "off"), sum(1 for r in rows if r.get("mtp") == "off"))
        self.assertNotIn("decode without drafts", (out / "report.log").read_text())

    def test_the_options_of_the_second_pass_are_checked_before_anything_starts(self):
        for more, said in ((dict(RLLM_SOAK_R6_NODRAFT="yes"), "RLLM_SOAK_R6_NODRAFT is 0 or 1"),
                           (dict(RLLM_SOAK_DECODE_NODRAFT_JUDGES="yes"), "RLLM_SOAK_DECODE_NODRAFT_JUDGES is 0 or 1"),
                           (dict(RLLM_SOAK_R6_NODRAFT=0, RLLM_SOAK_DECODE_NODRAFT_JUDGES=1),
                            "RLLM_SOAK_DECODE_NODRAFT_JUDGES=1 needs the pass without drafts")):
            done = self.soak(**more)
            self.assertEqual(done.returncode, 2, (more, done.said))
            self.assertIn(said, done.said)
            self.assertEqual(self.docker_log(), "")

    def test_an_existing_container_is_refused_and_left_alone(self):
        env = self.env(RLLM_PORT=free_port(), RLLM_CKPT=self.root / "ckpt", RLLM_MANIFEST=self.root / "manifest",
                       RLLM_KEY_ENV_FILE=self.root / "key.env", RLLM_GPU=MAIN, RLLM_PEER_GPU=PEER, RLLM_SESSION="other")
        (self.root / "key.env").write_text("NINFER_KEY=the-key-of-the-service\n")
        made = subprocess.run(["bash", str(TARGET / "rllm-service.sh"), "create"], capture_output=True, text=True,
                              env=env, timeout=60)
        self.assertEqual(made.returncode, 0, made.stdout + made.stderr)
        (self.state / "docker.log").write_text("")
        done = self.soak()
        self.assertEqual(done.returncode, 1, done.said)
        self.assertIn("a container tiny-rllm exists", done.said)
        self.assertTrue((self.state / "c" / "tiny-rllm").is_dir())
        self.assertNotRegex(self.docker_log(), r"(?m)^docker (compose|start|stop|rm|kill) ")
        self.assertNotIn("the-key-of-the-service", done.said)

    def test_what_contradicts_the_service_is_refused_before_anything(self):
        for flags in ("--no-self-check", "--gpu GPU-x", "--listen 0.0.0.0:1"):
            done = self.soak(RLLM_SERVER_FLAGS=flags)
            self.assertEqual(done.returncode, 2, (flags, done.said))
            self.assertIn("RLLM_SERVER_FLAGS of the service soak", done.said)
        done = self.soak(RLLM_SOAK_SERVICE="yes")
        self.assertEqual(done.returncode, 2, done.said)
        self.assertEqual(self.docker_log(), "")

    def test_a_key_of_the_service_in_the_environment_is_not_used(self):
        (self.root / "key.env").write_text("NINFER_KEY=the-key-of-the-service\n")
        done = self.soak(RLLM_KEY_ENV_FILE=self.root / "key.env", NINFER_KEY="the-key-of-the-service",
                         RLLM_HOST="0.0.0.0")
        self.assertIn("UP tiny-rllm on 127.0.0.1:", done.said)
        key = (self.state / "server.key").read_text()
        self.assertNotEqual(key, "the-key-of-the-service")
        self.assertNotIn("compose mounts the key file " + str(self.root / "key.env"), self.docker_log())
        self.assertNotIn("the-key-of-the-service", done.said)

    def test_a_restart_of_the_container_is_missed(self):
        # The server dies once in the load; the entrypoint ends, the stand-in starts it again.
        done = self.soak(RLLM_SOAK_SECONDS=8, STUB_KILL_AFTER=5)
        self.assertRegex(done.said, r"(?m)^MISSED the container restarted 1 times? in the run")
        self.assertRegex(done.said, r"(?m)^MISSED the end of the server: exit code (?!0\b)")
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse((self.state / "c" / "tiny-rllm").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
