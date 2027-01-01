"""server.sh and soak.sh with stand-ins for docker, nvidia-smi and the server. ServerChecks also runs on
Windows. The stand-ins need Linux, without a card:

    python3 -B tools/target/ref/test_server_shell.py

The stand-ins are written into a directory of their own for every test. The main card has
GPU-11111111-main, the peer card GPU-22222222-peer; the peer card uses 300 MiB, and what the holder
and the server put on it (files peer.* of the state directory).
"""
import inspect
import json
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TARGET = Path(__file__).resolve().parent.parent
MAIN, PEER = "GPU-11111111-main", "GPU-22222222-peer"
NEEDS = ("bash", "flock", "setsid", "timeout", "pgrep", "pkill", "tar", "sha256sum")
ON_LINUX = sys.platform.startswith("linux") and all(shutil.which(n) for n in NEEDS)

DOCKER = r'''#!/usr/bin/env bash
# docker: containers are processes, their ids files in $STUB_STATE.
set -uo pipefail
S=$STUB_STATE
echo "docker $*" >> "$S/docker.log"
sub=$1
shift
pid_of() { cat "$S/$1.pid" 2> /dev/null; }
write_state() {
    local tmp="$S/.$1.$BASHPID"
    printf '%s\n' "$2" > "$tmp" && mv -f "$tmp" "$S/$1"
}
gone() {
    local p
    p=$(pid_of "$1") || return 0
    # As a container: stop signals what runs in it, kill ends it.
    pkill -"$2" -P "$p" 2> /dev/null
    if [[ $2 == KILL ]]; then kill -KILL "$p" 2> /dev/null; fi
    for _ in $(seq 100); do kill -0 "$p" 2> /dev/null || break; sleep 0.1; done
    if [[ -f $S/$1.files ]]; then rm -f $(cat "$S/$1.files"); fi
}
case $sub in
    ps)
        exit 0 ;;
    pull) exit 0 ;;
    kill) for id in "$@"; do gone "$id" KILL; done; exit 0 ;;
    stop)
        if [[ -n ${STUB_FAIL_STOP:-} ]]; then exit 1; fi
        if [[ ${!#} == srv* ]]; then
            for sample in ${STUB_WAIT:-}; do
                for _ in {1..200}; do [[ -e $S/$sample ]] && break; sleep 0.05; done
                if [[ ! -e $S/$sample ]]; then
                    echo "timeout waiting for $sample" >> "$S/docker.log"
                    break
                fi
            done
        fi
        gone "${!#}" TERM
        echo "server stopped" >> "$S/docker.log"
        exit 0 ;;
    inspect)
        id=${!#}
        p=$(pid_of "$id") || exit 1
        if [[ -n ${STUB_NOT_RUNNING:-} ]]; then
            for _ in {1..100}; do
                if grep -q '^ready on ' "$S/$id.log" 2>/dev/null; then echo false; exit 0; fi
                sleep 0.1
            done
            echo "timeout waiting for ready on" >> "$S/docker.log"
            echo false; exit 0
        fi
        case $2 in
            *Running*) if kill -0 "$p" 2> /dev/null; then echo true; else echo false; fi ;;
            *) echo "$p" ;;
        esac
        exit 0
        ;;
    logs)
        id=${!#}
        if [[ " $* " == *" -f "* ]]; then
            while ! [[ -f $S/$id.log ]]; do sleep 0.1; done
            tail -n +1 -f --pid="$(pid_of "$id")" "$S/$id.log"
        else
            cat "$S/$id.log"
        fi
        exit 0
        ;;
    wait)
        p=$(pid_of "${!#}")
        while kill -0 "$p" 2> /dev/null; do sleep 0.1; done
        sleep 0.1
        cat "$S/${!#}.code" 2> /dev/null || echo 137
        echo "exit collected" >> "$S/docker.log"
        exit 0
        ;;
    run) ;;
    *) echo "docker stub: unknown $sub" >&2; exit 2 ;;
esac
detach=''
while (($#)); do
    case $1 in
        -d) detach=1; shift ;;
        --rm | --init | --pull=*) shift ;;
        -v | -e | --gpus | --label | --network | --cpus | -w | --shm-size | --entrypoint) shift 2 ;;
        -*) shift ;;
        *) break ;;
    esac
done
image=$1
shift
case $image in rllm-ref:*) exit 0 ;; esac
case $1 in
    bash) exit 0 ;;
    /target/release/peer-hold)
        id=hold$RANDOM$RANDOM
        write_state "$id.files" "$S/peer.hold" || exit 1
        (
            write_state peer.hold "$2" || exit 1
            echo "PEER HOLD ready mib=$2"
            while :; do sleep 0.1; done
        ) < /dev/null >> "$S/$id.log" 2>&1 &
        write_state "$id.pid" "$!" || exit 1
        echo "$id"
        ;;
    /target/release/rllm-server | /target/release/rllm-server.testing)
        id=srv$RANDOM$RANDOM
        write_state "$id.files" "$S/peer.server" || exit 1
        (
            python3 -B "$FAKE_SERVER" "${@:2}" >> "$S/$id.log" 2>&1
            write_state "$id.code" "$?" || exit 1
        ) < /dev/null > /dev/null 2>&1 &
        write_state "$id.pid" "$!" || exit 1
        echo "$id"
        ;;
    *) echo "docker stub: cannot run $image $*" >&2; exit 2 ;;
esac
'''

NVIDIA_SMI = r'''#!/usr/bin/env bash
# nvidia-smi: two empty cards; the peer card holds 300 MiB and the files peer.* of $STUB_STATE.
S=$STUB_STATE
main=GPU-11111111-main peer=GPU-22222222-peer
args=" $* "
if [[ -n ${STUB_TRACK_SAMPLES:-} ]]; then
    trap 'echo "sampler stopped $args" >> "$S/docker.log"; exit 0' TERM
fi
card=$(sed -n 's/.* -i \([^ ]*\) .*/\1/p' <<< "$args")
used() {
    if [[ $1 == "$main" ]]; then echo 40000; return; fi
    local sum=${STUB_PEER_BASE:-300} f value
    for f in "$S"/peer.*; do
        [[ -f $f ]] || continue
        if ! value=$(cat "$f" 2> /dev/null); then
            [[ -e $f ]] || continue
            echo "nvidia-smi stub: cannot read $f" >&2
            return 1
        fi
        if ! [[ $value =~ ^[0-9]+$ ]]; then
            printf 'nvidia-smi stub: expected MiB in %s, got %q\n' "$f" "$value" >&2
            return 1
        fi
        sum=$((sum + 10#$value))
    done
    echo "$sum"
}
now() {
    local stamp nanos
    stamp=$(date "$@" '+%Y/%m/%d %H:%M:%S.%N')
    nanos=${stamp##*.}
    printf '%s.%s\n' "${stamp%.*}" "${nanos:0:3}"
}
case $args in
    *" --query-gpu=name,uuid "*)
        echo "NVIDIA RTX PRO 5000 Blackwell, $main"
        echo "NVIDIA GeForce RTX 5070 Ti, $peer"
        ;;
    *"--query-compute-apps"*) if [[ -n $card && -f $S/apps.$card ]]; then cat "$S/apps.$card"; fi ;;
    *"--query-gpu=index,name"*)
        echo "0, NVIDIA RTX PRO 5000 Blackwell, 500 MiB, 48000 MiB"
        echo "1, NVIDIA GeForce RTX 5070 Ti, 300 MiB, 16000 MiB"
        ;;
    *" -lms 100 "*)
        if [[ -n ${STUB_STOP_FAST:-} ]]; then exit 1; fi
        # About 10 lines a second (the loop costs a date and a cat a line), or STUB_100MS_SLEEP
        # apart; STUB_100MS_GAP: a pause of that many seconds after the fifth line.
        n=0
        while :; do
            mib=$(used "$card") || exit 1
            echo "$(now), $mib"
            n=$((n + 1))
            # Line six follows the pause after line five, also in a dry run.
            if [[ $n == "${STUB_FAST_LINES:-}" ]]; then touch "$S/fast.ready"; fi
            if [[ $n == 5 && -n ${STUB_100MS_GAP:-} ]]; then sleep "$STUB_100MS_GAP"; fi
            sleep "${STUB_100MS_SLEEP:-0.07}"
        done
        ;;
    *" -l 1 "*)
        while :; do
            mib=$(used "$card") || exit 1
            echo "$(now), $mib, 50, 2000, 300.00"
            if [[ -n ${STUB_WAIT:-} && ! -e $S/card.${card:-all} ]]; then touch "$S/card.${card:-all}"; fi
            sleep 1
        done
        ;;
    *" -lms 1000 "*)
        # Every card of -i a,b, each second, as soak.sh asks: timestamp first. With STUB_BUNCH=N
        # the lines of N seconds come out together, as a nvidia-smi that holds its output back.
        IFS=, read -ra each <<< "$card"
        # The device clock ticks once a second even if the shell runs late.
        tick=$(date +%s)
        while :; do
            lines=''
            for _ in $(seq "${STUB_BUNCH:-1}"); do
                stamp=$(now -d "@$tick")
                tick=$((tick + 1))
                for c in "${each[@]}"; do
                    mib=$(used "$c") || exit 1
                    lines+="$stamp, $c, $mib, 50, 2000, 300.00, 0x0"$'\n'
                done
                sleep 1
            done
            printf '%s' "$lines"
            if [[ ! -e $S/bunch.ready ]]; then touch "$S/bunch.ready"; fi
        done
        ;;
    *"--query-gpu=memory.used"*)
        if [[ -n ${STUB_NO_IDLE:-} && $card == "$peer" && ! -s $S/server.argv ]]; then exit 1; fi
        used "$card" || exit 1
        # The one-shot peer read after startup belongs to server.sh's memory sampler.
        if [[ $card == "$peer" && -s $S/server.argv && ! -e $S/memory.ready ]]; then touch "$S/memory.ready"; fi
        ;;
    *) echo "nvidia-smi stub: $*" >&2; exit 2 ;;
esac
'''


def write_state(path, value):
    # Keep the unfinished file outside the peer.* glob.
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(value, encoding="utf-8")
    tmp.replace(path)


SERVER = r'''"""rllm-server as far as server.sh asks it: the line of the choice, /health, /metrics."""
import http.server, json, os, signal, sys, threading, time
from pathlib import Path
''' + inspect.getsource(write_state) + r'''
S = Path(os.environ["STUB_STATE"])
args = sys.argv[1:]
write_state(S / "server.argv", json.dumps(args))
port = int(args[args.index("--listen") + 1].rsplit(":", 1)[1])
main = args[args.index("--gpu") + 1] if "--gpu" in args else "GPU-11111111-main"
PEER = "GPU-22222222-peer"
STATES = ("live", "off", "absent", "busy", "too_small", "failed", "dead", "hung", "reviving")
REASONS = ("short", "restored_short", "refused", "dead", "off", "cancelled", "reviving", "between")
single = "--single-gpu" in args
state = "off" if single else os.environ.get("FAKE_STATE", "live")
chosen = os.environ.get("FAKE_CHOSEN", PEER if state == "live" else "none")
peer_file = S / "peer.server"


def say(line):
    print(line, flush=True)


if single:
    say("front select: state=off")
elif state == "absent":
    say(f"front select: state=absent chosen=none main={main}")
else:
    say(f'front select: state={state} chosen={chosen} main={main} reserve_mib=2700 need_mib=11000 | card={PEER} '
        f'ordinal=1 name="RTX 5070 Ti" total_mib=16303 free_mib=16000 others_mib=0 spare_mib=4300 '
        f'why={"chosen" if state == "live" else "busy"}')
if state == "live":
    say(f"front budget: the second card is expected to take {os.environ.get('FAKE_BUDGET', '9500')} MiB")
    write_state(peer_file, os.environ.get("FAKE_PEER_MIB", "9000"))
    # FAKE_IMAGES: a server that reads images; "silent" does not say what its encoder takes.
    if os.environ.get("FAKE_IMAGES") == "on":
        say("images: read by an encoder on the second card (card 1) while its front is up: it takes 1674 MiB (852 MiB of weights, "
            "822 MiB of work), 1026 MiB of the 2700 MiB of --front-reserve-mib are left")
elif os.environ.get("FAKE_TOUCH_PEER"):
    say(f"a context on {PEER}")
    write_state(peer_file, os.environ.get("FAKE_TOUCH_MIB", "400"))
asked = {"metrics": 0}


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        if self.path != "/v1/completions":
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        tokens = body["max_tokens"]
        usage = dict(prompt_tokens=len(body["prompt"]), completion_tokens=tokens)
        try:
            for _ in range(tokens):
                self.wfile.write(b'data: {"choices":[{"text":"x"}]}\n\n')
            self.wfile.write(b"data: " + json.dumps(dict(choices=[], usage=usage)).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
        except ConnectionError:
            # The soak cuts some requests on purpose.
            pass

    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({"front": state}).encode()
        elif self.path == "/metrics":
            wait_for = os.environ.get("STUB_SERVER_WAIT")
            if wait_for:
                # Keep this below server.sh's ten-second HTTP timeout, while allowing a slow host.
                deadline = time.monotonic() + 8
                marker = S / wait_for
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                if not marker.exists():
                    print(f"STUB_SERVER_WAIT timeout: {wait_for}", flush=True)
                    self.send_error(503, f"timeout waiting for {wait_for}")
                    return
            asked["metrics"] += 1
            now = state if asked["metrics"] == 1 else os.environ.get("FAKE_END_STATE", state)
            every = 'engine="0",model_name="m"'
            lines = [f'rllm:front_state{{{every},state="{s}"}} {int(s == now)}' for s in STATES]
            lines += [f"rllm:front_up{{{every}}} {int(now == 'live')}", f"rllm:front_prompts_total{{{every}}} 0",
                      f"rllm:front_tokens_total{{{every}}} 0"]
            lines += [f'rllm:front_passed_by_total{{{every},why="{w}"}} 0' for w in REASONS]
            lines += [f"vllm:num_requests_running{{{every}}} 0", f"vllm:num_requests_waiting{{{every}}} 0"]
            if os.environ.get("FAKE_IMAGES"):
                lines.append(f"rllm:image_encoder_up{{{every}}} 1")
            # The warm-up opened before ready (no clock: no "queue"); FAKE_OPENED more at the end.
            opened = int(os.environ.get("FAKE_OPENED", "0")) if asked["metrics"] > 1 else 0
            lines += [f'rllm:request_stage_seconds_count{{{every},stage="{s}"}} {opened + (s == "open")}'
                      for s in ("parse", "template", "queue", "open", "read", "first_token")]
            lines += [f"rllm:requests_{n}_total{{{every}}} {opened if n == 'finished' else 0}"
                      for n in ("finished", "failed", "cancelled")]
            body = ("\n".join(lines) + "\n").encode()
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
if not os.environ.get("FAKE_NO_READY"):
    kv = os.environ.get("FAKE_KV") or (args[args.index("--kv-format") + 1] if "--kv-format" in args else "fp8")
    say(f"ready on 127.0.0.1:{port}, keys and values in {kv}")
server.serve_forever()
if os.path.exists(peer_file):
    os.remove(peer_file)
say("the model gave back its memory in 0.1 s")
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
'''

# python3: what the judges of server.sh are asked, one line of arguments each, then the real one.
PYTHON = r'''#!/usr/bin/env bash
printf '%s\n' "$*" >> "$STUB_STATE/python.log"
# STUB_PYTHON_HOLD: a judge with these words among its arguments stays five seconds first, so that a test has
# the time to act while it runs.
if [[ -n ${STUB_PYTHON_HOLD:-} && "$*" == *"$STUB_PYTHON_HOLD"* ]]; then sleep 5; fi
exec /usr/bin/python3 "$@"
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(sys.platform.startswith("linux"), "peer-hold needs Linux signals")
@unittest.skipUnless(shutil.which("gcc"), "gcc is needed to build peer-hold with the CUDA stub")
class PeerHold(unittest.TestCase):
    def test_term_during_allocation_frees_the_memory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "cuda.h").write_text(r'''
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_SUCCESS 0
typedef int CUresult, CUdevice, CUcontext;
typedef void *CUdeviceptr;

static void *allocation;
static int cuGetErrorName(int status, const char **name) { *name = "stub error"; return 0; }
static int cuInit(unsigned flags) {
    sigset_t mask;
    sigprocmask(SIG_BLOCK, NULL, &mask);
    if (sigismember(&mask, SIGTERM) && sigismember(&mask, SIGINT))
        fprintf(stderr, "both blocked at cuInit\n");
    return 0;
}
static int cuDeviceGet(CUdevice *d, int index) { *d = index; return 0; }
static int cuDevicePrimaryCtxRetain(CUcontext *c, CUdevice d) { *c = 1; return 0; }
static int cuCtxSetCurrent(CUcontext c) { return 0; }
static int cuMemAlloc(CUdeviceptr *p, size_t n) {
    *p = allocation = malloc(n);
    puts("allocating");
    fflush(stdout);
    // The test lets us finish only after sending SIGTERM.
    return getchar() == EOF || allocation == NULL;
}
static int cuMemsetD8(CUdeviceptr p, unsigned char value, size_t n) { memset(p, value, n); return 0; }
static int cuCtxSynchronize(void) { return 0; }
static int cuMemGetInfo(size_t *left, size_t *total) { *left = 0; *total = 1 << 20; return 0; }
static int cuMemFree(CUdeviceptr p) {
    if (!p || p != allocation) abort();
    free(p);
    allocation = NULL;
    puts("cuMemFree called");
    return 0;
}
static int cuDevicePrimaryCtxRelease(CUdevice d) { return 0; }
''', encoding="utf-8")
            holder = root / "peer-hold"
            subprocess.run(["gcc", "-O2", "-Wall", "-Werror", "-I", root, TARGET / "peer-hold.c", "-o", holder],
                           check=True, timeout=30)
            with subprocess.Popen([holder, "1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) as process:
                try:
                    self.assertTrue(select.select([process.stdout], [], [], 5)[0], "did not reach cuMemAlloc")
                    self.assertEqual(process.stdout.readline(), "allocating\n")
                    process.terminate()
                    out, err = process.communicate("\n", timeout=5)
                finally:
                    if process.poll() is None:
                        process.kill()
            self.assertEqual(process.returncode, 0, (out, err))
            self.assertIn("both blocked at cuInit", err)
            self.assertEqual(out.splitlines(), ["PEER HOLD ready mib=1 free_mib=0 total_mib=1",
                                                "cuMemFree called", "PEER HOLD freed"])


@unittest.skipUnless(ON_LINUX, "bash, flock, setsid and the rest of a Linux host")
class Stage(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="rllm-shell-"))
        self.home, self.bin, self.state = self.root / "home", self.root / "bin", self.root / "state"
        for d in (self.home / "rllm", self.home / "bin", self.bin, self.state):
            d.mkdir(parents=True)
        for name, text in (("docker", DOCKER), ("nvidia-smi", NVIDIA_SMI), ("python3", PYTHON)):
            (self.bin / name).write_text(text, encoding="utf-8")
            (self.bin / name).chmod(0o755)
        (self.root / "fake_server.py").write_text(SERVER, encoding="utf-8")

    def tearDown(self):
        subprocess.run(["pkill", "-f", str(self.root)], check=False)
        shutil.rmtree(self.root, ignore_errors=True)

    def env(self, **more):
        env = {"HOME": str(self.home), "PATH": f"{self.bin}:/usr/local/bin:/usr/bin:/bin", "STUB_STATE": str(self.state),
               "FAKE_SERVER": str(self.root / "fake_server.py"), "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8"}
        env.update({k: str(v) for k, v in more.items()})
        return env


class NvidiaStub(Stage):
    def test_nvidia_stub_now_keeps_three_fraction_digits_with_uutils_date(self):
        fake_date = self.bin / "date"
        fake_date.write_text("""#!/usr/bin/env bash
case $1 in
    +*%3N*) printf '2026/12/21 00:00:40.7\\n' ;;
    +*%N*) printf '2026/12/21 00:00:40.007\\n' ;;
    *) exit 2 ;;
esac
""", encoding="utf-8")
        fake_date.chmod(0o755)
        process = subprocess.Popen([self.bin / "nvidia-smi", "-i", PEER,
                                    "--query-gpu=timestamp,memory.used", "--format=csv,noheader,nounits",
                                    "-lms", "100"], env=self.env(), stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        try:
            line = process.stdout.readline()
        finally:
            process.terminate()
            process.communicate(timeout=5)
        self.assertRegex(line, r"^2026/12/21 00:00:40\.007, \d+$")


class ServerScript(Stage):
    def server(self, **more):
        """(exit code, what server.sh printed, the flags of the server, the commands of docker)."""
        samples = ["fast.ready", f"card.{MAIN}", f"card.{PEER}", "memory.ready"]
        planted = "STUB_100MS_GAP" in more or "STUB_100MS_SLEEP" in more
        for name in ("docker.log", "server.argv", *samples):
            (self.state / name).unlink(missing_ok=True)
        env = self.env(**dict(dict(RLLM_NO_BUILD=1, RLLM_SPEED_RUNS=" ", RLLM_PORT=free_port(), PEER_UUID=PEER,
                                   RLLM_CKPT=self.root / "ckpt", RLLM_MANIFEST_DIR=self.root / "manifest",
                                   STUB_WAIT=" ".join(samples), STUB_FAST_LINES=6 if planted else 2,
                                   # Density is judged before docker stop, so wait for line six here.
                                   STUB_SERVER_WAIT="fast.ready" if planted else ""), **more))
        done = subprocess.run(["bash", str(TARGET / "server.sh"), MAIN, "speed"], env=env, capture_output=True,
                              text=True, timeout=180)
        text = done.stdout + done.stderr
        argv_file = self.state / "server.argv"
        argv = json.loads(argv_file.read_text()) if argv_file.exists() else []
        docker = (self.state / "docker.log").read_text() if (self.state / "docker.log").exists() else ""
        self.assertNotIn("timeout waiting for", docker)
        self.assertNotIn("KNOWN GAP", text)
        return done.returncode, text, argv, docker

    def started(self, docker):
        return next(line for line in docker.splitlines() if "/target/release/rllm-server" in line)

    def test_server_binary_is_under_release(self):
        for bad in ("/tmp/rllm-server", "/target/release/../debug/rllm-server", "/target/release/"):
            code, text, _, docker = self.server(RLLM_SERVER_BIN=bad)
            self.assertEqual(code, 2, text)
            self.assertNotIn("docker run", docker)
        code, text, _, docker = self.server(RLLM_SERVER_BIN="/target/release/rllm-server.testing")
        self.assertEqual(code, 0, text)
        self.assertIn("/target/release/rllm-server.testing /ckpt", self.started(docker))

    def test_two_cards_by_default_the_server_chooses_and_reports_live(self):
        code, text, argv, docker = self.server()
        self.assertEqual(code, 0, text)
        self.assertIn("SERVER OK speed", text)
        self.assertIn("FRONT STATE once ready: live, expected live", text)
        self.assertIn("FRONT STATE at the end: live, expected live", text)
        self.assertEqual(argv[argv.index("--gpu") + 1], MAIN)
        self.assertFalse({"--front-gpu", "--single-gpu"} & set(argv), argv)
        # Built here, without the file of the self-check; a caller that has one says so, and only that is sent.
        self.assertEqual(argv.count("--no-self-check"), 1)
        self.assertIn("--gpus all", self.started(docker))
        self.assertIn("FRONT METRICS", text)
        for name in ("card-main", "card-peer", "peer-100ms"):
            self.assertRegex(text, rf"SAMPLES {name}: [1-9]")
        self.assertIn("PEAK main_MiB=40000 peer_MiB=9300", text)
        self.assertIn("BUDGET peer_MiB=9500 peak_MiB=9300", text)

    def test_the_file_of_the_self_check_reaches_the_server(self):
        code, text, argv, _ = self.server(RLLM_SERVER_FLAGS="--self-check /target/a.json")
        self.assertEqual(code, 0, text)
        self.assertEqual(argv[argv.index("--self-check") + 1], "/target/a.json")
        self.assertNotIn("--no-self-check", argv)

    def test_waiting_for_two_cards_and_getting_one_is_missed(self):
        for state in ("busy", "absent"):
            code, text, _, _ = self.server(FAKE_STATE=state)
            self.assertNotEqual(code, 0, text)
            self.assertIn(f"MISSED the server reports rllm:front_state {state} once ready, expected live", text)
            self.assertNotIn("SERVER OK", text)

    def test_a_second_card_other_than_the_peer_card_is_missed(self):
        code, text, _, _ = self.server(FAKE_CHOSEN="GPU-33333333-other")
        self.assertNotEqual(code, 0)
        self.assertIn(f"MISSED the server chose GPU-33333333-other as its second card, not {PEER}", text)

    def test_the_state_waited_for_is_the_one_asked(self):
        code, text, _, _ = self.server(RLLM_EXPECT_STATE="busy")
        self.assertNotEqual(code, 0)
        self.assertIn("MISSED the server reports rllm:front_state live once ready, expected busy", text)
        code, text, _, _ = self.server(RLLM_EXPECT_STATE="busy", FAKE_STATE="busy")
        self.assertEqual(code, 0, text)
        # No band, no budget to hold: the ceiling only. No front-metrics either.
        code, text, _, _ = self.server(RLLM_EXPECT_STATE="busy", FAKE_STATE="busy", RLLM_BUDGET_CHECK=1)
        self.assertEqual(code, 0, text)
        self.assertIn("BUDGET none: the server reports busy", text)
        self.assertNotIn("FRONT METRICS", text)
        # The state at the end counts as well.
        code, text, _, _ = self.server(FAKE_END_STATE="dead")
        self.assertIn("MISSED the server reports rllm:front_state dead at the end, expected live", text)

    def test_the_holder_is_taken_off_the_peak_once_and_ends_before_the_last_check(self):
        code, text, _, docker = self.server(RLLM_PEER_HOLD_MIB=2000, RLLM_BUDGET_CHECK=1, FAKE_BUDGET=9200)
        self.assertEqual(code, 0, text)
        self.assertIn("HOLD peer_MiB=2300", text)
        self.assertIn("PEAK main_MiB=40000 peer_MiB=11300", text)
        self.assertIn("BUDGET peer_MiB=9200 peak_MiB=9000 (the peak of the card 11300 less HOLD 2300)", text)
        hold = next(line for line in docker.splitlines() if "peer-hold" in line and " run " in f" {line} ")
        self.assertIn(f"--gpus device={PEER}", hold)
        self.assertLess(docker.index("peer-hold 2000"), docker.index("/target/release/rllm-server"))
        self.assertFalse((self.state / "peer.hold").exists(), "the holder is still there")
        # Not taken off: the budget of the whole card would pass, and it does not.
        code, text, _, _ = self.server(RLLM_PEER_HOLD_MIB=2000, RLLM_BUDGET_CHECK=1, FAKE_BUDGET=11400)
        self.assertNotEqual(code, 0)
        self.assertIn("MISSED budget of the peer card 11400 MiB, the peak was 9000", text)
        # Its line is in hold.txt; the ceiling of 13,141 holds the whole card.
        code, text, _, _ = self.server(RLLM_PEER_HOLD_MIB=4000, FAKE_PEER_MIB=9000, FAKE_BUDGET=9200, RLLM_BUDGET_CHECK=1)
        self.assertIn("MISSED VRAM of the peer card: 13300 MiB, the limit is 13141", text)
        self.assertNotIn("MISSED budget", text)

    def test_the_prompts_of_the_front_are_held_to_the_requests_the_server_opened(self):
        """server.sh api: no list of the requests sent, the server's own count of them."""
        code, text, _, _ = self.server()
        self.assertEqual(code, 0, text)
        self.assertIn("requests that opened in the server (stage queue)=0, that ended (finished, failed, cancelled)=0",
                      text)
        code, text, _, _ = self.server(FAKE_OPENED=2)
        self.assertNotEqual(code, 0, text)
        self.assertIn("MISSED: 0 prompts through the pipe and 0 past it, 2 requests opened in the server", text)

    def test_the_encoder_of_images_is_added_to_the_limit_and_the_budget(self):
        """The line of the server, beside 11,958 MiB of band and a measured peak of 13,528. The card of the
        stand-in has 300 MiB of others."""
        served = dict(FAKE_IMAGES="on", FAKE_BUDGET=11958, FAKE_PEER_MIB=13228)
        code, text, _, _ = self.server(**served)
        self.assertEqual(code, 0, text)
        self.assertIn("IMAGES on where=second mib=1674", text)
        self.assertIn("BUDGET peer_MiB=13632 peak_MiB=13528, 1674 of it for the image encoder", text)
        # Over the budget with the encoder counted, and too far below it.
        code, text, _, _ = self.server(**dict(served, FAKE_PEER_MIB=13333))
        self.assertNotEqual(code, 0, text)
        self.assertIn("MISSED budget of the peer card 13632 MiB, the peak was 13633", text)
        code, text, _, _ = self.server(**dict(served, FAKE_PEER_MIB=12731))
        self.assertIn("MISSED budget of the peer card 13632 MiB, the peak was 13031", text)
        # The limit of the card: 13,141 and 1,674.
        code, text, _, _ = self.server(**dict(served, FAKE_PEER_MIB=14516, FAKE_BUDGET=13200))
        self.assertIn("MISSED VRAM of the peer card: 14816 MiB, the limit is 14815", text)

    def test_a_server_that_reads_images_and_does_not_say_what_they_take_is_missed(self):
        code, text, _, _ = self.server(FAKE_IMAGES="silent", FAKE_BUDGET=11958, FAKE_PEER_MIB=13228)
        self.assertNotEqual(code, 0, text)
        self.assertIn("MISSED the server reads images and does not say what its encoder takes (where=none mib=0)", text)
        self.assertIn("MISSED VRAM of the peer card: 13528 MiB, the limit is 13141", text)
        self.assertIn("MISSED budget of the peer card 11958 MiB, the peak was 13528", text)

    def test_the_budget_is_judged_against_the_peak_unless_turned_off_by_name(self):
        """With the state live, server.sh judges the budget without being asked."""
        code, text, _, _ = self.server(FAKE_BUDGET=9200)
        self.assertNotEqual(code, 0, text)
        self.assertIn("MISSED budget of the peer card 9200 MiB, the peak was 9300", text)
        code, text, _, _ = self.server(FAKE_BUDGET=10000)
        self.assertIn("MISSED budget of the peer card 10000 MiB, the peak was 9300", text)
        # Off only by an explicit 0, which says so.
        code, text, _, _ = self.server(FAKE_BUDGET=9200, RLLM_BUDGET_CHECK=0)
        self.assertEqual(code, 0, text)
        self.assertIn("BUDGET NOT judged: RLLM_BUDGET_CHECK=0", text)
        for value in ("yes", "2", "off"):
            code, text, _, _ = self.server(RLLM_BUDGET_CHECK=value)
            self.assertEqual(code, 2, (value, text))
            self.assertIn("RLLM_BUDGET_CHECK is 1 (the default) or 0", text)

    def test_the_series_of_100_ms_has_to_be_about_as_dense_as_asked(self):
        """At least 8 lines a second over its span and no gap above 1 s, in a dry run too."""
        code, text, _, _ = self.server()
        self.assertEqual(code, 0, text)
        self.assertRegex(text, r"SAMPLES peer-100ms.txt: \d+ lines over [\d.]+ s, [\d.]+ a second \(at least 8\), "
                               r"the longest gap [\d.]+ s \(at most 1")
        for stub, said in ((dict(STUB_100MS_SLEEP=.3), r"a second \(at least 8\)"),
                           (dict(STUB_100MS_GAP=1.6), r"the longest gap 1\.\d\d s")):
            for dry in ({}, dict(RLLM_SIZE="dry")):
                code, text, _, _ = self.server(**stub, **dry)
                self.assertTrue((self.state / "fast.ready").exists(), (stub, dry, text))
                self.assertNotEqual(code, 0, (stub, dry, text))
                self.assertRegex(text, r"MISSED the samples of 100 ms of the peer card are too few: peer-100ms.txt: "
                                 r".*" + said)

    def test_no_gpu_flag_leaves_out_gpu_and_the_container_still_sees_every_card(self):
        code, text, argv, docker = self.server(RLLM_NO_GPU_FLAG=1)
        self.assertEqual(code, 0, text)
        self.assertNotIn("--gpu", argv)
        self.assertIn("--gpus all", self.started(docker))

    def test_one_card_is_single_gpu_and_leaves_the_peer_card_alone(self):
        code, text, argv, docker = self.server(RLLM_EXPECT="one")
        self.assertEqual(code, 0, text)
        self.assertIn("--single-gpu", argv)
        self.assertEqual(argv[argv.index("--gpu") + 1], MAIN)
        self.assertIn("--gpus all", self.started(docker))
        self.assertIn("FRONT STATE once ready: off, expected off", text)
        code, text, _, _ = self.server(RLLM_EXPECT="one", FAKE_TOUCH_PEER=1)
        self.assertNotEqual(code, 0)
        self.assertIn("MISSED the peer card went from 300 to 700 MiB, and the server reports off", text)
        self.assertIn(f"MISSED server.log names the peer card {PEER}, and the server reports off", text)
        # The container sees the main card only: absent.
        code, text, _, docker = self.server(RLLM_VISIBLE="main", RLLM_EXPECT_STATE="absent", FAKE_STATE="absent")
        self.assertEqual(code, 0, text)
        self.assertIn(f"--gpus device={MAIN}", self.started(docker))

    def test_an_idle_peer_card_at_0_mib_is_no_miss_on_one_card(self):
        code, text, _, _ = self.server(RLLM_EXPECT="one", STUB_PEER_BASE=0)
        self.assertEqual(code, 0, text)
        self.assertIn("PEAK main_MiB=40000 peer_MiB=0", text)

    def judges(self):
        """The arguments of every judge that server.sh ran, by its name."""
        found = {}
        for line in (self.state / "python.log").read_text().splitlines():
            words = line.split()
            for i, word in enumerate(words):
                if word.endswith((("/ref/speed.py", "/ref/batch_speed.py"))) and i + 1 < len(words):
                    if words[i + 1] in ("report", "hit-report"):
                        found[f"{Path(word).stem} {words[i + 1]}"] = words[i + 2:]
        return found

    def test_how_the_speed_is_judged_follows_the_state_that_the_server_reports(self):
        before, one, two = self.root / "before.log", self.root / "vllm-1.log", self.root / "vllm-2.log"
        runs = dict(RLLM_SPEED_RUNS="r6 batch", RLLM_R6_BEFORE=before, RLLM_R6_VLLM=f"{one} {two}",
                    RLLM_BATCH_VLLM=self.root / "batch-vllm.log")
        # Two cards: the hard marks, against both logs of vLLM; the sessions against vLLM.
        self.server(**runs)
        judged = self.judges()
        r6 = judged["speed report"]
        self.assertIn("--marks", r6)
        self.assertEqual([r6[i + 1] for i, w in enumerate(r6) if w == "--vllm"], [str(one), str(two)])
        self.assertIn(str(before), r6)
        self.assertNotIn("--one-card-before", r6)
        self.assertIn(str(self.root / "batch-vllm.log"), judged["batch_speed report"])
        # One card, whatever was asked of the peer card: the floors, no vLLM, no marks.
        for state in (dict(RLLM_EXPECT_STATE="busy", FAKE_STATE="busy"), dict(RLLM_EXPECT="one")):
            (self.state / "python.log").unlink()
            _, text, _, _ = self.server(**runs, **state)
            judged = self.judges()
            r6 = judged["speed report"]
            self.assertNotIn("--marks", r6, state)
            self.assertNotIn("--vllm", r6, state)
            self.assertEqual(r6[r6.index("--one-card-before") + 1], str(before))
            self.assertNotIn(str(self.root / "batch-vllm.log"), judged["batch_speed report"])
            self.assertIn("ONE CARD: the sessions are not held to vLLM on one card", text)
        # Two cards that report one: still the floors only, and MISSED for the state.
        (self.state / "python.log").unlink()
        _, text, _, _ = self.server(**runs, FAKE_STATE="busy")
        self.assertNotIn("--marks", self.judges()["speed report"])
        self.assertIn("MISSED the server reports rllm:front_state busy once ready, expected live", text)
        # A dry run: never the marks; both logs of vLLM still read.
        (self.state / "python.log").unlink()
        self.server(**runs, RLLM_SIZE="dry")
        r6 = self.judges()["speed report"]
        self.assertNotIn("--marks", r6)
        self.assertEqual(r6.count("--vllm"), 2)
        # hit: one card unless the server reports live.
        for state, one_card in ((dict(), False), (dict(RLLM_EXPECT="one"), True)):
            (self.state / "python.log").unlink()
            self.server(RLLM_SPEED_RUNS="hit", RLLM_PREFIX="on", **state)
            self.assertEqual("--one-card" in self.judges()["speed hit-report"], one_card, state)

    def test_4_bits_are_held_to_a_log_of_fp8_by_name_only(self):
        base, again = self.root / "fp8.log", self.root / "fp8-again.log"
        for file in (base, again):
            file.write_text("R6 {}\n")
        code, text, argv, _ = self.server(RLLM_SPEED_RUNS="r6", RLLM_KV_FORMAT="fp4", RLLM_R6_KV_BASE=f"{base} {again}",
                                          RLLM_SERVER_FLAGS="--sessions 2")
        r6 = self.judges()["speed report"]
        self.assertEqual([r6[i + 1] for i, w in enumerate(r6) if w == "--against-fp8"], [str(base), str(again)])
        self.assertEqual(r6[r6.index("--kv") + 1], "fp4")
        self.assertFalse({"--marks", "--vllm", "--one-card-before"} & set(r6), r6)
        # The stand-in made no cases, so there is no R6 to judge: that has to miss, as a run that is too slow.
        self.assertNotEqual(code, 0)
        self.assertRegex(text, r"(?m)^MISSED r6-report$")
        self.assertNotIn("R6 is not judged without RLLM_R6_VLLM", text)
        # The rows get the card and every flag but the format, which is what two runs have to share.
        http = next(x for x in (self.state / "python.log").read_text().splitlines() if "speed.py http" in x)
        self.assertRegex(http, rf"--setup card={MAIN} state=live visible=all hold=0 binary=/target/release/rllm-server flags= --sessions 2 .*--gpu {MAIN}")
        self.assertNotIn("fp4", http)
        self.assertEqual(argv[argv.index("--kv-format") + 1], "fp4")
        # FP8 keeps its own marks: by default and by name.
        for wrong in (dict(), dict(RLLM_KV_FORMAT="fp8"), dict(RLLM_KV_FORMAT="bf16"), dict(RLLM_KV_FORMAT="fp4", RLLM_R6_VLLM=base),
                      dict(RLLM_KV_FORMAT="fp4", RLLM_R6_BEFORE=base), dict(RLLM_KV_FORMAT="fp4", RLLM_SPEED_RUNS="batch"),
                      dict(RLLM_KV_FORMAT="fp4", RLLM_R6_KV_BASE=self.root / "none.log")):
            code, text, _, docker = self.server(**{**dict(RLLM_SPEED_RUNS="r6", RLLM_R6_KV_BASE=base), **wrong})
            self.assertEqual(code, 2, (wrong, text))
            self.assertNotIn("rllm-server", docker)

    def test_a_dry_run_passes_its_size_on_and_says_it_is_no_evidence(self):
        code, text, _, docker = self.server(RLLM_SIZE="dry", RLLM_BUDGET_CHECK=1, FAKE_BUDGET=20000)
        self.assertEqual(code, 0, text)
        prepare = [line for line in docker.splitlines() if "rllm-ref:" in line]
        self.assertEqual(len(prepare), 2)
        self.assertTrue(all("-e RLLM_SIZE" in line for line in prepare), prepare)
        self.assertIn("DRY budget of the peer card 20000 MiB, the peak was 9300", text)
        self.assertEqual(text.strip().splitlines()[-1], "DRY RUN: not evidence")
        results = self.root / "dry"
        code, text, _, _ = self.server(RLLM_SIZE="dry", RLLM_RESULTS=results)
        self.assertEqual(code, 0, text)
        self.assertEqual(len(list(results.glob("server-speed.*"))), 1)
        self.assertTrue((self.home / "rllm" / "regress.lock").exists())

    def test_what_is_asked_wrong_ends_before_anything_runs(self):
        for wrong in (dict(RLLM_R6_JUDGE="known"), dict(RLLM_EXPECT="three"), dict(RLLM_EXPECT_STATE="asleep"),
                      dict(RLLM_EXPECT="one", RLLM_EXPECT_STATE="live"), dict(RLLM_VISIBLE="peer"),
                      dict(RLLM_PEER_HOLD_MIB="lots"), dict(RLLM_SIZE="small"), dict(PEER_UUID=""),
                      dict(RLLM_PEER_CARD=PEER, RLLM_FRONT_PEER="GPU-33333333-other"), dict(RLLM_PEER_CARD=MAIN),
                      dict(RLLM_EXPECT="one", RLLM_FRONT_PEER=PEER), dict(RLLM_SPEED_RUNS="pairs", RLLM_EXPECT="one"),
                      dict(RLLM_NO_GPU_FLAG="yes")):
            code, text, _, docker = self.server(**wrong)
            self.assertEqual(code, 2, (wrong, text))
            self.assertNotIn("rllm-server", docker)


    def test_term_to_the_whole_group_ends_it_at_once(self):
        """As the end of a session sends it: the samplers die in the same moment as the script hears of it. A
        bare wait in its finish then span for ever, in about half of the runs, so once is not enough."""
        results, asked = self.root / "results", self.state / "python.log"
        for turn in range(10):
            asked.unlink(missing_ok=True)
            # The judge stays, or on a slow machine it, the last step, could be over before the signal is sent.
            env = self.env(RLLM_NO_BUILD=1, RLLM_SPEED_RUNS=" ", RLLM_PORT=free_port(), PEER_UUID=PEER,
                           RLLM_CKPT=self.root / "ckpt", RLLM_MANIFEST_DIR=self.root / "manifest", RLLM_RESULTS=results,
                           STUB_PYTHON_HOLD="front_metrics.py check")
            said = self.root / f"said-{turn}.txt"
            with self.subTest(turn=turn), said.open("w") as out:
                script = subprocess.Popen(["bash", str(TARGET / "server.sh"), MAIN, "speed"], env=env, stdout=out,
                                          stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    # The first judge runs in `attend`, beside the samplers.
                    until = time.monotonic() + 60
                    while not (asked.exists() and "front_metrics.py check" in asked.read_text()):
                        self.assertIsNone(script.poll(), said.read_text())
                        self.assertLess(time.monotonic(), until, said.read_text())
                        time.sleep(0.005)
                    os.killpg(script.pid, signal.SIGTERM)
                    try:
                        code = script.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        self.fail("still there 15 s after TERM:\n" + said.read_text())
                    self.assertEqual(code, 143, said.read_text())
                    self.assertRegex(said.read_text(), r"MISSED the run ended early, in .* \(exit code 143\)")
                    until = time.monotonic() + 5
                    while left := subprocess.run(["pgrep", "-af", str(self.root)], capture_output=True, text=True).stdout:
                        self.assertLess(time.monotonic(), until, left)
                        time.sleep(0.05)
                finally:
                    # The script that spins ignores TERM.
                    if script.poll() is None:
                        os.killpg(script.pid, signal.SIGKILL)
                        script.wait()


class SoakScript(Stage):
    def soak(self, **more):
        env = self.env(RLLM_SOAK_R=0, RLLM_SOAK_HOST_RULE="b", PEER_UUID=PEER, **more)
        return subprocess.run(["bash", str(TARGET / "soak.sh"), MAIN], capture_output=True, text=True,
                              timeout=60, env=env)

    def test_the_soak_runs_only_with_a_session_file(self):
        for more in ({}, dict(RLLM_SESSION_FILE=self.root / "no-such-session.txt")):
            done = self.soak(**more)
            self.assertEqual(done.returncode, 2, (more, done.stdout, done.stderr))
            self.assertIn("soak.sh needs a session file: RLLM_SESSION_FILE", done.stderr)
            # Nothing started: no result directory, no container, no lock.
            self.assertEqual(list((self.home / "rllm").glob("soak.*")), [], more)
            self.assertFalse((self.state / "docker.log").exists(), more)
        # With the file it goes past that check, and stops only where the stand-ins end it.
        file = self.home / "rllm" / "sessions" / "rllm-x.txt"
        file.parent.mkdir(parents=True)
        file.write_text("SESSION_START 2026-12-20T00:00:00Z\n")
        done = self.soak(RLLM_SESSION_FILE=file, RLLM_SOAK_CASES=self.root / "no-cases")
        self.assertNotIn("needs a session file", done.stderr)
        self.assertIn("no soak.json", done.stderr)

    def cases(self):
        """soak.json and its friends, from synthetic IDs (soak.py prompts --synthetic)."""
        sys.path.insert(0, str(TARGET / "ref"))
        import contextlib
        import io
        import soak
        import speed
        src, out = self.root / "ids", self.root / "cases"
        src.mkdir(exist_ok=True)
        cases = [dict(name=n, prompt=[7 + i % 50 for i in range(40)], max_tokens=1500) for n in speed.SHORT]
        cases += [dict(name=n, prompt=[(i * 7919) % 150_000 for i in range(tokens)], max_tokens=1024)
                  for n, (_, tokens) in speed.LONG.items()]
        (src / "speed.json").write_text(json.dumps(cases))
        (src / "batch_speed.json").write_text(json.dumps([dict(prompts=[[(i * 31 + s) % 150_000 for i in range(5000)]
                                                                         for s in range(4)])]))
        with contextlib.redirect_stdout(io.StringIO()):
            soak.prompts(out, synthetic=src)
        return out

    def whole(self, **more):
        """A few seconds of soak.sh against the stand-in server, through the report.
        (what it printed, its result directory)"""
        file = self.home / "rllm" / "sessions" / "rllm-x.txt"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("SESSION_START 2026-12-20T00:00:00Z\n")
        meminfo = self.root / "meminfo"
        meminfo.write_text("MemTotal: 131072000 kB\nMemAvailable: 100000000 kB\n")
        done = self.soak(RLLM_SESSION_FILE=file, RLLM_SOAK_CASES=self.cases(), RLLM_NO_BUILD=1, RLLM_PORT=free_port(),
                         RLLM_CKPT=self.root / "ckpt", RLLM_MANIFEST_DIR=self.root / "manifest", RLLM_SOAK_SECONDS=4,
                         RLLM_SOAK_MEMINFO=meminfo, **more)
        dirs = sorted((self.home / "rllm").glob("soak.*"))
        self.assertEqual(len(dirs), 1, done.stdout + done.stderr)
        return done.stdout + done.stderr, dirs[0]

    def test_the_wait_of_the_server_and_the_size_of_the_step_reach_the_tools(self):
        # The report holds rule 8 to the --front-timeout-ms of the server, or to its default.
        text, _ = self.whole(RLLM_SERVER_FLAGS="--prefix-cache-mib 4096 --front-timeout-ms 250")
        self.assertRegex(text, r"--- soak.py report .*--front-timeout-ms 250\b")
        self.assertIn("--front-timeout-ms 250", (self.state / "docker.log").read_text())
        shutil.rmtree(self.home / "rllm")
        text, _ = self.whole()
        self.assertRegex(text, r"--- soak.py report .*--front-timeout-ms 1000\b")
        file = self.home / "s.txt"
        file.write_text("SESSION_START\n")
        done = self.soak(RLLM_SESSION_FILE=file, RLLM_SERVER_FLAGS="--front-timeout-ms")
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("--front-timeout-ms '' of RLLM_SERVER_FLAGS", done.stderr)
        # The cases made in the reference image are those of RLLM_SIZE.
        self.soak(RLLM_SESSION_FILE=file, RLLM_SIZE="dry", RLLM_NO_BUILD=1, RLLM_PORT=free_port())
        prompts = [line for line in (self.state / "docker.log").read_text().splitlines() if "soak.py prompts" in line]
        self.assertEqual(len(prompts), 1, prompts)
        self.assertIn(" -e RLLM_SIZE ", prompts[0])

    def test_the_report_judges_the_format_that_the_server_runs(self):
        text, _ = self.whole(RLLM_SERVER_FLAGS="--kv-format fp4")
        self.assertRegex(text, r"(?m)^--- soak.py report --kv fp4 ")
        shutil.rmtree(self.home / "rllm")
        text, _ = self.whole()
        self.assertRegex(text, r"(?m)^--- soak.py report --kv fp8 ")
        # A server in another format than its flags say is not soaked at all.
        shutil.rmtree(self.home / "rllm")
        text, out = self.whole(RLLM_SERVER_FLAGS="--kv-format fp4", FAKE_KV="fp8")
        self.assertIn("WRONG KV FORMAT: the server says 'fp8', asked for fp4", text)
        self.assertNotIn("--- soak.py report", text)
        self.assertFalse((out / "report.log").exists())
        file = self.home / "s.txt"
        file.write_text("SESSION_START\n")
        done = self.soak(RLLM_SESSION_FILE=file, RLLM_SERVER_FLAGS="--kv-format")
        self.assertEqual(done.returncode, 2, done.stderr)

    def test_used_always_reads_a_number_while_the_server_rewrites_its_file(self):
        peer = self.state / "peer.server"
        write_state(peer, "9000")
        # Run used in a loop without the delay between samples.
        reader = NVIDIA_SMI.split("case $args in", 1)[0] + r'''
n=0
while [[ ! -e "$S/done" ]]; do
    used "$peer" || exit 1
    n=$((n + 1))
    if [[ $n == 11 ]]; then touch "$S/read.eleven"; fi
done
'''
        samples = self.state / "samples"
        command = ["timeout", "10", "bash", "-c", reader]
        with samples.open("w") as out, subprocess.Popen(command, env=self.env(), stdout=out,
                                                       stderr=subprocess.STDOUT) as process:
            try:
                end = time.monotonic() + 2
                while process.poll() is None and (time.monotonic() < end or not (self.state / "read.eleven").exists()):
                    write_state(peer, "9000")
            finally:
                (self.state / "done").touch()
        lines = samples.read_text().splitlines()
        self.assertEqual(process.returncode, 0, lines[-3:])
        self.assertGreater(len(lines), 10)
        self.assertFalse([(i, line) for i, line in enumerate(lines) if line != "9300"])

    def test_the_samples_carry_the_time_that_nvidia_smi_took_not_when_its_lines_came(self):
        # nvidia-smi gives the lines of two seconds at once: their times stay one second apart.
        text, out = self.whole(STUB_BUNCH=2, STUB_FAST_LINES=11, STUB_WAIT="bunch.ready fast.ready")
        self.assertNotIn("timeout waiting for", (self.state / "docker.log").read_text())
        stamp = r"\d{4}/\d\d/\d\d \d\d:\d\d:\d\d\.\d{3}"
        gpu = (out / "gpu.csv").read_text().splitlines()
        self.assertGreaterEqual(len(gpu), 4, text)
        for line in gpu:
            self.assertRegex(line, rf"^{stamp}, GPU-[0-9]+-(main|peer), \d+, 50, ")
        main = [line.split(",")[0] for line in gpu if "-main," in line]
        seconds = [time.mktime(time.strptime(t[:19], "%Y/%m/%d %H:%M:%S")) + float(t[19:]) for t in main]
        self.assertTrue(all(.8 < b - a < 1.5 for a, b in zip(seconds, seconds[1:])), main)
        peer = (out / "peer.txt").read_text().splitlines()
        self.assertGreater(len(peer), 10, text)
        bad = [(i, line) for i, line in enumerate(peer[:-1]) if not re.fullmatch(rf"{stamp}, \d+", line)]
        self.assertFalse(bad, "peer.txt (index, line)")
        self.assertRegex((out / "cards.txt").read_text(), rf"(?m)^utc_offset=[+-]\d{{4}}$")
        # The report reads them.
        report = (out / "report.log").read_text()
        self.assertRegex(report, r"SOAK 9 main card: [2-9]\d* temperatures")
        self.assertRegex(report, r"SOAK 5 peer card peak \d+ MiB \([1-9]\d+ samples of 100 ms\)")


class ServerChecks(unittest.TestCase):
    """Check the shell commands on Windows too. Run the Python in them against small logs."""
    def setUp(self):
        self.server = (TARGET / "server.sh").read_text(encoding="utf-8")

    def test_every_read_of_the_cards_has_a_time_limit(self):
        for line in self.server.splitlines():
            if "nvidia-smi -" in line and not line.strip().startswith("#"):
                if " -l " in line or " -lms " in line:
                    self.assertNotIn("timeout", line)
                else:
                    self.assertIn("timeout -k 5 30 nvidia-smi", line)

    def test_no_step_leaves_the_session_of_its_caller(self):
        for script in (self.server, (TARGET / "soak.sh").read_text(encoding="utf-8")):
            self.assertNotRegex(script, r"(?m)^\s*setsid ")

    def test_no_bare_wait_while_signals_are_ignored(self):
        for script in (self.server, (TARGET / "soak.sh").read_text(encoding="utf-8")):
            finish = re.search(r"(?ms)^finish\(\) \{.*?^\}", script)[0]
            self.assertIn('wait "${jobs[@]}"', finish)
            # Without its comments: a wait with no pid, at the start of a command.
            code = re.sub(r"(?m)(^|\s)#.*$", "", finish)
            self.assertNotRegex(code, r"(?m)(^|[;&|{(]|\bthen|\bdo|\belse)\s*wait\s*(2>|\|\||&&|[;&)}]|$)")

    def test_a_name_of_the_model_in_the_environment_is_not_for_a_server_of_these_scripts(self):
        for name in ("server.sh", "soak.sh", "long-soak.sh"):
            script = (TARGET / name).read_text(encoding="utf-8")
            self.assertRegex(script, r"(?m)^unset .*\bRLLM_MODEL\b", name)

    def test_peak_uses_memory_with_a_timestamp(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "peer-100ms.txt"
            path.write_text("2026/12/20 05:51:04.123, 300\n2026/12/20 05:51:04.223, 9000\n"
                            "no time, 20000\n2026/02/31 05:51:04, 21000\n2026/12/20 05:51:04.323, N/A\n"
                            "2026/12/20 05:51:04.423, nan\n2026/12/20 05:51:04.523\n")
            done = self.embedded(self.server, "from soak import number, smi_time", TARGET / "ref", path)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(done.stdout.strip(), "2 300 9000")

    def test_the_fast_sampler_passes_its_start(self):
        self.assertTrue(re.search(r'peer_start=\$\(date \+%s\.%N\)\s+nvidia-smi .* -lms 100 ', self.server))
        self.assertTrue(re.search(r'samples ".*?/peer-100ms.txt" .*--start "\$peer_start"', self.server))

    def test_idle_requires_samples_in_both_directions(self):
        self.assertTrue("from two idle samples" in self.server)
        self.assertTrue(" - tolerance" in self.server and " + tolerance" in self.server)
        self.assertTrue("PEAK NOT MEASURED" in self.server)
        if ON_LINUX:
            stage = ServerScript()
            stage.setUp()
            self.addCleanup(stage.tearDown)
            code, text, _, _ = stage.server(RLLM_EXPECT="one", STUB_NO_IDLE=1)
            self.assertNotEqual(code, 0, text)
            self.assertIn("NOT MEASURED idle peer card", text)
            code, text, _, _ = stage.server(RLLM_EXPECT="one", FAKE_TOUCH_PEER=1, FAKE_TOUCH_MIB=1)
            self.assertNotEqual(code, 0, text)
            self.assertIn("MISSED the peer card went from 300 to 301 MiB", text)

    def embedded(self, script, marker, *args):
        code = next((s for s in re.findall(r"-c '([^']+)'", script) if marker in s), None)
        self.assertIsNotNone(code, marker)
        env = {k: v for k, v in os.environ.items() if not k.startswith("RLLM_")}
        return subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code, *args], env=env,
                              capture_output=True, encoding="utf-8", timeout=15)

    def test_client_count_includes_warmups_and_completed_turns(self):
        self.assertTrue('--requests "$count"' in self.server)
        self.assertTrue('if [[ $mode == speed && -n ${clients_ok:-}' in self.server)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "sent.jsonl").write_text('{"tool":"r6","prompt":10}\n' * 3)
            (root / "turns-replayed.json").write_text("[{}, {}]")
            (root / "turns.log").write_text("2 turns OK\n")
            for items, n in [(("r6",), 3), (("turns",), 2), (("turns", "r6"), 5)]:
                done = self.embedded(self.server, "sent.jsonl", root, *items)
                self.assertEqual(done.stdout.strip(), str(n), done.stderr)
            self.assertNotEqual(self.embedded(self.server, "sent.jsonl", root, "r6", "batch").returncode, 0)
            (root / "turns.log").write_text("FAILED\n")
            done = self.embedded(self.server, "sent.jsonl", root, "turns", "r6")
            self.assertNotEqual(done.returncode, 0)
            self.assertEqual(done.stdout, "")

if __name__ == "__main__":
    unittest.main(verbosity=2)
