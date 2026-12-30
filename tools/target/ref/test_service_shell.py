"""rllm-service.sh, runtime/entrypoint.sh and service_drill.py with stand-ins for docker, nvidia-smi
and the server. Needs Linux (or WSL), no docker and no card:

    python3 -B tools/target/ref/test_service_shell.py

The stand-in for docker runs the real entrypoint.sh as a process and starts it again as `restart: unless-stopped` does.
What only docker itself can show (the image, the compose file, a real restart) is in test_service_docker.py.
"""
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent
MAIN, PEER = "GPU-11111111-main", "GPU-22222222-peer"
# What the service gives the server unless RLLM_MTP=off.
MTP_FLAGS = ["--mtp", "--kv-pages", "4110", "--min-capacity", "786432", "--workspace-mib", "512"]
ON_LINUX = sys.platform.startswith("linux") and all(shutil.which(n) for n in ("bash", "flock", "sha256sum"))

DOCKER = r'''#!/usr/bin/env python3
"""docker for rllm-service.sh. A container is a directory in $STUB_STATE/c with its files and a supervisor."""
import json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path
S = Path(os.environ["STUB_STATE"])
C = S / "c"
C.mkdir(exist_ok=True)
args = sys.argv[1:]
with open(S / "docker.log", "a") as log:
    print("docker", *args, file=log)


def read(name, what, default=None):
    try:
        return (C / name / what).read_text().strip()
    except OSError:
        return default


def write(name, what, value):
    tmp = C / name / f".{what}.{os.getpid()}"
    tmp.write_text(str(value))
    tmp.replace(C / name / what)


def need(name):
    if not (C / name).is_dir():
        sys.exit(f"Error: No such container: {name}")


def create(name, argv, env):
    if (C / name).exists():
        sys.exit(f"Conflict. The container name {name} is already in use")
    (C / name / "state").mkdir(parents=True)
    shutil.copytree(S / "opt", C / name / "opt")
    write(name, "argv", json.dumps(argv))
    write(name, "env", json.dumps(env))
    write(name, "restarts", 0)
    write(name, "running", "false")
    write(name, "code", 0)


def start(name):
    gone = os.environ.get("STUB_GONE", "").split(",")
    env = json.loads(read(name, "env"))
    for card in (env.get("RLLM_GPU", ""), env.get("RLLM_PEER_GPU", "")):
        if card and card in gone:
            sys.exit("Error response from daemon: failed to create task for container: failed to create shim task: OCI runtime "
                     f"create failed: runc create failed: unable to start container process: error during container init: error "
                     f"running prestart hook #0: exit status 1, stdout: , stderr: Auto-detected mode as 'legacy'\n"
                     f"nvidia-container-cli: device error: {card}: unknown device: unknown")
    write(name, "started", 1)
    write(name, "running", "true")
    subprocess.Popen([sys.executable, __file__, "supervise", name], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)


def supervise(name):
    os.environ.update(json.loads(read(name, "env")))
    argv = [a.replace("/opt/rllm", str(C / name / "opt")) for a in json.loads(read(name, "argv"))]
    while True:
        with open(C / name / "log", "a") as log:
            p = subprocess.Popen(argv, stdout=log, stderr=log)
        write(name, "pid", p.pid)
        code = p.wait()
        code = 128 - code if code < 0 else code
        write(name, "code", code)
        if read(name, "stopped") or name != "tiny-rllm" or os.environ.get("STUB_NO_RESTART"):
            break
        write(name, "restarts", int(read(name, "restarts")) + 1)
        time.sleep(0.1)
    write(name, "running", "false")


def stop(name, sig=signal.SIGTERM, wait=20):
    write(name, "stopped", 1)
    until = time.time() + wait
    while read(name, "running") == "true":
        if time.time() > until:
            sig = signal.SIGKILL
        if sig == signal.SIGKILL:       # the end of a container ends all that runs in it
            subprocess.run(["pkill", "-KILL", "-P", read(name, "pid", "0")])
        try:
            os.kill(int(read(name, "pid", "0")) or 10 ** 9, sig if not read(name, "told") or sig == signal.SIGKILL else 0)
            write(name, "told", 1)
        except OSError:
            pass
        time.sleep(0.05)


def value(name, form):
    form = form.strip("{}").strip()
    env = json.loads(read(name, "env"))
    return {".State.Running": read(name, "running"), ".RestartCount": read(name, "restarts"), ".State.ExitCode": read(name, "code"),
            ".State.Status": "running" if read(name, "running") == "true" else "exited" if read(name, "started") else "created", ".State.OOMKilled": "false",
            ".Config.StopTimeout": "90"}.get(form, "\n".join(f"{k}={v}" for k, v in env.items()) if "Env" in form else form)


def rest(a, flags):
    """The arguments after the options; `flags` are options without a value."""
    out = {}
    while a and a[0].startswith("-"):
        if a[0] in flags or "=" in a[0]:
            a = a[1:]
        else:
            out.setdefault(a[0], []).append(a[1])
            a = a[2:]
    return out, a


sub = args[0]
if sub == "supervise":
    supervise(args[1])
elif args[:2] == ["image", "inspect"]:
    if args[-1] in os.environ.get("STUB_NO_IMAGE", "").split(","):
        sys.exit(1)
    if "-f" in args:
        print("1048576" if ".Size" in args[3] else "label")
elif sub == "inspect" or args[:2] == ["container", "inspect"]:
    need(args[-1])
    if "-f" in args:
        print(value(args[-1], args[args.index("-f") + 1]))
elif sub == "compose":
    e = os.environ
    # As ${RLLM_LAYER_FLAGS?...} of compose.rllm.yaml: set, but it may be empty.
    if "RLLM_LAYER_FLAGS" not in e:
        sys.exit("required variable RLLM_LAYER_FLAGS is missing a value")
    # And ${RLLM_VISION_FLAGS?...}, before --drain.
    if "RLLM_VISION_FLAGS" not in e:
        sys.exit("required variable RLLM_VISION_FLAGS is missing a value")
    (S / "compose.env").write_text(json.dumps({k: v for k, v in e.items() if k.startswith("RLLM_")}))
    env = {k: e[k] for k in ("RLLM_PORT", "RLLM_GPU", "RLLM_PEER_GPU")}
    with open(S / "docker.log", "a") as log:
        print("compose mounts the key file", e["RLLM_KEY_ENV_FILE"], file=log)
    env.update(RLLM_KEY_FILE=e["RLLM_KEY_ENV_FILE"], RLLM_HOME=str(C / "tiny-rllm" / "opt"),
               RLLM_STATE_DIR=str(C / "tiny-rllm" / "state"), RLLM_FAILURE_PAUSE="0")
    create("tiny-rllm", ["bash", "/opt/rllm/entrypoint.sh", "/ckpt", "/manifest", "--listen", f"{e['RLLM_HOST']}:{e['RLLM_PORT']}",
                         "--gpu", e["RLLM_GPU"], *e["RLLM_VISION_FLAGS"].split(),
                         "--drain", e["RLLM_DRAIN"], *e["RLLM_LAYER_FLAGS"].split(),
                         *e.get("RLLM_SERVER_FLAGS", "").split()], env)
    if "-d" in args:
        start("tiny-rllm")
elif sub == "start":
    need(args[1])
    start(args[1])
elif sub == "stop":
    need(args[-1])
    stop(args[-1])
elif sub == "rm":
    need(args[-1])
    if read(args[-1], "running") == "true":
        if "-f" not in args:
            sys.exit("cannot remove a running container")
        stop(args[-1], signal.SIGKILL)
    shutil.rmtree(C / args[-1])
elif sub == "logs":
    need(args[-1])
    print(read(args[-1], "log", ""))
elif sub == "cp":
    side = [str(C / a.split(":")[0]) + a.split(":")[1].replace("/opt/rllm", "/opt") if ":" in a else a for a in args[1:]]
    if not os.path.exists(side[0]):
        sys.exit("no such file in the container")
    shutil.copy(*side)
elif sub == "exec":
    need(args[1])
    if read(args[1], "running") != "true":
        sys.exit("container is not running")
    os.environ["RLLM_STATE_DIR"] = str(C / args[1] / "state")
    argv = [a.replace("/opt/rllm", str(C / args[1] / "opt")) for a in args[2:]]
    if argv[0].endswith(".sh"):
        argv.insert(0, "bash")
    os.execvp(argv[0], argv)
elif sub == "ps":
    for c in C.iterdir():
        if read(c.name, "running") == "true":
            print(c.name)
elif sub == "run":
    opts, left = rest(args[1:], ("--rm", "--init", "-d"))
    if "-d" in args:
        name = opts["--name"][0]
        argv = left[1:]
        argv[0] = "/opt/rllm/" + argv[0].rsplit("/", 1)[1]
        create(name, argv, {})
        start(name)
    elif "--write-self-check" in left:
        out = [v for v in opts["-v"] if v.endswith(":/out")][0].split(":")[0]
        Path(out, Path(left[left.index("--write-self-check") + 1]).name).write_text(" ".join(left))
    elif "cat" in left or opts.get("--entrypoint") == ["cat"]:
        print("a" * 64)
    # Else a build in the build container: nothing to do.
elif sub == "build":
    if "--iidfile" in args:
        Path(args[args.index("--iidfile") + 1]).write_text("sha256:stage")
    shutil.copytree(args[-1], S / "ctx", dirs_exist_ok=True)
else:
    sys.exit(f"docker stub: unknown {args}")
'''

NVIDIA_SMI = r'''#!/usr/bin/env python3
"""Two cards. $STUB_STATE/apps/<pid> names the cards a server is on; only those of living processes count."""
import os, sys
from pathlib import Path
S, args = Path(os.environ["STUB_STATE"]), sys.argv[1:]
card = args[args.index("-i") + 1] if "-i" in args else None
query = [a for a in args if a.startswith("--query")][0]
here = [c for c in ("GPU-11111111-main", "GPU-22222222-peer") if c not in os.environ.get("STUB_GONE", "").split(",")]
if card is not None and card.lower() not in [c.lower() for c in here]:
    sys.exit(print("No devices were found", file=sys.stderr) or 6)
pids = []
for f in sorted((S / "apps").iterdir()):
    try:
        os.kill(int(f.name), 0)
    except OSError:
        continue
    if card in f.read_text().split():
        pids.append(f.name)
if "name,uuid" in query:
    names = {"GPU-11111111-main": "NVIDIA RTX PRO 5000 Blackwell", "GPU-22222222-peer": "NVIDIA GeForce RTX 5070 Ti"}
    print("\n".join(f"{names[c]}, {c}" for c in here))
elif query == "--query-gpu=uuid":
    print("\n".join(here))
elif "compute-apps=pid" in query:
    print("\n".join(pids))
elif "compute-apps" in query:
    for p in pids:
        print(f"{card}, {p}, 100 MiB, server")
elif "=memory.used" in query:
    print(2 + 9000 * len(pids) + int(os.environ.get("STUB_LEAK", "0")) * len(list((S / "apps").iterdir())))
else:
    print("RTX PRO 5000, 2 MiB, 40")
'''

# rllm-server as far as the service script and the drills ask it. FAKE_* say what is wrong with it.
SERVER = r'''#!/usr/bin/env python3
import http.server, json, os, signal, sys, threading, time
from pathlib import Path
S, E, args = Path(os.environ["STUB_STATE"]), os.environ, sys.argv[1:]
value = lambda flag: args[args.index(flag) + 1]
print("rllm-server 0.1.0 commit=abc binary_sha256=" + E.get("RLLM_BINARY_SHA256", "unknown"), flush=True)
with open(S / "starts", "a") as f:
    print(json.dumps(args), file=f)
starts = len((S / "starts").read_text().splitlines())
if "--fake-exit" in args:
    print("rllm-server: cannot (exit code %s)" % value("--fake-exit"), flush=True)
    sys.exit(int(value("--fake-exit")))
known = Path(sys.argv[0]).with_name("self-check.fp8.json")
if known.exists() and "--no-self-check" not in args and json.loads(known.read_text())["answers"][0]["tokens"] != [1, 2]:
    if not E.get("FAKE_BLIND_CHECK"):
        sys.exit("wrong answer") if E.get("FAKE_WRONG_CODE") else os._exit(14)
key = E.get("NINFER_KEY")
cards = E.get("RLLM_GPU", "GPU-11111111-main") + " " + E.get("RLLM_PEER_GPU", "")
(S / "apps" / str(os.getpid())).write_text(cards)
port = int(value("--listen").rsplit(":", 1)[1])
drain = float(value("--drain")) if "--drain" in args else 30
ready, stopping = time.time() + float(E.get("FAKE_LOAD", "0.5")), threading.Event()
running, lock = [0], threading.Lock()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, status, body):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if time.time() < ready:
            # FAKE_SLOW_HEALTH: the script waits in its check of /health, whose output goes to /dev/null.
            if E.get("FAKE_SLOW_HEALTH"):
                (S / "health.asked").touch()
                time.sleep(float(E["FAKE_SLOW_HEALTH"]))
            self.reply(503, b"")
        elif self.path == "/health":
            self.reply(200, b'{"front":"%s"}' % (b"busy" if starts > 1 and E.get("FAKE_LOSES_FRONT") else b"live"))
        else:
            self.reply(200, b'vllm:num_requests_running{m="x"} %d\n' % running[0])

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if key and self.headers.get("Authorization") != "Bearer " + key:
            return self.reply(401, b"")
        if time.time() < ready:
            return self.reply(503, b"")
        question = body["messages"][0]["content"]
        if not body.get("stream"):
            text = {"What": "391", "Thủ": "Tokyo", "Write": "PLANET"}.get(question.split()[0], "an answer to " + question)
            if starts > 1 and E.get("FAKE_WRONG_AFTER"):
                text = "banana"
            return self.reply(200, json.dumps(dict(choices=[dict(message=dict(content=text))])).encode())
        self.send_response(200)
        self.end_headers()
        with lock:
            running[0] += 1
        try:
            while not over.is_set():
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
                self.wfile.flush()
                time.sleep(0.01)
            self.wfile.write(b"data: [DONE]\n\n")
        except OSError:
            pass
        finally:
            with lock:
                running[0] -= 1


over = threading.Event()
http.server.ThreadingHTTPServer.allow_reuse_address = True
server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)


def end():
    if not E.get("FAKE_ACCEPTS"):
        server.shutdown()
        server.server_close()
    time.sleep(drain)
    over.set()
    time.sleep(0.3)
    if E.get("FAKE_HANGS"):
        time.sleep(300)
    os._exit(int(E.get("FAKE_END", "0")))


signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=end).start())
server.serve_forever()
threading.Event().wait()
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(ON_LINUX, "needs Linux with flock")
class Stage(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="rllm-service-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.home, self.state, bin_dir = self.root / "home", self.root / "state", self.root / "bin"
        for d in (self.home, self.state / "apps", bin_dir, self.root / "ckpt", self.root / "manifest"):
            d.mkdir(parents=True)
        (self.root / "ckpt" / "config.json").write_text("{}")
        for name, text in (("docker", DOCKER), ("nvidia-smi", NVIDIA_SMI)):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        self.opt = self.state / "opt"
        self.install(SERVER)
        self.port = free_port()
        self.addCleanup(self.kill_all)
        self.env = dict(os.environ, HOME=str(self.home), PATH=f"{bin_dir}:{os.environ['PATH']}", STUB_STATE=str(self.state),
                        RLLM_PORT=str(self.port), RLLM_CKPT=str(self.root / "ckpt"), RLLM_MANIFEST=str(self.root / "manifest"),
                        RLLM_DRAIN="3", RLLM_LOAD_TIMEOUT="15", RLLM_DRILL_DEADLINE="15", PYTHONDONTWRITEBYTECODE="1")
        for name in ("NINFER_KEY", "RLLM_KEY_ENV_FILE", "RLLM_GPU", "RLLM_PEER_GPU", "RLLM_COMMIT", "RLLM_DIRTY"):
            self.env.pop(name, None)

    def install(self, server):
        self.opt.mkdir(exist_ok=True)
        shutil.copy(TARGET / "runtime" / "entrypoint.sh", self.opt)
        (self.opt / "rllm-server").write_text(server)
        (self.opt / "rllm-server").chmod(0o755)
        done = subprocess.run(["sha256sum", str(self.opt / "rllm-server")], capture_output=True, text=True, check=True)
        (self.opt / "binary.sha256").write_text(done.stdout.split()[0] + "\n")

    def kill_all(self):
        subprocess.run(["pkill", "-KILL", "-f", str(self.root)], check=False)

    def service(self, *args, timeout=120, script=None, **more):
        env = {**self.env, **{k: str(v) for k, v in more.items()}}
        done = subprocess.run(["bash", str(script or TARGET / "rllm-service.sh"), *args], capture_output=True, text=True,
                              timeout=timeout, env=env)
        done.said = done.stdout + done.stderr
        return done

    def docker_log(self):
        file = self.state / "docker.log"
        return file.read_text() if file.exists() else ""

    def starts(self):
        file = self.state / "starts"
        return len(file.read_text().splitlines()) if file.exists() else 0

    def assert_empty(self, done):
        self.assertIn("MACHINE as found", done.said)
        self.assertEqual(list((self.state / "c").iterdir()), [])


class Entrypoint(Stage):
    """The decision on an end, with a server that is a line of bash."""

    def start(self, server, wait=None, **more):
        self.install("#!/usr/bin/env bash\n" + server)
        (self.state / "now").unlink(missing_ok=True)        # of the start before
        env = {**self.env, "RLLM_HOME": str(self.opt), "RLLM_STATE_DIR": str(self.state), "RLLM_FAILURE_PAUSE": "0",
               **{k: str(v) for k, v in more.items()}}
        p = subprocess.Popen(["bash", str(self.opt / "entrypoint.sh"), "/ckpt", "--x"], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, start_new_session=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(lambda: p.poll() is not None or os.killpg(p.pid, signal.SIGKILL) or p.wait())
        if wait:
            until = time.time() + 10
            while time.time() < until and wait not in self.now():
                time.sleep(0.02)
            self.assertIn(wait, self.now())
        return p

    def now(self):
        file = self.state / "now"
        return file.read_text() if file.exists() else ""

    def end(self, p, timeout=10):
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out

    def test_a_restart_cannot_cure_these_so_nothing_is_restarted(self):
        for code in (10, 13, 14):
            p = self.start(f"exit {code}", wait=f"parked code={code} ")
            time.sleep(0.3)
            self.assertIsNone(p.poll(), "the container has to stay, or docker starts it again")
            p.terminate()
            code_, out = self.end(p)
            self.assertEqual(code_, code)
            self.assertIn(f"PARKED code={code}", out)

    def test_what_may_pass_ends_the_container_with_its_code(self):
        for server, code in (("exit 1", 1), ("exit 11", 11), ("exit 12", 12), ("exit 15", 15), ("exit 101", 101),
                             ("kill -KILL $$", 137), ("exit 0", 1)):
            shutil.rmtree(self.state / "failures", ignore_errors=True)
            (self.state / "failures").unlink(missing_ok=True)
            self.assertEqual(self.end(self.start(server))[0], code, server)

    def test_the_fifth_failure_in_a_row_parks_and_old_ones_do_not_count(self):
        (self.state / "failures").write_text(f"{int(time.time()) - 4000}\n" * 9)
        for n in range(1, 5):
            code, out = self.end(self.start("exit 12"))
            self.assertEqual(code, 12)
            self.assertIn(f"end {n} of 5", out)
        self.start("exit 12", wait="parked code=12 why=5 ends")
        self.assertFalse((self.state / "failures").exists(), "a start by hand begins to count anew")

    def test_the_wait_before_a_restart_grows(self):
        for n, least in ((1, 0), (2, 1), (3, 2)):
            began = time.time()
            self.end(self.start("exit 1", RLLM_FAILURE_PAUSE=1))
            self.assertGreaterEqual(time.time() - began, least)
            self.assertLess(time.time() - began, least + 1, f"end {n}")

    def test_term_reaches_the_server_and_its_code_is_kept(self):
        # The server needs a second to end: `wait` comes back early with the code of the signal.
        for code in (0, 7, 14):
            p = self.start(f"trap 'sleep 1; echo drained; exit {code}' TERM; touch $RLLM_STATE_DIR/up$$; while :; do sleep 0.05; done",
                           wait="running pid=")
            time.sleep(0.5)
            p.terminate()
            got, out = self.end(p)
            self.assertEqual(got, code)
            self.assertIn("drained", out)
            self.assertNotIn("PARKED", out)

    def test_term_ends_the_wait_before_a_restart(self):
        self.end(self.start("exit 1"))
        p = self.start("exit 1", wait="ended", RLLM_FAILURE_PAUSE=30)
        time.sleep(0.3)
        p.terminate()
        self.assertEqual(self.end(p, 5)[0], 1)

    def test_the_key_goes_to_the_server_and_nowhere_else(self):
        file = self.root / "a.env"
        for line in ("NINFER_KEY=s3cret-a=b", 'NINFER_KEY="s3cret-a=b"\r', "export NINFER_KEY='s3cret-a=b'"):
            file.write_text(f"OTHER=no\n{line}\nX_NINFER_KEY=wrong\n", newline="")
            p = self.start('[[ $NINFER_KEY == "s3cret-a=b" && -z ${OTHER:-} ]] && exit 13; exit 10', wait="parked", RLLM_KEY_FILE=file)
            self.assertIn("code=13", self.now(), line)
            p.terminate()
            self.assertNotIn("s3cret", self.end(p)[1])
        self.assertNotIn("s3cret", "".join(f.read_text() for f in self.state.iterdir() if f.is_file()))

    def test_no_key_or_another_binary_parks_before_the_server_starts(self):
        file = self.root / "a.env"
        file.write_text("OTHER=1\n")
        self.start("touch $RLLM_STATE_DIR/ran", wait="parked code=10 why=no line NINFER_KEY", RLLM_KEY_FILE=file)
        self.start("touch $RLLM_STATE_DIR/ran", wait="parked code=10 why=cannot read", RLLM_KEY_FILE=self.root / "none")
        (self.opt / "binary.sha256").write_text("0" * 64)
        env = {**self.env, "RLLM_HOME": str(self.opt), "RLLM_STATE_DIR": str(self.state)}
        p = subprocess.Popen(["bash", str(self.opt / "entrypoint.sh")], env=env, stderr=subprocess.PIPE, text=True)
        self.assertIn("PARKED code=10: the binary has SHA-256", p.stderr.readline())
        p.terminate()
        self.end(p)
        self.assertFalse((self.state / "ran").exists())


class Up(Stage):
    def test_up_status_and_down(self):
        done = self.service("up")
        self.assertEqual(done.returncode, 0, done.said)
        self.assertRegex(done.stdout, r'ready after \d+ s: \{"front":"live"\}')
        self.assertIn("running pid=", self.service("status").stdout)
        self.assertIn("is running already", self.service("up").said)
        self.assertEqual(self.service("down").returncode, 0)
        self.assertEqual(list((self.state / "c").iterdir()), [])
        self.assertFalse((self.home / "rllm/service/test-key.env").exists())

    def test_8082_is_refused_unless_it_is_meant(self):
        done = self.service("up", RLLM_PORT=8082)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("RLLM_ALLOW_8082", done.said)
        self.assertEqual(self.starts(), 0)
        # With the word it goes on, to the next check.
        done = self.service("up", RLLM_PORT=8082, RLLM_ALLOW_8082="yes", RLLM_CKPT="/none")
        self.assertIn("cannot read the checkpoint", done.said)

    def test_what_is_not_right_is_refused_before_a_container_is_made(self):
        (self.state / "apps" / str(os.getpid())).write_text(PEER)
        self.assertIn("a card is in use", self.service("up").said)
        # The second card is no matter for one card.
        one = self.service("up", "--one-card")
        self.assertEqual(one.returncode, 0, one.said)
        self.service("down")
        (self.state / "apps" / str(os.getpid())).unlink()
        with socket.create_server(("127.0.0.1", self.port)):
            self.assertIn("is in use", self.service("up").said)
        self.assertNotIn("tiny-rllm", " ".join(p.name for p in (self.state / "c").iterdir()))
        for more, says in ((dict(RLLM_HOST="0.0.0.0"), "RLLM_KEY_ENV_FILE"), (dict(RLLM_STOP_GRACE="20s"), "docker would kill"),
                           (dict(RLLM_MANIFEST="/none"), "manifest"), (dict(RLLM_PRIMARY_NAME="none"), "main card"),
                           (dict(RLLM_PEER_NAME="none"), "second card"), (dict(RLLM_GPU=PEER), "same one"),
                           (dict(STUB_NO_IMAGE="tiny-rllm:local"), "no image")):
            done = self.service("up", **more)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn(says, done.said)
        self.assertEqual(self.starts(), 1)

    def test_create_makes_the_container_while_another_role_serves(self):
        (self.state / "apps" / str(os.getpid())).write_text(MAIN)
        file = self.root / "k.env"
        file.write_text("NINFER_KEY=s3cret-key\n")
        with socket.create_server(("127.0.0.1", self.port)):
            done = self.service("create", RLLM_KEY_ENV_FILE=file)
        self.assertEqual(done.returncode, 0, done.said)
        self.assertEqual((self.starts(), (self.state / "c/tiny-rllm/running").read_text()), (0, "false"))
        # It is not thrown away for a test, neither by another port nor by a drill.
        (self.state / "apps" / str(os.getpid())).unlink()
        self.assertIn("exists for port", self.service("up", RLLM_PORT=free_port()).said)
        self.assertIn("a container tiny-rllm exists", self.service("drill", "all").said)
        self.assertTrue((self.state / "c/tiny-rllm").exists())
        self.assertEqual(self.service("up").returncode, 0)

    def last_start(self):
        return json.loads((self.state / "starts").read_text().splitlines()[-1])

    def composed(self, **more):
        """The command and the memory of the container that `create` makes with these settings: compose.rllm.yaml itself, with the
        variables that the script gives to docker compose."""
        file = self.root / "k.env"
        file.write_text("NINFER_KEY=s3cret-key\n")
        done = self.service("create", RLLM_KEY_ENV_FILE=file, **{"RLLM_PORT": 18082, "RLLM_DRAIN": "", **more})
        self.assertEqual(done.returncode, 0, done.said)
        self.service("down")
        env = json.loads((self.state / "compose.env").read_text())

        def value(m):
            name, how, word = m.groups()
            if how.startswith("?"):
                self.assertIn(name, env)
            return env.get(name) or (word if how == ":-" else "")
        text = (TARGET / "compose.rllm.yaml").read_text(encoding="utf-8")
        text = re.sub(r"\$\{(\w+)(:-|:\?|\?)([^{}]*)\}", value, text)
        command = re.search(r"command: >-\n(.*?)\n    volumes:", text, re.S).group(1)
        return " ".join(command.split()), re.search(r"mem_limit: (\S+)", text).group(1)

    def test_a_service_with_no_new_setting_has_the_command_line_of_before_longer_sessions(self):
        # Word for word: a server of up to 262,144 tokens is asked for nothing new.
        begins = f"/ckpt /manifest --listen 127.0.0.1:18082 --model qwen4-35b-a3b --gpu {MAIN}"
        layer = "--mtp --kv-pages 4110 --min-capacity 786432 --workspace-mib 512"
        self.assertEqual(self.composed(), (f"{begins} --no-vision --drain 30 {layer}", "48g"))
        self.assertEqual(self.composed(RLLM_MTP="off"), (f"{begins} --no-vision --drain 30", "48g"))
        # With images, more memory and a larger store.
        self.assertEqual(self.composed(RLLM_VISION="on", RLLM_MEMORY="54g", RLLM_SERVER_FLAGS="--prefix-cache-gib 13"),
                         (f"{begins} --prefix-cache-gib 7 --drain 30 {layer} --prefix-cache-gib 13", "54g"))

    def test_a_server_of_a_million_tokens_is_made_with_the_settings_there_are(self):
        # The server takes the last of a flag that comes twice.
        flags = "--context 1048576 --kv-format fp4b --max-tokens 32768 --prefix-cache-gib 13"
        line, memory = self.composed(RLLM_VISION="on", RLLM_MEMORY="54g", RLLM_SERVER_FLAGS=flags)
        self.assertEqual(line, f"/ckpt /manifest --listen 127.0.0.1:18082 --model qwen4-35b-a3b --gpu {MAIN} --prefix-cache-gib 7 "
                               f"--drain 30 {' '.join(MTP_FLAGS)} {flags}")
        self.assertEqual(memory, "54g")

    def test_the_service_drafts_by_default_and_rllm_mtp_off_gives_the_flags_of_before(self):
        done = self.service("up", RLLM_SERVER_FLAGS="--kv-pages 3000 --sessions 3")
        self.assertEqual(done.returncode, 0, done.said)
        args = self.last_start()
        # After --drain, and RLLM_SERVER_FLAGS last: the server takes the last of a flag that comes twice.
        drain = args.index("--drain")
        self.assertEqual(args[drain + 2:], [*MTP_FLAGS, "--kv-pages", "3000", "--sessions", "3"], args)
        self.service("down")
        for off in ("off", "on"):
            done = self.service("up", RLLM_MTP=off)
            self.assertEqual(done.returncode, 0, done.said)
            args = self.last_start()
            self.assertEqual(args[args.index("--drain") + 2:], [] if off == "off" else MTP_FLAGS, args)
            self.service("down")
        starts = self.starts()
        for wrong in ("no", "OFF", "0"):
            done = self.service("up", RLLM_MTP=wrong)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn(f"RLLM_MTP is on or off, not '{wrong}'", done.said)
        self.assertEqual(self.starts(), starts)
        self.assertEqual(list((self.state / "c").iterdir()), [])
        # Only where a server is made: the commands that look or take down still work.
        for command in ("status", "down"):
            self.assertEqual(self.service(command, RLLM_MTP="no").returncode, 0, command)

    def test_flags_that_do_not_fit_the_memory_of_the_container_are_refused(self):
        cache = "--prefix-cache-gib"
        fits = [dict(), dict(RLLM_VISION="on"), dict(RLLM_VISION="on", RLLM_SERVER_FLAGS=f"{cache} 16 {cache} 5"),
                dict(RLLM_VISION="on", RLLM_SERVER_FLAGS=f"{cache} 16", RLLM_MEMORY="57g"),
                dict(RLLM_VISION="on", RLLM_SERVER_FLAGS="--no-prefix-cache", RLLM_MEMORY="42g"),
                dict(RLLM_VISION="on", RLLM_SERVER_FLAGS=f"{cache} 8 --image-ram-mib 2048"),
                # Not for this script to judge: the server refuses it.
                dict(RLLM_SERVER_FLAGS=f"{cache} many")]
        for more in fits:
            done = self.service("up", **more)
            self.assertEqual(done.returncode, 0, (more, done.said))
            self.service("down")
        starts = self.starts()
        for more, need in ((dict(RLLM_VISION="on", RLLM_SERVER_FLAGS=f"{cache} 8"), 49305),
                           (dict(RLLM_VISION="on", RLLM_SERVER_FLAGS=f"{cache} 16", RLLM_MEMORY="56g"), 57497),
                           (dict(RLLM_VISION="on", RLLM_SERVER_FLAGS="--image-decode-mib 6200"), 49361),
                           (dict(RLLM_SERVER_FLAGS=f"{cache} 18"), 50073), (dict(RLLM_MEMORY="46000m"), 48025)):
            done = self.service("up", **more)
            self.assertNotEqual(done.returncode, 0, more)
            self.assertIn(f"these flags may take {need} MiB of host memory", done.said, more)
        self.assertIn("RLLM_MEMORY is a number of g or m", self.service("up", RLLM_MEMORY="much").said)
        self.assertEqual(self.starts(), starts)
        self.assertEqual(list((self.state / "c").iterdir()), [])
        # Only where a server is made.
        for command in ("status", "down"):
            self.assertEqual(self.service(command, RLLM_MEMORY="1g").returncode, 0, command)

    def test_the_service_reads_no_images_unless_rllm_vision_is_on(self):
        # Images stay off until somebody turns them on.
        done = self.service("up")
        self.assertEqual(done.returncode, 0, done.said)
        args = self.last_start()
        drain = args.index("--drain")
        self.assertEqual(args[drain - 1], "--no-vision", args)
        self.assertEqual(args.count("--no-vision"), 1, args)
        # The flags after --drain are those of before.
        self.assertEqual(args[drain + 2:], MTP_FLAGS, args)
        self.service("down")
        for vision in ("on", "off", ""):
            done = self.service("up", RLLM_VISION=vision)
            self.assertEqual(done.returncode, 0, done.said)
            args = self.last_start()
            self.assertEqual("--no-vision" in args, vision != "on", (vision, args))
            # The room for images comes from the kept prefixes, and only with images.
            self.assertEqual("--prefix-cache-gib 7" in " ".join(args), vision == "on", (vision, args))
            self.assertEqual(args[args.index("--drain") + 2:], MTP_FLAGS, args)
            self.service("down")
        starts = self.starts()
        for wrong in ("yes", "ON", "1", "true"):
            done = self.service("up", RLLM_VISION=wrong)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn(f"RLLM_VISION is on or off, not '{wrong}'", done.said)
        self.assertEqual(self.starts(), starts)
        self.assertEqual(list((self.state / "c").iterdir()), [])
        for command in ("status", "down"):
            self.assertEqual(self.service(command, RLLM_VISION="yes").returncode, 0, command)
        # A container keeps what it was made with.
        file = self.root / "k.env"
        file.write_text("NINFER_KEY=s3cret-key\n")
        self.assertEqual(self.service("create", RLLM_KEY_ENV_FILE=file, RLLM_VISION="on").returncode, 0)
        argv = json.loads((self.state / "c/tiny-rllm/argv").read_text())
        self.assertNotIn("--no-vision", argv)
        self.service("down")
        self.assertEqual(self.service("create", RLLM_KEY_ENV_FILE=file).returncode, 0)
        argv = json.loads((self.state / "c/tiny-rllm/argv").read_text())
        self.assertIn("--no-vision", argv)

    def test_create_gives_the_container_the_flags_of_the_layer_it_was_made_with(self):
        file = self.root / "k.env"
        file.write_text("NINFER_KEY=s3cret-key\n")
        done = self.service("create", RLLM_KEY_ENV_FILE=file, RLLM_MTP="off")
        self.assertEqual(done.returncode, 0, done.said)
        argv = json.loads((self.state / "c/tiny-rllm/argv").read_text())
        self.assertNotIn("--mtp", argv)
        self.service("down")
        self.service("create", RLLM_KEY_ENV_FILE=file)
        argv = json.loads((self.state / "c/tiny-rllm/argv").read_text())
        self.assertEqual(argv[argv.index("--drain") + 2:], MTP_FLAGS)

    def test_one_card_reaches_the_container_as_an_empty_second_card(self):
        self.service("up", "--one-card")
        env = json.loads((self.state / "c/tiny-rllm/env").read_text())
        self.assertEqual((env["RLLM_GPU"], env["RLLM_PEER_GPU"]), (MAIN, ""))

    def test_a_server_that_parks_ends_the_wait_at_once(self):
        began = time.time()
        done = self.service("up", RLLM_SERVER_FLAGS="--fake-exit 14", RLLM_LOAD_TIMEOUT=60)
        self.assertNotEqual(done.returncode, 0)
        self.assertLess(time.time() - began, 20)
        self.assertIn("does not serve: parked code=14", done.said)
        self.assertEqual(self.starts(), 1)

    def test_a_server_that_never_gets_ready_meets_the_deadline(self):
        done = self.service("up", FAKE_LOAD=600, RLLM_LOAD_TIMEOUT=2)
        self.assertIn("not ready after 2 s", done.said)
        self.assertNotEqual(done.returncode, 0)

    def test_no_output_has_the_key(self):
        file = self.root / "k.env"
        file.write_text("NINFER_KEY=s3cret-key\n")
        done = self.service("up", RLLM_KEY_ENV_FILE=file)
        self.assertEqual(done.returncode, 0, done.said)
        self.assertIn(f"compose mounts the key file {file}", self.docker_log())
        self.assertNotIn("s3cret", done.said + self.docker_log() + self.service("status").said)
        self.service("down", RLLM_KEY_ENV_FILE=file)
        self.assertTrue(file.exists(), "down removes only a key that up made")

    def test_create_takes_the_key_of_the_service_and_nothing_else(self):
        done = self.service("create")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("create needs RLLM_KEY_ENV_FILE", done.said)
        self.assertFalse((self.state / "c/tiny-rllm").exists())

    def test_a_card_that_is_gone_is_named_before_a_container_is_made(self):
        for command in ("up", "create"):
            done = self.service(command, RLLM_PEER_GPU="GPU-deadbeef-peer", RLLM_KEY_ENV_FILE=self.root / "none")
            self.assertNotEqual(done.returncode, 0, done.said)
            self.assertIn("the second card GPU-deadbeef-peer is not in this machine (dead or taken out). Docker would not start", done.said)
            self.assertIn(f"RLLM_PEER_GPU= tools/target/rllm-service.sh {command}", done.said)
            self.assertIn(f"{command} --one-card", done.said)
            done = self.service(command, STUB_GONE=PEER, RLLM_PEER_GPU=PEER)
            self.assertIn(f"the second card {PEER} is not in this machine", done.said)
            # Found by its name, as by default.
            done = self.service(command, STUB_GONE=PEER, RLLM_KEY_ENV_FILE=self.root / "none")
            self.assertIn("no card named 'RTX 5070 Ti' is in this machine. Docker would not start", done.said)
            self.assertIn(f"{command} --one-card", done.said)
        done = self.service("up", RLLM_GPU="GPU-deadbeef-main")
        self.assertIn("the main card GPU-deadbeef-main is not in this machine. nvidia-smi lists: GPU-11111111-main GPU-22222222-peer", done.said)
        self.assertNotIn("compose", self.docker_log())
        self.assertEqual(self.starts(), 0)
        self.assertFalse((self.state / "c/tiny-rllm").exists())
        # The way out that the message gives.
        done = self.service("up", STUB_GONE=PEER, RLLM_PEER_GPU="")
        self.assertEqual(done.returncode, 0, done.said)
        self.assertEqual(json.loads((self.state / "c/tiny-rllm/env").read_text())["RLLM_PEER_GPU"], "")

    def test_a_card_that_dies_after_create_keeps_the_container_from_starting(self):
        """What `docker start` would meet. The server is never started, so it cannot fall back to one card itself."""
        file = self.root / "k.env"
        file.write_text("NINFER_KEY=s3cret-key\n")
        self.assertEqual(self.service("create", RLLM_KEY_ENV_FILE=file).returncode, 0)
        env = {**self.env, "STUB_GONE": PEER}
        done = subprocess.run(["docker", "start", "tiny-rllm"], capture_output=True, text=True, env=env)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(f"nvidia-container-cli: device error: {PEER}: unknown device", done.stderr)
        self.assertEqual(subprocess.run(["docker", "inspect", "-f", "{{.State.Status}}", "tiny-rllm"], capture_output=True, text=True,
                                        env=env).stdout.strip(), "created")
        time.sleep(1)
        self.assertEqual(self.starts(), 0)
        done = self.service("up", STUB_GONE=PEER)
        self.assertIn("A container made before with that card has to be made again", done.said)
        self.assertTrue((self.state / "c/tiny-rllm").exists(), "the refusal leaves the container of the service as it was")
        self.service("down")
        done = self.service("create", "--one-card", STUB_GONE=PEER, RLLM_KEY_ENV_FILE=file)
        self.assertEqual(done.returncode, 0, done.said)
        self.assertEqual(subprocess.run(["docker", "start", "tiny-rllm"], env=env).returncode, 0)


class Drills(Stage):
    def test_both_drills_pass_and_leave_nothing(self):
        done = self.service("drill", "all")
        self.assertEqual(done.returncode, 0, done.said)
        self.assertRegex(done.stdout, r"right answer [\d.]+ s after the kill")
        self.assertRegex(done.stdout, r"4\.0 requests running, drain 3 s")
        self.assertRegex(done.stdout, r"ended after [3-9]\.\d s with code 0")
        self.assertIn("OK drill all", done.stdout)
        self.assertNotIn("MISSED", done.said)
        self.assertEqual(self.starts(), 2)
        self.assert_empty(done)

    def missed(self, drill, says, **more):
        done = self.service("drill", drill, **more)
        self.assertNotEqual(done.returncode, 0, done.said)
        self.assertRegex(done.said, "MISSED .*" + says)
        self.assertIn(f"FAILED drill {drill}", done.said)
        self.assert_empty(done)

    def test_kill_without_a_restart_is_missed(self):
        self.missed("kill", "no right answer within 4 s", STUB_NO_RESTART=1, RLLM_DRILL_DEADLINE=4)

    def test_a_wrong_answer_after_the_restart_is_missed(self):
        self.missed("kill", "wrong answer", FAKE_WRONG_AFTER=1)

    def test_memory_that_stays_on_a_card_is_missed(self):
        self.missed("kill", "something was left", STUB_LEAK=600)

    def test_a_second_card_that_is_lost_is_missed(self):
        self.missed("kill", "was live before and is busy after", FAKE_LOSES_FRONT=1)

    def test_a_server_that_still_accepts_after_term_is_missed(self):
        self.missed("term", "a new request after TERM got HTTP 200", FAKE_ACCEPTS=1)

    def test_a_server_that_docker_has_to_kill_is_missed(self):
        self.missed("term", "ended with 137", FAKE_HANGS=1)

    def test_an_end_with_an_error_is_missed(self):
        self.missed("term", "ended with 3 ", FAKE_END=3)

    def test_a_wrong_token_in_the_answers_parks_the_server(self):
        (self.opt / "self-check.fp8.json").write_text(json.dumps(dict(answers=[dict(tokens=[1, 2])])))
        done = self.service("up")
        self.assertEqual(done.returncode, 0, "the right file has to pass: " + done.said)
        self.service("down")
        (self.state / "starts").unlink()
        done = self.service("drill", "self-check")
        self.assertEqual(done.returncode, 0, done.said)
        self.assertIn("DRILL parked: parked code=14", done.stdout)
        self.assertEqual(self.starts(), 1)
        self.assert_empty(done)
        self.missed("self-check", "/health said 200", FAKE_BLIND_CHECK=1)
        self.missed("self-check", "did not end for good with 14: parked code=1 ", FAKE_WRONG_CODE=1)

    def test_the_answers_are_written_for_the_kv_format_of_the_flags(self):
        for flags, kv in (("", "fp8"), ("--kv-format bf16 --sessions 2 --kv-format fp4", "fp4")):
            done = self.service("write-self-check", RLLM_SERVER_FLAGS=flags)
            self.assertEqual(done.returncode, 0, done.said)
            (made,) = (self.home / "rllm/service").glob(f"self-check.*/self-check.{kv}.json")
            self.assertIn(f"--kv-format {kv} --write-self-check /out/self-check.{kv}.json", made.read_text())
            self.assertIn(f"copy it to tools/target/runtime/self-check.{kv}.json", done.stdout)
        done = self.service("write-self-check", RLLM_SERVER_FLAGS="--kv-format")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("no KV format", done.said)

    def service_key(self):
        file = self.root / "service.env"
        file.write_text("NINFER_KEY=the-key-of-the-service\n")
        os.utime(file, (1, 1))
        return file

    def assert_key_untouched(self, file, said):
        self.assertIn("uses a key of its own: RLLM_KEY_ENV_FILE is not read", said)
        self.assertEqual((file.read_text(), file.stat().st_mtime), ("NINFER_KEY=the-key-of-the-service\n", 1))
        log = self.docker_log()
        self.assertNotIn(str(file), log)
        self.assertRegex(log, r"compose mounts the key file .*/rllm/service/session-key\.\w{6}\n")
        self.assertEqual([p.name for p in (self.home / "rllm/service").glob("*key*")], [], "the key of the session is left")

    def test_a_drill_never_reads_the_key_of_the_service(self):
        file = self.service_key()
        done = self.service("drill", "all", RLLM_KEY_ENV_FILE=file, RLLM_HOST="0.0.0.0")
        self.assertEqual(done.returncode, 0, done.said)
        self.assertIn("listens on 127.0.0.1, not on 0.0.0.0", done.said)
        self.assertIn(f"--listen', '127.0.0.1:{self.port}'", repr(json.loads((self.state / "starts").read_text().splitlines()[0])))
        self.assert_key_untouched(file, done.said)
        # Also when it fails before it starts anything.
        (self.state / "docker.log").unlink()
        with socket.create_server(("127.0.0.1", self.port)):
            done = self.service("drill", "kill", RLLM_KEY_ENV_FILE=file)
        self.assertIn("is in use", done.said)
        self.assertEqual([p.name for p in (self.home / "rllm/service").glob("*key*")], [])

    def test_a_drill_that_is_cut_off_takes_its_server_down(self):
        file = self.service_key()
        # TERM while the script waits for a /health whose answer it sends to /dev/null: what clean says
        # must still be seen.
        p = subprocess.Popen(["bash", str(TARGET / "rllm-service.sh"), "drill", "term"],
                             env={**self.env, "FAKE_LOAD": "60", "FAKE_SLOW_HEALTH": "2", "RLLM_KEY_ENV_FILE": str(file)},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        until = time.time() + 60
        while not (self.state / "health.asked").exists() and time.time() < until:
            time.sleep(0.05)
        self.assertEqual(self.starts(), 1, "the drill did not get to start its server")
        time.sleep(0.3)
        p.terminate()
        out, _ = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 143, out)
        self.assertIn("MACHINE as found", out)
        self.assertEqual(list((self.state / "c").iterdir()), [])
        self.assert_key_untouched(file, out)

    def test_a_drill_leaves_a_server_alone_that_was_there_before(self):
        self.service("up")
        done = self.service("drill", "all")
        self.assertIn("is running already", done.said)
        self.assertEqual(self.starts(), 1)
        self.assertEqual((self.state / "c/tiny-rllm/running").read_text(), "true")

    def test_the_image_and_the_build_have_to_answer_alike(self):
        done = self.service("same")
        self.assertEqual(done.returncode, 0, done.said)
        self.assertIn("SAME 7 answers", done.stdout)
        self.assert_empty(done)
        # Both servers with the flags of the service: the MTP layer on, as the image serves.
        image, build = [json.loads(line) for line in (self.state / "starts").read_text().splitlines()]
        for args in (image, build):
            self.assertEqual(args[args.index("--mtp"):][:len(MTP_FLAGS)], MTP_FLAGS, args)
        (self.state / "starts").unlink()
        # The second server, the build, answers otherwise.
        done = self.service("same", FAKE_WRONG_AFTER=1)
        self.assertIn("MISSED different answers", done.said)
        self.assertNotEqual(done.returncode, 0)
        self.assert_empty(done)


class Build(Stage):
    def tree(self):
        src = self.root / "src"
        shutil.copytree(TARGET, src / "tools/target", ignore=shutil.ignore_patterns("ref", "__pycache__"))
        (src / "crates/a").mkdir(parents=True)
        for name in ("Cargo.toml", "Cargo.lock", ".mcp.json", ".env", "crates/a/lib.rs"):
            (src / name).write_text(name)
        return src

    def test_only_what_the_build_needs_is_in_the_context_and_the_commit_is_said(self):
        script = self.tree() / "tools/target/rllm-service.sh"
        done = self.service("build", script=script)
        self.assertIn("RLLM_COMMIT", done.said)
        self.assertNotEqual(done.returncode, 0)
        done = self.service("build", script=script, RLLM_COMMIT="0123456789abcdef", RLLM_DIRTY=0)
        self.assertEqual(done.returncode, 0, done.said)
        self.assertIn("BUILT tiny-rllm:0123456789ab = tiny-rllm:local", done.stdout)
        files = {str(p.relative_to(self.state / "ctx")) for p in (self.state / "ctx").rglob("*") if p.is_file()}
        self.assertEqual({f for f in files if not f.startswith("src/tools/target/runtime/")},
                         {"src/Cargo.toml", "src/Cargo.lock", "src/crates/a/lib.rs"})
        log = self.docker_log()
        self.assertEqual(log.count("docker build --network none"), 2)
        self.assertIn("RLLM_BINARY_SHA256=" + "a" * 64, log)
        # Not said to be clean counts as dirty.
        self.assertIn("tiny-rllm:0123456789ab-dirty", self.service("build", script=script, RLLM_COMMIT="0123456789abcdef").said)

    def test_a_base_image_that_is_not_here_stops_before_docker_looks_for_it(self):
        done = self.service("build", script=self.tree() / "tools/target/rllm-service.sh", RLLM_COMMIT="0123456", STUB_NO_IMAGE="ubuntu:24.04")
        self.assertIn("no image ubuntu:24.04", done.said)
        self.assertNotIn("docker build", self.docker_log())


class Pieces(Stage):
    def test_crates_are_held_to_the_lock_file(self):
        reg = self.root / "reg"
        (reg / "index/i").mkdir(parents=True)
        (reg / "cache/i").mkdir(parents=True)
        (reg / "cache/i/a-1.0.0.crate").write_text("crate a")
        (reg / "cache/i/old-9.0.0.crate").write_text("not in the lock file")
        sha = subprocess.run(["sha256sum", str(reg / "cache/i/a-1.0.0.crate")], capture_output=True, text=True).stdout.split()[0]
        lock = self.root / "Cargo.lock"

        def run(checksum):
            lock.write_text(f'[[package]]\r\nname = "a"\r\nversion = "1.0.0"\r\nchecksum = "{checksum}"\r\n\r\n[[package]]\nname = "mine"\n'
                            f'version = "0.1.0"\n\n[[package]]\nname = "win"\nversion = "2.0.0"\nchecksum = "00"\n', newline="")
            shutil.rmtree(self.root / "out", ignore_errors=True)
            return subprocess.run(["bash", str(TARGET / "runtime/crates.sh"), str(lock), str(reg), str(self.root / "out")],
                                  capture_output=True, text=True)
        done = run(sha)
        self.assertIn("crates: 1 with the checksums of Cargo.lock, not in the registry: win-2.0.0", done.stdout)
        self.assertEqual([p.name for p in (self.root / "out/cache/i").iterdir()], ["a-1.0.0.crate"])
        done = run("1" * 64)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("is not the crate", done.stderr)

    def test_the_libraries_are_sorted_by_where_they_come_from(self):
        d = self.root / "libs"
        d.mkdir()
        (d / "maps").write_text("7f00-7f01 r-xp 0 08:01 1    /usr/lib/x86_64-linux-gnu/libc.so.6\n"
                                "7f02-7f03 r-xp 0 08:01 2    /opt/rllm/lib/libnvrtc.so.13\n"
                                "7f04-7f05 r-xp 0 08:01 3    /usr/lib/x86_64-linux-gnu/libcuda.so.595.112\n"
                                "7f06-7f07 rw-p 0 00:00 0    [heap]\n7f08-7f09 r--s 0 08:01 9 /ckpt/model-1.safetensors\n")
        (d / "trace").write_text("   12:\tfile=libnvrtc.so [0];  dynamically loaded by ./rllm-server [0]\n"
                                 "   12:\tfile=libnvrtc-builtins.so.13.0 [0];  dynamically loaded by /opt/rllm/lib/libnvrtc.so.13 [0]\n"
                                 "   12:\tcalling init: /opt/rllm/lib/libnvrtc-builtins.so.13.0\n")
        (d / "mounts").write_text("/\n/usr/lib/x86_64-linux-gnu/libcuda.so.595.112\n")
        (d / "libs").write_text("/opt/rllm/lib/libnvrtc.so.13\n/opt/rllm/lib/libnvrtc-builtins.so.13.0\n")
        run = lambda: subprocess.run(["bash", str(TARGET / "runtime-libs.sh"), "--files", str(d)], capture_output=True, text=True)
        done = run()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.splitlines(), [
            "DRIVER /usr/lib/x86_64-linux-gnu/libcuda.so.595.112", "IMAGE /opt/rllm/lib/libnvrtc-builtins.so.13.0",
            "IMAGE /opt/rllm/lib/libnvrtc.so.13", "SYSTEM /usr/lib/x86_64-linux-gnu/libc.so.6", "NOT FOUND libnvrtc.so"])
        with open(d / "libs", "a") as f:
            f.write("/opt/rllm/lib/libextra.so.1\n")
        done = run()
        self.assertEqual(done.returncode, 1)
        self.assertIn("UNUSED /opt/rllm/lib/libextra.so.1", done.stdout)

    def test_the_health_check_is_the_status_of_health(self):
        run = lambda: subprocess.run(["bash", str(TARGET / "runtime/healthcheck.sh")], env=self.env, capture_output=True).returncode
        self.assertNotEqual(run(), 0)
        for load, good in (("0", True), ("600", False)):
            p = subprocess.Popen([str(self.opt / "rllm-server"), "--listen", f"127.0.0.1:{self.port}"], env={**self.env, "FAKE_LOAD": load},
                                 stdout=subprocess.DEVNULL)
            time.sleep(1)
            self.assertEqual(run() == 0, good)
            p.kill()
            p.wait()


class Text(unittest.TestCase):
    """What can be read off the files, also on Windows."""

    def test_nothing_here_touches_another_role_or_the_network(self):
        for name in ("rllm-service.sh", "compose.rllm.yaml", "Dockerfile.runtime", "ref/service_drill.py", "runtime/entrypoint.sh"):
            code = "\n".join(line for line in (TARGET / name).read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#"))
            self.assertIsNone(re.search(r"docker pull|curl |apt-get", code), name)

    def test_the_codes_that_park_are_those_that_the_server_calls_permanent(self):
        source = Path(os.environ.get("RLLM_EXIT_RS") or TARGET.parent.parent / "crates/rllm-server/src/exit.rs")
        if not source.exists():
            self.skipTest(f"no {source}: entrypoint.sh "
                          "has 10 13 14 by hand (RLLM_EXIT_RS=<path of exit.rs> checks another tree)")
        text = source.read_text(encoding="utf-8")
        enum = re.search(r"pub enum Code \{(.*?)\}", text, re.S)
        arms = re.search(r"fn may_pass\(self\) -> bool \{(.*?)\n    \}", text, re.S)
        self.assertTrue(enum and arms, f"{source} no longer has `pub enum Code` and `fn may_pass` as this test reads them: "
                                       "read the codes from where the server keeps them now")
        number = {name: int(n) for name, n in re.findall(r"(\w+) = (\d+),", enum.group(1))}
        verdict = {}
        for names, passes in re.findall(r"((?:Self::\w+\s*\|?\s*)+)=>\s*(true|false)", arms.group(1)):
            for name in re.findall(r"Self::(\w+)", names):
                verdict[name] = passes == "true"
        self.assertEqual(set(verdict), set(number), f"{source}: may_pass does not name every code")
        cannot = {number[name] for name, passes in verdict.items() if not passes}
        entry = (TARGET / "runtime/entrypoint.sh").read_text(encoding="utf-8")
        here = re.search(r"RLLM_PERMANENT_CODES:-([0-9 ]+)\}", entry)
        self.assertTrue(here, "entrypoint.sh has no default of RLLM_PERMANENT_CODES")
        self.assertEqual({int(c) for c in here.group(1).split()}, cannot,
                         f"entrypoint.sh parks on {here.group(1).strip()}; {source} says a restart cannot cure {sorted(cannot)}")

    def test_the_compose_file_has_the_flags_of_the_layer_before_those_of_the_caller_and_a_bounded_log(self):
        text = (TARGET / "compose.rllm.yaml").read_text(encoding="utf-8")
        command = [line.strip() for line in re.search(r"command: >-\n(.*?)\n    volumes:", text, re.S).group(1).splitlines()]
        self.assertEqual(command[-3][:len("--drain ")], "--drain ", command)
        self.assertTrue(command[-2].startswith("${RLLM_LAYER_FLAGS?") and command[-2].endswith("}"), command)
        self.assertEqual(command[-1], "${RLLM_SERVER_FLAGS:-}", command)
        # Empty is off: no default may turn it back on, and no character of the message may read as another operator.
        message = re.search(r"\$\{RLLM_LAYER_FLAGS\?([^}]*)\}", text).group(1)
        self.assertFalse(set(message) & set(":-+?"), message)
        self.assertNotIn("RLLM_LAYER_FLAGS:", text)
        self.assertNotIn("RLLM_LAYER_FLAGS-", text)
        self.assertIn("options: {max-size: 50m, max-file: \"5\"}", text)
        script = (TARGET / "rllm-service.sh").read_text(encoding="utf-8")
        self.assertIn("on) export RLLM_LAYER_FLAGS='" + " ".join(MTP_FLAGS) + "' ;;", script)

    def test_the_pages_hold_three_sessions_of_the_whole_context(self):
        given = dict(zip(MTP_FLAGS[1::2], MTP_FLAGS[2::2]))
        # 2,048 tokens of the ten attention layers in FP8: "KV arrays, bytes of 2048 tokens" in the log of the server.
        tokens = int(given["--kv-pages"]) * (2 << 20) * 2048 // 22_446_080
        self.assertEqual(int(given["--min-capacity"]), 3 * 262_144)
        self.assertGreaterEqual(tokens, 3 * 262_144)

    def test_files_for_linux_have_no_carriage_return(self):
        for name in ("rllm-service.sh", "compose.rllm.yaml", "Dockerfile.runtime", "runtime-libs.sh", "runtime/entrypoint.sh",
                     "runtime/healthcheck.sh", "runtime/crates.sh"):
            self.assertNotIn(b"\r", (TARGET / name).read_bytes(), name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
