"""The client side of rllm-service.sh: fixed questions, a kill in the middle of an answer and a stop with
four running requests. Everything has a deadline.

  service_drill.py right --url URL [--deadline S]        ask until the fixed questions are answered right
  service_drill.py answers --url URL --out FILE          the greedy answers to FIXED, for `same`
  service_drill.py compare A.json B.json                 the same text for every question, or exit 1
  service_drill.py kill --url URL --container NAME --cards A,B --deadline S
  service_drill.py spoil RIGHT.json WRONG.json            the answers of the self-check with one token changed
  service_drill.py parked --url URL --container NAME --cards A,B --code N   it must end with that code, never
                                                         serve, and not be started again
  service_drill.py term --url URL --container NAME --cards A,B --drain S

The key comes from NINFER_KEY (tools/api/client.py), and no line printed has it. kill and term expect a server that is
ready, with nothing else on the cards. They print lines DRILL and MISSED, and end with 1 when anything is MISSED.
Starting before and taking down after is the work of rllm-service.sh.
"""
import argparse
import http.client
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "api"))
import client  # noqa: E402

MODEL = "qwen4-35b-a3b"
CHAT = "/v1/chat/completions"
# Short questions with one right answer: (question, what a right answer has in it).
RIGHT = [("What is 17 times 23? Answer with the number only.", "391"),
         ("Thủ đô của Nhật Bản là thành phố nào? Chỉ trả lời tên thành phố.", "Tokyo"),
         ("Write the word 'planet' in upper case letters. Answer with that word only.", "PLANET")]
# Longer ones, for two servers that have to write the same text at temperature 0.
FIXED = [q for q, _ in RIGHT] + [
    "Giải thích ngắn gọn vì sao trời có màu xanh.",
    "Write a Python function that returns the n-th Fibonacci number without recursion, with a docstring.",
    "Translate into Vietnamese: The warehouse closes at six, and every order after that ships the next morning.",
    "List the planets of the solar system in order from the sun, one per line, with one fact each."]
STREAMS = 4         # the server runs four requests at once (--sessions)
CHUNKS = 20         # pieces of an answer that have to arrive before it counts as "in the middle"
FREE_WITHIN = 10    # seconds after the end until the cards have to be empty
SLACK_MIB = 512     # a restarted server may use this much more of a card than the first one did
FAILURES = (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError)

missed = []


def miss(text):
    missed.append(text)
    client.say(f"MISSED {text}")


def body(question, tokens, **more):
    return {"model": MODEL, "messages": [{"role": "user", "content": question}], "max_tokens": tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, **more}


def ask(url, question, tokens, timeout):
    reply = client.request(url, CHAT, body(question, tokens), token=client.key(), timeout=timeout)
    if reply.status != 200:
        raise ValueError(f"HTTP {reply.status} {client.snip(reply.text, 200)}")
    return reply.json()["choices"][0]["message"]["content"] or ""


def right_once(url, timeout=60):
    """None when every question of RIGHT is answered right, else what went wrong and whether it was a wrong text."""
    for question, want in RIGHT:
        try:
            text = ask(url, question, 32, timeout)
        except FAILURES as e:
            return f"{type(e).__name__}: {client.snip(str(e), 160)}", False
        if want not in text:
            return f"wrong answer to {question!r}: {client.snip(text, 80)!r}", True
    return None


def wait_right(url, deadline):
    """Seconds until all of RIGHT are right, or None. A wrong text is a miss at once: waiting does not mend it."""
    began = time.monotonic()
    said = None
    while time.monotonic() - began < deadline:
        left = deadline - (time.monotonic() - began)
        said = right_once(url, max(1, min(60, left)))
        if said is None:
            return time.monotonic() - began
        if said[1]:
            break
        time.sleep(0.5)
    miss(f"no right answer within {deadline:g} s: {said[0] if said else 'not asked'}")
    return None


class Stream(threading.Thread):
    """One long answer. `pieces` grows while it runs; `end` says how it ended."""

    def __init__(self, url, number):
        super().__init__(daemon=True)
        self.url, self.number, self.pieces, self.end = url, number, 0, None
        self.finish = None

    def run(self):
        conn = None
        try:
            question = f"Tell a very long story about lighthouse number {self.number}, in many chapters."
            conn, reply = client.open_stream(self.url, CHAT, body(question, 30000, stream=True, ignore_eos=True),
                                             token=client.key(), timeout=120)
            if reply.status != 200:
                self.end = f"HTTP {reply.status}"
                return
            for raw in reply:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                if line.endswith("[DONE]"):
                    self.end = "done"
                    return
                chunk = json.loads(line[5:])
                if "error" in chunk:
                    self.end = "error event"
                    return
                self.pieces += 1
                for choice in chunk.get("choices") or []:
                    self.finish = choice.get("finish_reason") or self.finish
            self.end = "cut"
        except FAILURES as e:
            self.end = f"cut ({type(e).__name__})"
        finally:
            if conn:
                conn.close()


def in_the_middle(url, count, deadline=120):
    streams = [Stream(url, n) for n in range(count)]
    for s in streams:
        s.start()
    until = time.monotonic() + deadline
    while time.monotonic() < until:
        if all(s.pieces >= CHUNKS for s in streams):
            return streams
        if any(s.end for s in streams):
            break
        time.sleep(0.05)
    miss(f"the {count} long answers did not get going: {[(s.pieces, s.end) for s in streams]}")
    return None


def run(*command, timeout=60):
    done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        raise RuntimeError(f"{' '.join(command[:3])}: exit {done.returncode}: {client.snip(done.stderr.strip(), 200)}")
    return done.stdout.strip()


def cards(uuids):
    """{uuid: (MiB used, host pids on it)}"""
    out = {}
    for uuid in uuids:
        used = run("nvidia-smi", "-i", uuid, "--query-gpu=memory.used", "--format=csv,noheader,nounits")
        pids = run("nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader")
        out[uuid] = (int(used), {p.strip() for p in pids.splitlines() if p.strip()})
    return out


def inspect(name, what):
    return run("docker", "inspect", "-f", "{{" + what + "}}", name)


def state_of(name):
    return run("docker", "exec", name, "/opt/rllm/entrypoint.sh", "state")


def front(url):
    """What /health says about the second card, or None."""
    try:
        reply = client.request(url, "/health", timeout=5)
        return reply.json().get("front") if reply.status == 200 else None
    except FAILURES:
        return None


def kill(a):
    before, restarts, reading = cards(a.cards), int(inspect(a.container, ".RestartCount")), front(a.url)
    old = set().union(*(pids for _, pids in before.values()))
    client.say(f"DRILL kill: cards {show(before)}, front={reading}")
    if not old:
        return miss("the server has no process on the cards: nothing to compare with")
    streams = in_the_middle(a.url, 1)
    if not streams:
        return
    said = state_of(a.container)
    if not said.startswith("running pid="):
        return miss(f"the container is not running a server: {said}")
    # From inside: the server runs as another user than ours, and `docker kill` would count as a stop by
    # hand, after which docker does not start the container again.
    run("docker", "exec", a.container, "bash", "-c", f"kill -KILL {int(said.split('=')[1])}")
    killed = time.monotonic()
    client.say(f"DRILL kill -9 after {streams[0].pieces} pieces of an answer")
    streams[0].join(30)
    if streams[0].end is None or streams[0].end == "done":
        miss(f"the running answer ended as {streams[0].end}, not cut")
    took = wait_right(a.url, a.deadline)
    if took is None:
        return
    client.say(f"DRILL kill: right answer {time.monotonic() - killed:.1f} s after the kill (deadline {a.deadline:g} s)")
    if int(inspect(a.container, ".RestartCount")) != restarts + 1:
        miss(f"RestartCount went from {restarts} to {inspect(a.container, '.RestartCount')}, not up by one")
    after = cards(a.cards)
    client.say(f"DRILL kill: cards after {show(after)}, front={front(a.url)}")
    left = old & set().union(*(pids for _, pids in after.values()))
    if left:
        miss(f"processes of the killed server are still on the cards: {sorted(left)}")
    for uuid, (used, _) in after.items():
        if used > before[uuid][0] + SLACK_MIB:
            miss(f"card {uuid}: {used} MiB after the restart, {before[uuid][0]} before: something was left")
    if front(a.url) != reading:
        miss(f"the second card was {reading} before and is {front(a.url)} after")


def show(seen):
    return ", ".join(f"{uuid[:12]} {used} MiB {len(pids)} processes" for uuid, (used, pids) in seen.items())


def term(a):
    grace = int(inspect(a.container, ".Config.StopTimeout"))
    streams = in_the_middle(a.url, STREAMS)
    if not streams:
        return
    running = client.metric(a.url, "vllm:num_requests_running")
    client.say(f"DRILL term: {running} requests running, drain {a.drain:g} s, docker waits {grace} s")
    if running != STREAMS:
        miss(f"{running} requests are running, not {STREAMS}")
    began = time.monotonic()
    stop = subprocess.Popen(["docker", "stop", a.container], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    if stop.poll() is not None:
        miss("the server was gone before a new request could be tried")
    else:
        try:
            reply = client.request(a.url, CHAT, body("Hi", 4), token=client.key(), timeout=5)
            client.say(f"DRILL term: a new request after TERM got HTTP {reply.status}")
            if reply.status != 503:
                miss(f"a new request after TERM got HTTP {reply.status}")
        except FAILURES as e:
            client.say(f"DRILL term: a new request after TERM was refused ({type(e).__name__})")
    try:
        stop.wait(grace + 30)
    except subprocess.TimeoutExpired:
        stop.kill()
        return miss(f"docker stop did not end within {grace + 30} s")
    took = time.monotonic() - began
    code, oom = inspect(a.container, ".State.ExitCode"), inspect(a.container, ".State.OOMKilled")
    for s in streams:
        s.join(10)
    client.say(f"DRILL term: ended after {took:.1f} s with code {code}; answers "
               + ", ".join(f"{s.pieces} pieces {s.finish or ''} {s.end}" for s in streams))
    # The drain, a prompt or step under way, and the memory of the cards.
    if took > a.drain + 20:
        miss(f"the stop took {took:.1f} s, more than the drain of {a.drain:g} s and 20 s")
    if code != "0" or oom != "false":
        miss(f"the server ended with {code} (OOM {oom}), not 0: 137 means that docker had to kill it")
    if any(s.end is None for s in streams):
        miss("an answer still hangs after the end of the server")
    until = time.monotonic() + FREE_WITHIN
    while True:
        after = cards(a.cards)
        if not any(pids for _, pids in after.values()):
            break
        if time.monotonic() > until:
            miss(f"the cards are not empty {FREE_WITHIN} s after the end: {show(after)}")
            break
        time.sleep(0.5)
    client.say(f"DRILL term: cards after {show(after)}")


def parked(a):
    """The container parks with the code, without a 200 of /health on the way, a restart, or anything on the cards."""
    until, said = time.monotonic() + a.deadline, 'starting'
    while time.monotonic() < until and not said.startswith("parked"):
        if front(a.url) is not None:
            return miss("/health said 200: the server took requests")
        if inspect(a.container, ".State.Running") != "true":
            return miss(f"the container ended with {inspect(a.container, '.State.ExitCode')}")
        try:
            said = state_of(a.container)
        except RuntimeError:        # between an end and the next start
            said = "between two starts"
        time.sleep(0.2)
    client.say(f"DRILL parked: {said}")
    if not said.startswith(f"parked code={a.code} "):
        return miss(f"the server did not end for good with {a.code}: {said}")
    # Longer than docker waits before a first restart.
    time.sleep(a.watch)
    if front(a.url) is not None:
        miss("/health says 200 after the end of the server")
    if inspect(a.container, ".RestartCount") != "0" or not state_of(a.container).startswith("parked"):
        miss(f"the container was started again: RestartCount {inspect(a.container, '.RestartCount')}, {state_of(a.container)}")
    after = cards(a.cards)
    if any(pids for _, pids in after.values()):
        miss(f"the cards are not empty: {show(after)}")


def spoil(a):
    data = json.loads(Path(a.files[0]).read_text(encoding="utf-8"))
    data["answers"][0]["tokens"][0] += 1
    Path(a.files[1]).write_text(json.dumps(data), encoding="utf-8")


def answers(a):
    out = {}
    for question in FIXED:
        out[question] = ask(a.url, question, 256, 300)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    client.say(f"{len(out)} answers in {a.out}")


def compare(a):
    one, two = (json.loads(Path(p).read_text(encoding="utf-8")) for p in a.files)
    if set(one) != set(FIXED) or set(two) != set(FIXED):
        return miss("a file does not hold the fixed questions")
    for question in FIXED:
        if one[question] != two[question]:
            miss(f"different answers to {question!r}")
        elif not one[question].strip():
            miss(f"no answer to {question!r}")
    if not missed:
        client.say(f"SAME {len(FIXED)} answers")


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("right", "answers", "kill", "term", "parked"):
        p = sub.add_parser(name)
        p.add_argument("--url", required=True)
        p.add_argument("--deadline", type=float, default=300)
        if name in ("kill", "term", "parked"):
            p.add_argument("--container", required=True)
            p.add_argument("--cards", required=True, type=lambda t: [c for c in t.split(",") if c])
            p.add_argument("--drain", type=float, default=30)
        if name == "parked":
            p.add_argument("--code", type=int, required=True)
            p.add_argument("--watch", type=float, default=20, help="seconds to look for a restart")
        if name == "answers":
            p.add_argument("--out", required=True)
    for name in ("compare", "spoil"):
        sub.add_parser(name).add_argument("files", nargs=2)
    a = ap.parse_args(argv)
    try:
        if a.what == "right":
            took = wait_right(a.url, a.deadline)
            if took is not None:
                client.say(f"right answers after {took:.1f} s")
        else:
            {"answers": answers, "compare": compare, "kill": kill, "term": term, "parked": parked, "spoil": spoil}[a.what](a)
    except (RuntimeError, subprocess.TimeoutExpired, *FAILURES) as e:
        miss(f"{a.what} broke off: {type(e).__name__}: {client.snip(str(e), 300)}")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(client.guarded(main))
