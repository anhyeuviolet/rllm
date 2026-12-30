"""How much of the starts of earlier prompts a cap of the prefix cache keeps, for conversations of coding
agents. One server per cap;
cache-sweep.sh starts them one after another and calls this file.

python cache_sweep.py run CASES.json --cap GIB --out ROWS.jsonl [--url URL]
python cache_sweep.py report ROWS.jsonl

CASES.json is the soak.json of soak.py (its agent head and its pool of token IDs). The key of the service
comes from NINFER_KEY, as in soak.py. The loads, chosen and not measured from real use:

- agents3, agents4: that many conversations at once, each from 40K to 200K tokens in 10 turns.
- small4: four at once, from 20K to 110K in 10 turns.
- keep: 16 conversations of 80K read one after another, then asked again with 4K more, the newest
  first: how many come back from the cache.

A row is one request: its prompt, what the server says it took from the cache, the seconds to the first
token. `missed` is what an endless cache would have given and this one did not.
"""
import argparse
import json
import statistics
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import soak  # noqa: E402

BLOCK = 2048
ANSWER = 64


class Talk:
    """One conversation: a start of its own, then the pool from a place of its own, over and over."""

    def __init__(self, agent, number):
        pool = agent["pool"]
        at = number * 4999 % len(pool)
        self.line = agent["head"][:1] + pool[at:at + 40] + agent["head"][1:]
        self.pool, self.at, self.close = pool, at, agent["close"] + agent["after"]
        self.before = 0

    def prompt(self, length):
        body = list(self.line)
        at = self.at
        while len(body) < length - len(self.close):
            take = self.pool[at:at + length - len(self.close) - len(body)]
            body += take
            at = (at + len(take)) % len(self.pool)
        return body + self.close


def turn(args, rows, lock, load, talk, name, step, length):
    prompt = talk.prompt(length)
    got = soak.ask(args.url, prompt, ANSWER, step)
    usage = got["usage"] or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if got["status"] != 200 or got["error"] or not got["stamps"] or usage.get("prompt_tokens") != len(prompt):
        raise RuntimeError(f"{load} {name} turn {step}: {got['status']} {got['error']} {usage}")
    # The part before the close is what the next prompt shares, in whole blocks.
    best = talk.before // BLOCK * BLOCK
    talk.before = len(prompt) - len(talk.close)
    row = dict(cap=args.cap, load=load, talk=name, turn=step, prompt=len(prompt), cached=cached or 0, best=best,
               ttft=got["stamps"][0] - got["t"])
    with lock:
        rows.append(row)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def run(args):
    agent = json.loads(Path(args.cases).read_text())["agent"]
    rows, lock, number = [], threading.Lock(), 0
    for load, n, first, last in (("agents3", 3, 40_000, 200_000), ("agents4", 4, 40_000, 200_000),
                                 ("small4", 4, 20_000, 110_000)):
        failed = []

        def one(k, talk, load=load, first=first, last=last, failed=failed):
            try:
                for step in range(10):
                    turn(args, rows, lock, load, talk, k, step, first + (last - first) * step // 9)
            except Exception as e:
                failed.append(e)

        threads = [threading.Thread(target=one, args=(k, Talk(agent, number + k))) for k in range(n)]
        number += n
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if failed:
            raise failed[0]
    talks = [Talk(agent, number + k) for k in range(16)]
    for step, order in enumerate((range(16), range(15, -1, -1))):
        for k in order:
            turn(args, rows, lock, "keep", talks[k], k, step, 80_000 + 4_000 * step)
    print(f"SWEEP cap {args.cap}: {len(rows)} requests")


def report(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    print("| Cap, GiB | Load | Taken from the cache, of what could be | Requests that missed | s to first token, median / worst "
          "(turns 2 on) | s of waiting in all |")
    print("| ---: | --- | ---: | ---: | ---: | ---: |")
    for cap in sorted({r["cap"] for r in rows}, reverse=True):
        for load in ("agents3", "agents4", "small4", "keep"):
            later = [r for r in rows if r["cap"] == cap and r["load"] == load and r["turn"]]
            if not later:
                continue
            best, cached = sum(r["best"] for r in later), sum(min(r["cached"], r["best"]) for r in later)
            # Two blocks and more below the best: the last block or two may be left out by the marks of snapshots.
            missed = sum(r["cached"] < r["best"] - 8 * BLOCK for r in later)
            times = [r["ttft"] for r in later]
            print(f"| {cap:g} | {load} | {cached / best:.1%} | {missed} of {len(later)} | {statistics.median(times):.2f} / "
                  f"{max(times):.2f} | {sum(times):.1f} |")


def main():
    parser = argparse.ArgumentParser(prog="cache_sweep.py")
    modes = parser.add_subparsers(dest="mode", required=True)
    g = modes.add_parser("run")
    g.add_argument("cases")
    g.add_argument("--cap", type=float, required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--url", default="http://127.0.0.1:18082")
    modes.add_parser("report").add_argument("rows")
    args = parser.parse_args()
    if args.mode == "run":
        run(args)
    else:
        report(args.rows)


if __name__ == "__main__":
    main()
