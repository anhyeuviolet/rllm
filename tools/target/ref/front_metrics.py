"""Does /metrics of a server with a second card count every request that
the tools sent, each once, and for the reason the tools expect?

python front_metrics.py check FROM.txt END.txt [--requests N] [--sent SENT.jsonl] [--turns TURNS.json] [--rest-chunks R]

FROM.txt and END.txt are /metrics of one server process, taken after it was ready and before it
stopped: what the server read before the first request of the tools (its own read at the start)
does not count. SENT.jsonl has a line for every request of speed.py and batch_speed.py (--sent),
TURNS.json the conversation that multi_turn.py --replay sent, with nothing cached. A request:

- with the header X-Rllm-Front: off      passed_by{why="off"}
- with nothing cached, of 4,096 tokens or fewer        passed_by{why="short"}
- with nothing cached and longer                       front_prompts_total
- with cached tokens                                   front_prompts_total when the rest goes through
                                                       the pipe (seeding, R chunks or more),
                                                       passed_by{why="restored_short"} when not
- read between two chunks of another prompt, without   passed_by{why="between"}, whatever it would have
  the header (rllm-server --read-order between)        been alone

R is the threshold of seeding that the runtime holds. With --rest-chunks R the restored
requests are counted exactly; without it any split between the two is taken, and that is said.
The tools do not know which of their requests went between: so many may be missing from the other
counts, but no more than the engine says it read between (rllm:prompts_read_between_total, which also
counts those that were off the front anyway). dead must not grow: no request here spoils the front. A prompt that the peer card refused for want
of room counts with those that were to go through the pipe, and is said. Exit code 1
with what differs.

The reasons `cancelled` and `reviving` count among those
past the pipe; the tools of speed give neither. rllm:front_state has its nine labels and exactly
one at 1, at both ends, and at the end the one of --state (default live). No counter front_*_total
falls. The equality is judged only when quiet: END must show no request running or waiting. Without
--sent and --turns (server.sh api keeps no list of its requests) the prompts through the pipe and
past it have to equal the requests that the server opened (its count of the stage "queue"), and no
more opened than ended (finished, failed, cancelled). With --requests the sum must also equal
the count of the clients.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

BLOCK = 2048
PROMPTS = "rllm:front_prompts_total"
PASSED = "rllm:front_passed_by_total"
# PassedBy::ALL of crates/rllm-runtime/src/model/front.rs, in its order.
REASONS = ("short", "restored_short", "refused", "dead", "off", "cancelled", "reviving", "between")
# Those that a server from before them has no line for. It passes no prompt by for such a reason, so a line
# that is not there says 0. A line of any other reason has to be there.
ADDED = ("between",)
# What the engine itself counts of them. A server without this line read none.
BETWEEN = "rllm:prompts_read_between_total"
# FrontState::ALL of the same file.
STATE = "rllm:front_state"
STATES = ("live", "off", "absent", "busy", "too_small", "failed", "dead", "hung", "reviving")
# Gauges that are 0 when no request runs: the equality is judged only then.
QUIET = ("vllm:num_requests_running", "vllm:num_requests_waiting")
# Requests that ended in the server, by how, and those that opened (metrics.rs, Stage::Queue): the
# count of the requests when the tools kept no list of them.
SEEN = ("rllm:requests_finished_total", "rllm:requests_failed_total", "rllm:requests_cancelled_total")
OPENED = "rllm:request_stage_seconds_count"
OPENED_KEY = (OPENED, (("stage", "queue"),))
SAMPLE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)$')
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')
# Labels that the server puts on every line (metrics.rs): one engine and one model, so they say
# nothing here, and a lookup by the other labels must not depend on them.
EVERY_LINE = ("engine", "model_name")


def parse(text):
    """{(name, ((label, value), ...)): value} of an exposition of /metrics, without EVERY_LINE."""
    found = {}
    for line in text.splitlines():
        match = SAMPLE.match(line.strip())
        if match and not line.startswith("#"):
            name, labels, value = match.groups()
            pairs = [(k, v) for k, v in LABEL.findall(labels or "") if k not in EVERY_LINE]
            key = name, tuple(sorted(pairs))
            if key in found:
                raise ValueError(f"{name}{labels} twice in /metrics")
            found[key] = float(value)
    return found


def rows_of(sent, turns):
    rows = []
    if sent:
        rows += [json.loads(line) for line in Path(sent).read_text(encoding="utf-8").splitlines() if line.strip()]
    if turns:
        # Replayed to a server that keeps nothing: nothing cached, whatever the recording found.
        rows += [dict(tool="turns", front="on", prompt=t["got"]["prompt"], cached=0)
                 for t in json.loads(Path(turns).read_text(encoding="utf-8"))]
    return rows


def check(before, after, rows, rest_chunks=None, state="live", listed=True, requests=None):
    """What differs, as text. Prints the counts. `listed`: `rows` is the list of every request of
    the tools. Without it the server counts the requests that opened."""
    start, end = parse(before), parse(after)
    wrong = []
    if (PROMPTS, ()) not in end:
        return [f"/metrics has no {PROMPTS}"]

    def grown(name, labels=()):
        return end.get((name, labels), 0) - start.get((name, labels), 0)

    # The state of the front, one label at 1, at both ends; that of the end is what was asked.
    for when, found in (("ready", start), ("end", end)):
        states = {dict(labels).get("state"): value for (name, labels), value in found.items() if name == STATE}
        if not states:
            if found is end:
                wrong.append(f"/metrics has no {STATE}")
            continue
        unknown = sorted(set(states) - set(STATES), key=str)
        if unknown:
            wrong.append(f"{STATE} at the {when}: labels that the interface does not name: {unknown}")
        up = [s for s, v in states.items() if v == 1]
        if len(up) != 1 or any(v not in (0, 1) for v in states.values()):
            wrong.append(f"{STATE} at the {when}: {len(up)} labels at 1, {states}")
        elif found is end and up[0] != state:
            wrong.append(f"{STATE} is {up[0]} at the end, expected {state}")
    # No counter of the front falls in a process, across a revival too.
    fell = sorted(f"{name}{dict(labels)}" if labels else name for (name, labels), value in start.items()
                  if name.startswith("rllm:front_") and name.endswith("_total") and end.get((name, labels), value) < value)
    if fell:
        wrong.append(f"counters that fell: {fell}")
    # The equality holds only when no request runs.
    busy = {name: end.get((name, ())) for name in QUIET if end.get((name, ()))}
    if busy:
        wrong.append(f"not quiet at the end: {busy}")
    reasons = {}
    for (name, labels), _ in end.items():
        if name == PASSED:
            why = dict(labels).get("why")
            reasons[why] = grown(name, labels)
    unknown = sorted(set(reasons) - set(REASONS), key=str)
    if unknown:
        wrong.append(f"reasons that this file does not name: {unknown}")
    # Or any prompt that the front should have had could pass for one read between.
    if reasons.get("between", 0) > grown(BETWEEN):
        wrong.append(f"passed_by between {reasons['between']:g}, but the engine read {grown(BETWEEN):g} between "
                     f"({BETWEEN})")
    piped = grown(PROMPTS)
    front = piped + sum(reasons.values())
    if requests is not None:
        print(f"FRONT METRICS clients sent {requests} requests, the front counted {front:g}")
        if front != requests:
            wrong.append(f"{front:g} prompts through the pipe or past it, {requests} requests sent by the clients")
    if not listed:
        # No list of the requests sent: the server counts them. Every request it took counts once in
        # the stage "queue" when it opens (served.rs open_request; not the warm-up of the server,
        # which has no clock, nor a request that ended while it waited); every one that opens is
        # counted by the front, once, through the pipe or past it. Each ended, finished, failed or
        # cancelled: no more opened than ended.
        missing = [n for n in SEEN if (n, ()) not in end] + [f"{OPENED}{{stage=\"queue\"}}"] * (OPENED_KEY not in end)
        seen = sum(grown(name) for name in SEEN)
        opened = end.get(OPENED_KEY, 0) - start.get(OPENED_KEY, 0)
        print(f"FRONT METRICS front_prompts={piped:g} " + " ".join(f"{why}={reasons.get(why, 0):g}" for why in REASONS)
              + f" | front_tokens={grown('rllm:front_tokens_total'):g} | requests that opened in the server "
              f"(stage queue)={opened:g}, that ended (finished, failed, cancelled)={seen:g}")
        if requests is None:
            print("FRONT METRICS the count is the server's own, not checked against the clients")
        if missing:
            wrong.append(f"/metrics has no {', '.join(missing)}: the requests of the server cannot be counted")
        else:
            if front != opened:
                wrong.append(f"{piped:g} prompts through the pipe and {sum(reasons.values()):g} past it, "
                             f"{opened:g} requests opened in the server")
            if opened > seen:
                wrong.append(f"{opened:g} requests opened in the server, only {seen:g} ended")
        if reasons.get("dead", 0):
            wrong.append(f"passed_by dead {reasons['dead']:g}, expected 0")
        if end.get(("rllm:front_up", ())) != 1:
            wrong.append(f"rllm:front_up is {end.get(('rllm:front_up', ()))} at the end")
        return wrong
    off = sum(r["front"] == "off" for r in rows)
    on = [r for r in rows if r["front"] != "off"]
    short = sum(not r["cached"] and r["prompt"] <= 2 * BLOCK for r in on)
    fresh = sum(not r["cached"] and r["prompt"] > 2 * BLOCK for r in on)
    restored = [r for r in on if r["cached"]]
    # A rest of two chunks or fewer never goes through the pipe.
    eligible = [r for r in restored if r["prompt"] - r["cached"] > 2 * BLOCK]
    if rest_chunks is not None:
        eligible = [r for r in eligible if math.ceil((r["prompt"] - r["cached"]) / BLOCK) >= rest_chunks]
    print(f"FRONT METRICS requests={len(rows)} off={off} short={short} fresh_long={fresh} restored={len(restored)} "
          f"restored_long={len(eligible)} | front_prompts={piped:g} "
          + " ".join(f"{why}={reasons.get(why, 0):g}" for why in REASONS)
          + f" | front_tokens={grown('rllm:front_tokens_total'):g} "
          f"seeded_tokens={grown('rllm:front_seeded_tokens_total'):g} fell_back={grown('rllm:front_fell_back_total'):g}")
    if front != len(rows):
        wrong.append(f"{piped:g} prompts through the pipe and {sum(reasons.values()):g} past it, "
                     f"{len(rows)} requests sent")
    # The tools of speed cancel nothing and kill no front.
    for why, want in (("off", off), ("dead", 0), ("cancelled", 0), ("reviving", 0)):
        if reasons.get(why, 0) != want:
            wrong.append(f"passed_by {why} {reasons.get(why, 0):g}, expected {want}")
    # Those read between two chunks of another are missing from the counts below: first from the short
    # ones, and what is left of them (`longer`) from those that were to go through the pipe or restored.
    between = reasons.get("between", 0)
    missing = short - reasons.get("short", 0)
    if not 0 <= missing <= between:
        wrong.append(f"passed_by short {reasons.get('short', 0):g}, expected {short}"
                     + (f" less at most {between:g} read between" if between else ""))
    longer = between - min(max(missing, 0), between)
    # The peer card may refuse a prompt for want of room and stay alive: that prompt was
    # one to go through the pipe, and reads on one card instead.
    refused = reasons.get("refused", 0)
    if refused:
        print(f"FRONT METRICS NOTE the peer card refused {refused:g} prompts that were to go through the pipe")
    piped += refused
    seeded = piped - fresh
    if rest_chunks is None:
        print(f"FRONT METRICS the threshold of seeding was not given: {seeded:g} of {len(restored)} restored "
              f"requests through the pipe is taken if it lies between 0 and {len(eligible)}")
        if not -longer <= seeded <= len(eligible):
            wrong.append(f"{piped:g} prompts through the pipe, {fresh} fresh long ones and at most "
                         f"{len(eligible)} restored ones expected")
    elif not len(eligible) - longer <= seeded <= len(eligible):
        wrong.append(f"{piped:g} prompts through the pipe, expected {fresh} fresh and {len(eligible)} restored"
                     + (f" less at most {longer:g} read between" if longer else ""))
    if reasons.get("restored_short", 0) != len(restored) - max(seeded + longer, 0):
        wrong.append(f"passed_by restored_short {reasons.get('restored_short', 0):g}, expected "
                     f"{len(restored) - max(seeded + longer, 0):g}")
    if end.get(("rllm:front_up", ())) != 1:
        wrong.append(f"rllm:front_up is {end.get(('rllm:front_up', ()))} at the end")
    return wrong


def main(argv):
    parser = argparse.ArgumentParser(prog="front_metrics.py")
    modes = parser.add_subparsers(dest="mode", required=True)
    one = modes.add_parser("check")
    one.add_argument("before", type=Path)
    one.add_argument("after", type=Path)
    one.add_argument("--sent", type=Path)
    one.add_argument("--requests", type=int, help="number of requests sent by the clients")
    one.add_argument("--turns", type=Path)
    one.add_argument("--rest-chunks", type=int)
    one.add_argument("--state", choices=STATES, default="live")
    a = parser.parse_args(argv)
    rows = rows_of(a.sent, a.turns)
    wrong = check(a.before.read_text(encoding="utf-8"), a.after.read_text(encoding="utf-8"), rows, a.rest_chunks,
                  a.state, listed=bool(a.sent or a.turns), requests=a.requests)
    if wrong:
        print("FRONT METRICS MISSED: " + "; ".join(wrong))
        return 1
    print("FRONT METRICS OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
