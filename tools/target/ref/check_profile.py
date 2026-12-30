"""Validate the entire prefill and cached decode trace, or summarize CUDA stream time.

python check_profile.py GATE OUT check|time|native SIZE    # profile builds, on long_prompts.json
python check_profile.py live PLAIN.log LIVE.log SIZE ...   # rllm-long-digest without and with profile-live
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import long_states


def check(gate, out, mode, size):
    prompts = json.loads((gate / "long_prompts.json").read_text())
    prompt = next(p for p in prompts if p["name"] == "long_" + size)
    answer = json.loads((out / (size + ".json")).read_text())
    lines = (out / (size + ".log")).read_text().splitlines()
    n = len(prompt["ids"])
    if answer["prompt"] != prompt["ids"] or answer["text"].strip() != prompt["code"]:
        raise ValueError("prompt or passcode mismatch")
    chunks = [min(n - i, 2048) for i in range(0, n, 2048)]
    decode = len(answer["tokens"]) - 1
    marker = "BLOCK" if mode == "check" else "PROFILE"
    trace = [line for line in lines if line.startswith(marker + " ")]
    if decode < 1 or [int(line.split()[1]) for line in trace] != chunks + [1] * decode:
        raise ValueError("incomplete prefill or cached decode")
    if mode == "check":
        baseline = Path(__file__).with_name("long_blocks.sha256")
        expected = {name: digest for digest, name in
                    (line.split() for line in baseline.read_text().splitlines())}
        digest = hashlib.sha256("".join(line + "\n" for line in trace).encode()).hexdigest()
        if digest != expected[size]:
            raise ValueError(f"{size} block trace changed: {digest}")
        print(size, len(chunks), "prefill chunks and", decode, "cached steps match", digest)
    else:
        for label, rows in (("prefill", trace[:-decode]), ("decode", trace[-decode:])):
            totals = Counter()
            for line in rows:
                totals.update(json.loads(line.split(" ", 2)[2]))
            print(size, mode, label, "stream ms", dict(totals))
        print("prompt seconds", answer["prompt_seconds"], "tok/s", n / answer["prompt_seconds"])


def frames(log, sizes):
    """The frames of every prompt, from its start to its last step."""
    found, at = {}, None
    for line in log.read_text(encoding="utf-8").splitlines():
        kind, _, rest = line.partition(" ")
        if kind == "PROMPT":
            at = found.setdefault(rest.split()[0], [])
        elif kind == "LIVE" and at is not None:
            rows, report = rest.split(" ", 1)
            at.append((int(rows), json.loads(report)))
    for size in sizes:
        n = long_states.PROMPTS[size][0]
        want = [min(n - i, 2048) for i in range(0, n, 2048)] + [1] * (long_states.TOKENS - 1)
        if [rows for rows, _ in found.get(size, [])] != want:
            raise ValueError(f"{log}: incomplete frames of {size}")
    return found


def times(log):
    rows = (line.split(" ", 2) for line in log.read_text(encoding="utf-8").splitlines())
    return {r[1]: json.loads(r[2]) for r in rows if r[0] == "TIME"}


def table(title, rows, key, per):
    totals = Counter()
    for _, report in rows:
        totals.update(report[key])
    whole = sum(totals.values())
    print(f"{title}: {whole / per:.3f} ms")
    for label, ms in totals.most_common():
        print(f"  {label:16} {ms / per:10.3f} ms {100 * ms / whole:6.1f}%")
    return whole / per


def live(plain, timed, sizes):
    if long_states.read(plain, sizes) != long_states.read(timed, sizes):
        raise ValueError("the timed build gives other states or tokens")
    found, without, with_marks = frames(timed, sizes), times(plain), times(timed)
    for size in sizes:
        chunks, steps = found[size][:1 - long_states.TOKENS], found[size][1 - long_states.TOKENS:]
        # Reading the events of a step is over before the next one, and is not part of it.
        step_ms = [t - f["read_ms"] for t, (_, f) in zip(with_marks[size]["step_ms"], steps)]
        # The first step follows the digest of the state and is several times slower, and the plain
        # build records its graph in it. Wall times and tables are both means over the others.
        first, steps = (without[size]["step_ms"][0], step_ms[0]), steps[1:]
        for name, rows, per, before, after in (
            ("prompt", chunks, 1, without[size]["prompt_seconds"] * 1e3, with_marks[size]["prompt_seconds"] * 1e3),
            ("step", steps, len(steps), mean(without[size]["step_ms"][1:]), mean(step_ms[1:])),
        ):
            over = after / before - 1
            use = "within 5%" if abs(over) <= 0.05 else "over 5%: use the tables for ranking only"
            if name == "step":
                print(f"{size} step: means over {per} steps. The first one, right after the digest, is left out "
                      f"({first[0]:.3f} ms plain, {first[1]:.3f} ms timed)")
            print(f"== {size} {name}: wall {before:.3f} ms plain, {after:.3f} ms timed, {over:+.1%}, {use}")
            table(f"{size} {name}, main stream", rows, "main", per)
            table(f"{size} {name}, aux stream", rows, "aux", per)
            # While a prompt is read the queue of commands is full, and the host waits for the card.
            if name == "step":
                print(f"{size} step, host launching: {sum(f['host_ms'] for _, f in rows) / per:.3f} ms")
    print("LIVE PROFILE OK")


if __name__ == "__main__":
    if sys.argv[1] == "live":
        live(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
    else:
        check(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
