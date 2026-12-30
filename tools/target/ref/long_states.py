"""Prompts and recorded states of rllm-long-digest.

python long_states.py prompts GATE OUT.json [SIZE ...]
python long_states.py record LOG LOG           # two runs that have to agree
python long_states.py check LOG [BASELINE]     # against the states of the KV format that ran
python long_states.py recorded [FORMAT]        # code 2 when that format has none yet
python long_states.py baseline [FORMAT]        # the name of its file
python long_states.py same LOG LOG             # two runs with --store, one card and two

Every KV format has states of its own: long_states.sha256 for BF16, long_states.fp8.sha256 for
FP8. A log says which format ran ("KV FORMAT fp8"). One that says nothing is of BF16.

The three prompts of the second gate, long_64k, long_16k and long_4k, stand one after the other
and repeat. A prompt is the start of that text, cut to its length, so it may end anywhere. The
gate data has checksums of its own (gate.sha256), and so does every prompt here.

Codes: 1 the run itself is wrong, 2 nothing is recorded yet, 3 only the recorded states differ,
4 two runs of the same program differ.
"""
import array
import hashlib
import json
import re
import sys
from pathlib import Path

# Length, then SHA-256 of the IDs as little-endian u32.
PROMPTS = {
    "88k": (87893, "ffdba4adec96d60d41b3d9a200ee857dd96cbad181b7f32d09af68e59fe646f6"),
    "220k": (220000, "9652c30cabcd1c1c0fdaff2ee0fcfe74bf3db833226f92bc6a895eb5ec877a12"),
    "255k": (255000, "f84a78bd7400d57ffb7191d7b5a40af3f82a894d2f376fd06539337560358f0c"),
}
TOKENS = 64


def baseline(kv_format="bf16"):
    """The file with the states of a KV format. That of BF16 keeps the name it had before formats."""
    if not re.fullmatch(r"[a-z0-9]+", kv_format):
        raise ValueError(f"not a KV format: {kv_format!r}")
    return Path(__file__).with_name("long_states.sha256" if kv_format == "bf16" else f"long_states.{kv_format}.sha256")


BASELINE = baseline()


def stop(code, text):
    print(text, file=sys.stderr)
    sys.exit(code)


def prompts(gate, sizes=tuple(PROMPTS)):
    rows = {p["name"]: p["ids"] for p in json.loads((gate / "long_prompts.json").read_text(encoding="utf-8"))}
    text = rows["long_64k"] + rows["long_16k"] + rows["long_4k"]
    cases = []
    for size in sizes:
        length, digest = PROMPTS[size]
        ids = (text * (length // len(text) + 1))[:length]
        words = array.array("I", ids)
        if sys.byteorder != "little":
            words.byteswap()
        if hashlib.sha256(words.tobytes()).hexdigest() != digest:
            raise ValueError(f"the {size} prompt is not the one whose states are recorded")
        cases.append([size, ids])
    return cases


def read(log, sizes=tuple(PROMPTS)):
    """The states and the tokens of a complete run over exactly these sizes."""
    lines = log.read_text(encoding="utf-8").splitlines()
    if "LONG DIGEST OK" not in lines:
        raise ValueError(f"{log}: the run did not end well")
    rows = [line.split(" ", 2) for line in lines]
    want = [f"tokens={PROMPTS[s][0]} sha256={PROMPTS[s][1]}" for s in sizes]
    if [r[1:] for r in rows if r[0] == "PROMPT"] != [list(p) for p in zip(sizes, want)]:
        raise ValueError(f"{log}: other prompts than expected")
    states = [(name, digest) for kind, digest, name in (r for r in rows if r[0] == "STATE")]
    if [name for name, _ in states] != [f"{s}.{at}" for s in sizes for at in ("read", "decoded")]:
        raise ValueError(f"{log}: missing states")
    tokens = {r[1]: json.loads(r[2]) for r in rows if r[0] == "TOKENS"}
    if list(tokens) != list(sizes) or any(len(t) != TOKENS for t in tokens.values()):
        raise ValueError(f"{log}: missing tokens")
    return dict(states), tokens


def kv_format(log):
    """The KV format of a run."""
    found = {line[len("KV FORMAT "):] for line in log.read_text(encoding="utf-8").splitlines()
             if line.startswith("KV FORMAT ")}
    if len(found) > 1:
        raise ValueError(f"{log}: more than one KV format")
    return found.pop() if found else "bf16"


def pattern(log):
    """What the run filled the KV pages with before it used them."""
    found = [line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("POISON ")]
    if len(found) != 1:
        raise ValueError(f"{log}: the KV pages were not filled")
    return found[0]


def recorded(path=BASELINE):
    if not path.exists():
        stop(2, f"{path.name} does not exist: no states are recorded yet. Run long-digest.sh <GPU UUID> "
                "record on the main card, in that KV format, and commit what it prints.")
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines()]
    return {name: digest for digest, name in rows}


def record(first, second):
    """The text of the file of states."""
    one, two = read(first), read(second)
    if kv_format(first) != kv_format(second):
        raise ValueError("the two runs are of different KV formats")
    if pattern(first) == pattern(second):
        raise ValueError("both runs filled the KV pages alike")
    if one != two:
        names = [n for n in one[0] if one[0][n] != two[0][n]] + [f"{s} tokens" for s in one[1] if one[1][s] != two[1][s]]
        stop(4, f"TWO RUNS DIFFER, nothing to record: {', '.join(names)}")
    return "".join(f"{digest}  {name}\n" for name, digest in one[0].items())


def check(log, path=None):
    """Against the states of the format that ran, so that no run is held to those of another."""
    kind = kv_format(log)
    path = path or baseline(kind)
    expected = recorded(path)
    states, _ = read(log)
    if expected.keys() != states.keys():
        raise ValueError(f"{path}: does not hold the states of {', '.join(states)}")
    changed = [name for name in states if states[name] != expected[name]]
    for name in changed:
        print(f"{name} was {expected[name]}, is {states[name]}")
    if changed:
        stop(3, "ONLY THE STATE BASELINE FAILED")
    print(f"LONG STATES OK {len(states)} {kind}")


# What two runs with --store must agree on, one card and two.
SAME = ("PROMPT", "STATE", "TOKENS", "STORE", "TAIL")


def same(first, second):
    """0 when both runs end well, are of one KV format, have tails, and print the same lines of
    SAME in the same order; 3 with what differs."""
    lines = []
    for log in (first, second):
        text = log.read_text(encoding="utf-8").splitlines()
        if "LONG DIGEST OK" not in text:
            stop(1, f"{log}: the run did not end well")
        lines.append([line for line in text if line.split(" ", 1)[0] in SAME])
    if kv_format(first) != kv_format(second):
        stop(1, "the two runs are of different KV formats")
    if not any(line.startswith("TAIL ") for line in lines[0]):
        stop(1, f"{first}: no TAIL lines, was it run with --store?")
    differ = [f"{a!r} against {b!r}" for a, b in zip(*lines) if a != b]
    if len(lines[0]) != len(lines[1]):
        differ.append(f"{len(lines[0])} lines against {len(lines[1])}")
    if differ:
        print(f"STORE RUNS DIFFER: {len(differ)} lines")
        for what in differ:
            print(f"  {what}")
        stop(3, "the two runs through the prefix store differ")
    print(f"STORE RUNS SAME {len(lines[0])} lines {kv_format(first)}")


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "prompts":
        sizes = args[2:] or list(PROMPTS)
        Path(args[1]).write_text(json.dumps(prompts(Path(args[0]), sizes)), encoding="utf-8")
    elif mode == "record":
        print(record(*map(Path, args)), end="")
    elif mode == "check":
        check(*map(Path, args))
    elif mode == "recorded":
        recorded(baseline(*args))
    elif mode == "baseline":
        print(baseline(*args).name)
    elif mode == "same":
        same(*map(Path, args))
    else:
        sys.exit(__doc__)
