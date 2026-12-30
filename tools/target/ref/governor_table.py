"""A new table of times for the depth governor (crates/rllm-runtime/src/governor.rs) from measured rounds.

python governor_table.py LOG... [--least N] [--case NAME]

A LOG is any mix of
    run.log of mtp-speed.sh         its lines CELL: rounds of a depth that was forced on every session, on the
                                    same prompts. The right source: every depth is there, on one kind of prompt
    the log of rllm-server          its lines MTP ROUNDS at the stop: what the governor chose to run. Many rounds,
                                    but mixes that it never chose are missing, and one that it chose only for
                                    short prompts stands beside one that it chose for long ones

Printed: what was found for each mix beside the table that ran, the mixes without N rounds (default 100), and
the constants PLAIN, WINDOWS (by sessions: tokens drafted and milliseconds) and DRAFT in Rust. A mix in both
kinds of line is taken from CELL; --case takes only the cells of one case, such as 86K. Rounds beside the reading of a prompt are left out: the governor learns no
time from them.

The constants printed go into governor.rs by hand. The exit code is 1 while a mix that the table
needs is missing: then nothing is printed for Rust.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROUNDS = re.compile(r"MTP ROUNDS sessions (\d+) drafting (\d+) steps (\d+) drafts (\d+): (\d+) rounds, drafts ([\d.]+) ms, "
                    r"the rest ([\d.]+) ms; the tables ([\d.]+) and ([\d.]+) ms")
SESSIONS, DEPTH = (1, 2, 3, 4), 3


def read(lines, case=None):
    """{(sessions, drafting, steps, drafts): [source, rounds, ms of the drafts, ms of the rest]} of a log."""
    found = {}
    for text in lines:
        if text.startswith("CELL "):
            cell = json.loads(text[5:])
            mean, n, depth = cell["round_ms_mean"], cell["sessions"], cell["depth"]
            if case and cell["name"] != case or not cell["rounds_timed"] or mean["all"] is None:
                continue
            key = n, n if depth else 0, depth, n * depth
            draft = mean["draft"] if depth else 0.
            add(found, key, "CELL", cell["rounds_timed"], draft, mean["all"] - draft)
        elif got := ROUNDS.search(text):
            *key, rounds = map(int, got.groups()[:5])
            draft, rest = map(float, got.groups()[5:7])
            add(found, tuple(key), "ROUNDS", rounds, draft, rest)
    return found


def add(found, key, source, rounds, draft, rest):
    """Takes rounds in: with those of the same source as one mean, in place of those of a worse one."""
    old = found.get(key)
    if old and old[0] != source:
        if old[0] == "CELL":
            return
        old = None
    if old:
        all_of = old[1] + rounds
        draft = (old[2] * old[1] + draft * rounds) / all_of
        rest = (old[3] * old[1] + rest * rounds) / all_of
        rounds = all_of
    found[key] = [source, rounds, draft, rest]


def windows(found, least):
    """{sessions: {tokens drafted: ms without the drafts}}: of the mixes with as many tokens, CELL before
    ROUNDS, then the one with the most rounds."""
    best = {}
    for (n, _, _, drafts), (source, rounds, _, rest) in found.items():
        weight = source == "CELL", rounds
        if rounds >= least and weight > best.get((n, drafts), ((False, 0), 0))[0]:
            best[n, drafts] = weight, rest
    out = {}
    for (n, drafts), (_, rest) in sorted(best.items()):
        out.setdefault(n, {})[drafts] = rest
    return out


def missing(table):
    """The mixes that the table needs: a plain step and every depth for all, with 1 to 4 sessions."""
    return [(n, n * depth) for n in SESSIONS for depth in range(DEPTH + 1) if n * depth not in table.get(n, {})]


def fit_drafts(found, least):
    """(ms, ms a step, ms a token) of the drafts, by least squares over the mixes, each of the same weight."""
    points = [((1., steps, drafts), draft) for (_, _, steps, drafts), (_, rounds, draft, _) in found.items() if steps and rounds >= least]
    rows = [[sum(x[i] * x[j] for x, _ in points) for j in range(3)] + [sum(x[i] * y for x, y in points)] for i in range(3)]
    for i in range(3):
        pivot = max(range(i, 3), key=lambda k: abs(rows[k][i]))
        rows[i], rows[pivot] = rows[pivot], rows[i]
        if abs(rows[i][i]) < 1e-9:
            raise ValueError("too few kinds of drafts to fit their time")
        for k in range(3):
            if k != i:
                by = rows[k][i] / rows[i][i]
                rows[k] = [a - by * b for a, b in zip(rows[k], rows[i])]
    fit = [rows[i][3] / rows[i][i] for i in range(3)]
    return fit, max(abs(sum(a * b for a, b in zip(fit, x)) - y) for x, y in points)


def report(paths, least, case=None, out=print):
    texts = (text for path in paths for text in Path(path).read_text(encoding="utf-8", errors="replace").splitlines())
    found = read(texts, case)
    if not found:
        out("no lines CELL or MTP ROUNDS")
        return 1
    out("| Sessions | Drafting | Steps | Tokens | From | Rounds | Drafts, ms | The rest, ms |\n| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |")
    for (n, drafting, steps, drafts), (source, rounds, draft, rest) in sorted(found.items()):
        few = "" if rounds >= least else " (too few)"
        out(f"| {n} | {drafting} | {steps} | {drafts} | {source} | {rounds}{few} | {draft:.3f} | {rest:.3f} |")
    table = windows(found, least)
    lacks = missing(table)
    if lacks:
        out(f"NO TABLE: fewer than {least} rounds for (sessions, tokens drafted) " + ", ".join(map(str, lacks)))
        return 1
    fit, off = fit_drafts(found, least)
    # More drafts only take longer: the search of the governor ends at the first that is too dear.
    for n in SESSIONS:
        times = [table[n][drafts] for drafts in sorted(table[n])]
        if times != sorted(times):
            out(f"LOOK AT THE ROUNDS of {n} sessions: more drafts took less time, {times}")
            return 1
    out("\n// PLAIN, 1 to 4 sessions (8 and 16 stay as they are)")
    out(", ".join(f"({n}, {table[n][0]:.2f})" for n in SESSIONS))
    out("// WINDOWS, by sessions: tokens drafted and milliseconds without the drafts")
    for n in SESSIONS:
        out("&[" + ", ".join(f"({drafts}, {ms:.2f})" for drafts, ms in table[n].items() if drafts) + "],")
    out(f"// DRAFT, within {off:.2f} ms of every mix\n[{', '.join(f'{x:.3f}' for x in fit)}]")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="governor_table.py")
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--least", type=int, default=100)
    parser.add_argument("--case")
    args = parser.parse_args()
    sys.exit(report(args.logs, args.least, args.case))
