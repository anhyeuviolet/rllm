"""What the rows of a round with drafts cost, part by part.

python round_profile.py cases VERSUS.json CASES.json    # the coding agents of versus.py as cases of mtp-speed.sh
python round_profile.py report PLAIN.log LIVE.log

Both logs are run.log of mtp-speed.sh with the same cases and flags, LIVE.log of the build with profile-live. A window
of the live build is a line LIVE whose main stream begins with `window_upload`; one without is a plain step, of
a depth of 0 or of a session that has its last tokens. The rows of a window are the sessions and their drafts.

Printed for each number of rows: the milliseconds of every label, beside those of the numbers before. Then a check,
TABLES OK or MISSED: the main stream and what the host did before it (`fill_ms`), against the part `window` of the plain build, which has
both and runs the same kernels as a recorded graph. Where the host took nearly as long to launch the kernels as the
main stream to run them, the card may have waited for it, and the row is marked: a graph has no such wait. The
marks and launches one by one cost time, so past 5% the tables are good for ranking only: exit code 3. It is 1 when
there is no table, or a number of rows is missing in it.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

LEAST, CLOSE, HOST_BOUND = 50, .05, .9


def agents(cases):
    """The cases of versus.py with several coding agents at once, as rllm-mtp-speed reads them."""
    return [dict(name=c["name"], prompts=c["prompts"], max_tokens=c["max_tokens"], ignore_end=True)
            for c in cases if c["kind"] == "many" and c["set"] == "agent"]


def windows(lines):
    """{rows: [the frames of the windows]} without the first of each: its kernels may be loaded in it."""
    found = {}
    for line in lines:
        # rllm-cuda has a line LIVE of its own: `LIVE gpu=...`, what is free on the card.
        if re.match(r"LIVE \d+ \{", line):
            _, rows, report = line.split(" ", 2)
            report = json.loads(report)
            if "window_upload" in report["main"]:
                found.setdefault(int(rows), []).append(report)
    return {rows: frames[1:] for rows, frames in sorted(found.items())}


def plain(lines):
    """{rows: ms of the window} of the cells of the plain build, by their rounds."""
    sums = {}
    for line in lines:
        if line.startswith("CELL "):
            cell = json.loads(line[5:])
            ms, n = cell["round_ms_mean"]["window"], cell["rounds_timed"]
            if cell["depth"] and n and ms is not None:
                rows = cell["sessions"] * (cell["depth"] + 1)
                one = sums.setdefault(rows, [0., 0])
                one[0] += ms * n
                one[1] += n
    return {rows: ms / n for rows, (ms, n) in sums.items()}


def means(frames, side):
    total = Counter()
    for frame in frames:
        total.update(frame[side])
    return {label: ms / len(frames) for label, ms in total.items()}


def show(title, by):
    rows = list(by)
    labels = sorted({label for part in by.values() for label in part}, key=lambda label: -by[rows[-1]].get(label, 0.))
    print(f"\n{title}\n| ms | " + " | ".join(f"{n} rows" for n in rows) + " |\n| --- |" + " ---: |" * len(rows))
    for label in labels:
        print(f"| {label} | " + " | ".join(f"{by[n].get(label, 0.):.3f}" for n in rows) + " |")
    print("| all | " + " | ".join(f"{sum(by[n].values()):.3f}" for n in rows) + " |")


def report(plain_lines, live_lines):
    found = {rows: frames for rows, frames in windows(live_lines).items() if len(frames) >= LEAST}
    without = plain(plain_lines)
    if not found or not without:
        print("ROUND PROFILE NOT MADE: no windows in the one log or no cells with drafts in the other")
        return 1
    main = {rows: means(frames, "main") for rows, frames in found.items()}
    show("Main stream", main)
    show("Second stream", {rows: means(frames, "aux") for rows, frames in found.items()})
    print("\n| Rows | Windows | Main stream, ms | Host before it, ms | Plain window, ms | Change | Host launching, ms |\n|" + " ---: |" * 7)
    far, missing = [], [rows for rows in without if rows not in found]
    for rows, frames in found.items():
        card = sum(main[rows].values())
        fill, host = (sum(f[k] for f in frames) / len(frames) for k in ("fill_ms", "host_ms"))
        plain_ms = change = "-"
        if rows in without:
            by = (card + fill) / without[rows] - 1
            plain_ms, change = f"{without[rows]:.3f}", f"{by:+.1%}"
            if abs(by) > CLOSE:
                far.append(rows)
        mark = " (the card may have waited)" if host > HOST_BOUND * card else ""
        print(f"| {rows} | {len(frames)} | {card:.3f} | {fill:.3f} | {plain_ms} | {change} | {host:.3f}{mark} |")
    if missing:
        print(f"TABLES MISSED: too few windows of {missing} rows")
    elif far:
        print(f"TABLES MISSED: more than {CLOSE:.0%} off at {far} rows; the tables are for ranking only")
    else:
        print("TABLES OK")
    return 1 if missing else 3 if far else 0


def main(mode, first, second):
    if mode == "cases":
        found = agents(json.loads(Path(first).read_text(encoding="utf-8"))["cases"])
        if not found:
            raise ValueError(f"{first}: no case of several coding agents")
        Path(second).write_text(json.dumps(found), encoding="utf-8")
        print("cases", [(c["name"], [len(p) for p in c["prompts"]], c["max_tokens"]) for c in found])
        return 0
    if mode != "report":
        raise ValueError(f"no mode {mode}")
    return report(*(Path(p).read_text(encoding="utf-8", errors="replace").splitlines() for p in (first, second)))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
