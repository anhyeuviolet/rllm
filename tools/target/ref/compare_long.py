"""Set rllm, and vLLM when given, beside the runs of diagnose_long.py. Standard library only.

  compare_long.py <diagnose_long.py output> [label=<list of [token, lead] per position> ...]

Prints, for each pair of runs, at how many positions the best token differs, and at how many of
those the row's run led by more than 1 and by more than 4. If rllm is right, its rows look like
those of the reference's own variants; if it is wrong, it stands apart from all of them.
"""
import json
import sys
from pathlib import Path


def main(path, *others):
    data = json.loads(Path(path).read_text())
    runs = {k: (v["id"], v["gap"]) for k, v in data["runs"].items() if k != "again"}
    again, base = data["runs"]["again"], data["runs"]["base"]
    print("the same run again is identical:", again["id"] == base["id"] and not any(again["change"]))
    for other in others:
        label, file = other.split("=", 1)
        rows = json.loads(Path(file).read_text())
        runs[label] = tuple(map(list, zip(*(rows[0] if len(rows) == 1 else rows))))
    count = len(data["ids"])
    assert all(len(v[0]) == count for v in runs.values())
    for low, high in ((0, 2048), (2048, count)):
        print(f"positions {low} to {high}: different tokens / row leads by > 1 / by > 4")
        print(" " * 10 + "".join(f"{k:>16}" for k in runs))
        for a, (ids, gap) in runs.items():
            cells = []
            for other, _ in runs.values():
                wrong = [gap[i] for i in range(low, min(high, count)) if ids[i] != other[i]]
                cells.append(f"{len(wrong)}/{sum(g > 1 for g in wrong)}/{sum(g > 4 for g in wrong)}")
            print(f"{a:10}" + "".join(f"{c:>16}" for c in cells))
    names = [k for k in runs if k in data["runs"]]
    for label in runs:
        rest = [n for n in names if n != label]
        agreed = [i for i in range(count) if len({runs[n][0][i] for n in rest}) == 1]
        alone = [i for i in agreed if runs[label][0][i] != runs[rest[0]][0][i]]
        leads = sorted((round(min(runs[n][1][i] for n in rest), 3) for i in alone), reverse=True)
        print(f"{label}: alone against {len(rest)} agreeing runs at {len(alone)} of {len(agreed)}, their smallest lead there {leads[:6]}")


if __name__ == "__main__":
    main(*sys.argv[1:])
