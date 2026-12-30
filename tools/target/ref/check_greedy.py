"""Compare rllm's own greedy sequences with the second gate. Standard library only.

  check_greedy.py <second gate dir> <names.json> <tokens.json from rllm-first-token --greedy>

Check every clear step until the first actual difference, which must itself be a near tie.
After that the two prefixes differ. check_forced.py covers the remaining fixed positions.
"""
import json
import sys
from pathlib import Path

from check_second import RULE, RULES, near, prefix


def main(gate, names, actual):
    tokens = json.loads((gate / "tokens.json").read_text())
    names = json.loads(names.read_text())
    rows = json.loads(actual.read_text())
    if len(names) != len(rows) or set(names) != set(tokens):
        raise ValueError("the run does not cover the gate's prompts")
    failed = {rule: [] for rule in RULES}
    judged = {rule: 0 for rule in RULES}
    for name, row in zip(names, rows):
        want = tokens[name]["greedy"]
        if len(row) < len(want):
            raise ValueError(f"{name}: {len(row)} tokens, expected {len(want)}")
        step = next((i for i, (a, b) in enumerate(zip(row, want)) if a[0] != b["id"]), None)
        ties = {rule: next((i for i, b in enumerate(want) if near(b, variants)), len(want))
                for rule, variants in RULES.items()}
        print(f"{name:16} first difference {step} first tie {ties}",
              "" if step is None else f"rllm {row[step]} reference {want[step]}")
        for rule, variants in RULES.items():
            count, ok = prefix(want, step, variants)
            judged[rule] += count
            if not ok:
                failed[rule].append(name)
    for rule, bad in failed.items():
        print(rule, "PASS" if not bad else f"FAIL {bad}",
              f"({judged[rule]} of {64 * len(names)} steps judged)")
    return 1 if failed[RULE] else 0


if __name__ == "__main__":
    sys.exit(main(*map(Path, sys.argv[1:])))
