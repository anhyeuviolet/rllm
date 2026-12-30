"""Judge a recorded second gate. check_second.py <run dir>; standard library only.

A step is a near tie when the lead of the chosen token is at most twice the change of that
lead under another valid computation, or when that computation puts another token first.

  alt and emulated  the rule; chosen on 2026-12-15
  alt only          printed beside it, not judged

The first actual disagreement must be a near tie. Matching ties preserve the common prefix.
Exits 0 when the rule passes.
"""
import json
import sys
from pathlib import Path

RULE = "alt and emulated"
RULES = {RULE: ("alt", "emulated"), "alt only": ("alt",)}


def near(row, variants=RULES[RULE]):
    return any(row["gap"] <= 2 * row[v] or row[f"{v}_id"] != row["id"] for v in variants)


def prefix(steps, step, variants):
    """Count clear positions with identical input prefixes, including a failing position."""
    if step is not None and not 0 <= step < len(steps):
        raise ValueError("first difference outside the reference sequence")
    end = len(steps) if step is None else step + 1
    return sum(not near(r, variants) for r in steps[:end]), step is None or near(steps[step], variants)


def judge(tokens, differs, variants):
    first_difference = {d["prompt"]: d["step"] for d in differs}
    failed = []
    total = 0
    for name, record in tokens.items():
        steps = record["greedy"]
        ties = [i for i, row in enumerate(steps) if near(row, variants)]
        tie = ties[0] if ties else len(steps)
        step = first_difference.get(name)
        judged, ok = prefix(steps, step, variants)
        total += judged
        forced = record.get("forced", [])
        clear = sum(not near(row, variants) for row in forced)
        print(f"  {name:16} first tie {tie:3} differs from vLLM at {step} "
              f"clear greedy {judged} clear forced positions {clear}/{len(forced)} {'OK' if ok else 'FAIL'}")
        if not ok:
            failed.append(name)
    print(f"  {total} clear greedy steps judged")
    return failed


def main(folder):
    tokens = json.loads((folder / "tokens.json").read_text())
    differs = json.loads((folder / "differs.json").read_text())
    if len(tokens) != 8 or any(len(t["greedy"]) != 64 for t in tokens.values()):
        raise ValueError("expected 8 prompts of 64 tokens")
    failed = {}
    for rule, variants in RULES.items():
        print(rule)
        failed[rule] = judge(tokens, differs, variants)
        print(f"  {'PASS' if not failed[rule] else 'FAIL ' + ', '.join(failed[rule])}")
    return 1 if failed[RULE] else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
