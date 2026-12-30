"""The lines CELL of rllm-mtp-speed as tables.

python mtp_speed.py RUN_LOG

`total` is all sessions together: their tokens over the time in which all of them generated. Depths
are compared by it (`x plain`). The mean and the median are those of single sessions.

It judges one thing alone: whether every answer with drafts is the one without. Windows settle bit
for bit what plain steps settle, so any other token is a fault of rllm, near tie or not, and the
exit code is 1. The gap of the two best logits at that place is printed to help find it.
"""
import json
import sys

PARTS = ("draft", "window", "draw", "commit", "host", "all")


def cells(path):
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line[5:]) for line in lines if line.startswith("CELL ")]


def number(value, digits):
    """A number that was not measured is null in JSON: `-`."""
    return "-" if value is None else f"{value:.{digits}f}"


def report(rows, out=print):
    """Prints the table and returns how many answers differ."""
    out("| case | sessions | T | drafts | total tok/s | x plain | mean | median | tokens/round | right by place | "
        "draft | window | draw | commit | host | round ms | read tok/s | same answers |")
    out("| --- |" + " ---: |" * 17)

    def key(c):
        return c["name"], c["sessions"], c["temperature"]

    plain = {key(c): c["tok_s_total"] for c in rows if c["depth"] == 0}
    wrong = 0
    for c in rows:
        total, base = c["tok_s_total"], plain.get(key(c))
        ratio = total / base if total is not None and base else None
        same = f"{c['same_as_depth_0']}/{c['runs'] * c['sessions']}" if "same_as_depth_0" in c else ""
        row = [c["name"], c["sessions"], f"{c['temperature']:g}", c["depth"], number(total, 1), number(ratio, 2),
               number(c["tok_s_mean"], 1), number(c["tok_s_median"], 1), number(c["tokens_per_round"], 2),
               " ".join(number(v, 2) for v in c["right_share"]),
               *(number(c["round_ms_median"][k], 2) for k in PARTS),
               " ".join(number(v, 0) for v in c["read_tok_s"]), same]
        out("| " + " | ".join(map(str, row)) + " |")
        for d in c.get("differences", []):
            wrong += 1
            out(f"DIFFERS {c['name']} x{c['sessions']} T={c['temperature']:g} depth {c['depth']}: {json.dumps(d)}")
    return wrong


if __name__ == "__main__":
    rows = cells(sys.argv[1])
    if not rows:
        sys.exit("no lines CELL")
    sys.exit(1 if report(rows) else 0)
