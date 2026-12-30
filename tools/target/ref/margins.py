"""Which prompts have a clear first token? margins.py <run dir>; standard library only.

The margin is the base run's distance between its two best tokens. It is clear when it
exceeds twice the largest change of that same distance under a second valid computation
(emulated, alt), the rule the tolerances use. Prints the prefill and the cached step.
"""
import json
import os
import sys


def margins(run_dir):
    report = json.load(open(os.path.join(run_dir, "run.json")))
    entries = {(e["prompt"], e["step"], e["variant"]): e for e in report["logits"]}
    out = {}
    for (prompt, step, variant), base in entries.items():
        if variant != "base" or step == "full":
            continue
        (a, va), (b, vb) = base["top"][:2]
        changes = []
        for name in ("emulated", "alt"):
            top = dict(entries[prompt, step, name]["top"])
            # A token that left the top 20 has no known value, so the margin cannot count as clear.
            changes.append(abs(top[a] - top[b] - (va - vb)) if a in top and b in top else float("inf"))
        out[prompt, step] = {"margin": va - vb, "change": max(changes), "clear": va - vb > 2 * max(changes)}
    return out


if __name__ == "__main__":
    for (prompt, step), m in margins(sys.argv[1]).items():
        print(f"{prompt:14} {step:8} margin {m['margin']:.3f} largest change {m['change']:.3f} "
              f"{'clear' if m['clear'] else 'NOT CLEAR'}")
