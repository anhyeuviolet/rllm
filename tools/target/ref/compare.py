"""Compare unrounded per-check maxima and coverage. Never update the baseline."""
import json
import math
import sys
from pathlib import Path


def load(path):
    checks = json.loads(path.read_text())
    if not isinstance(checks, dict) or not checks:
        raise ValueError(f"empty or invalid summary: {path}")
    for name, row in checks.items():
        if (row.keys() != {"cases", "rel_l2", "max_abs_over_max_ref"}
                or type(row["cases"]) is not int or row["cases"] <= 0
                or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0
                       for v in row.values())):
            raise ValueError(f"invalid metrics: {path} {name} {row}")
    return checks


def compare(actual, baseline):
    passed = True
    print("check | cases | rel_l2 | max_abs/max_ref | result")
    for key in sorted(actual.keys() | baseline.keys()):
        if key not in actual or key not in baseline:
            print(key, "missing result" if key not in actual else "missing baseline")
            passed = False
            continue
        new, old = actual[key], baseline[key]
        ok = (new["cases"] >= old["cases"] and new["rel_l2"] <= old["rel_l2"]
              and new["max_abs_over_max_ref"] <= old["max_abs_over_max_ref"])
        cells = [str(new[k]) if new[k] == old[k] else f"{old[k]} -> {new[k]}"
                 for k in ("cases", "rel_l2", "max_abs_over_max_ref")]
        print(key, *cells, "OK" if ok else "FAIL", sep=" | ")
        passed &= ok
    return passed


if __name__ == "__main__":
    folder, baseline = map(Path, sys.argv[1:])
    results = {f"{p.stem}/{k}": v for p in folder.glob("*.json")
               if p.name != "measured.json" for k, v in load(p).items()}
    (folder / "measured.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    sys.exit(0 if compare(results, load(baseline)) else 1)
