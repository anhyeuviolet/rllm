"""Compare rllm's best token at every position of a fixed text with the reference.

  check_forced.py <greedy dir of run-second.sh> <names.json> <forced.json>
  check_forced.py <name.safetensors of reference_long.py> <forced.json>

Every position that is not a near tie (check_second.py) must have the same token. Standard
library only. Prints how many positions were judged and how rllm does on the near ties.
"""
import array
import json
import struct
import sys
from pathlib import Path

from check_second import near


def short(gate, names, actual):
    tokens = json.loads((gate / "tokens.json").read_text())
    names = json.loads(names.read_text())
    if set(names) != set(tokens) or len(names) != len(actual):
        raise ValueError("the run does not cover the gate's prompts")
    for name, row in zip(names, actual):
        yield name, row, [r["id"] for r in tokens[name]["forced"]], [near(r) for r in tokens[name]["forced"]]


def long(path, actual):
    data = path.read_bytes()
    size = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + size])

    def tensor(name, dtype, code):
        assert header[name]["dtype"] == dtype
        a, b = header[name]["data_offsets"]
        return array.array(code, data[8 + size + a:8 + size + b]).tolist()
    (row,) = actual
    yield path.stem, row, tensor("id", "I32", "i"), [bool(v) for v in tensor("near", "BOOL", "B")]


def main(*paths):
    *gate, actual = map(Path, paths)
    actual = json.loads(actual.read_text())
    failed, judged, total = 0, 0, 0
    for name, row, want, ties in (short if len(gate) == 2 else long)(*gate, actual):
        if not len(row) == len(want) == len(ties):
            raise ValueError(f"{name}: {len(row)} positions, expected {len(want)}")
        wrong = [i for i, (a, b) in enumerate(zip(row, want)) if a[0] != b]
        clear = [i for i in wrong if not ties[i]]
        print(f"{name:16} positions {len(row)} judged {ties.count(False)} wrong {len(clear)} "
              f"other token at a near tie {len(wrong) - len(clear)} of {ties.count(True)}")
        for i in clear[:10]:
            print("   position", i, "rllm", row[i], "reference", want[i])
        failed, judged, total = failed + len(clear), judged + ties.count(False), total + len(row)
    print("FORCED", "PASS" if not failed and judged else "FAIL", f"({judged} of {total} positions judged, {failed} wrong)")
    return 0 if not failed and judged else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
