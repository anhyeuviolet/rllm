"""What pair-blocks.sh ran on the two cards: are the block hashes the same, and how do the times compare?

python pair_blocks.py prompt LONG_PROMPTS.json SIZE OUT.ids    # the token IDs of long_SIZE, for `rllm generate --ids`
python pair_blocks.py compare DIR                               # DIR holds main|peer.check|time.log and .json

compare ends with 3 when the two cards hashed other bits, or drew another token. The times are only printed.
"""
import json
import sys
from collections import Counter
from pathlib import Path

# The label whose time holds the loads of the windows: model.rs loads four layers before this mark.
LOADS = "hyper_attn"


def lines(log, marker):
    """[(rows, rest)] of the lines `MARKER rows rest` of a log, in their order."""
    found = []
    for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
        kind, _, rest = line.partition(" ")
        if kind == marker:
            rows, _, rest = rest.partition(" ")
            found.append((int(rows), rest))
    return found


def chunks(n):
    return [min(n - i, 2048) for i in range(0, n, 2048)]


def blocks(main, peer, tokens):
    """The chunks whose hashes differ, by their number from 0. Raises when a log does not hold every chunk once."""
    want = chunks(tokens)
    for name, log in (("main", main), ("peer", peer)):
        if [rows for rows, _ in log] != want:
            raise ValueError(f"the {name} card hashed chunks of {[rows for rows, _ in log]}, expected {want}")
    return [i for i, (a, b) in enumerate(zip(main, peer)) if a != b]


def times(log, tokens):
    """(total ms per label over all chunks, the same of the last chunk alone)."""
    rows = lines(log, "PROFILE")
    if [n for n, _ in rows] != chunks(tokens):
        raise ValueError(f"timed chunks of {[n for n, _ in rows]}, expected {chunks(tokens)}")
    total = Counter()
    for _, report in rows:
        total.update(json.loads(report))
    return total, Counter(json.loads(rows[-1][1]))


def compare(out):
    answers = {who: json.loads((out / f"{who}.check.json").read_text()) for who in ("main", "peer")}
    tokens = len(answers["main"]["prompt"])
    differ = blocks(lines(out / "main.check.log", "BLOCK"), lines(out / "peer.check.log", "BLOCK"), tokens)
    n = len(chunks(tokens))
    same_token = answers["main"]["tokens"] == answers["peer"]["tokens"] and answers["main"]["prompt"] == answers["peer"]["prompt"]
    if differ or not same_token:
        print(f"PAIR BLOCKS DIFFER: chunks {differ} of {n}, the drawn token is {'the same' if same_token else 'another'}")
    else:
        print(f"PAIR BLOCKS OK: {n} chunks of {tokens} tokens hash alike on both cards, 40 layers each, same token drawn")
    main_all, main_last = times(out / "main.time.log", tokens)
    peer_all, peer_last = times(out / "peer.time.log", tokens)
    print(f"stream ms over {n} chunks, by label; the weights of a window load before the mark {LOADS}, so that label,")
    print("the row of all labels and the tok/s below mostly time the loads. The last layer's MLP is in no hash: the token covers it")
    print(f"{'label':<24} {'main':>10} {'peer':>10} {'peer/main':>9}   {'last chunk main':>15} {'peer':>10} {'peer/main':>9}")
    for label in sorted(main_all, key=lambda k: -main_all[k]):
        a, b, c, d = main_all[label], peer_all.get(label, 0.0), main_last.get(label, 0.0), peer_last.get(label, 0.0)
        print(f"{label:<24} {a:>10.1f} {b:>10.1f} {b / a if a else 0:>9.2f}   {c:>15.1f} {d:>10.1f} {d / c if c else 0:>9.2f}")
    if LOADS not in main_all:
        print(f"NO LABEL {LOADS}: the loads are under another label now, and no row below is free of them")
    for title, skip in (("all", ()), (f"all but {LOADS}", (LOADS,))):
        a, b, c, d = (sum(v for k, v in t.items() if k not in skip) for t in (main_all, peer_all, main_last, peer_last))
        print(f"{title:<24} {a:>10.1f} {b:>10.1f} {b / a:>9.2f}   {c:>15.1f} {d:>10.1f} {d / c:>9.2f}")
    for who in ("main", "peer"):
        seconds = json.loads((out / f"{who}.time.json").read_text())["prompt_seconds"]
        print(f"{who}: prompt {seconds:.1f} s with the layers streamed, {tokens / seconds:.0f} tok/s")
    return 3 if differ or not same_token else 0


def main(argv):
    if len(argv) == 4 and argv[0] == "prompt":
        rows = json.loads(Path(argv[1]).read_text())
        row = next((r for r in rows if r["name"] == "long_" + argv[2]), None)
        if row is None:
            print(f"no prompt long_{argv[2]} in {argv[1]}", file=sys.stderr)
            return 2
        Path(argv[3]).write_text(json.dumps(row["ids"]))
        return 0
    if len(argv) == 2 and argv[0] == "compare":
        return compare(Path(argv[1]))
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
