"""The memory of the server once its prefix store is full. The freed blocks of the store
are given back to the system (prefix::empty_bin): the rules were written before that was measured.

python store_memory.py driver KEEP_LOG FIX_LOG
python store_memory.py server DIR [--before DIR]

`driver` reads two runs of rllm-store-memory (no card): with --keep, the bin as before the fix,
and without it. `server` reads a result directory of `server.sh speed` with RLLM_SPEED_RUNS=hit
(host_memory.py series), and with --before the same of an earlier run, for the times.

Per send, in MiB: above = RssAnon less RssAnon once loaded; store = rllm:prefix_cache_bytes;
outside = above - store. "Freed blocks" = the most bytes of blocks the store has held so far less
what it holds now: what glibc kept before the fix. Without the gauges of blocks and snapshots (logs
of an old server) they come from the store's bytes, which only one count of each gives.

Prints STORE lines; each rule that fails is a line "STORE MISSED: ...". Exit code 1 only when the data
are missing.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import host_memory  # noqa: E402

BLOCK_BYTES = 22_454_272
SNAPSHOT_BYTES = 65_048_600
MIB = 2**20
CAP_MIB = 16384
LIMIT_MIB = CAP_MIB + 1536
# The rules.
LEVEL_MIB = 128
OUTSIDE_MIB = 512
SHIFT_MIB = 1024
FOLLOW_SLOPE = 0.5
SLOWER = 0.03
DRIVER_FIX_MIB = 256
DRIVER_KEEP_MIB = 1024


def thirds(values):
    """The medians of the middle and the last third."""
    n = len(values)
    return statistics.median(values[n // 3: n - n // 3]), statistics.median(values[n - n // 3:])


def split(store):
    """(blocks, snapshots) whose bytes are `store`, or None."""
    for snapshots in range(0, 1000):
        rest = store - snapshots * SNAPSHOT_BYTES
        if rest < 0:
            return None
        if rest % BLOCK_BYTES == 0:
            return rest // BLOCK_BYTES, snapshots
    return None


def slope(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0


def driver(keep_log, fix_log):
    missed = []
    for name, path in (("keep", keep_log), ("fix", fix_log)):
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        rows = [dict(kv.split("=") for kv in line.split()[4:] if "=" in kv)
                for line in text.splitlines() if line.startswith("SEND ")]
        if not rows:
            raise ValueError(f"no SEND lines in {path}")
        outside = [float(r["outside_mib"]) for r in rows]
        middle, last = thirds(outside)
        gone = next((line for line in text.splitlines() if line.startswith("GONE ")), "GONE ?")
        end = next((line for line in text.splitlines() if line.startswith("END ")), "")
        if "count_mismatches=0" not in end or "cut_short=0" not in end:
            missed.append(f"the driver ({name}) did not end as the store should: {end or 'no END line'}")
        for line in text.splitlines():
            if line.startswith("TIME copy_"):
                print(f"STORE DRIVER {name} {line}")
        print(f"STORE DRIVER {name}: {len(rows)} sends, outside peak {max(outside):.0f} MiB, median of the middle "
              f"third {middle:.0f}, of the last third {last:.0f}; {gone}")
        if name == "fix" and (last > DRIVER_FIX_MIB or last - middle > LEVEL_MIB):
            missed.append(f"the driver with the fix: outside {last:.0f} MiB in the last third (at most "
                          f"{DRIVER_FIX_MIB}), {last - middle:+.0f} over the middle one (at most {LEVEL_MIB})")
        if name == "keep":
            said = "reproduces" if last >= DRIVER_KEEP_MIB else "does NOT reproduce (information)"
            print(f"STORE DRIVER keep {said} the growth: {last:.0f} MiB in the last third (from {DRIVER_KEEP_MIB})")
    return missed


def ttft_by_group(path):
    """{(group, rest): median ttft, ms} of the timed sends of the first round (tails 0 to 9)."""
    out = {}
    for row in host_memory_rows(path):
        if row["kind"] == "timed" and row["tail"] < 10:
            out.setdefault((row["group"], row["rest"]), []).append(row["ttft"] * 1e3)
    return {k: statistics.median(v) for k, v in out.items()}


def host_memory_rows(path):
    return [json.loads(x[4:]) for x in (Path(path) / "hit.log").read_text(encoding="utf-8").splitlines()
            if x.startswith("HIT ")]


def server(path, before=None):
    rows, loaded, sampled = host_memory.series(path)
    raw = host_memory_rows(path)
    missed = []
    blocks, snapshots = [], []
    for r in raw:
        after = r["after"]
        if after.get("blocks") is not None and after.get("snapshots") is not None:
            b, s = int(after["blocks"]), int(after["snapshots"])
        else:
            found = split(int(after["store"]))
            if found is None:
                raise ValueError(f"no count of blocks and snapshots gives {after['store']} bytes")
            b, s = found
        blocks.append(b)
        snapshots.append(s)
    most, freed = 0, []
    for b in blocks:
        most = max(most, b)
        freed.append((most - b) * BLOCK_BYTES / MIB)
    outside = [r["outside"] for r in rows]
    above = [r["above"] for r in rows]
    full = next((i for i in range(1, len(rows)) if rows[i]["store"] < rows[i - 1]["store"]), None)
    print(f"STORE SERVER {path}: {len(rows)} sends, RssAnon once loaded {loaded:.0f} MiB; the store first dropped "
          f"something at send {full + 1 if full is not None else 'never'}")
    step = max(1, len(rows) // 24)
    for i in list(range(0, len(rows), step)) + [len(rows) - 1]:
        r = rows[i]
        print(f"STORE SERIES {r['n']} {r['group']} {r['kind']} blocks={blocks[i]} snapshots={snapshots[i]} "
              f"store={r['store']:.0f} above={r['above']:.0f} outside={r['outside']:.0f} freed_blocks={freed[i]:.0f}")
    if full is None:
        missed.append("the store never dropped anything: the run did not test what it was for")
        return missed
    after_full = len(rows) - full
    middle, last = thirds(outside[full:])
    peak_sent = max(above)
    print(f"STORE LIMIT peak above {peak_sent:.0f} MiB after a send, {sampled if sampled is not None else '?'} in the "
          f"1 s samples; the limit is {LIMIT_MIB} (cap {CAP_MIB} + 1,536)")
    if peak_sent > LIMIT_MIB or (sampled is not None and sampled > LIMIT_MIB):
        missed.append(f"host memory: {max(peak_sent, sampled or 0):.0f} MiB above loaded, the limit is {LIMIT_MIB}")
    # The limit holds for the 1 s samples too: without them (no memory.txt, or no line of it read) it
    # cannot be told, which server.sh also misses in its step ("memory was not measured").
    if sampled is None:
        missed.append(f"host memory: no 1 s samples in {Path(path) / 'memory.txt'}, so the limit is not held to "
                      f"them")
    # What the server held outside its store before it first dropped anything, and what it may hold
    # once full: that and OUTSIDE_MIB.
    base = max(outside[:full])
    print(f"STORE LEVEL {after_full} sends once full: outside median {middle:.0f} MiB in the middle third, "
          f"{last:.0f} in the last third ({last - middle:+.0f}; at most {LEVEL_MIB} more, and at most "
          f"{base + OUTSIDE_MIB:.0f}: {base:.0f} before the store was full and {OUTSIDE_MIB}); "
          f"peak {max(outside[full:]):.0f}")
    if last - middle > LEVEL_MIB:
        missed.append(f"outside the store grows: {last - middle:+.0f} MiB from the middle to the last third")
    if last > base + OUTSIDE_MIB:
        missed.append(f"outside the store: {last:.0f} MiB in the last third, at most {base + OUTSIDE_MIB:.0f}")
    shift = max(freed[full:])
    print(f"STORE SHIFT the store held at most {max(blocks)} blocks and {blocks[-1]} at the end, snapshots "
          f"{snapshots[full]} -> {snapshots[-1]}: up to {shift:.0f} MiB of freed blocks (from {SHIFT_MIB})")
    if shift < SHIFT_MIB:
        missed.append(f"the store did not shift from blocks to snapshots ({shift:.0f} MiB): not tested, run again longer")
    b = slope(freed[full:], outside[full:])
    print(f"STORE FOLLOW outside against freed blocks once full: slope {b:.2f} (before the fix: about 1; "
          f"at most {FOLLOW_SLOPE})")
    if b > FOLLOW_SLOPE:
        missed.append(f"outside still follows the freed blocks (slope {b:.2f})")
    if before:
        missed += times(path, before)
    return missed


def times(path, before):
    """The rule for the times. The groups of hit run before the store first drops anything, where the fix does
    nothing: their change from the run before is the drift of the session (card, clocks). Each row of the
    sweep, which runs on a full store, may be at most SLOWER slower than that drift."""
    now, then = ttft_by_group(path), ttft_by_group(before)
    missed = [f"TIME: no timed sends of {k[0]} rest {k[1]}" for k in sorted(then) if k not in now]
    change = {k: now[k] / then[k] - 1 for k in then if k in now}
    control = [c for k, c in change.items() if not k[0].startswith("sweep")]
    if not control:
        return missed + ["TIME: no group before the store was full to tell the drift of the session"]
    drift = statistics.median(control)
    print(f"STORE TIME drift of the session, the median change of the groups before the store was full: "
          f"{drift * 100:+.1f}%")
    for k in sorted(change):
        sweep = k[0].startswith("sweep")
        print(f"STORE TIME {k[0]} rest={k[1]} median ttft {now[k]:.1f} ms, before {then[k]:.1f} "
              f"({change[k] * 100:+.1f}%{f'; {(change[k] - drift) * 100:+.1f}% over the drift, at most +{SLOWER * 100:.0f}%' if sweep else ', control'})")
        if sweep and change[k] - drift > SLOWER:
            missed.append(f"TIME: {k[0]} rest {k[1]}: {(change[k] - drift) * 100:+.1f}% slower than before, over "
                          f"the drift of {drift * 100:+.1f}%")
    return missed


def main(argv):
    parser = argparse.ArgumentParser(prog="store_memory.py")
    modes = parser.add_subparsers(dest="mode", required=True)
    d = modes.add_parser("driver")
    d.add_argument("keep", type=Path)
    d.add_argument("fix", type=Path)
    s = modes.add_parser("server")
    s.add_argument("dir", type=Path)
    s.add_argument("--before", type=Path)
    args = parser.parse_args(argv)
    try:
        missed = driver(args.keep, args.fix) if args.mode == "driver" else server(args.dir, args.before)
    except (OSError, ValueError, KeyError) as e:
        print(f"STORE NO DATA: {e}")
        return 1
    for m in missed:
        print(f"STORE MISSED: {m}")
    print(f"STORE VERDICT {args.mode}: {'ok' if not missed else f'{len(missed)} missed'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
