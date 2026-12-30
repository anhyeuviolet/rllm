"""The memory of the server on the host against its sends: the same workload of `hit`, once on one
card and once on two.

python host_memory.py series DIR [--cards 1|2]
python host_memory.py compare ONE_CARD_DIR TWO_CARD_DIR

DIR is the result directory of `server.sh speed` with RLLM_SPEED_RUNS=hit: hit.log, whose rows say
what the server held after every send (speed.py hit --pid), anon-loaded.txt (RssAnon once the
server was ready) and memory.txt (a sample a second; its second column is RssAnon, its fifth the
time). Everything in MiB. After send n:

  above    RssAnon less what the server held once loaded
  store    rllm:prefix_cache_bytes, the contents of the prefix store
  outside  above less store: what the server holds beyond the contents of its store
  seeded   sends so far whose rest was read through the pipe after a hit (front_seeded_tokens grew)

`series` prints them for one run, `compare` both side by side, and for each run: the peak of
`above` (of the samples, as server.sh takes it, and of the sends) against the old limit of
server.sh, 16,384 + 1,536 = 17,920 MiB, which is not moved: as information on one card and as the
criterion on two, where server.sh itself judges and counts it; the peak of `outside`; and its growth
over the last third of the sends. It "levels off" when that growth is at most LEVEL_MIB; the number
is printed either way. `compare` then reads the two runs by the rule written before them,
from the difference of the two peaks of `outside` and from the excess of two cards over one per
seeded send (from the first seeded send to the end): peaks within SAME_MIB either way and an excess
that grows by at most PER_SEEDED_MIB a seeded send is the store's own, as before the pipe; peaks
FRONT_MIB or more apart, or more than SAME_MIB apart with an excess that grows with seeding, is the
share of the front; anything else is undecided, and both runs are made once more.

Exit code 1 only when the data are missing: a limit or a reading is never a failure here.
"""
import argparse
import json
import math
import sys
from pathlib import Path

LIMIT_MIB = 16384 + 1536
# The rule. 256 MiB is about four snapshots of 62 MiB (65,048,600 bytes) or twelve
# blocks of 21 MiB: what the allocator may keep of a few freed pieces, about 12% of the 2,133 MiB
# seen outside the store before. Twice that is the share of the front.
SAME_MIB = 256
FRONT_MIB = 512
# Levels off: at most this much growth over the last third of the sends.
LEVEL_MIB = 128
# The excess grows with seeding: more than this per seeded send.
PER_SEEDED_MIB = 4.0


def series(path):
    """[{n, kind, front, above, store, outside, seeded, finished}], the RssAnon once loaded, and
    the peak of `above` of the samples. Raises ValueError when something is missing."""
    path = Path(path)
    loaded_file = path / "anon-loaded.txt"
    if not loaded_file.exists():
        raise ValueError(f"no {loaded_file}")
    loaded = float(loaded_file.read_text().split()[0])
    rows = [json.loads(x[4:]) for x in (path / "hit.log").read_text(encoding="utf-8").splitlines()
            if x.startswith("HIT ")]
    if not rows:
        raise ValueError(f"no rows in {path / 'hit.log'}")
    out, seeded, before = [], 0, None
    for n, r in enumerate(rows, 1):
        after = r.get("after")
        if not after or after.get("rss_mib") is None or after.get("store") is None:
            raise ValueError(f"send {n} of {path / 'hit.log'} says nothing of the memory after it (--pid?)")
        grown = after.get("seeded") or 0
        if before is not None and grown > before:
            seeded += 1
        before = grown
        store = after["store"] / 2**20
        above = after["rss_mib"] - loaded
        out.append(dict(n=n, kind=r["kind"], front=r["front"], group=r["group"], above=above, store=store,
                        outside=above - store, seeded=seeded, finished=after.get("finished"), t=after.get("t")))
    sampled = []
    memory = path / "memory.txt"
    if memory.exists():
        for line in memory.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                sampled.append(int(parts[1]) - loaded)
    return out, loaded, max(sampled) if sampled else None


def summary(name, rows, loaded, sampled, cards):
    """Prints the figures of one run; returns them."""
    peak = max(rows, key=lambda r: r["outside"])
    last = len(rows) - math.ceil(len(rows) / 3)
    growth = rows[-1]["outside"] - rows[last - 1]["outside"] if last >= 1 else 0.0
    early = rows[last - 1]["outside"] - rows[0]["outside"] if last >= 1 else 0.0
    sends_above = max(r["above"] for r in rows)
    top = max(x for x in (sampled, sends_above) if x is not None)
    print(f"HOST {name}: {len(rows)} sends, {rows[-1]['seeded']} seeded; RssAnon once loaded {loaded:.0f} MiB")
    print(f"HOST {name} outside the store: peak {peak['outside']:.0f} MiB after send {peak['n']} "
          f"({peak['group']} {peak['kind']}); at the end {rows[-1]['outside']:.0f}")
    levels = growth <= LEVEL_MIB
    print(f"HOST {name} growth outside the store over the last third (sends {last + 1}..{len(rows)}): "
          f"{growth:+.0f} MiB, {growth / max(len(rows) - last, 1):+.1f} per send; over the sends before it "
          f"{early:+.0f} MiB. {'Levels off' if levels else 'Does not level off'} (at most {LEVEL_MIB} MiB)")
    role = ("criterion; server.sh judges and counts it in its step" if cards == 2
            else "information, not a criterion on one card")
    print(f"HOST {name} LIMIT above loaded: peak {top:.0f} MiB (samples {'-' if sampled is None else f'{sampled:.0f}'}, "
          f"sends {sends_above:.0f}), the old limit {LIMIT_MIB}: {'over' if top > LIMIT_MIB else 'within'} ({role})")
    return dict(peak=peak["outside"], growth=growth, levels=levels, top=top)


def compare(one_dir, two_dir):
    one, loaded_one, sampled_one = series(one_dir)
    two, loaded_two, sampled_two = series(two_dir)
    if [(r["group"], r["kind"], r["front"]) for r in one] != [(r["group"], r["kind"], r["front"]) for r in two]:
        raise ValueError("the two runs sent other requests")
    print("HOST SERIES n group kind front | one card: store above outside | two cards: store above outside seeded")
    for a, b in zip(one, two):
        print(f"HOST SERIES {a['n']} {a['group']} {a['kind']} {a['front']} | {a['store']:.0f} {a['above']:.0f} "
              f"{a['outside']:.0f} | {b['store']:.0f} {b['above']:.0f} {b['outside']:.0f} {b['seeded']}")
    s1 = summary("one card", one, loaded_one, sampled_one, 1)
    s2 = summary("two cards", two, loaded_two, sampled_two, 2)
    diff = s2["peak"] - s1["peak"]
    print(f"HOST PEAK OUTSIDE one card {s1['peak']:.0f} MiB, two cards {s2['peak']:.0f} MiB, difference {diff:+.0f} MiB")
    # Where the excess stands at the first seeded send and at the end, per seeded send in between.
    seeded = [b for b in two if b["seeded"] > 0]
    grows = False
    if seeded:
        first = seeded[0]["n"] - 1
        start = two[first]["outside"] - one[first]["outside"]
        end = two[-1]["outside"] - one[-1]["outside"]
        count = two[-1]["seeded"] - two[first]["seeded"] + 1
        per = (end - start) / count
        grows = per > PER_SEEDED_MIB
        print(f"HOST EXCESS of two cards over one: {start:+.0f} MiB at the first seeded send ({first + 1}), {end:+.0f} "
              f"at the end, {per:+.1f} MiB per seeded send over {count}: "
              + ("grows with seeding" if grows else f"does not grow with seeding (at most {PER_SEEDED_MIB:g})"))
    else:
        print("HOST EXCESS: no seeded send on two cards; the run on two cards did not do what it was to")
    if not seeded:
        reading = "undecided: nothing was seeded"
    elif abs(diff) <= SAME_MIB and not grows:
        reading = (f"the store's own, as before the pipe (peaks within {SAME_MIB} MiB either way, the excess "
                   "does not grow with seeding)")
    elif diff >= FRONT_MIB or (diff > SAME_MIB and grows):
        reading = (f"the share of the front ({diff:+.0f} MiB at the peak"
                   + (", growing with seeding)" if grows else ", not growing with seeding: a fixed cost)"))
    else:
        reading = ("undecided: " + (f"the excess grows with seeding while the peaks are within {SAME_MIB} MiB"
                                    if abs(diff) <= SAME_MIB else
                                    f"peaks {diff:+.0f} MiB apart, between {SAME_MIB} and {FRONT_MIB} or lower on two "
                                    "cards") + "; both runs once more before anything is decided")
    print(f"HOST READING (its rule was written before the run): {reading}")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(prog="host_memory.py")
    modes = parser.add_subparsers(dest="mode", required=True)
    one = modes.add_parser("series")
    one.add_argument("dir", type=Path)
    one.add_argument("--cards", type=int, choices=(1, 2), default=2)
    both = modes.add_parser("compare")
    both.add_argument("one", type=Path)
    both.add_argument("two", type=Path)
    a = parser.parse_args(argv)
    try:
        if a.mode == "series":
            rows, loaded, sampled = series(a.dir)
            for r in rows:
                print(f"HOST SERIES {r['n']} {r['group']} {r['kind']} {r['front']} | {r['store']:.0f} {r['above']:.0f} "
                      f"{r['outside']:.0f} {r['seeded']}")
            summary(f"{a.cards} card{'s' if a.cards == 2 else ''}", rows, loaded, sampled, a.cards)
            return 0
        return compare(a.one, a.two)
    except (ValueError, OSError) as e:
        print(f"HOST MEMORY MISSED: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
