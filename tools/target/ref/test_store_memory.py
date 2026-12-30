"""CPU checks for store_memory.py, its rules on small made-up runs:
each rule misses on the fault it is for, and only that rule; a clean run misses nothing.

python3 -B test_store_memory.py
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import store_memory
from store_memory import BLOCK_BYTES, MIB, SNAPSHOT_BYTES

LOADED = 800.0
SENDS = 90
# Send 31 is the first that the store drops something at: sends 31 to 90 are the 60 once full,
# their middle third 51 to 70 and their last third 71 to 90.
FULL = 31


def printed_by(call, *args):
    """(what the call returned; what it printed, one string)."""
    with patch("builtins.print") as printed:
        got = call(*args)
    return got, "\n".join(" ".join(map(str, c.args)) for c in printed.call_args_list)


def clean_blocks(n):
    """The store fills with blocks, then holds fewer of them and more snapshots, as measured:
    180 blocks (3,855 MiB) freed by the end."""
    return 20 * n if n < FULL else 600 - 3 * (n - FULL + 1)


def group_of(n):
    """(group, rest) of send n: three control groups before the store is full, the sweep after."""
    if n < FULL:
        return [("hit8k", 81920), ("hit100k", 20480), ("hit200k", 8192)][(n - 1) // 10]
    return "sweep100k", (6144, 8192, 12288, 16384)[(n - FULL) // 15]


class Rules(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def run_dir(self, name, outside=lambda n: 200.0, blocks=clean_blocks, snapshots=lambda n: n, sends=SENDS,
                ttft=lambda group, rest: 1.0, kind=lambda group: "timed", gauges=True, samples=True, extra=()):
        """A result directory of `server.sh speed` with hit: after send n the store holds BLOCKS(n)
        blocks and SNAPSHOTS(n) snapshots, and the server OUTSIDE(n) MiB beyond them; a 1 s sample
        a send (and the EXTRA ones, MiB above loaded) unless SAMPLES is False."""
        path = self.root / name
        path.mkdir()
        (path / "anon-loaded.txt").write_text(f"{LOADED:.0f}\n")
        rows, lines = [], []
        for n in range(1, sends + 1):
            b, s = blocks(n), snapshots(n)
            store = b * BLOCK_BYTES + s * SNAPSHOT_BYTES
            above = store / MIB + outside(n)
            group, rest = group_of(n)
            after = dict(t=n, rss_mib=LOADED + above, store=store, finished=n, seeded=0, piped=None)
            if gauges:
                after |= dict(blocks=b, snapshots=s)
            rows.append("HIT " + json.dumps(dict(group=group, kind=kind(group), front="on", rest=rest,
                                                 tail=(n - 1) % 10, ttft=ttft(group, rest), after=after)))
            lines.append(f"40000 {int(LOADED + above)} 50000 9000 {n}.0")
        lines += [f"40000 {int(LOADED + x)} 50000 9000 0.5" for x in extra]
        (path / "hit.log").write_text("\n".join(rows) + "\n")
        if samples:
            (path / "memory.txt").write_text("\n".join(lines) + "\n")
        return path

    def missed(self, path, before=None):
        missed, text = printed_by(store_memory.server, path, before)
        self.assertIn("STORE SERVER", text)
        return missed

    def assert_only(self, missed, *starts):
        self.assertEqual(len(missed), len(starts), missed)
        for m, start in zip(missed, starts):
            self.assertTrue(m.startswith(start), f"{m!r} does not start with {start!r}")

    def test_a_clean_run_misses_nothing(self):
        path = self.run_dir("clean")
        missed, text = printed_by(store_memory.server, path, None)
        self.assertEqual(missed, [])
        self.assertIn(f"the store first dropped something at send {FULL}", text)
        self.assertIn("up to 3855 MiB of freed blocks", text)
        self.assertIn("slope 0.00", text)
        # The same without the gauges of blocks and snapshots (the logs of an old server): from the bytes.
        self.assertEqual(self.missed(self.run_dir("bare", gauges=False)), [])
        self.assertEqual(self.missed(path, self.run_dir("before")), [])

    def test_rule_1_the_limit_after_a_send(self):
        path = self.run_dir("spike", outside=lambda n: 4200.0 if n == 60 else 200.0)
        # The samples missed the peak: the sends alone tell it.
        (path / "memory.txt").write_text(f"40000 {int(LOADED + 15000)} 50000 9000 1.0\n")
        self.assert_only(self.missed(path), "host memory: 18843 MiB above loaded, the limit is 17920")

    def test_rule_1_the_limit_in_the_samples_alone(self):
        path = self.run_dir("sampled", extra=[18000])
        self.assert_only(self.missed(path), "host memory: 18000 MiB above loaded, the limit is 17920")

    def test_rule_1_misses_without_the_samples(self):
        self.assert_only(self.missed(self.run_dir("nomemory", samples=False)), "host memory: no 1 s samples in")
        path = self.run_dir("empty", samples=False)
        (path / "memory.txt").write_text("")
        self.assert_only(self.missed(path), "host memory: no 1 s samples in")

    def test_rule_2_outside_grows_in_the_last_third(self):
        # +300 MiB in the last third: under the level of rule 3 (200 + 512), and the slope against
        # the freed blocks stays about 0.1.
        path = self.run_dir("grows", outside=lambda n: 500.0 if n > 70 else 200.0)
        self.assert_only(self.missed(path), "outside the store grows: +300 MiB from the middle to the last third")

    def test_rule_3_outside_is_too_high_once_full(self):
        path = self.run_dir("high", outside=lambda n: 1000.0 if n >= FULL else 200.0)
        self.assert_only(self.missed(path), "outside the store: 1000 MiB in the last third, at most 712")

    def test_rule_4_outside_follows_the_freed_blocks(self):
        # Once full the store frees 50 blocks, then goes between 590 and 600 of them: the freed
        # blocks go between 214 and 0 MiB, and outside with them, the thirds alike.
        def blocks(n):
            return clean_blocks(n) if n < FULL else 550 if n == FULL else 600 - 10 * (n % 2)

        def outside(n):
            return 200.0 + (600 - blocks(n)) * BLOCK_BYTES / MIB if n >= FULL else 200.0

        path = self.run_dir("follows", outside=outside, blocks=blocks, snapshots=lambda n: min(n, FULL))
        self.assert_only(self.missed(path), "outside still follows the freed blocks (slope 1.00)")

    def test_rule_5_a_run_that_tested_nothing_is_missed(self):
        # The store frees 10 blocks at most once full: 214 MiB, under 1,024.
        path = self.run_dir("short", blocks=lambda n: clean_blocks(n) if n < FULL else 599 - (n - FULL) // 6,
                            snapshots=lambda n: min(n, FULL - 1))
        self.assert_only(self.missed(path), "the store did not shift from blocks to snapshots (214 MiB)")
        # Nor does a store that never drops anything.
        path = self.run_dir("never", blocks=lambda n: 15 * n, sends=40)
        self.assert_only(self.missed(path), "the store never dropped anything")

    def test_rule_6_a_row_of_the_sweep_slower_than_the_drift(self):
        before = self.run_dir("before")

        def ttft(slow):
            return lambda group, rest: (1.01 if not group.startswith("sweep") else
                                        1.05 if (group, rest) == slow else 1.02)

        # Every group 1% slower, the sweep 2%: 1% over the drift.
        missed, text = printed_by(store_memory.server, self.run_dir("drift", ttft=ttft(None)), before)
        self.assertEqual(missed, [])
        self.assertIn("STORE TIME drift of the session, the median change of the groups before the store was full: "
                      "+1.0%", text)
        path = self.run_dir("slow", ttft=ttft(("sweep100k", 12288)))
        self.assert_only(self.missed(path, before), "TIME: sweep100k rest 12288: +4.0% slower than before")
        # A group with no timed sends misses too.
        path = self.run_dir("gone", kind=lambda group: "again" if group == "hit200k" else "timed")
        self.assert_only(self.missed(path, before), "TIME: no timed sends of hit200k rest 8192")

    def driver_log(self, name, outside, end="END store_mib=16352 count_mismatches=0 cut_short=0"):
        path = self.root / name
        lines = ["LOADED mem_mib=171 cap_mib=16384 sends=60 keep=false"]
        lines += [f"SEND {n} sweep100k timed blocks=500 snapshots=91 store_mib=16352 mem_mib=16443 "
                  f"outside_mib={outside(n)}" for n in range(1, 61)]
        lines += ["TIME copy_block n=1 mean_us=6535.7", end, "GONE mem_mib=8 (the store dropped and its bin done)"]
        path.write_text("\n".join(x for x in lines if x) + "\n")
        return path

    def driver(self, keep, fix):
        return printed_by(store_memory.driver, keep, fix)

    def test_rule_7_the_driver(self):
        keep = self.driver_log("keep", lambda n: 60 * n)
        flat = self.driver_log("flat", lambda n: 100)
        missed, text = self.driver(keep, flat)
        self.assertEqual(missed, [])
        self.assertIn("STORE DRIVER keep reproduces the growth: 3030 MiB in the last third", text)
        # A keep run that does not grow is information only.
        missed, text = self.driver(self.driver_log("keep-flat", lambda n: 80), flat)
        self.assertEqual(missed, [])
        self.assertIn("STORE DRIVER keep does NOT reproduce (information) the growth", text)
        # The fix over 256 MiB in its last third, or growing more than 128 MiB under that.
        self.assert_only(self.driver(keep, self.driver_log("high", lambda n: 400))[0],
                         "the driver with the fix: outside 400 MiB in the last third (at most 256), +0 over")
        self.assert_only(self.driver(keep, self.driver_log("grows", lambda n: 50 if n <= 40 else 200))[0],
                         "the driver with the fix: outside 200 MiB in the last third (at most 256), +150 over")
        # The counts of the store, in either run.
        for end in ("END count_mismatches=1 cut_short=0", "END count_mismatches=0 cut_short=2", ""):
            self.assert_only(self.driver(keep, self.driver_log("end", lambda n: 100, end=end))[0],
                             "the driver (fix) did not end as the store should")
            self.assert_only(self.driver(self.driver_log("keep-end", lambda n: 60 * n, end=end), flat)[0],
                             "the driver (keep) did not end as the store should")
            for p in ("end", "keep-end"):
                (self.root / p).unlink()

    def test_missing_data_ends_with_code_1(self):
        empty = self.root / "empty.txt"
        empty.write_text("LOADED mem_mib=171\n")
        code, text = printed_by(store_memory.main, ["driver", str(empty), str(empty)])
        self.assertEqual(code, 1)
        self.assertIn("STORE NO DATA: no SEND lines", text)
        path = self.run_dir("noloaded")
        (path / "anon-loaded.txt").unlink()
        code, text = printed_by(store_memory.main, ["server", str(path)])
        self.assertEqual(code, 1)
        self.assertIn("STORE NO DATA", text)
        code, text = printed_by(store_memory.main, ["server", str(self.run_dir("ok"))])
        self.assertEqual(code, 0)
        self.assertIn("STORE VERDICT server: ok", text)


if __name__ == "__main__":
    unittest.main(buffer=True)
