"""CPU checks for governor_table.py.

python3 -B test_governor_table.py
"""
import json
import tempfile
import unittest
from pathlib import Path

import governor_table


def quiet(what):
    out = []
    return what(out.append), out


ROUND = ("MTP ROUNDS sessions {} drafting {} steps {} drafts {}: {} rounds, drafts {:.3f} ms, the rest {:.3f} ms; "
         "the tables 1.000 and 2.000 ms")


def rest(n, drafts):
    return 6 + n + .8 * drafts


def draft(steps, drafts):
    return .1 + .3 * steps + .05 * drafts if steps else 0.


def cell(n, depth, timed=500, name="86K", more=0.):
    d = draft(depth, n * depth)
    return "CELL " + json.dumps(dict(name=name, sessions=n, depth=depth, rounds_timed=timed,
                                     round_ms_mean=dict(draft=d, all=d + rest(n, n * depth) + more)))


def table(lines, **how):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d, "log")
        path.write_text("\n".join(lines), encoding="utf-8")
        return quiet(lambda out: governor_table.report([path], how.pop("least", 100), out=out, **how))


class Table(unittest.TestCase):
    ALL = [cell(n, depth) for n in (1, 2, 3, 4) for depth in range(4)]

    def test_forced_depths_give_the_whole_table(self):
        code, out = table(self.ALL)
        self.assertEqual(code, 0, out)
        text = "\n".join(out)
        self.assertIn("(1, 7.00), (2, 8.00), (3, 9.00), (4, 10.00)", text)
        self.assertIn("&[(4, 13.20), (8, 16.40), (12, 19.60)],", text)
        self.assertIn("within 0.00 ms", text)
        self.assertIn("[0.100, 0.300, 0.050]", text)

    def test_a_missing_mix_gives_no_table(self):
        for gone in ([x for x in self.ALL if x != cell(4, 2)], [x if x != cell(4, 2) else cell(4, 2, timed=99) for x in self.ALL]):
            code, out = table(gone)
            self.assertEqual(code, 1)
            self.assertIn("(4, 8)", out[-1])
            self.assertFalse(any("DRAFT" in line for line in out))
        self.assertEqual(table(["nothing here"])[0], 1)

    def test_rounds_of_the_server_fill_in_and_never_replace(self):
        served = [ROUND.format(4, 4, 2, 5, 300, draft(2, 5), 14.), ROUND.format(4, 4, 2, 5, 100, draft(2, 5), 16.),
                  ROUND.format(4, 4, 2, 8, 9999, 5., 99.),
                  ROUND.format(1, 1, 1, 1, 9999, 5., 99.).replace("ROUNDS", "ROUNDS reading")]
        for lines in (self.ALL + served, served + self.ALL):
            code, out = table(lines)
            self.assertEqual(code, 0, out)
            # 300 rounds of 14 ms and 100 of 16.
            self.assertIn("&[(4, 13.20), (5, 14.50), (8, 16.40), (12, 19.60)],", out)
            self.assertFalse(any("99.0" in line for line in out))

    def test_more_drafts_that_take_less_time_are_looked_at(self):
        code, out = table([x if x != cell(2, 3) else cell(2, 3, more=-3.) for x in self.ALL])
        self.assertEqual(code, 1)
        self.assertIn("2 sessions", out[-1])

    def test_one_case_alone(self):
        code, out = table(self.ALL + [cell(n, d, name="short", more=5.) for n in (1, 2, 3, 4) for d in range(4)], case="86K")
        self.assertEqual(code, 0)
        self.assertIn("(1, 7.00), (2, 8.00), (3, 9.00), (4, 10.00)", "\n".join(out))


if __name__ == "__main__":
    unittest.main(buffer=True)
