"""CPU checks for round_profile.py.

python3 -B test_round_profile.py
"""
import contextlib
import io
import json
import unittest

import round_profile


def live(rows, first="window_upload", scale=1., host=2.):
    main = {first: .5 * scale, "moe_routed": rows * scale}
    return f"LIVE {rows} " + json.dumps(dict(fill_ms=.1, host_ms=host, read_ms=9., main=main, aux={"moe_shared": 1.}))


def cell(sessions, depth, window, rounds=100):
    return "CELL " + json.dumps(dict(sessions=sessions, depth=depth, rounds_timed=rounds, round_ms_mean=dict(window=window)))


def run(plain, timed):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = round_profile.report(plain, timed)
    return code, out.getvalue()


class Profile(unittest.TestCase):
    def test_parts_by_rows_and_the_check(self):
        # The first window of each number of rows is slow and is left out.
        timed = ["LIVE gpu=RTX free=1 total=2"] + [live(8, scale=50)] + [live(8)] * 60 + [live(16, scale=50)] + [live(16)] * 60
        code, text = run([cell(4, 1, 8.4), cell(4, 3, 16.6), cell(4, 0, None)], timed)
        self.assertEqual(code, 0, text)
        self.assertIn("| moe_routed | 8.000 | 16.000 |", text)
        self.assertIn("| all | 8.500 | 16.500 |", text)
        self.assertIn("| moe_shared | 1.000 | 1.000 |", text)
        self.assertIn("| 8 | 60 | 8.500 | 0.100 | 8.400 | +2.4% | 2.000 |", text)
        self.assertIn("TABLES OK", text)

    def test_cells_of_as_many_rows_are_one_mean_by_rounds(self):
        got = round_profile.plain([cell(2, 3, 14., 300), cell(4, 1, 13., 100), cell(1, 1, 8., 0)])
        self.assertEqual(got, {8: 13.75})

    def test_marks_that_cost_too_much(self):
        code, text = run([cell(4, 1, 7.)], [live(8)] * 60)
        self.assertEqual(code, 3)
        self.assertIn("TABLES MISSED: more than 5% off at [8] rows", text)

    def test_a_host_that_is_as_slow_as_the_card(self):
        _, text = run([cell(4, 1, 8.6)], [live(8, host=8.)] * 60)
        self.assertIn("| 8.000 (the card may have waited) |", text)

    def test_plain_steps_are_no_windows(self):
        code, text = run([cell(4, 1, 8.5)], [live(4, "upload")] * 60 + [live(8)] * 60)
        self.assertEqual(code, 0, text)
        self.assertNotIn("4 rows", text)

    def test_the_cases_of_versus(self):
        got = round_profile.agents([dict(name="agent16K", kind="many", set="agent", prompts=[[1], [2]], max_tokens=9, sessions=[4]),
                                    dict(name="86K", kind="many", set="sessions", prompts=[[1]], max_tokens=9),
                                    dict(name="edit_16K", kind="one", set="agent", prompt=[1], max_tokens=9)])
        self.assertEqual(got, [dict(name="agent16K", prompts=[[1], [2]], max_tokens=9, ignore_end=True)])

    def test_windows_that_are_missing(self):
        code, text = run([cell(4, 1, 8.5), cell(4, 3, 16.5)], [live(8)] * 60 + [live(16)] * 9)
        self.assertEqual(code, 1)
        self.assertIn("too few windows of [16] rows", text)
        self.assertEqual(run([cell(4, 1, 8.5)], [])[0], 1)


if __name__ == "__main__":
    unittest.main()
