"""CPU checks for mtp_speed.py.

python3 -B test_mtp_speed.py
"""
import unittest

from mtp_speed import PARTS, report


def cell(depth, total, **more):
    ms = dict.fromkeys(PARTS, 1.0)
    return dict(dict(name="long", sessions=4, depth=depth, temperature=1.0, runs=3, tok_s_total=total,
                     tok_s_mean=30.0, tok_s_median=35.0, tokens_per_round=1.5, right_share=[.5] * depth,
                     round_ms_median=ms, read_tok_s=[1000.0] * 4), **more)


def lines(rows):
    out = []
    return report(rows, out.append), [[v.strip() for v in line.split("|")[1:-1]] for line in out]


class Table(unittest.TestCase):
    def test_depths_are_compared_by_the_total(self):
        # The median of the sessions says that drafts gain. All tokens together say that they lose.
        wrong, out = lines([cell(0, 120.0, tok_s_median=20.0), cell(1, 90.0, same_as_depth_0=12, differences=[])])
        self.assertEqual(wrong, 0)
        self.assertEqual(out[0][4:8], ["total tok/s", "x plain", "mean", "median"])
        self.assertEqual(out[3][4:8], ["90.0", "0.75", "30.0", "35.0"])
        self.assertEqual(out[3][-1], "12/12")

    def test_a_cell_without_a_timed_round(self):
        nothing = dict.fromkeys(PARTS)
        empty = dict(tok_s_mean=None, tok_s_median=None, round_ms_median=nothing)
        wrong, out = lines([cell(0, None, **empty), cell(2, 90.0, round_ms_median=nothing)])
        self.assertEqual(wrong, 0)
        self.assertEqual(out[2][4:8], ["-"] * 4)
        self.assertEqual(out[3][4:6], ["90.0", "-"])
        self.assertEqual(out[3][10:16], ["-"] * 6)

    def test_another_answer_is_counted_near_tie_or_not(self):
        differences = [dict(at=5, gap=0.0, seed=0, session=0)]
        wrong, _ = lines([cell(0, 100.0), cell(1, 90.0, same_as_depth_0=11, differences=differences)])
        self.assertEqual(wrong, 1)


if __name__ == "__main__":
    unittest.main(buffer=True)
