"""Offline tests (no API calls): scoring rules, the context cutoff and the two-pass merge.

    python -m unittest discover tests
"""
import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import score  # noqa: E402
from code_transcript import overlaps, truncate_to_context  # noqa: E402
from schema import CodedInstance  # noqa: E402

DEMO = ROOT / "example" / "demo_affiliation.txt"


def gold_spans():
    units = score.load_units(DEMO)
    with open(ROOT / "example" / "demo_gold.csv", newline="") as f:
        rows = [(r["code"], r["start_unit_id"], r["end_unit_id"]) for r in csv.DictReader(f)]
    return units, score.to_spans(rows, units)


class ScoreTests(unittest.TestCase):
    def test_perfect_match(self):
        _, g = gold_spans()
        m = score.score({"c": g}, {"c": g})
        tp, fp = sum(m["tp"].values()), sum(m["fp"].values())
        caught, missed = sum(m["caught"].values()), sum(m["missed"].values())
        self.assertEqual(score.prf(tp, fp, caught, missed)[2], 1.0)

    def test_half_cover_counts_wrong_code_does_not(self):
        gold = [(0, 3, "CCI")]
        self.assertEqual(score.score({"c": gold}, {"c": [(3, 3, "CCI")]})["caught"]["CCI"], 0)  # covers 1/4 of gold
        self.assertEqual(score.score({"c": gold}, {"c": [(2, 3, "CCI")]})["caught"]["CCI"], 1)  # covers 2/4 (50% counts)
        m = score.score({"c": gold}, {"c": [(0, 3, "EA")]})
        self.assertEqual((m["fp"]["EA"], m["missed"]["CCI"], m["detected"]["CCI"]), (1, 1, 1))

    def test_unmatched_llm_instance_is_false_positive(self):
        m = score.score({"c": [(0, 1, "EA")]}, {"c": [(0, 1, "EA"), (5, 6, "EA")]})
        self.assertEqual((m["tp"]["EA"], m["fp"]["EA"]), (1, 1))

    def test_window(self):
        units = {"u_0001": (0, 10.0), "u_0002": (1, 481.0)}
        self.assertEqual(score.to_spans([("EA", "u_0001", "u_0002"), ("EA", "u_0002", "u_0002")], units),
                         [(0, 1, "EA")])


class PipelineTests(unittest.TestCase):
    def test_cutoff_drops_late_turns(self):
        text = "[x_0001] A (10.00s–12.00s): hi\n[x_0002] B (540.10s–541.00s): late\n    (laughter A, 541.00s–541.50s: laugh)"
        self.assertEqual(truncate_to_context(text), "[x_0001] A (10.00s–12.00s): hi")

    def test_overlap(self):
        a = CodedInstance(code="EA", start_unit_id="x_0003", end_unit_id="x_0005", confidence="low", rationale="")
        b = CodedInstance(code="CCI", start_unit_id="x_0005", end_unit_id="x_0007", confidence="low", rationale="")
        c = CodedInstance(code="CCI", start_unit_id="x_0006", end_unit_id="x_0007", confidence="low", rationale="")
        self.assertTrue(overlaps(a, b))
        self.assertFalse(overlaps(a, c))


if __name__ == "__main__":
    unittest.main()
