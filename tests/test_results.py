import csv
from pathlib import Path
from statistics import mean
import unittest

ROOT = Path(__file__).resolve().parents[1]
def rows(name):
    with (ROOT / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

class ResultsTest(unittest.TestCase):
    def test_coverage(self):
        rs = [r for r in rows("results/coverage/event_coverage.csv")
              if r["rule"] == "strict_primary" and r["deadline_days"] == "60" and r["event"] != "italy"]
        self.assertEqual(len(rs), 6)
        self.assertAlmostEqual(mean(float(r["earliest_inventory_coverage"]) for r in rs), .7926066368, places=8)
        self.assertAlmostEqual(mean(float(r["maximum_overlap_inventory_coverage"]) for r in rs), .9017119152, places=8)

    def test_native_ap(self):
        rs = rows("results/detection/pair_scores.csv")
        for event, expected in (("itogon", 3.363), ("thrissur", 5.237), ("italy", -6.017)):
            def ap(method):
                vals = [float(r["intersection_ap"]) for r in rs
                        if r["event"] == event and r["deadline_days"] == "60" and r["method"] == method]
                self.assertEqual(len(vals), 3)
                return mean(vals)
            self.assertAlmostEqual(100 * (ap("best_native") - ap("early_native")), expected, places=3)

if __name__ == "__main__":
    unittest.main()
