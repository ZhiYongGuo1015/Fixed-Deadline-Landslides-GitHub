"""Print the primary D60 coverage and paired detection contrasts."""
import csv
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
def rows(name):
    with (root / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

coverage = [r for r in rows("results/coverage/event_coverage.csv")
            if r["rule"] == "strict_primary" and r["deadline_days"] == "60" and r["event"] != "italy"]
for key in ("earliest_inventory_coverage", "maximum_overlap_inventory_coverage"):
    print(key, f"{100 * mean(float(r[key]) for r in coverage):.2f}%")
scores = rows("results/detection/pair_scores.csv")
for event in ("itogon", "thrissur", "italy"):
    def ap(method):
        return mean(float(r["intersection_ap"]) for r in scores
                    if r["event"] == event and r["deadline_days"] == "60" and r["method"] == method)
    print(event, "AP difference (pp)", f"{100 * (ap('best_native') - ap('early_native')):+.2f}")
