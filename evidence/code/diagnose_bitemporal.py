import csv
import json
from pathlib import Path

import numpy as np
import torch

from bitemporal_train import UNet, load_splits, infer, threshold_metrics, window_scores, average_precision


def threshold_for_fpr(scores, labels, maximum):
    negatives = np.sort(scores[~labels].ravel())
    rank = len(negatives) - int(np.floor(maximum * len(negatives))) - 1
    return max(float(np.nextafter(negatives[max(0, rank)], np.float32(np.inf))), 1e-7)


def main():
    datasets, _ = load_splits(Path("data"))
    state = torch.load("pilot_checkpoint.pt", weights_only=True, map_location="cpu")
    model = UNet().cuda()
    model.load_state_dict(state["state_dict"])
    results = {}
    for name in ("validation", "holdout"):
        data = datasets[name]
        scores = infer(model, data, 16)
        for days in (30, 60):
            full, support, _ = window_scores(data, scores, days)
            results[(name, days)] = (full, data.labels, support)
    scores, labels, _ = results[("validation", 60)]
    points = {"pilot_f1_threshold": float(state["threshold"])}
    points.update({f"source_fpr_{rate}": threshold_for_fpr(scores, labels, rate) for rate in (0.001, 0.005, 0.01, 0.02, 0.05)})
    out = {}
    rows = []
    for (name, days), (scores, labels, support) in results.items():
        event = "Hiroshima" if name == "validation" else "Hokkaido"
        item = {}
        for subset, subset_scores, subset_labels in (("full", scores, labels), ("paired", scores[support], labels[support])):
            item[subset] = {
                "ap": average_precision(subset_scores, subset_labels),
                "prevalence": float(subset_labels.mean()),
                "source_operating_points": {key: threshold_metrics(subset_scores, subset_labels, t) for key, t in points.items()},
            }
            for threshold in np.linspace(0.01, 0.99, 99):
                result = threshold_metrics(subset_scores, subset_labels, threshold)
                rows.append({"event": event, "days": days, "extent": subset, "threshold": float(threshold), **result})
        out[f"{event}_{days}"] = item
    with Path("diagnostics.json").open("x", encoding="utf-8") as handle:
        json.dump({"source_thresholds": points, "events": out}, handle, indent=2)
    with Path("diagnostics_pr.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("DIAGNOSTICS", json.dumps({key: {"paired_ap": val["paired"]["ap"], "recalls": {point: m["recall"] for point, m in val["full"]["source_operating_points"].items()}} for key, val in out.items()}), flush=True)


if __name__ == "__main__":
    main()
