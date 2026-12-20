"""Secondary rank diagnostic at equal empirical background prediction rates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bitemporal_train import threshold_metrics
from diagnose_bitemporal import threshold_for_fpr
from train_multitemporal import (
    ARMS, WINDOWS, Bundle, TemporalPooling, checksum, histogram_by_block, predict, scope,
)


def recall_at_cost(hists, denominators, multiplicities, rate):
    weighted = (multiplicities @ hists.reshape(len(hists), -1)).reshape(len(multiplicities), 2, -1)
    hits = np.cumsum(weighted[:, 0, ::-1], axis=1)
    errors = np.cumsum(weighted[:, 1, ::-1], axis=1)
    available = errors <= (multiplicities @ denominators[:, 1])[:, None] * rate
    return np.where(available, hits, 0).max(axis=1) / np.maximum(multiplicities @ denominators[:, 0], 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.frozen / "frozen.json").read_text(encoding="utf-8"))
    if checksum(Path(__file__).with_name("train_multitemporal.py")) != protocol["implementation_sha256"]:
        raise ValueError("Frozen model implementation changed")
    data = Bundle(args.data / "independent.npz")
    if sorted(set(data.region)) != ["itogon", "thrissur"]:
        raise ValueError("Unexpected independent event cohort")
    rate = .01
    results = {"note": "Empirical equal-cost rank diagnostic only; no thresholds returned or used to fit a model.", "background_cost": rate, "windows": {}}
    for index, cutoff in enumerate(WINDOWS):
        outputs = {"median_spectral": data.median_score[:, index].astype(np.float32)}
        for arm in ARMS:
            model = TemporalPooling(arm).cuda()
            path = args.frozen / f"{arm}.pt"
            if checksum(path) != protocol["checkpoint_sha256"][path.name]:
                raise ValueError(f"Checkpoint differs for {arm}")
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            outputs[arm] = predict(model, data, arm, cutoff)
        by_event = {}
        for event in sorted(set(data.region)):
            members = data.region == event
            blocks = data.block[members]
            groups = np.unique(blocks)
            truth = data.labels[members]
            denominators = np.array([
                (truth[blocks == group].sum(), (~truth[blocks == group]).sum()) for group in groups
            ])
            draws = np.random.default_rng(cutoff + 197).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), 999)
            arms = {}
            boot = {}
            for arm, scores in outputs.items():
                support = scope(data, arm, cutoff)[members]
                score = scores[members]
                full = np.where(support, score, 0)
                effective = threshold_for_fpr(full, truth, rate)
                arms[arm] = threshold_metrics(full, truth, effective)
                histogram = histogram_by_block(score, truth, support, blocks, groups, bins=1024)
                boot[arm] = recall_at_cost(histogram, denominators, draws, rate)
            intervals = {
                f"{left}__minus__{right}": np.quantile(boot[left] - boot[right], [.025, .975]).tolist()
                for left, right in protocol["primary_contrasts"]
            }
            by_event[event] = {"arms": arms, "recall_difference_intervals": intervals, "spatial_blocks": len(groups)}
        results["windows"][str(cutoff)] = by_event
        print("EQUAL_COST", cutoff, json.dumps({
            event: {arm: m["recall"] for arm, m in report["arms"].items()}
            for event, report in by_event.items()
        }), flush=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
