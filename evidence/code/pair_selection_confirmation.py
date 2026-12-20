"""Re-use frozen selection checkpoints for TP attribution and confirmation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import compare_pair_selection as comparison
from train_multitemporal import Bundle, TemporalPooling, WINDOWS, checksum, predict


def support_decomposition(test, scores, thresholds, window, event):
    rows = test["best"].region == event
    index = WINDOWS.index(window)
    target = test["best"].labels[rows]
    best = test["best"].common[rows, index]
    early = test["early"].common[rows, index]
    block_ids = test["best"].block[rows]
    groups = np.unique(block_ids)
    categories = {"common": best & early, "best_only": best & ~early, "early_only": early & ~best}
    whole_area = int(target.sum())
    groups_area = np.array([int(target[block_ids == group].sum()) for group in groups])
    draws = np.random.default_rng(8192 + window).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), 999
    )
    denominators = np.maximum(draws @ groups_area, 1)
    inventory = {piece: int(np.count_nonzero(mask & target)) for piece, mask in categories.items()}
    detections, by_block = {}, {}
    for method, (weight, selection) in comparison.BOARD.items():
        observed = best if selection == "best" else early
        tp = (scores[method][rows] >= thresholds[weight]) & target & observed
        detections[method] = {piece: int(np.count_nonzero(tp & support)) for piece, support in categories.items()}
        by_block[method] = {
            piece: np.array([np.count_nonzero(tp[block_ids == group] & support[block_ids == group]) for group in groups])
            for piece, support in categories.items()
        }
    effects = {}
    for contrast, (left, right) in comparison.CONTRASTS.items():
        effects[contrast] = {}
        for piece in categories:
            difference = detections[left][piece] - detections[right][piece]
            distribution = (draws @ (by_block[left][piece] - by_block[right][piece])) / denominators
            effects[contrast][piece] = {
                "tp_difference": difference, "recall_difference": difference / whole_area,
                "interval": np.quantile(distribution, [.025, .975]).tolist(),
            }
    return {
        "inventory_pixels": whole_area, "inventory_pixels_by_support": inventory,
        "inventory_pixels_outside_both": whole_area - sum(inventory.values()),
        "true_positives": detections, "differences_best_minus_early": effects, "spatial_blocks": len(groups),
    }


def read_locked_checkpoints(args, seed):
    root = args.early / f"seed_{seed}"
    lock = json.loads((root / "frozen.json").read_text(encoding="utf-8"))
    reference = json.loads((args.reference / f"ref_{seed}" / "frozen.json").read_text(encoding="utf-8"))
    if lock["seed"] != seed or reference["training_seed"] != seed:
        raise ValueError(f"Unexpected model seed: {seed}")
    if lock["thresholds"]["best"] != reference["thresholds"]["best_pair"]:
        raise ValueError("Best-rule threshold differs from previous freeze")
    weights = {"best": args.reference / f"ref_{seed}" / "best_pair.pt", "early": root / "early_pair.pt"}
    models = {}
    for name, path in weights.items():
        if checksum(path) != lock["checkpoint_hash"][name]:
            raise ValueError(f"Checkpoint hash differed for seed {seed} {name}")
        model = TemporalPooling("best_pair").cuda()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[name] = model
    return models, lock, root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("original", "confirmation"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--early", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    best = Bundle(args.data / "independent.npz")
    early = comparison.early_view(best)
    fingerprint = comparison.index_fingerprint(best)
    if fingerprint != comparison.index_fingerprint(early):
        raise RuntimeError("Identities or masks differ across strategy evaluations")
    events = comparison.EVENTS if args.kind == "original" else ("italy",)
    if sorted(set(best.region)) != sorted(events):
        raise RuntimeError("The real evaluation cohort differs from the required cohort")
    comparison.EVENTS = events
    arms = {"best": best, "early": early}
    results = {
        "cohort_kind": args.kind, "cohort": json.loads((args.data / "design.json").read_text(encoding="utf-8")),
        "fingerprint": fingerprint, "outputs": {},
        "notes": "All deployed thresholds are frozen Hiroshima thresholds. Columns named empirical 1% are rank diagnostics.",
    }
    for seed in (42, 137, 2026):
        models, lock, root = read_locked_checkpoints(args, seed)
        old = json.loads((root / "selection_metrics.json").read_text(encoding="utf-8"))
        if args.kind == "original" and old["datasets"]["test"]["best"]["fingerprints"] != fingerprint:
            raise ValueError("Original 613 labels or patch IDs changed")
        rows, spatial = {}, {}
        for window in WINDOWS:
            raw = {
                name: predict(models[weight], arms[mode], "best_pair", window)
                for name, (weight, mode) in comparison.BOARD.items()
            }
            rows[str(window)] = {}
            for event in events:
                decomposition = support_decomposition(arms, raw, lock["thresholds"], window, event)
                if args.kind == "original":
                    for name, counts in decomposition["true_positives"].items():
                        checked = old["predictions"][str(window)][event]["methods"][name]["fixed_threshold_metrics"]["tp"]
                        if sum(counts.values()) != checked:
                            raise ValueError(f"True-positive fractions did not recompose for {seed} {window} {event} {name}")
                    rows[str(window)][event] = {"decomposition": decomposition}
                else:
                    values = comparison.event_scoring(arms, raw, lock["thresholds"], spatial, window, event)
                    for name, counts in decomposition["true_positives"].items():
                        if sum(counts.values()) != values["methods"][name]["fixed_threshold_metrics"]["tp"]:
                            raise ValueError("Confirmation true-positive fractions did not recompose")
                    rows[str(window)][event] = {**values, "decomposition": decomposition}
            print("PAIR_MECHANISM", args.kind, seed, window, json.dumps({
                event: {
                    "natural_recall_decomposition": {
                        part: result["recall_difference"] for part, result in report["decomposition"]["differences_best_minus_early"]["natural"].items()
                    },
                    "metrics": {arm: [v["full_ap"], v["intersection_ap"], v["inventory_recall"], v["reference_background_rate"], v["empirical_1pct_background_recall"]]
                                for arm, v in report.get("methods", {}).items()},
                } for event, report in rows[str(window)].items()
            }), flush=True)
        results["outputs"][str(seed)] = {"frozen": lock, "windows": rows}
        if spatial:
            args.output.mkdir(parents=True, exist_ok=True)
            with (args.output / f"spatial_draws_seed_{seed}.npz").open("xb") as handle:
                np.savez_compressed(handle, **spatial)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "support_attribution.json").open("x", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
