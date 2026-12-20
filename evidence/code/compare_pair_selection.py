"""Paired early versus maximum-common-area selection under a locked protocol."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from bitemporal_train import average_precision, threshold_metrics
from diagnose_bitemporal import threshold_for_fpr
from equal_cost_temporal import recall_at_cost
from train_multitemporal import (
    Bundle, TemporalPooling, WINDOWS, bins_ap, checksum, fit,
    histogram_by_block, predict,
)

BOARD = {
    "best_native": ("best", "best"),
    "early_native": ("early", "early"),
    "best_weight_early_pair": ("best", "early"),
    "early_weight_best_pair": ("early", "best"),
}
CONTRASTS = {
    "natural": ("best_native", "early_native"),
    "fixed_best_checkpoint": ("best_native", "best_weight_early_pair"),
    "fixed_early_checkpoint": ("early_weight_best_pair", "early_native"),
}
EVENTS = ("itogon", "thrissur")
METRICS = ("full_ap", "intersection_ap", "full_recall", "background_rate", "equal_cost_recall", "inventory_coverage")


def early_view(best):
    """The slot union preserves both the best partner and the nearest-by-time one."""
    out = copy.copy(best)
    out.selections = np.full_like(best.selections, -1)
    out.common = np.zeros_like(best.common)
    for row, windows in enumerate(best.selections):
        offsets = best.days[row]
        for index, sides in enumerate(windows):
            pre = [int(slot) for slot in sides[0] if slot >= 0]
            post = [int(slot) for slot in sides[1] if slot >= 0]
            if not pre or not post:
                continue
            before = max(pre, key=lambda slot: (offsets[slot], slot))
            after = min(post, key=lambda slot: (offsets[slot], slot))
            assert offsets[before] < 0 < offsets[after] <= WINDOWS[index]
            shared = best.clear[row, before] & best.clear[row, after]
            if shared.any():
                out.selections[row, index, :, 0] = before, after
                out.common[row, index] = shared
            if shared.sum() > best.common[row, index].sum():
                raise ValueError(f"Early pair had more valid area than the maximum rule: {best.patch[row]}")
    out.multiple = out.common
    return out


def index_fingerprint(bundle):
    fingerprints = {}
    for key in ("patch", "region", "labels", "block"):
        arr = np.ascontiguousarray(getattr(bundle, key))
        prefix = json.dumps([arr.shape, arr.dtype.str]).encode()
        digest = hashlib.sha256(prefix)
        digest.update(memoryview(arr).cast("B"))
        fingerprints[key] = digest.hexdigest()
    return fingerprints


def snapshot(bundle):
    return {
        "patches": len(bundle.patch), "events": sorted(set(bundle.region)),
        "fingerprints": index_fingerprint(bundle),
        "windows": {
            str(cutoff): {
                "paired_patches": int(bundle.common[:, i].any(axis=(1, 2)).sum()),
                "paired_pixels": int(bundle.common[:, i].sum()),
                "paired_inventory_pixels": int((bundle.common[:, i] & bundle.labels).sum()),
            } for i, cutoff in enumerate(WINDOWS)
        },
    }


def calibrate(probability, bundle):
    support = bundle.common[:, 1]
    return threshold_for_fpr(np.where(support, probability, 0), bundle.labels, 0.01)


def evaluate(raw, y, mask, common, cutoff_threshold):
    score = np.where(mask, raw, 0)
    fixed = threshold_metrics(score, y, cutoff_threshold)
    matched = threshold_metrics(score, y, threshold_for_fpr(score, y, .01))
    if matched["fpr"] > .01 + 1e-10:
        raise RuntimeError("Empirical one-percent cost was exceeded")
    return {
        "full_ap": average_precision(score, y),
        "intersection_ap": average_precision(raw[common], y[common]),
        "inventory_coverage": np.count_nonzero(mask & y) / max(int(y.sum()), 1),
        "pixel_coverage": float(mask.mean()),
        "paired_patches": int(mask.any(axis=(1, 2)).sum()),
        "inventory_positive_pixels": int(y.sum()),
        "inventory_intersection_pixels": int(np.count_nonzero(common & y)),
        "inventory_recall": fixed.pop("recall"),
        "reference_background_rate": fixed.pop("fpr"),
        "fixed_threshold_metrics": fixed,
        "empirical_1pct_background_recall": matched["recall"],
        "empirical_1pct_actual_background_rate": matched["fpr"],
    }


def cluster_metrics(raw, y, mask, common, groups, blocks, draws, denominators, threshold):
    score = np.where(mask, raw, 0)
    bins = 512
    hist_full = histogram_by_block(score, y, np.ones_like(y), groups, blocks, bins=bins)
    hist_common = histogram_by_block(raw, y, common, groups, blocks, bins=bins)
    hist_observed = histogram_by_block(raw, y, mask, groups, blocks, bins=bins)
    action = (raw >= threshold) & mask
    totals = np.array([
        [
            np.count_nonzero(action[groups == block] & y[groups == block]),
            np.count_nonzero(action[groups == block] & ~y[groups == block]),
            np.count_nonzero(mask[groups == block] & y[groups == block]),
        ] for block in blocks
    ], dtype=np.int64)
    outcomes = draws @ totals
    weighted = draws @ denominators
    return {
        "full_ap": bins_ap((draws @ hist_full.reshape(len(blocks), -1)).reshape(len(draws), 2, bins)),
        "intersection_ap": bins_ap((draws @ hist_common.reshape(len(blocks), -1)).reshape(len(draws), 2, bins)),
        "full_recall": outcomes[:, 0] / np.maximum(weighted[:, 0], 1),
        "background_rate": outcomes[:, 1] / np.maximum(weighted[:, 1], 1),
        "equal_cost_recall": recall_at_cost(hist_observed, denominators, draws, .01),
        "inventory_coverage": outcomes[:, 2] / np.maximum(weighted[:, 0], 1),
    }


def event_scoring(test, raw, thresholds, partition, cutoff, event):
    chosen = test["best"].region == event
    y = test["best"].labels[chosen]
    blocks_for_patches = test["best"].block[chosen]
    index = WINDOWS.index(cutoff)
    masks = {mode: bundle.common[chosen, index] for mode, bundle in test.items()}
    common = masks["best"] & masks["early"]
    blocks = np.unique(blocks_for_patches)
    if len(blocks) < 4 or not np.any(common & y):
        raise ValueError(f"Insufficient intersection or spatial groups for {event} D{cutoff}")
    draws = np.random.default_rng(2073 + cutoff + 100 * EVENTS.index(event)).multinomial(
        len(blocks), np.full(len(blocks), 1 / len(blocks)), 999
    )
    denominators = np.array([
        (y[blocks_for_patches == block].sum(), (~y[blocks_for_patches == block]).sum()) for block in blocks
    ])
    measures, boots = {}, {}
    for name, (weight, mode) in BOARD.items():
        scores = raw[name][chosen]
        measures[name] = evaluate(scores, y, masks[mode], common, thresholds[weight])
        boots[name] = cluster_metrics(
            scores, y, masks[mode], common, blocks_for_patches, blocks, draws, denominators, thresholds[weight],
        )
    intervals = {}
    for name, (improved, control) in CONTRASTS.items():
        intervals[name] = {}
        for quantity in METRICS:
            values = boots[improved][quantity] - boots[control][quantity]
            partition[f"{cutoff}.{event}.{name}.{quantity}"] = values
            intervals[name][quantity] = np.quantile(values, [.025, .975]).tolist()
    grouping_hash = hashlib.sha256(np.ascontiguousarray(draws).tobytes()).hexdigest()
    return {
        "patches": int(chosen.sum()), "positive_patches": int(y.any(axis=(1, 2)).sum()),
        "support_intersection_pixels": int(common.sum()), "spatial_blocks": blocks.tolist(),
        "spatial_draws_sha256": grouping_hash, "methods": measures, "spatial_intervals": intervals,
    }


def run_seed(args, source, validation, test, seed):
    best_root = args.reference / f"ref_{seed}"
    previous = json.loads((best_root / "frozen.json").read_text(encoding="utf-8"))
    if previous["training_seed"] != seed or previous["training_budget_epochs"] != 12:
        raise ValueError("Reference seed or budget differs")
    weight_file = best_root / "best_pair.pt"
    if checksum(weight_file) != previous["checkpoint_sha256"][weight_file.name]:
        raise ValueError("The best-area checkpoint did not match its frozen hash")
    if checksum(args.source / "design.json") != previous["development_manifest_sha256"]:
        raise ValueError("Source archive selection differed from the frozen run")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    model_early, weights, validation_probability, history, selected = fit(
        "best_pair", source["early"], validation["early"], seed, epochs=12, batch=16
    )
    early_path = args.output / "early_pair.pt"
    torch.save(weights, early_path)
    best = TemporalPooling("best_pair").cuda()
    best.load_state_dict(torch.load(weight_file, map_location="cpu", weights_only=True))
    thresholds = {"early": calibrate(validation_probability, validation["early"]), "best": previous["thresholds"]["best_pair"]}
    check_best = predict(best, validation["best"], "best_pair", 60)
    recomputed = calibrate(check_best, validation["best"])
    if abs(recomputed - thresholds["best"]) > 1e-6:
        raise ValueError("Recomputed reference threshold differed")
    locked = {
        "seed": seed, "checkpoint_hash": {"early": checksum(early_path), "best": checksum(weight_file)},
        "thresholds": thresholds, "validation": "Hiroshima D60 fixed <=1% reference-background prediction rate",
        "registration_sha256": checksum(args.registration), "epochs": 12, "selected_early_epoch": selected,
    }
    with (args.output / "frozen.json").open("x", encoding="utf-8") as handle:
        json.dump(locked, handle, indent=2)
    models = {"early": model_early, "best": best}
    by_window, spatial = {}, {}
    for cutoff in WINDOWS:
        raw = {name: predict(models[weight], test[mode], "best_pair", cutoff) for name, (weight, mode) in BOARD.items()}
        by_window[str(cutoff)] = {
            event: event_scoring(test, raw, thresholds, spatial, cutoff, event) for event in EVENTS
        }
        print("SELECTION_TEST", seed, cutoff, json.dumps({
            event: {method: [metrics["full_ap"], metrics["intersection_ap"], metrics["inventory_recall"], metrics["reference_background_rate"], metrics["empirical_1pct_background_recall"]]
                    for method, metrics in row["methods"].items()} for event, row in by_window[str(cutoff)].items()
        }), flush=True)
    with (args.output / "paired_spatial_draws.npz").open("xb") as handle:
        np.savez_compressed(handle, **spatial)
    report = {
        **locked, "early_history": history, "rule_types": BOARD, "contrasts_best_minus_early": CONTRASTS,
        "predictions": by_window, "elapsed_seconds": round(time.perf_counter() - start, 2),
        "datasets": {name: {strategy: snapshot(bundle) for strategy, bundle in split.items()}
                     for name, split in (("training", source), ("calibration", validation), ("test", test))},
    }
    with (args.output / "selection_metrics.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(42, 137, 2026))
    args = parser.parse_args()
    source = Bundle(args.source / "train.npz")
    validation = Bundle(args.source / "validation.npz")
    test = Bundle(args.test / "independent.npz")
    if (set(source.region), set(validation.region), set(test.region)) != (
        {"chimanimani", "dominicamaria"}, {"hiroshima"}, set(EVENTS)
    ):
        raise ValueError("The selected events differ from the locked design")
    if {name: int((test.region == name).sum()) for name in EVENTS} != {"itogon": 223, "thrissur": 390}:
        raise ValueError("Wrong independent archive cohort")
    for group in (source, validation, test):
        assert len(set(group.patch)) == len(group.patch)
    early_test = early_view(test)
    if index_fingerprint(test) != index_fingerprint(early_test):
        raise ValueError("Patch, label or block mapping changed in the selection ablation")
    run_seed(args, {"best": source, "early": early_view(source)},
             {"best": validation, "early": early_view(validation)}, {"best": test, "early": early_test}, args.seed)


if __name__ == "__main__":
    main()
