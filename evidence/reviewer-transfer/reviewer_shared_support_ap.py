"""Compare all fixed selection policies on the same observable pixels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import train_multitemporal as tm

from compare_pair_selection import index_fingerprint
from reviewer_siamese import POLICIES, SEEDS, TRAINED, SiamDiff, views


def all_five_ap(a):
    tests = views(a.test / "independent.npz", (30, 60))
    base = tests["maximum"]
    events = sorted(set(base.region))
    if events != ["palu", "puerto_rico"]:
        raise ValueError("Expected the two prospectively registered events")
    point = {}
    book = {}
    metrics = {"scope": "All five input rules share the same pixels in each event and cutoff",
               "fingerprints": index_fingerprint(base), "windows": {}}
    for j, cutoff in enumerate(tm.WINDOWS):
        shared = np.logical_and.reduce([test.common[:, j] for test in tests.values()])
        metrics["windows"][str(cutoff)] = {}
        for event in events:
            region = base.region == event
            blocks = np.unique(base.block[region])
            hit = shared[region] & base.labels[region]
            draws = np.random.default_rng(1201 + cutoff).multinomial(
                len(blocks), np.full(len(blocks), 1 / len(blocks)), 999
            )
            book[cutoff, event] = region, blocks, draws, shared[region]
            metrics["windows"][str(cutoff)][event] = {
                "common_pixels": int(shared[region].sum()),
                "common_positive_pixels": int(hit.sum()),
                "all_blocks": len(blocks),
                "positive_blocks": len(np.unique(base.block[region][hit.any(axis=(1, 2))])),
                "model_runs": {},
                "equal_seed_means": {},
            }
    runs = {}
    for seed in SEEDS:
        old = json.loads((a.old_early / f"seed_{seed}" / "frozen.json").read_text())
        trained = a.models / f"seed_{seed}"
        siam = json.loads((trained / "freeze.json").read_text())
        models = {
            "old": {
                "earliest": (a.old_early / f"seed_{seed}" / "early_pair.pt", old["checkpoint_hash"]["early"]),
                "maximum": (a.reference / f"ref_{seed}" / "best_pair.pt", old["checkpoint_hash"]["best"]),
            },
            "siam": {key: (trained / f"{key}.pt", siam["arms"][key]["weights_sha256"]) for key in TRAINED},
        }
        for family, weights in models.items():
            for training, (path, digest) in weights.items():
                model = (SiamDiff("best_pair") if family == "siam" else tm.TemporalPooling("best_pair")).cuda()
                if digest != tm.checksum(path):
                    raise ValueError(f"Checkpoint changed: {path}")
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                for cutoff in tm.WINDOWS:
                    for policy in POLICIES if training == "maximum" else (training,):
                        score = tm.predict(model, tests[policy], "best_pair", cutoff)
                        method = f"{family}.{training}.{policy}"
                        run_name = f"{seed}.{method}"
                        for event in events:
                            region, blocks, draws, support = book[cutoff, event]
                            value = score[region]
                            labels = base.labels[region]
                            ap = tm.average_precision(value[support], labels[support])
                            histogram = tm.histogram_by_block(value, labels, support, base.block[region], blocks, bins=512)
                            boot = tm.bins_ap((draws @ histogram.reshape(len(blocks), -1)).reshape(999, 2, 512))
                            point[cutoff, event, run_name] = ap
                            runs[cutoff, event, run_name] = boot
                            metrics["windows"][str(cutoff)][event]["model_runs"][run_name] = ap
        print("SHARED_SUPPORT_SEED", seed, flush=True)
    for (cutoff, event) in book:
        item = metrics["windows"][str(cutoff)][event]
        methods = sorted({name.split(".", 1)[1] for name in item["model_runs"]})
        for method in methods:
            reference = method.split(".")[0] + ".maximum.maximum"
            delta = [point[cutoff, event, f"{seed}.{method}"] - point[cutoff, event, f"{seed}.{reference}"] for seed in SEEDS]
            boot_delta = np.mean([runs[cutoff, event, f"{seed}.{method}"] -
                                  runs[cutoff, event, f"{seed}.{reference}"] for seed in SEEDS], axis=0)
            item["equal_seed_means"][method] = {
                "ap": float(np.mean([point[cutoff, event, f"{seed}.{method}"] for seed in SEEDS])),
                "ap_difference_vs_maximum_native": float(np.mean(delta)),
                "spatial_interval": np.quantile(boot_delta, [.025, .975]).tolist(),
            }
    a.output.mkdir(parents=True, exist_ok=False)
    with (a.output / "shared_support.json").open("x", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("test", "output", "models", "old-early", "reference"):
        p.add_argument(f"--{key}", type=Path, required=True)
    all_five_ap(p.parse_args())
