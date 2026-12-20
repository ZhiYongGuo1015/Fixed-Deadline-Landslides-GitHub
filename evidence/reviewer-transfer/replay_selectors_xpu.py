"""Local FP32 fallback for the frozen-selector evaluations when CUDA is occupied."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parent
SEEDS = (42, 137, 2026)


def checkpoint_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def replay(model, view, window, device, modelkit):
    source = modelkit.View(view, window, "best_pair")
    answer = np.zeros(view.labels.shape, dtype=np.float32)
    for x, mask, present, days, _, _, rows in DataLoader(source, batch_size=24):
        out = model(*(t.to(device) for t in (x, mask, present, days))).sigmoid().cpu().numpy()
        answer[rows.numpy()] = out
    return answer


def budget_metrics(probabilities, labels, support, calibration):
    scores = np.where(support, probabilities, 0)
    negative = np.sort(scores[~labels])
    positive = np.sort(scores[labels])
    results = {}

    def at_threshold(threshold):
        threshold = np.float32(threshold)
        fp = len(negative) - int(negative.searchsorted(threshold))
        tp = len(positive) - int(positive.searchsorted(threshold))
        return {"recall": tp / len(positive), "fpr": fp / len(negative),
                "precision": tp / max(tp + fp, 1)}

    for key, calibrated in calibration.items():
        rate = float(key)
        rank = max(0, len(negative) - int(np.floor(rate * len(negative))) - 1)
        local = max(float(np.nextafter(negative[rank], np.float32(np.inf))), 1e-7)
        results[key] = {"source_transfer": at_threshold(calibrated),
                        "test_rank_diagnostic": at_threshold(local)}
    return results


def evaluate(views, window, family, models, thresholds, modelkit, selection, device):
    scores = {}
    policies = tuple(views)
    for rule, model in models.items():
        for policy in (policies if rule == "maximum" else (rule,)):
            scores[rule, policy] = replay(model, views[policy], window, device, modelkit)
    ref = scores["maximum", "maximum"]
    base = views["maximum"]
    time = modelkit.WINDOWS.index(window)
    all_shared = np.logical_and.reduce([view.common[:, time] for view in views.values()])
    results = {}
    for event in sorted(set(base.region)):
        subset = base.region == event
        common = all_shared[subset]
        label = base.labels[subset]
        for (training, rule), probabilities in scores.items():
            result = selection.event_results(views, probabilities, thresholds[training], rule,
                                             window, event, ref, "maximum")
            result["all_five_common_ap"] = selection.average_precision(
                probabilities[subset][common], label[common])
            result["all_five_common_inventory"] = int((common & label).sum())
            results.setdefault(event, {})[f"{family}.{training}.{rule}"] = result
    return results


def assessed_weights(seed, family, args, modelkit, selection, device, reference):
    if family == "old":
        evidence = args.evidence / "detection" / f"seed_{seed}"
        frozen = json.loads((evidence / "frozen.json").read_text())
        rules = ("earliest", "maximum")
        hashes = {r: frozen["checkpoint_hash"][w] for r, w in zip(rules, ("early", "best"))}
        thresholds = {r: reference[f"{seed}.{w}"] for r, w in zip(rules, ("early", "best"))}
        files = {r: evidence / "weights" / f"{w}_pair.pt" for r, w in zip(rules, ("early", "best"))}
        ctor = modelkit.TemporalPooling
    else:
        folder = args.siamese / f"seed_{seed}"
        frozen = json.loads((folder / "freeze.json").read_text(encoding="utf-8-sig"))
        rules = selection.TRAINED
        hashes = {r: frozen["arms"][r]["weights_sha256"] for r in rules}
        thresholds = {r: frozen["arms"][r]["thresholds"] for r in rules}
        files = {r: folder / f"{r}.pt" for r in rules}
        ctor = selection.SiamDiff
    models = {}
    for r in rules:
        assert checkpoint_hash(files[r]) == hashes[r], files[r]
        model = ctor("best_pair").eval().to(device)
        model.load_state_dict(torch.load(files[r], weights_only=True, map_location="cpu"))
        models[r] = model
    return models, thresholds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("evidence", "selector-input", "factorial", "protocol-code", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--siamese", type=Path)
    p.add_argument("--family", choices=("old", "siam"))
    p.add_argument("--device", default="xpu")
    p.add_argument("--only-d60", action="store_true")
    args = p.parse_args()
    sys.path[:0] = [str(ROOT / "learned"), str(args.protocol_code)]
    import reviewer_siamese as selection
    import train_multitemporal as toolkit

    selection.budget_metrics = budget_metrics
    windows = (30, 60)
    reference = json.loads(args.factorial.read_text(encoding="utf-8-sig"))["source_thresholds"]
    views = selection.views(args.selector_input, windows)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        outcome = {"seed": seed, "device": str(device), "precision": "float32",
                   "fingerprints": selection.index_fingerprint(views["maximum"]),
                   "thresholds": {}, "windows": {}}
        families = (args.family,) if args.family else (("old", "siam") if args.siamese else ("old",))
        for family in families:
            models, threshold = assessed_weights(seed, family, args, toolkit, selection,
                                                device, reference)
            outcome["thresholds"].update({family + "_" + k: v for k, v in threshold.items()})
            for window in (60,) if args.only_d60 else windows:
                output = evaluate(views, window, family, models, threshold, toolkit, selection, device)
                merged = outcome["windows"].setdefault(str(window), {})
                for event, policies in output.items():
                    merged.setdefault(event, {}).update(policies)
                print(f"REPLAY {seed} {family} D{window}", flush=True)
        (args.output / f"seed_{seed}.json").write_text(
            json.dumps(outcome, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
