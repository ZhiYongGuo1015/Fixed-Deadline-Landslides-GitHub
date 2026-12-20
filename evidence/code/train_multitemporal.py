"""Matched-budget temporal pooling experiments and locked external evaluation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from bitemporal_train import UNet, average_precision, loss_for_support, threshold_metrics
from diagnose_bitemporal import threshold_for_fpr


ARMS = ("best_pair", "unmasked_no_time", "masked_no_time", "masked_real")
WINDOWS = (30, 60)


class TemporalPooling(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.use_quality = arm != "unmasked_no_time"
        self.use_time = arm == "masked_real"
        self.embedding = nn.Sequential(nn.Conv2d(11, 6, 3, padding=1), nn.ReLU())
        self.score = nn.Conv2d(6, 1, 1)
        self.day_embedding = nn.Linear(1, 6, bias=False)
        self.day_score = nn.Linear(1, 1, bias=False)
        self.decoder = UNet()

    def forward(self, images, quality, present, days):
        batch, frames, channels, height, width = images.shape
        if self.use_quality:
            active = quality & present[..., None, None]
            images = images * active.unsqueeze(2)
            quality_input = active.unsqueeze(2).to(images.dtype)
        else:
            active = present[..., None, None].expand_as(quality)
            quality_input = torch.zeros_like(images[:, :, :1])
        stacked = torch.cat((images, quality_input), dim=2)
        features = self.embedding(stacked.reshape(batch * frames, channels + 1, height, width))
        day = torch.sign(days) * torch.log1p(torch.abs(days)) / 6
        day = day.reshape(batch * frames, 1)
        if not self.use_time:
            day = torch.zeros_like(day)
        features = features + self.day_embedding(day)[..., None, None]
        logits = self.score(features) + self.day_score(day)[..., None, None]
        features = features.reshape(batch, 2, 2, 6, height, width)
        weights = torch.sigmoid(logits.float()).reshape(batch, 2, 2, 1, height, width)
        weights = weights * active.reshape(batch, 2, 2, 1, height, width)
        pooled = (features * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1e-5)
        pre, post = pooled[:, 0], pooled[:, 1]
        count = active.reshape(batch, 2, 2, height, width).sum(dim=2)
        context = torch.cat(((count > 0).float(), count.float() / 2), dim=1)
        return self.decoder(torch.cat((pre, post, post - pre, context), dim=1))


class Bundle:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            for field in (
                "images", "clear", "days", "selections", "labels", "region", "block", "patch",
                "median_score", "median_support", "file_date",
            ):
                setattr(self, field, archive[field])
        self.labels = self.labels.astype(bool)
        if len(self.labels) != len(set(self.patch)):
            raise ValueError("Patch IDs repeat in a temporal bundle")
        self.common = np.zeros((len(self.labels), 2, *self.labels.shape[1:]), dtype=bool)
        self.multiple = self.common.copy()
        for i, cutoffs in enumerate(self.selections):
            for window, sides in enumerate(cutoffs):
                if min(sides[:, 0]) < 0:
                    continue
                self.common[i, window] = self.clear[i, sides[0, 0]] & self.clear[i, sides[1, 0]]
                self.multiple[i, window] = (
                    self.clear[i, sides[0][sides[0] >= 0]].any(axis=0)
                    & self.clear[i, sides[1][sides[1] >= 0]].any(axis=0)
                )
                if np.any(self.common[i, window] & ~self.multiple[i, window]):
                    raise ValueError("The strong-pair support is not nested in the learned multiframe support")


class View(Dataset):
    def __init__(self, bundle, cutoff, arm):
        self.bundle = bundle
        self.window = WINDOWS.index(cutoff)
        self.arm = arm
        self.indices = np.flatnonzero(bundle.common[:, self.window].any(axis=(1, 2)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, number):
        source = self.bundle
        row = self.indices[number]
        positions = source.selections[row, self.window].copy()
        if self.arm == "best_pair":
            positions[:, 1] = -1
        positions = positions.ravel()
        present = positions >= 0
        positions = np.maximum(positions, 0)
        images = source.images[row, positions].astype(np.float32) / 10000
        clear = source.clear[row, positions] & present[:, None, None]
        days = source.days[row, positions].astype(np.float32) * present
        return (
            torch.from_numpy(images), torch.from_numpy(clear), torch.from_numpy(present),
            torch.from_numpy(days), torch.from_numpy(source.labels[row].astype(np.float32)),
            torch.from_numpy(source.common[row, self.window]), int(row),
        )


@torch.inference_mode()
def predict(model, bundle, arm, cutoff, batch=16):
    model.eval()
    array = np.zeros(bundle.labels.shape, dtype=np.float32)
    view = View(bundle, cutoff, arm)
    for x, clear, present, days, _, _, row in DataLoader(view, batch_size=batch, pin_memory=True):
        with torch.autocast("cuda", dtype=torch.float16):
            z = model(*[item.cuda(non_blocking=True) for item in (x, clear, present, days)])
        array[row.numpy()] = z.float().sigmoid().cpu().numpy()
    return array


def scope(bundle, arm, cutoff):
    week = WINDOWS.index(cutoff)
    if arm == "median_spectral":
        return bundle.median_support[:, week]
    if arm == "best_pair":
        return bundle.common[:, week]
    return bundle.multiple[:, week]


def measure(bundle, probabilities, cutoff, arm, threshold):
    support = scope(bundle, arm, cutoff)
    common = bundle.common[:, WINDOWS.index(cutoff)]
    y = bundle.labels
    scores = np.where(support, probabilities, 0)
    return {
        "patches": len(y),
        "positive_patches": int(y.any(axis=(1, 2)).sum()),
        "covered_patches": int(support.any(axis=(1, 2)).sum()),
        "landslide_coverage": np.count_nonzero(support & y) / max(int(y.sum()), 1),
        "pixel_coverage": float(support.mean()),
        "common_ap": average_precision(probabilities[common], y[common]),
        "full_ap": average_precision(scores, y),
        "operating_point": threshold_metrics(scores, y, threshold),
    }


def fit(arm, source, validation, seed, epochs, batch):
    torch.manual_seed(seed)
    model = TemporalPooling(arm).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    scaler = torch.amp.GradScaler("cuda")
    pool = View(source, 60, arm)
    support = source.common[:, 1]
    positive = int(np.count_nonzero(source.labels & support))
    negative = int(np.count_nonzero(~source.labels & support))
    pos_weight = torch.tensor(min(20, max(1, negative / max(positive, 1))), device="cuda")
    batches = DataLoader(
        pool, batch_size=batch, pin_memory=True, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    history = []
    top = -1
    common = validation.common[:, 1]
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for images, clear, present, days, label, mask, _ in batches:
            images, clear, present, days, label, mask = [
                item.cuda(non_blocking=True) for item in (images, clear, present, days, label, mask)
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                z = model(images, clear, present, days)
                loss = loss_for_support(z, label, mask, pos_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss for {arm}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
        prob = predict(model, validation, arm, 60, batch)
        score = average_precision(prob[common], validation.labels[common])
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "validation_common_ap": score}
        history.append(record)
        if score is not None and score > top:
            top = score
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            selected = epoch
            best_prob = prob
        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            print("OPTIMIZE", arm, json.dumps(record), flush=True)
    model.load_state_dict(best)
    return model, best, best_prob, history, selected


def record_text(target, data):
    with target.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def development(data, destination, epochs, batch, seed):
    source, validation, dev = (Bundle(data / f"{phase}.npz") for phase in ("train", "validation", "development"))
    if (set(source.region), set(validation.region), set(dev.region)) != (
        {"chimanimani", "dominicamaria"}, {"hiroshima"}, {"hokkaido"}
    ):
        raise ValueError("Unexpected training, calibration, or development events")
    summary = {"epochs": epochs, "batch": batch, "seed": seed, "gpu": torch.cuda.get_device_name(0), "arms": {}}
    for arm in (*ARMS, "median_spectral"):
        if arm == "median_spectral":
            baseline = validation.median_score[:, 1].astype(np.float32)
            predictions = {cutoff: dev.median_score[:, i].astype(np.float32) for i, cutoff in enumerate(WINDOWS)}
            history, selected = [], None
        else:
            model, weights, baseline, history, selected = fit(arm, source, validation, seed, epochs, batch)
            predictions = {cutoff: predict(model, dev, arm, cutoff, batch) for cutoff in WINDOWS}
            torch.save(weights, destination / f"{arm}.pt")
        threshold = threshold_for_fpr(np.where(scope(validation, arm, 60), baseline, 0), validation.labels, .01)
        summary["arms"][arm] = {
            "threshold": threshold, "history": history, "selected_epoch": selected,
            "validation": measure(validation, baseline, 60, arm, threshold),
            "hokkaido_dev": {str(cutoff): measure(dev, predictions[cutoff], cutoff, arm, threshold) for cutoff in WINDOWS},
        }
        print("DEVELOPMENT", arm, json.dumps({k: (m["common_ap"], m["operating_point"]["recall"], m["operating_point"]["fpr"])
                                             for k, m in summary["arms"][arm]["hokkaido_dev"].items()}), flush=True)
    record_text(destination / "development.json", summary)
    checkpoint_names = [f"{arm}.pt" for arm in ARMS]
    freeze = {
        "training_seed": seed, "training_budget_epochs": epochs, "trained_arms": ARMS,
        "checkpoint_sha256": {name: checksum(destination / name) for name in checkpoint_names},
        "thresholds": {arm: outcome["threshold"] for arm, outcome in summary["arms"].items()},
        "implementation_sha256": checksum(Path(__file__)),
        "development_manifest_sha256": checksum(data / "design.json"),
        "training_events": ["chimanimani", "dominicamaria"], "calibration_event": "hiroshima",
        "development_event": "hokkaido", "independent_events": ["itogon", "newzealand", "thrissur"],
        "cutoffs": WINDOWS, "primary_cutoff": 60, "primary_metric": "exact AP on best-pair common support",
        "operating_rule": "at most 1% reference-background prediction rate in Hiroshima D60; carry threshold across all events and windows",
        "spatial_interval": "paired 5-km block bootstrap, 999 draws, 512-bin common-domain AP and exact operational recall",
        "primary_contrasts": [["masked_real", "best_pair"], ["masked_real", "masked_no_time"], ["masked_no_time", "unmasked_no_time"]],
    }
    record_text(destination / "frozen.json", freeze)
    print("FROZEN", json.dumps(freeze), flush=True)


def histogram_by_block(score, label, support, blocks, keys, bins=512):
    output = np.zeros((len(keys), 2, bins), dtype=np.int64)
    for i, block in enumerate(keys):
        rows = blocks == block
        values = score[rows][support[rows]]
        y = label[rows][support[rows]]
        bin_numbers = np.minimum((values * bins).astype(np.int32), bins - 1)
        output[i, 0] = np.bincount(bin_numbers[y], minlength=bins)
        output[i, 1] = np.bincount(bin_numbers[~y], minlength=bins)
    return output


def bins_ap(histogram):
    positives = histogram[:, 0, ::-1]
    total = histogram.sum(axis=1)[:, ::-1]
    precision = np.cumsum(positives, axis=1) / np.maximum(np.cumsum(total, axis=1), 1)
    return (precision * positives).sum(axis=1) / np.maximum(positives.sum(axis=1), 1)


def bootstrap(bundle, event, masks, scores, point_results, thresholds, contrasts, cutoff=60):
    here = bundle.region == event
    labels = bundle.labels[here]
    groups = bundle.block[here]
    common = masks[here]
    unique = np.unique(groups)
    if len(unique) < 4 or not labels[common].any():
        return {"spatial_blocks": len(unique), "intervals": {}}
    rng = np.random.default_rng(920 + cutoff)
    draws = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=999)
    ap, recall = {}, {}
    for arm, raw in scores.items():
        score = raw[here]
        hist = histogram_by_block(score, labels, common, groups, unique)
        ap[arm] = bins_ap((draws @ hist.reshape(len(unique), -1)).reshape(len(draws), 2, -1))
        valid = scope(bundle, arm, cutoff)[here]
        hit = (score >= thresholds[arm]) & valid & labels
        pos = np.array([labels[groups == group].sum() for group in unique])
        hits = np.array([hit[groups == group].sum() for group in unique])
        recall[arm] = (draws @ hits) / np.maximum(draws @ pos, 1)
    intervals = {}
    for left, right in contrasts:
        key = f"{left}__minus__{right}"
        intervals[key] = {
            "common_ap_difference": point_results[left]["common_ap"] - point_results[right]["common_ap"],
            "common_ap_interval": np.quantile(ap[left] - ap[right], [0.025, 0.975]).tolist(),
            "full_recall_difference": point_results[left]["operating_point"]["recall"] - point_results[right]["operating_point"]["recall"],
            "full_recall_interval": np.quantile(recall[left] - recall[right], [0.025, 0.975]).tolist(),
        }
    return {"spatial_blocks": len(unique), "intervals": intervals}


def event_measure(bundle, scores, arm, threshold, cutoff, event):
    subset = bundle.region == event
    common = bundle.common[subset, WINDOWS.index(cutoff)]
    support = scope(bundle, arm, cutoff)[subset]
    truth = bundle.labels[subset]
    probability = scores[subset]
    full = np.where(support, probability, 0)
    return {
        "patches": len(truth), "labeled_patches": int(truth.any(axis=(1, 2)).sum()),
        "landslide_coverage": int(np.count_nonzero(support & truth)) / max(int(truth.sum()), 1),
        "paired_pixel_coverage": float(support.mean()),
        "common_ap": average_precision(probability[common], truth[common]),
        "common_prevalence": float(truth[common].mean()) if common.any() else None,
        "full_ap": average_precision(full, truth),
        "operating_point": threshold_metrics(full, truth, threshold),
    }


def independent(data, frozen, output, batch):
    protocol = json.loads((frozen / "frozen.json").read_text(encoding="utf-8"))
    if protocol["implementation_sha256"] != checksum(Path(__file__)):
        raise ValueError("Evaluation implementation differs from the frozen model protocol")
    model_weights = {}
    for arm in ARMS:
        checkpoint = frozen / f"{arm}.pt"
        if checksum(checkpoint) != protocol["checkpoint_sha256"][checkpoint.name]:
            raise ValueError(f"Frozen checkpoint hash changed: {arm}")
        model_weights[arm] = torch.load(checkpoint, weights_only=True, map_location="cpu")
    bundle = Bundle(data / "independent.npz")
    events = sorted(set(bundle.region))
    if not events or not set(events).issubset(protocol["independent_events"]):
        raise ValueError("Unexpected independent region")
    result = {"protocol": protocol, "test_manifest": json.loads((data / "design.json").read_text(encoding="utf-8")), "windows": {}}
    for cutoff in WINDOWS:
        scores = {"median_spectral": bundle.median_score[:, WINDOWS.index(cutoff)].astype(np.float32)}
        for arm in ARMS:
            model = TemporalPooling(arm).cuda()
            model.load_state_dict(model_weights[arm])
            scores[arm] = predict(model, bundle, arm, cutoff, batch)
        points = protocol["thresholds"]
        by_event = {
            event: {arm: event_measure(bundle, probabilities, arm, points[arm], cutoff, event)
                    for arm, probabilities in scores.items()}
            for event in events
        }
        spatial = {
            event: bootstrap(bundle, event, bundle.common[:, WINDOWS.index(cutoff)], scores,
                             by_event[event], points, protocol["primary_contrasts"], cutoff)
            for event in events
        }
        result["windows"][str(cutoff)] = {"events": by_event, "spatial": spatial}
        print("INDEPENDENT", cutoff, json.dumps({
            event: {arm: [m["common_ap"], m["operating_point"]["recall"], m["operating_point"]["fpr"]]
                    for arm, m in outcomes.items()} for event, outcomes in by_event.items()
        }), flush=True)
    record_text(output / "independent.json", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    if args.frozen:
        independent(args.data, args.frozen, args.output, args.batch)
    else:
        development(args.data, args.output, args.epochs, args.batch, args.seed)
    print("ELAPSED", round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()
