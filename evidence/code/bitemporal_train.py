"""A short two-image U-Net baseline with a whole-event holdout."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def convolution_block(in_channels, channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (16, 32, 64)
        self.down = nn.ModuleList(
            convolution_block(source, target) for source, target in zip((22, *widths), widths)
        )
        self.bottom = convolution_block(widths[-1], 128)
        self.expand = nn.ModuleList(
            nn.ConvTranspose2d(source, target, 2, stride=2)
            for source, target in zip((128, 64, 32), reversed(widths))
        )
        self.up = nn.ModuleList(convolution_block(2 * width, width) for width in reversed(widths))
        self.predict = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottom(x)
        for expand, block, skip in zip(self.expand, self.up, reversed(skips)):
            x = block(torch.cat((expand(x), skip), dim=1))
        return self.predict(x).squeeze(1)


class Pairs(Dataset):
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as bundle:
            self.images = bundle["reflectance"]
            self.valid = bundle["valid"]
            self.labels = bundle["label"].astype(bool)
            self.post_day = bundle["post_day"]
            self.patch = bundle["patch"]
            self.region = bundle["region"]
        if self.images.shape != (len(self.labels), 2, 10, 128, 128):
            raise ValueError(f"Unexpected optical input shape in {path}")
        if self.valid.shape != (len(self.labels), 2, 128, 128) or self.labels.shape[1:] != (128, 128):
            raise ValueError(f"Unexpected quality-mask or label shape in {path}")
        if np.any((self.post_day < 0) | (self.post_day > 60)):
            raise ValueError(f"Post-event images outside the pilot window in {path}")
        self.support = self.valid[:, 0] & self.valid[:, 1]
        self.active = np.flatnonzero((self.post_day > 0) & self.support.any(axis=(1, 2)))
        if not np.array_equal(self.active, np.flatnonzero(self.post_day > 0)):
            raise ValueError(f"A reported image pair has no shared optical support in {path}")

    def __len__(self):
        return len(self.active)

    def get_patch(self, index):
        values = self.images[index].astype(np.float32) / 10000
        valid = self.valid[index]
        values *= valid[:, None, :, :]
        values = np.concatenate((values.reshape(20, 128, 128), valid), axis=0)
        return (
            torch.from_numpy(values), torch.from_numpy(self.labels[index].astype(np.float32)),
            torch.from_numpy(self.support[index]), index,
        )

    def __getitem__(self, slot):
        return self.get_patch(int(self.active[slot]))


def loss_for_support(logits, labels, support, pos_weight):
    supervised = support.float()
    labels = labels.float()
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none", pos_weight=pos_weight)
    bce = (bce * supervised).sum() / supervised.sum().clamp_min(1)
    probability = torch.sigmoid(logits) * supervised
    hit = (probability * labels).sum()
    dice_loss = 1 - (2 * hit + 1) / (probability.sum() + (labels * supervised).sum() + 1)
    return bce + 0.5 * dice_loss


def train_batch(model, optimizer, scaler, x, y, support, pos_weight):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(x)
        loss = loss_for_support(logits, y, support, pos_weight)
    if not torch.isfinite(loss):
        raise FloatingPointError("The training loss is nonfinite")
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return float(loss.detach().cpu())


@torch.inference_mode()
def infer(model, dataset, batch_size):
    model.eval()
    probabilities = np.zeros(dataset.labels.shape, dtype=np.float32)
    for x, _, _, index in DataLoader(dataset, batch_size=batch_size, pin_memory=True):
        with torch.autocast("cuda", dtype=torch.float16):
            predictions = model(x.cuda(non_blocking=True))
        probabilities[index.numpy()] = predictions.float().sigmoid().cpu().numpy()
    return probabilities


def average_precision(scores, labels):
    scores = scores.ravel()
    labels = labels.ravel()
    positive = int(labels.sum())
    if not positive:
        return None
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    cumulative = np.cumsum(labels[order], dtype=np.int64)
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    true_positive = cumulative[ends]
    increments = np.diff(true_positive, prepend=0)
    return float(np.sum(increments * true_positive / (ends + 1)) / positive)


def threshold_metrics(scores, labels, threshold):
    prediction = scores >= threshold
    true_positive = int(np.count_nonzero(prediction & labels))
    false_positive = int(np.count_nonzero(prediction & ~labels))
    false_negative = int(labels.sum()) - true_positive
    negatives = len(labels.ravel()) - int(labels.sum())
    return {
        "tp": true_positive, "fp": false_positive, "fn": false_negative,
        "precision": true_positive / max(true_positive + false_positive, 1),
        "recall": true_positive / max(true_positive + false_negative, 1),
        "f1": 2 * true_positive / max(2 * true_positive + false_positive + false_negative, 1),
        "iou": true_positive / max(true_positive + false_positive + false_negative, 1),
        "fpr": false_positive / max(negatives, 1),
    }


def window_scores(data, probability, days):
    eligible = (data.post_day > 0) & (data.post_day <= days)
    support = data.support & eligible[:, None, None]
    return np.where(support, probability, 0), support, eligible


def assess(data, probabilities, days, threshold):
    scores, support, eligible = window_scores(data, probabilities, days)
    labels = data.labels
    labeled_area = int(labels.sum())
    full = threshold_metrics(scores, labels, threshold)
    full["ap"] = average_precision(scores, labels)
    observed = threshold_metrics(scores[support], labels[support], threshold)
    observed["ap"] = average_precision(scores[support], labels[support])
    return {
        "patches": len(labels),
        "labeled_patches": int(labels.any(axis=(1, 2)).sum()),
        "paired_patches": int(eligible.sum()),
        "paired_labeled_patches": int((eligible & labels.any(axis=(1, 2))).sum()),
        "paired_pixel_coverage": float(support.mean()),
        "paired_landslide_coverage": int(np.count_nonzero(support & labels)) / max(labeled_area, 1),
        "reference_landslide_pixels": labeled_area,
        "observed_landslide_pixels": int(np.count_nonzero(support & labels)),
        "full": full, "observed_only": observed,
    }


def smoke_fit(train, pos_weight):
    observable_positive = (train.labels & train.support).sum(axis=(1, 2))
    indices = np.argsort(-observable_positive)[:12]
    if len(indices) != 12 or min(observable_positive[indices]) == 0:
        raise RuntimeError("Not enough observable positive source patches for the smoke test")
    rows = [train.get_patch(index) for index in indices]
    x, y, support = [torch.stack(items).cuda() for items in list(zip(*rows))[:3]]
    model = UNet().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda")
    log = [train_batch(model, optimizer, scaler, x, y, support, pos_weight) for _ in range(40)]
    result = {
        "patches": len(indices), "steps": len(log),
        "first_five_mean_loss": float(np.mean(log[:5])),
        "last_five_mean_loss": float(np.mean(log[-5:])),
    }
    print("SMOKE", json.dumps(result), flush=True)
    if result["last_five_mean_loss"] >= result["first_five_mean_loss"]:
        raise RuntimeError("Smoke-test loss did not fall")
    return result


def load_splits(source):
    samples = {phase: Pairs(source / f"{phase}.npz") for phase in ("train", "validation", "holdout")}
    groups = {phase: sorted(set(data.region)) for phase, data in samples.items()}
    expected = {"train": ["chimanimani", "dominicamaria"], "validation": ["hiroshima"], "holdout": ["hokkaido"]}
    if groups != expected:
        raise ValueError(f"Unexpected source and held-out events: {groups}")
    patch_lists = [patch for data in samples.values() for patch in data.patch]
    if len(patch_lists) != 1500 or len(set(patch_lists)) != len(patch_lists):
        raise ValueError("Expected 1,500 disjoint input patch IDs")
    return samples, groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("An NVIDIA CUDA device is required")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.manual_seed(42)
    samples, groups = load_splits(args.data)
    train, validation, holdout = (samples[phase] for phase in ("train", "validation", "holdout"))
    valid_positive = np.count_nonzero(train.labels & train.support)
    valid_negative = np.count_nonzero(~train.labels & train.support)
    pos_weight = torch.tensor(min(20, max(1, valid_negative / max(valid_positive, 1))), device="cuda")
    print("GPU", torch.cuda.get_device_name(0), torch.__version__, flush=True)
    print("SPLITS", json.dumps({name: [len(data.labels), len(data.active)] for name, data in samples.items()}), flush=True)
    smoke = smoke_fit(train, pos_weight)

    torch.manual_seed(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = UNet().cuda()
    learning_rate = 0.0003
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda")
    loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=True, pin_memory=True,
        generator=torch.Generator().manual_seed(42),
    )
    training_log = []
    best_ap = -1
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for values, label, support, _ in loader:
            losses.append(train_batch(
                model, optimizer, scaler, values.cuda(non_blocking=True),
                label.cuda(non_blocking=True), support.cuda(non_blocking=True), pos_weight,
            ))
        source_probability = infer(model, validation, args.batch_size)
        source_scores, _, _ = window_scores(validation, source_probability, 60)
        score = average_precision(source_scores, validation.labels)
        if score is None:
            raise RuntimeError("The validation event has no positive pixels")
        entry = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_d60_ap": score}
        training_log.append(entry)
        print("EPOCH", json.dumps(entry), flush=True)
        if score > best_ap:
            best_ap, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_source_probability = source_probability
        if args.patience and epoch - best_epoch >= args.patience:
            print(f"EARLY_STOP epoch={epoch} best={best_epoch}", flush=True)
            break

    source_scores, _, _ = window_scores(validation, best_source_probability, 60)
    thresholds = np.arange(0.05, 0.951, 0.025)
    threshold = float(max(thresholds, key=lambda point: threshold_metrics(source_scores, validation.labels, point)["f1"]))
    model.load_state_dict(best_state)
    holdout_probability = infer(model, holdout, args.batch_size)
    results = {
        str(days): assess(holdout, holdout_probability, days, threshold) for days in (60, 30)
    }
    summary = {
        "device": torch.cuda.get_device_name(0), "torch_version": torch.__version__,
        "seed": 42, "epochs": len(training_log), "epoch_limit": args.epochs,
        "patience": args.patience, "batch_size": args.batch_size, "learning_rate": learning_rate,
        "loss": "positive-weighted BCE plus 0.5 Dice loss on jointly valid pixels",
        "positive_weight": float(pos_weight), "parameter_count": sum(p.numel() for p in model.parameters()),
        "dataset": json.loads((args.data / "dataset.json").read_text(encoding="utf-8")),
        "event_splits": groups,
        "smoke": smoke, "history": training_log, "selected_epoch": best_epoch,
        "threshold": threshold, "threshold_rule": "maximize validation D60 full-area F1 on a fixed grid",
        "validation_d60": assess(validation, best_source_probability, 60, threshold),
        "hokkaido_holdout": results,
        "evaluation_note": "D30 reuses the same checkpoint and threshold. Patches with no eligible pair and pixels outside paired optical support contribute no detected pixels in full-area evaluation.",
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    with (args.output / "metrics.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    torch.save({"state_dict": best_state, "threshold": threshold, "epoch": best_epoch}, args.output / "checkpoint.pt")
    print("FINISHED", json.dumps({
        "selected_epoch": best_epoch, "threshold": threshold,
        "elapsed_seconds": summary["elapsed_seconds"], "hokkaido_holdout": results,
    }), flush=True)


if __name__ == "__main__":
    main()
