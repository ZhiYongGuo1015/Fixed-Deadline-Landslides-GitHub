"""Use the frozen native models for seven-deadline precision/recall sensitivity."""

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
DEADLINES = (7, 14, 21, 30, 45, 60, 90)
POLICIES = ("earliest", "maximum")
WEIGHT_LABELS = ("early", "best")
SEEDS = (42, 137, 2026)
RATES = ("0.001", "0.005", "0.01", "0.02", "0.05")
BINS = 8192


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_models(module, detection, device, calibration):
    models = {}
    for sid, seed in enumerate(SEEDS):
        root = detection / f"seed_{seed}"
        freeze = json.loads((root / "frozen.json").read_text())
        for i, family in enumerate(WEIGHT_LABELS):
            weights = root / "weights" / f"{family}_pair.pt"
            assert digest(weights) == freeze["checkpoint_hash"][family]
            model = module.TemporalPooling("best_pair").eval().to(device)
            model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
            thresholds = calibration[f"{seed}.{family}"]
            assert abs(thresholds["0.01"] - freeze["thresholds"][family]) < 1e-6
            models[sid, i] = model, np.array([thresholds[r] for r in RATES])
    return models


@torch.inference_mode()
def predict(model, tensors, batch):
    logits = []
    for a in range(0, len(tensors[0]), batch):
        b = a + batch
        logits.append(model(*(item[a:b] for item in tensors)).sigmoid().cpu().numpy())
    return np.concatenate(logits)


def prepare_chunk(input_tiles, policy, device):
    images, validity, slots_by_patch, record_map = [], [], [], {}
    for i, (x, q, _, rules, _, *_) in enumerate(input_tiles):
        slots = rules[policy][:, :, 0]
        slots_by_patch.append(slots)
        for a, b in sorted({tuple(row) for row in slots if min(row) >= 0}):
            record_map[i, a, b] = len(images)
            images.append(x[[a, a, b, a]])
            validity.append(q[[a, a, b, a]])
    if not images:
        return None, slots_by_patch, record_map
    values = torch.from_numpy(np.stack(images)).to(device, dtype=torch.float32).div_(10000)
    clear = torch.from_numpy(np.stack(validity)).to(device)
    present = torch.tensor((True, False, True, False), device=device).expand(len(values), -1)
    day = torch.zeros((len(values), 4), device=device)
    return (values, clear, present, day), slots_by_patch, record_map


def bins(scores):
    return np.minimum((scores * BINS).astype(np.int32), BINS-1)


def hist_add(hist, scores, y):
    ranks = bins(scores)
    hist[0] += np.bincount(ranks[~y], minlength=BINS)
    hist[1] += np.bincount(ranks[y], minlength=BINS)


def ap(hist):
    neg, pos = hist[:, ::-1].astype(np.float64)
    n = pos.sum()
    if not n:
        return None
    pos_so_far = pos.cumsum()
    all_so_far = (pos + neg).cumsum()
    precision = np.divide(pos_so_far, all_so_far, out=np.zeros_like(pos_so_far), where=all_so_far > 0)
    return float((precision * pos).sum() / n)


def rate_at_budget(hist, rate, nneg, npos):
    neg, pos = hist[:, ::-1]
    steps = np.flatnonzero(neg.cumsum() > int(np.floor(rate * nneg)))
    edge = int(steps[0]) if len(steps) else len(neg)
    return {"recall": float(pos[:edge].sum() / npos), "fpr": float(neg[:edge].sum() / nneg)}


def summarize(data, selected, full, common, inventory, total, reference):
    out = {}
    seed_values = {}
    nneg = total - inventory
    for j, deadline in enumerate(DEADLINES):
        records = {}
        for i, policy in enumerate(POLICIES):
            values = {}
            for s, seed in enumerate(SEEDS):
                joint_ap = ap(common[s, i, j])
                values[str(seed)] = {
                    "shared_ap": joint_ap,
                    "hir_transfer": {
                        r: {"recall": float(data[s, i, j, a, 1] / inventory),
                            "fpr": float(data[s, i, j, a, 0] / nneg)}
                        for a, r in enumerate(RATES)
                    },
                    "equal_cost_histogram": {
                        r: rate_at_budget(full[s, i, j], float(r), nneg, inventory)
                        for r in RATES
                    },
                }
                if deadline in (30, 60):
                    weight = WEIGHT_LABELS[i]
                    pair = "EE" if i == 0 else "MM"
                    expected = reference["windows"][str(deadline)]["runs"][f"{seed}.{weight}"]
                    exact_ap = expected["common_four_ap"][pair]
                    key = (deadline, seed, policy)
                    seed_values[str(key)] = {
                        "abs_ap_delta": abs(joint_ap - exact_ap),
                        "abs_transferred_recall_delta": abs(
                            values[str(seed)]["hir_transfer"]["0.01"]["recall"]
                            - expected["budgets"][pair]["0.01"]["source_transfer"]["recall"]
                        )
                    }
                    assert abs(joint_ap - exact_ap) <= .005, (key, joint_ap, exact_ap)
                    assert seed_values[str(key)]["abs_transferred_recall_delta"] <= .005, key
            scores = [v["shared_ap"] for v in values.values() if v["shared_ap"] is not None]
            records[policy] = {"inventory_coverage": float(selected[i, j] / inventory),
                               "shared_ap": mean(scores) if scores else None,
                               "shared_inventory": int(common[0, i, j, 1].sum()),
                               "runs": values}
        out[str(deadline)] = records
    return out, seed_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence", "netcdf", "factorial", "protocol-code", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--chunk", type=int, default=18)
    parser.add_argument("--device", default="xpu")
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT / "reviewer-transfer"), str(args.protocol_code)]
    import train_multitemporal as original
    from reviewer_pair_inputs import read_tile

    study = json.loads((args.evidence / "metadata" / "italy_dataset.json").read_text())
    source = json.loads(args.factorial.read_text(encoding="utf-8-sig"))
    dates = [date.fromisoformat(d).toordinal() for d in study["event_date_range"]]
    files = sorted((args.netcdf / "s2_part14").glob("italy_s2_*.nc"))
    assert len(files) == study["cohort"]["italy"]["patches"] == 500
    device = torch.device(args.device)
    models = load_models(original, args.evidence / "detection", device, source["source_thresholds"])
    hist = np.zeros((len(SEEDS), 2, len(DEADLINES), 2, BINS), dtype=np.int64)
    common = np.zeros_like(hist)
    transferred = np.zeros((len(SEEDS), 2, len(DEADLINES), len(RATES), 2), dtype=np.int64)
    selected = np.zeros((2, len(DEADLINES)), dtype=np.int64)
    inventory = 0
    for cursor in range(0, len(files), args.chunk):
        paths = files[cursor:cursor+args.chunk]
        tiles = [read_tile(path, *dates, DEADLINES, POLICIES) for path in paths]
        masks = []
        for _, q, _, options, _, *_ in tiles:
            tile_masks = np.zeros((2, len(DEADLINES), 128, 128), dtype=bool)
            for i, policy in enumerate(POLICIES):
                for j, (a, b) in enumerate(options[policy][:, :, 0]):
                    if min(a, b) >= 0:
                        tile_masks[i, j] = q[a] & q[b]
            masks.append(tile_masks)
        inventory += sum(int(t[4].sum()) for t in tiles)
        for i, policy in enumerate(POLICIES):
            tensors, slots, lookup = prepare_chunk(tiles, policy, device)
            if tensors is None:
                continue
            probs = [predict(models[s, i][0], tensors, args.batch) for s in range(len(SEEDS))]
            del tensors
            for k, (_, _, _, _, label, *_) in enumerate(tiles):
                y = label.astype(bool)
                for j, (a, b) in enumerate(slots[k]):
                    if min(a, b) < 0:
                        continue
                    id_ = lookup[k, a, b]
                    support = masks[k][i, j]
                    shared = support & masks[k][1-i, j]
                    selected[i, j] += int((support & y).sum())
                    for s, score in enumerate(probs):
                        hist_add(hist[s, i, j], score[id_][support], y[support])
                        if shared.any():
                            hist_add(common[s, i, j], score[id_][shared], y[shared])
                        p_score = score[id_][support & y]
                        n_score = score[id_][support & ~y]
                        thresholds = models[s, i][1]
                        transferred[s, i, j, :, 0] += np.count_nonzero(n_score[:, None] >= thresholds, axis=0)
                        transferred[s, i, j, :, 1] += np.count_nonzero(p_score[:, None] >= thresholds, axis=0)
        if cursor // args.chunk % 3 == 0 or cursor + args.chunk >= len(files):
            print(f"REPLAY {cursor + len(paths)}/{len(files)}", flush=True)
    assert np.array_equal(common[:,0].sum(axis=-1),common[:,1].sum(axis=-1))
    values, parity = summarize(transferred, selected, hist, common, inventory,
                               len(files) * 128 * 128, source)
    report = {"event": "italy", "score_precision": "FP32", "backend": str(device),
              "dataset_revision": study["source_revision"], "cohort_patches": len(files),
              "inventory_pixels": inventory, "bins": BINS, "windows": values,
              "native_cuda_parity_D30_D60": parity}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
