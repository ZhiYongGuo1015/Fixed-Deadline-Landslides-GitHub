"""Replay Italy's four date combinations and compare spectral scores on shared pixels."""

import argparse
import csv
from datetime import date
import json
from pathlib import Path

from netCDF4 import Dataset, num2date
import numpy as np


BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
INDEX_BANDS = ("B04", "B08", "B12")
WINDOWS = (30, 60)
METHODS = ("earliest", "max_post_only", "max_pre_only", "max_overlap")
FEATURES = ("ndvi_decline", "nbr_decline", "mean_decline")
SUBSETS = ("all", "positive_patches", "vegetated_pre")
ENDPOINTS = np.linspace(-2.0, 2.0, 2049)
BINS = len(ENDPOINTS) - 1
DRAWS = 999
EPSILON = 1e-4


def cube(ds, variable):
    src = ds[variable]
    return np.asarray(src[:]).transpose([src.dimensions.index(dim) for dim in ("time", "y", "x")])


def open_row(file):
    with file.open(encoding="utf-8-sig", newline="") as input_file:
        return list(csv.DictReader(input_file))


def read_patch(path):
    with Dataset(path) as ds:
        ds.set_auto_maskandscale(False)
        clock = ds["time"]
        dates = [date(t.year, t.month, t.day) for t in num2date(
            clock[:], clock.units, getattr(clock, "calendar", "standard")
        )]
        assert len(dates) == 15 and dates == sorted(dates)
        crop = cube(ds, "MASK")
        assert np.all(crop == crop[0]) and np.isin(crop[0], (0, 1)).all()
        land = crop[0].astype(bool)
        valid = np.isin(cube(ds, "SCL"), (4, 5, 6))
        values = {}
        for band in BANDS:
            stored = cube(ds, band)
            valid &= np.isfinite(stored) & (stored >= 0) & (stored <= 10000)
            if band in INDEX_BANDS:
                values[band] = stored.astype(np.float32) / 10000
        r, n, s = (np.where(valid, values[band], 0.0) for band in INDEX_BANDS)
        indices = np.stack(((n - r) / (n + r + EPSILON), (n - s) / (n + s + EPSILON)))
        group = f"{ds.crs}:{int(ds['x'][64] // 5000)}:{int(ds['y'][64] // 5000)}"
    return dates, land, valid, indices, group


def date_pairs(valid, dates, onset, end, deadline):
    good = valid.mean(axis=(1, 2)) >= 0.5
    before = [i for i in reversed(range(len(dates))) if good[i] and dates[i] < onset]
    after = [i for i in range(len(dates)) if good[i] and 0 < (dates[i] - end).days <= deadline]
    if not before or not after:
        return None
    areas = (valid[after, None] & valid[None, before]).sum(axis=(2, 3))
    best_post, best_pre = np.unravel_index(areas.argmax(), areas.shape)
    e, m = (before[0], after[0]), (before[best_pre], after[best_post])
    return e, (e[0], m[1]), (m[0], e[1]), m


def season(d):
    return ("winter", "spring", "summer", "autumn")[(d.month % 12) // 3]


def seasonal_gap(left, right):
    x, y = (date(2000, day.month, day.day).timetuple().tm_yday for day in (left, right))
    return min(abs(x - y), 366 - abs(x - y))


def to_hist(values, label):
    slots = np.clip(np.searchsorted(ENDPOINTS, values, side="right") - 1, 0, BINS-1)
    return np.stack([np.bincount(slots[~label], minlength=BINS),
                     np.bincount(slots[label], minlength=BINS)])


def rank_metrics(counts):
    background = counts[..., 0, ::-1].astype(float)
    positive = counts[..., 1, ::-1].astype(float)
    cum_bg = background.cumsum(axis=-1)
    cum_pos = positive.cumsum(axis=-1)
    support = cum_bg[..., -1] * cum_pos[..., -1]
    concordance = np.sum(positive * (cum_bg[..., -1, None] - cum_bg + .5 * background), axis=-1)
    auc = np.divide(concordance, support, out=np.full_like(support, np.nan), where=support > 0)
    total = cum_bg + cum_pos
    precision = np.divide(cum_pos, total, out=np.zeros_like(cum_pos), where=total > 0)
    val = np.sum(positive * precision, axis=-1)
    ap = np.divide(val, cum_pos[..., -1], out=np.full_like(val, np.nan),
                   where=cum_pos[..., -1] > 0)
    return {"ap": ap, "auc": auc}


def quantile(hist, q, absolute=False):
    centers = (ENDPOINTS[1:] + ENDPOINTS[:-1]) / 2
    if not hist.sum():
        return None
    if absolute:
        order = np.argsort(abs(centers))
        centers, hist = abs(centers[order]), hist[order]
    i = min(int(np.searchsorted(np.cumsum(hist), q * hist.sum())), len(centers) - 1)
    return float(centers[i])


def describe_distribution(counts):
    return {name: {
        "count": int(row.sum()), "p25": quantile(row, 0.25), "median": quantile(row, 0.5),
        "p75": quantile(row, 0.75), "absolute_median": quantile(row, 0.5, True),
        "absolute_p90": quantile(row, 0.90, True),
    } for name, row in zip(("background", "inventory"), counts)}


def summarize(hist):
    blocks = hist.shape[0]
    rng = np.random.default_rng(1141)
    bootstrap = rng.multinomial(blocks, np.repeat(1 / blocks, blocks), size=DRAWS).astype(np.float32)
    combined = hist.sum(axis=0)
    point = rank_metrics(combined)
    result = {"methods": {}, "contrasts": {}}
    for i, name in enumerate(METHODS):
        result["methods"][name] = {
            **{m: float(values[i]) for m, values in point.items()},
            **describe_distribution(combined[i]),
        }
    scores = {name: [] for name in point}
    for i in range(len(METHODS)):
        pooled = (bootstrap @ hist[:, i].reshape(blocks, -1).astype(np.float32)).reshape(DRAWS, 2, BINS)
        for name, values in rank_metrics(pooled).items():
            scores[name].append(values)
    effects = {
        "max_minus_earliest": (-1, 0, 0, 1),
        "mean_post_replacement": (-.5, .5, -.5, .5),
        "mean_pre_replacement": (-.5, -.5, .5, .5),
        "interaction": (1, -1, -1, 1),
    }
    for name, weights in effects.items():
        weights = np.array(weights)
        result["contrasts"][name] = {
            metric: {"difference": float(weights @ point[metric]),
                     "interval": np.nanquantile(weights @ np.stack(values), [.025, .975]).tolist()}
            for metric, values in scores.items()
        }
    return result


def row_dates(dates, e, m, onset, end, score, land, valid):
    output = {}
    for method, (pre, post) in zip(("earliest", "max_overlap"), (e, m)):
        d0, d1 = dates[pre], dates[post]
        output.update({
            f"{method}_pre": d0.isoformat(), f"{method}_post": d1.isoformat(),
            f"{method}_pre_gap_days": (onset - d0).days,
            f"{method}_post_lag_days": (d1 - end).days,
            f"{method}_pair_interval_days": (d1 - d0).days,
            f"{method}_seasonal_gap_days": seasonal_gap(d0, d1),
            f"{method}_pre_season": season(d0), f"{method}_post_season": season(d1),
            f"{method}_area": int(np.sum(valid[pre] & valid[post])),
            f"{method}_inventory": int(np.sum(valid[pre] & valid[post] & land)),
        })
        for name, value in zip(FEATURES, score):
            output[f"{method}_background_absmedian_{name}"] = float(np.median(abs(value))) if value.size else ""
    return output


def aggregate_dates(rows):
    ret = {"paired_patches": len(rows)}
    for method in ("earliest", "max_overlap"):
        ret[method] = {
            field: np.percentile([row[f"{method}_{field}"] for row in rows], [25, 50, 75]).tolist()
            for field in ("pre_gap_days", "post_lag_days", "pair_interval_days", "seasonal_gap_days")
        }
        for side in ("pre", "post"):
            ret[method][side + "_season"] = {
                key: sum(row[f"{method}_{side}_season"] == key for row in rows)
                for key in ("winter", "spring", "summer", "autumn")
            }
        ret[method]["cross_season_pairs"] = sum(
            row[f"{method}_pre_season"] != row[f"{method}_post_season"] for row in rows)
    for side in ("pre", "post"):
        ret[f"changed_{side}"] = sum(row[f"earliest_{side}"] != row[f"max_overlap_{side}"] for row in rows)
    ret["changed_both"] = sum(row["earliest_pre"] != row["max_overlap_pre"] and
                              row["earliest_post"] != row["max_overlap_post"] for row in rows)
    return ret


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("evidence", "netcdf", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    design = json.loads((args.evidence / "metadata" / "italy_dataset.json").read_text())
    onset, end = [date.fromisoformat(d) for d in design["event_date_range"]]
    archive = [r for r in open_row(args.evidence / "italy_confirmation_patches.csv")
               if r["rule"] == "strict_primary" and int(r["deadline_days"]) in WINDOWS]
    lookup = {(r["patch"], int(r["deadline_days"])): r for r in archive}
    patches = sorted({r["patch"] for r in archive})
    spatial_blocks = sorted({r["spatial_block"] for r in archive})
    position = {key: i for i, key in enumerate(spatial_blocks)}
    assert len(patches) == 500 and len(lookup) == 1000
    counts = np.zeros((len(WINDOWS), len(SUBSETS), len(FEATURES), len(spatial_blocks),
                       len(METHODS), 2, BINS), dtype=np.uint32)
    all_rows = []
    for i, patch in enumerate(patches, 1):
        source = lookup[patch, 60]
        dates, land, valid, indices, group = read_patch(args.netcdf / source["volume"] / patch)
        assert group == source["spatial_block"] and int(land.sum()) == int(source["inventory_pixels"])
        for j, cutoff in enumerate(WINDOWS):
            ref = lookup[patch, cutoff]
            pairs = date_pairs(valid, dates, onset, end, cutoff)
            if pairs is None or any(not (valid[a] & valid[b]).any() for a, b in (pairs[0], pairs[-1])):
                assert int(ref["pair_intersection_inventory"]) == 0
                continue
            e, m = pairs[0], pairs[-1]
            support = np.logical_and.reduce(valid[list(set(e + m))], axis=0)
            assert int((support & land).sum()) == int(ref["pair_intersection_inventory"])
            masks = (support, support & land.any(), support & (indices[0, e[0]] >= 0.5))
            patch_scores = []
            for k, (a, b) in enumerate(pairs):
                values = indices[:, a] - indices[:, b]
                values = np.concatenate((values, values.mean(axis=0, keepdims=True)))
                if k in (0, 3):
                    patch_scores.append(values[:, support & ~land])
                for p, mask in enumerate(masks):
                    labels = land[mask]
                    for f, values_on_mask in enumerate(values[:, mask]):
                        counts[j, p, f, position[group], k] += to_hist(values_on_mask, labels).astype(np.uint32)
            row = {"patch": patch, "window": cutoff, "block": group, "common_area": int(support.sum()),
                   "common_inventory": int((support & land).sum()),
                   **row_dates(dates, e, m, onset, end, patch_scores, land, valid)}
            for method, source_prefix in (("earliest", "earliest"), ("max_overlap", "maximum_overlap")):
                for metric in ("area", "inventory"):
                    assert row[f"{method}_{metric}"] == int(ref[f"{source_prefix}_{metric}"])
                assert row[f"{method}_post_lag_days"] == int(float(ref[f"{source_prefix}_post_day"]))
            all_rows.append(row)
        if i % 100 == 0:
            print(f"READ {i}/{len(patches)}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "italy_patch_dates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    np.savez_compressed(args.output / "italy_spectral_histograms.npz", histogram=counts,
                        edges=ENDPOINTS, windows=WINDOWS, methods=METHODS,
                        metrics=FEATURES, subsets=SUBSETS, blocks=spatial_blocks)
    results = {"dataset_revision": design["source_revision"], "date_range": design["event_date_range"],
               "cohort_size": len(patches), "spatial_blocks": len(spatial_blocks),
               "bins": BINS, "draws": DRAWS, "windows": {}}
    for j, d in enumerate(WINDOWS):
        print(f"SUMMARIZE D{d}", flush=True)
        results["windows"][str(d)] = {
            "dates": aggregate_dates([r for r in all_rows if r["window"] == d]),
            "spectral": {name: {feature: summarize(counts[j, p, f])
                                for f, feature in enumerate(FEATURES)}
                         for p, name in enumerate(SUBSETS)},
        }
    (args.output / "italy_spectral_results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
