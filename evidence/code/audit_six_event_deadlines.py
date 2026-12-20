"""Compare label-blind observation policies at fixed deadlines on six Sen12Landslides events."""

import argparse
from collections import defaultdict
import csv
from datetime import date
from pathlib import Path
import sys

from netCDF4 import Dataset, num2date
import numpy as np


WINDOWS = (7, 14, 21, 30, 45, 60, 90)
VOLUMES = (1, 4, 7, 20, 27)
COUNTS = {"chimanimani": 500, "dominicamaria": 500, "hiroshima": 304, "hokkaido": 196,
          "itogon": 223, "thrissur": 390}
RULES = {"strict_primary": ((4, 5, 6), 0.50, None),
         "scl_7": ((4, 5, 6, 7), 0.50, None),
         "clear_25pct": ((4, 5, 6), 0.25, None),
         "pre_90days": ((4, 5, 6), 0.50, 90)}
POLICIES = ("earliest", "fixed_first_post", "fixed_recent_pre", "maximum_overlap", "multi_union")


def masks_at_deadlines(valid, qualified, ordinals, onset, end, lookback):
    pre_ages = onset - ordinals
    before = (pre_ages > 0) & qualified
    if lookback is not None:
        before &= pre_ages <= lookback
    pre = np.flatnonzero(before)[::-1]  # Most recent first for ties.
    after_days = ordinals - end
    post = np.flatnonzero((after_days > 0) & (after_days <= WINDOWS[-1]) & qualified)
    prior = valid[pre].any(axis=0)
    pairs = valid[post, None] & valid[None, pre]
    areas = pairs.sum(axis=(2, 3))
    empty = np.zeros(valid.shape[1:], dtype=bool)
    old_union = empty
    old_best_area = 0
    for deadline in WINDOWS:
        count = int(np.count_nonzero(after_days[post] <= deadline))
        if not len(pre) or not count:
            yield deadline, (empty,) * len(POLICIES), None, None
            continue
        candidates = areas[:count]
        best_post, best_pre = np.unravel_index(candidates.argmax(), candidates.shape)
        union = prior & valid[post[:count]].any(axis=0)
        best = pairs[best_post, best_pre]
        assert not (old_union & ~union).any() and not (best & ~union).any()
        assert old_best_area <= candidates[best_post, best_pre]
        old_best_area = candidates[best_post, best_pre]
        old_union = union
        first = int(after_days[post[0]]) if candidates[0, 0] else None
        optimal = int(after_days[post[best_post]]) if candidates[best_post, best_pre] else None
        yield deadline, (pairs[0, 0], pairs[0, candidates[0].argmax()], pairs[candidates[:, 0].argmax(), 0],
                         best, union), first, optimal


def audit_patch(path, event, protocol, bands, read_cube):
    onset, end = (date.fromisoformat(x).toordinal() for x in protocol[event])
    with Dataset(path) as ds:
        ds.set_auto_maskandscale(False)
        clock = ds["time"]
        dates = num2date(clock[:], clock.units, getattr(clock, "calendar", "standard"))
        ordinals = np.array([date(x.year, x.month, x.day).toordinal() for x in dates])
        assert len(ordinals) == 15 and (np.diff(ordinals) >= 0).all()
        scl = read_cube(ds["SCL"])
        labels = read_cube(ds["MASK"])
        assert np.isin(labels[0], (0, 1)).all() and (labels == labels[0]).all()
        label = labels[0] == 1
        block = f"{ds.crs}:{int(ds['x'][64] // 5000)}:{int(ds['y'][64] // 5000)}"
        valid = np.ones(scl.shape, dtype=bool)
        for band in bands:
            data = read_cube(ds[band])
            valid &= np.isfinite(data) & (data >= 0) & (data <= 10000)
    positive = int(label.sum())
    mask_base = np.isin(scl, (4, 5, 6)) & valid
    for rule, (codes, minimum, lookback) in RULES.items():
        masks = mask_base if len(codes) == 3 else mask_base | ((scl == 7) & valid)
        qualified = masks.mean(axis=(1, 2)) >= minimum
        for day, supports, early, optimal in masks_at_deadlines(masks, qualified, ordinals, onset, end, lookback):
            both = supports[0] & supports[3]
            newly = supports[3] & ~supports[0]
            lost = supports[0] & ~supports[3]
            yield {"event": event, "patch": path.name, "volume": path.parent.name, "spatial_block": block,
                   "rule": rule, "deadline_days": day, "inventory_pixels": positive, "pixels": label.size,
                   "earliest_post_day": early, "maximum_overlap_post_day": optimal,
                   **{f"{p}_area": int(s.sum()) for p, s in zip(POLICIES, supports)},
                   **{f"{p}_inventory": int((s & label).sum()) for p, s in zip(POLICIES, supports)},
                   "pair_intersection_inventory": int((both & label).sum()),
                   "optimal_new_inventory": int((newly & label).sum()), "optimal_lost_inventory": int((lost & label).sum())}


def summarize(group, rng):
    inventory = sum(r["inventory_pixels"] for r in group)
    domain = sum(r["pixels"] for r in group)
    totals = {key: sum(r[key] for r in group) for key in ("pair_intersection_inventory", "optimal_new_inventory",
              "optimal_lost_inventory", *(p + "_inventory" for p in POLICIES), *(p + "_area" for p in POLICIES))}
    assert totals["maximum_overlap_inventory"] - totals["earliest_inventory"] == (
        totals["optimal_new_inventory"] - totals["optimal_lost_inventory"])
    assert totals["maximum_overlap_area"] >= max(totals[p + "_area"] for p in POLICIES[:-2])
    blocks = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    for row in group:
        blocks[row["spatial_block"]] += (row["inventory_pixels"], row["earliest_inventory"], row["maximum_overlap_inventory"])
    array = np.stack(list(blocks.values()))
    samples = array[rng.integers(len(array), size=(2500, len(array)))].sum(axis=1)
    samples = samples[samples[:, 0] > 0]
    lower, upper = np.quantile((samples[:, 2] - samples[:, 1]) / samples[:, 0], [0.025, 0.975])
    delays = [r["maximum_overlap_post_day"] - r["earliest_post_day"] for r in group
              if r["maximum_overlap_post_day"] is not None and r["earliest_post_day"] is not None]
    return {"event": group[0]["event"], "rule": group[0]["rule"], "deadline_days": group[0]["deadline_days"],
            "patches": len(group), "spatial_blocks": len(blocks), "inventory_pixels": inventory, "domain_pixels": domain,
            **{p + "_inventory_coverage": totals[p + "_inventory"] / inventory for p in POLICIES},
            **{p + "_domain_coverage": totals[p + "_area"] / domain for p in POLICIES},
            "optimal_new_inventory_fraction": totals["optimal_new_inventory"] / inventory,
            "optimal_lost_inventory_fraction": totals["optimal_lost_inventory"] / inventory,
            "optimal_minus_earliest_low": float(lower), "optimal_minus_earliest_high": float(upper),
            "patches_with_both_pair_strategies": len(delays), "median_extra_days_to_selected_post": np.median(delays) if delays else "",
            "fraction_optimum_selects_later_post": np.mean(np.asarray(delays) > 0) if delays else ""}


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--italy-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.project / "scripts/multitemporal_protocol"))
    from bitemporal_prepare import BANDS, read_cube
    from prepare_multitemporal import REGIONS

    volumes = (14,) if args.italy_only else VOLUMES
    counts = {"italy": 500} if args.italy_only else COUNTS
    period = {**REGIONS, "italy": ("2023-05-01", "2023-05-17")}
    groups = defaultdict(list)
    members = [(p, p.stem.rsplit("_s2_", 1)[0]) for volume in volumes
               for p in sorted((args.project / "data/netcdf" / f"s2_part{volume:02}").glob("*.nc"))]
    members = [(p, region) for p, region in members if region in counts]
    assert len({p.name for p, _ in members}) == len(members) == sum(counts.values())
    for i, (path, event) in enumerate(members, 1):
        for row in audit_patch(path, event, period, BANDS, read_cube):
            groups[event, row["rule"], row["deadline_days"]].append(row)
        if i % 300 == 0:
            print(f"AUDITED {i}/{len(members)}", flush=True)
    for (event, _, _), group in groups.items():
        assert len(group) == counts[event]
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(210713)
    write(args.output / "six_event_deadline_summary.csv", [summarize(g, rng) for g in groups.values()])
    write(args.output / "six_event_deadline_patches.csv", [r for group in groups.values() for r in group])
    print(f"VERIFIED {len(members)} unique patches in {len(groups)} event-deadline configurations")


if __name__ == "__main__":
    main()
