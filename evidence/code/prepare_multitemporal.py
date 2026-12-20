"""Pack nested operational windows for the matched-budget S2 experiments."""
import argparse
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path
import warnings

from netCDF4 import Dataset, num2date
import numpy as np

from bitemporal_prepare import BANDS, SIDE, VALID_SCL, check_grid, read_cube


PER_SIDE = 2
MAX_FRAMES = 8
WINDOWS = (30, 60)
REGIONS = {
    "chimanimani": ("2019-03-15", "2019-03-19"),
    "dominicamaria": ("2017-09-18", "2017-09-19"),
    "hiroshima": ("2018-06-28", "2018-07-09"),
    "hokkaido": ("2018-09-06", "2018-09-06"),
    "itogon": ("2018-09-13", "2018-09-15"),
    "thrissur": ("2018-08-07", "2018-08-18"),
}
DEVELOPMENT = {
    "train": ("chimanimani", "dominicamaria"),
    "validation": ("hiroshima",),
    "development": ("hokkaido",),
}
INDEPENDENT = ("itogon", "thrissur")


def spectral_median(x, clear, pre, post):
    prediction = np.zeros((SIDE, SIDE), dtype=np.float32)
    support = np.zeros((SIDE, SIDE), dtype=bool)
    if not len(pre) or not len(post):
        return prediction, support
    bands = [BANDS.index(name) for name in ("B04", "B08", "B12")]
    composites = []
    for candidates in (pre, post):
        selected = x[candidates][:, bands].astype(np.float32) / 10000
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            composites.append(np.nanmedian(np.where(clear[candidates, None], selected, np.nan), axis=0))
    before, after = composites
    support = np.isfinite(before).all(axis=0) & np.isfinite(after).all(axis=0)
    red0, nir0, swir0 = np.nan_to_num(before, nan=0)
    red1, nir1, swir1 = np.nan_to_num(after, nan=0)
    delta_ndvi = (nir0 - red0) / (nir0 + red0 + 1e-4) - (nir1 - red1) / (nir1 + red1 + 1e-4)
    delta_nbr = (nir0 - swir0) / (nir0 + swir0 + 1e-4) - (nir1 - swir1) / (nir1 + swir1 + 1e-4)
    prediction[support] = np.clip((delta_ndvi[support] + delta_nbr[support] + 4) / 8, 0, 1)
    return prediction, support


def choose_indices(pre, post, clear):
    indices = np.full((2, PER_SIDE), -1, dtype=np.int16)
    if not pre or not post:
        return indices
    first, second = max(
        ((left, right) for right in post for left in reversed(pre)),
        key=lambda pair: np.count_nonzero(clear[pair[0]] & clear[pair[1]]),
    )
    if not np.any(clear[first] & clear[second]):
        return indices
    kept_pre = [first, *(item for item in reversed(pre) if item != first)][:PER_SIDE]
    kept_post = [second, *(item for item in post if item != second)][:PER_SIDE]
    indices[0, :len(kept_pre)] = kept_pre
    indices[1, :len(kept_post)] = kept_post
    return indices


def pack_patch(path, region):
    with Dataset(path) as ds:
        ds.set_auto_maskandscale(False)
        check_grid(ds)
        dates = ds["time"]
        clocks = num2date(dates[:], dates.units, getattr(dates, "calendar", "standard"))
        ordinals = np.array([date(x.year, x.month, x.day).toordinal() for x in clocks])
        order = np.argsort(ordinals, kind="stable")
        ordinals = ordinals[order]
        event_start, event_end = (date.fromisoformat(day).toordinal() for day in REGIONS[region])
        days = np.where(ordinals < event_start, ordinals - event_start, ordinals - event_end)
        clear = np.isin(read_cube(ds["SCL"])[order], VALID_SCL)
        x = np.zeros((len(ordinals), len(BANDS), SIDE, SIDE), dtype=np.uint16)
        for index, name in enumerate(BANDS):
            values = read_cube(ds[name])[order]
            clear &= np.isfinite(values) & (values >= 0) & (values <= 10000)
            x[:, index] = np.clip(np.nan_to_num(values, nan=0), 0, 10000)
        masks = read_cube(ds["MASK"])
        label = masks[0].astype(np.uint8)
        if not np.all(masks == label) or not np.isin(label, (0, 1)).all():
            raise ValueError(f"Unexpected label in {path.name}")
        crs = str(getattr(ds, "crs", getattr(ds["spatial_ref"], "spatial_ref", "unknown")))
        block = f"{hashlib.sha1(crs.encode()).hexdigest()[:8]}:{int(ds['x'][SIDE // 2] // 5000)}:{int(ds['y'][SIDE // 2] // 5000)}"
        source_date = str(getattr(ds, "event_date", ""))

    qualified = clear.mean(axis=(1, 2)) >= 0.5
    pre = np.flatnonzero(qualified & (ordinals < event_start)).tolist()
    slots = np.full((2, 2, PER_SIDE), -1, dtype=np.int16)
    reference = np.zeros((2, SIDE, SIDE), dtype=np.float16)
    reference_support = np.zeros((2, SIDE, SIDE), dtype=bool)
    for index, window in enumerate(WINDOWS):
        post = np.flatnonzero(qualified & (ordinals > event_end) & (ordinals <= event_end + window)).tolist()
        slots[index] = choose_indices(pre, post, clear)
        reference[index], reference_support[index] = spectral_median(x, clear, pre, post)
    union = np.unique(slots[slots >= 0])
    if len(union) > MAX_FRAMES:
        raise RuntimeError("Temporal slot cap was exceeded")
    valid_slots = slots >= 0
    slots[valid_slots] = np.searchsorted(union, slots[valid_slots])
    return x[union], clear[union], days[union], slots, label, block, source_date, reference, reference_support


def write_split(phase, members, out):
    count = len(members)
    images = np.zeros((count, MAX_FRAMES, len(BANDS), SIDE, SIDE), dtype=np.uint16)
    clear = np.zeros((count, MAX_FRAMES, SIDE, SIDE), dtype=bool)
    days = np.zeros((count, MAX_FRAMES), dtype=np.int16)
    selections = np.full((count, len(WINDOWS), 2, PER_SIDE), -1, dtype=np.int8)
    labels = np.zeros((count, SIDE, SIDE), dtype=np.uint8)
    ref_scores = np.zeros((count, len(WINDOWS), SIDE, SIDE), dtype=np.float16)
    ref_support = np.zeros((count, len(WINDOWS), SIDE, SIDE), dtype=bool)
    patches, regions, blocks, source_dates = [], [], [], []
    for i, (path, region) in enumerate(members):
        x, q, offset, slots, label, block, source_date, reference, support = pack_patch(path, region)
        n = len(offset)
        images[i, :n], clear[i, :n], days[i, :n] = x, q, offset
        selections[i], labels[i], ref_scores[i], ref_support[i] = slots, label, reference, support
        patches.append(path.name)
        regions.append(region)
        blocks.append(block)
        source_dates.append(source_date)
        if (i + 1) % 200 == 0 or i + 1 == count:
            print(f"PACK {phase} {i + 1}/{count}", flush=True)
    with (out / f"{phase}.npz").open("xb") as destination:
        np.savez_compressed(
            destination, images=images, clear=clear, days=days, selections=selections, labels=labels,
            median_score=ref_scores, median_support=ref_support, patch=np.array(patches),
            region=np.array(regions), block=np.array(blocks), file_date=np.array(source_dates),
        )
    return {region: {"patches": regions.count(region), "positive": int(labels[np.array(regions) == region].any(axis=(1, 2)).sum()),
                     "file_dates": dict(Counter(day for r, day in zip(regions, source_dates) if r == region))}
            for region in sorted(set(regions))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("development", "independent"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    pools = DEVELOPMENT if args.kind == "development" else {"independent": INDEPENDENT}
    all_members = [(path, path.stem.rsplit("_s2_", 1)[0]) for folder in args.roots for path in sorted(folder.rglob("*.nc"))]
    if not all_members or len({path.name for path, _ in all_members}) != len(all_members):
        raise ValueError("Missing or duplicate archive members")
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {"kind": args.kind, "cutoffs": WINDOWS, "events": REGIONS, "splits": {}}
    for phase, regions in pools.items():
        members = [(path, region) for path, region in all_members if region in regions]
        if not members:
            raise ValueError(f"No files for {phase}")
        if phase == "independent":
            expected_counts = {"itogon": 223, "thrissur": 390}
            expected_dates = {"itogon": "2018-09-15", "thrissur": "2018-08-07"}
            if Counter(region for _, region in members) != expected_counts:
                raise ValueError("Independent archive membership differs from the registered inventory audit")
            for path, region in members:
                with Dataset(path) as sample:
                    documented = str(getattr(sample, "event_date", ""))
                if documented and documented != expected_dates[region]:
                    raise ValueError(f"Unexpected inventory date in {path.name}: {documented}")
        metadata["splits"][phase] = write_split(phase, members, args.output)
    with (args.output / "design.json").open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print("PACKED", json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
