"""Prepare auditable two-image pairs from the selected Sen12Landslides files."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from netCDF4 import Dataset, num2date
import numpy as np


BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
VALID_SCL = (4, 5, 6)
SPLITS = {
    "train": ("chimanimani", "dominicamaria"),
    "validation": ("hiroshima",),
    "holdout": ("hokkaido",),
}
SIDE = 128


def read_cube(variable):
    order = [variable.dimensions.index(axis) for axis in ("time", "y", "x")]
    return np.asarray(variable[:]).transpose(order)


def read_plane(variable, frame):
    dimensions = list(variable.dimensions)
    time_axis = dimensions.index("time")
    selection = [slice(None)] * len(dimensions)
    selection[time_axis] = frame
    dimensions.pop(time_axis)
    return np.asarray(variable[tuple(selection)]).transpose(
        dimensions.index("y"), dimensions.index("x")
    )


def check_grid(dataset):
    for axis in ("x", "y"):
        coordinates = np.asarray(dataset[axis][:])
        if coordinates.shape != (SIDE,) or not np.allclose(np.abs(np.diff(coordinates)), 10, atol=0.01):
            raise ValueError(f"Unexpected {axis} pixel grid")
        if not (np.all(np.diff(coordinates) > 0) or np.all(np.diff(coordinates) < 0)):
            raise ValueError(f"Nonmonotonic {axis} coordinates")
    for name in (*BANDS, "SCL", "MASK"):
        variable = dataset[name]
        if len(variable.dimensions) != 3 or set(variable.dimensions) != {"time", "x", "y"}:
            raise ValueError(f"Incompatible grid in {name}: {variable.dimensions}")
    return bool(dataset["y"][0] < dataset["y"][-1]), bool(dataset["x"][0] > dataset["x"][-1])


def read_patch(path, row):
    with Dataset(path) as dataset:
        dataset.set_auto_maskandscale(False)
        flip_y, flip_x = check_grid(dataset)
        clock = dataset["time"]
        timestamps = num2date(clock[:], clock.units, getattr(clock, "calendar", "standard"))
        dates = [f"{item.year:04}-{item.month:02}-{item.day:02}" for item in timestamps]
        if dates != row["acquisition_dates"].split(";") or len(dates) != 15:
            raise ValueError("Acquisition dates differ from the audited manifest")
        days = (np.array(dates, dtype="datetime64[D]") - np.datetime64(row["event_date"])).astype(int)
        scl = read_cube(dataset["SCL"])
        masks = read_cube(dataset["MASK"])
        if masks.shape != scl.shape or masks.shape != (15, SIDE, SIDE):
            raise ValueError("Image grid and label grid shapes differ")
        label = masks[0]
        if not np.all(masks == label) or np.any((label != 0) & (label != 1)):
            raise ValueError("Expected one stable binary landslide label")
        if int(label.sum()) != int(row["positive_pixels"]):
            raise ValueError("Landslide area differs from the audited manifest")

        reflectance = np.zeros((2, len(BANDS), SIDE, SIDE), dtype=np.uint16)
        valid = np.zeros((2, SIDE, SIDE), dtype=bool)
        sample = {
            "trace": row["path"], "region": row["region"], "event_date": row["event_date"],
            "pre_date": "", "post_date": "", "pre_day": 0, "post_day": 0,
            "status": "valid_pair", "flip_y": flip_y, "flip_x": flip_x,
        }
        clear = np.isin(scl, VALID_SCL)
        qualified = clear.mean(axis=(1, 2)) >= 0.50
        pre = np.flatnonzero((days < 0) & qualified)
        post = np.flatnonzero((days > 0) & (days <= 60) & qualified)
        for window in (30, 60):
            count = int(((days > 0) & (days <= window) & qualified).sum())
            if count != int(row[f"d{window}_qualified_frames"]):
                raise ValueError(f"Frame selection disagrees with the {window}-day audit")
        if not pre.size or not post.size:
            sample["status"] = "no_qualified_pre" if not pre.size else "no_qualified_post"
            return sample, reflectance, valid, label

        for side, frame in enumerate((pre[-1], post[0])):
            valid[side] = clear[frame]
            for band_index, band in enumerate(BANDS):
                plane = read_plane(dataset[band], int(frame))
                valid[side] &= np.isfinite(plane) & (plane >= 0) & (plane <= 10000)
                reflectance[side, band_index] = np.clip(np.nan_to_num(plane, nan=0), 0, 10000).astype(np.uint16)
        if not np.any(valid[0] & valid[1]):
            sample["status"] = "no_jointly_valid_pixels"
            return sample, np.zeros_like(reflectance), np.zeros_like(valid), label
        sample.update(
            pre_date=dates[pre[-1]], post_date=dates[post[0]],
            pre_day=int(days[pre[-1]]), post_day=int(days[post[0]]),
        )
        return sample, reflectance, valid, label


def make_preview(rows, source, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regions = [region for members in SPLITS.values() for region in members]
    read_examples = []
    figure, axes = plt.subplots(len(regions), 3, figsize=(8.3, 9.8))
    for position, region in enumerate(regions):
        candidates = sorted(
            (row for row in rows if row["region"] == region and int(row["positive_pixels"]) > 0),
            key=lambda row: int(row["d60_paired_clear_landslide_pixels"]), reverse=True,
        )[:14]
        best = None
        for row in candidates:
            sample, images, valid, label = read_patch(source / row["path"], row)
            observable = int(np.count_nonzero(label & valid[0] & valid[1]))
            if sample["post_day"] and (best is None or observable > best[0]):
                best = observable, sample, images, label
        if not best or best[0] == 0:
            raise ValueError(f"No observable positive example in {region}")
        observable, sample, images, label = best
        rgb = images[:, [2, 1, 0]].transpose(0, 2, 3, 1)
        rgb = (np.clip(rgb.astype(np.float32) / 3800, 0, 1)) ** 0.75
        if sample["flip_y"]:
            rgb = rgb[:, ::-1]
            label = label[::-1]
        if sample["flip_x"]:
            rgb = rgb[:, :, ::-1]
            label = label[:, ::-1]
        axes[position, 0].imshow(rgb[0])
        axes[position, 1].imshow(rgb[1])
        axes[position, 2].imshow(rgb[1])
        overlay = np.zeros((*label.shape, 4), dtype=np.float32)
        overlay[label > 0] = (1.0, 0.18, 0.43, 0.43)
        axes[position, 2].imshow(overlay)
        axes[position, 2].contour(label, levels=[0.5], colors="#ffd0df", linewidths=0.45)
        axes[position, 0].set_title(f"{region.title()} | {sample['pre_date']}", fontsize=8, loc="left")
        axes[position, 1].set_title(f"{sample['post_date']} ({sample['post_day']} d)", fontsize=8)
        axes[position, 2].set_title(f"{Path(sample['trace']).stem} | {int(label.sum()):,} px", fontsize=8)
        for axis in axes[position]:
            axis.set_xticks([])
            axis.set_yticks([])
            for frame in axis.spines.values():
                frame.set_visible(False)
        read_examples.append({**sample, "label_pixels": int(label.sum()), "jointly_observed_label_pixels": observable})
    figure.suptitle("Sen12Landslides alignment check", x=0.04, ha="left", fontsize=16, fontweight="bold")
    figure.text(0.04, 0.95, "Pre-event RGB   /   Post-event RGB   /   Post-event RGB with inventory mask", fontsize=9)
    figure.subplots_adjust(left=0.035, right=0.985, top=0.916, bottom=0.025, hspace=0.20, wspace=0.05)
    with destination.open("xb") as image:
        figure.savefig(image, format="png", dpi=175)
    plt.close(figure)
    print(json.dumps(read_examples, indent=2), flush=True)


def prepare_split(rows, source, destination, phase):
    count = len(rows)
    x = np.zeros((count, 2, len(BANDS), SIDE, SIDE), dtype=np.uint16)
    valid = np.zeros((count, 2, SIDE, SIDE), dtype=bool)
    mask = np.zeros((count, SIDE, SIDE), dtype=np.uint8)
    records = []
    for index, row in enumerate(rows):
        try:
            sample, x[index], valid[index], mask[index] = read_patch(source / row["path"], row)
        except Exception as error:
            raise RuntimeError(f"{phase}: {row['path']}") from error
        support = valid[index, 0] & valid[index, 1]
        sample["positive_pixels"] = int(mask[index].sum())
        sample["paired_pixels"] = int(support.sum())
        sample["paired_positive_pixels"] = int(np.count_nonzero(support & mask[index]))
        records.append(sample)
        if (index + 1) % 200 == 0 or index + 1 == count:
            print(f"PREPARE {phase} {index + 1}/{count}", flush=True)
    with (destination / f"{phase}.npz").open("xb") as handle:
        np.savez_compressed(
            handle, reflectance=x, valid=valid, label=mask,
            post_day=np.array([row["post_day"] for row in records], dtype=np.int16),
            patch=np.array([row["trace"] for row in records]),
            region=np.array([row["region"] for row in records]),
        )
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/netcdf"))
    parser.add_argument("--audit", type=Path, default=Path("data/manifests/s2_multi_event_pilot_patch_audit.csv"))
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preview", type=Path)
    modes.add_argument("--output", type=Path)
    options = parser.parse_args()
    with options.audit.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1500 or len({row["path"] for row in rows}) != 1500:
        raise ValueError("Expected the 1,500 unique audited patches")
    if options.preview:
        make_preview(rows, options.input, options.preview)
        return

    options.output.mkdir(parents=True, exist_ok=False)
    metadata = {"bands": BANDS, "valid_scl": VALID_SCL, "splits": SPLITS, "patch_counts": {}}
    all_records = []
    for phase, regions in SPLITS.items():
        records = prepare_split([row for row in rows if row["region"] in regions], options.input, options.output, phase)
        all_records.extend({**row, "split": phase} for row in records)
        metadata["patch_counts"][phase] = {
            "total": len(records),
            "positive": sum(row["positive_pixels"] > 0 for row in records),
            "pair_status": dict(Counter(row["status"] for row in records)),
            "windows": {
                str(days): {
                    "paired_patches": sum(0 < row["post_day"] <= days for row in records),
                    "paired_pixels": sum(row["paired_pixels"] for row in records if 0 < row["post_day"] <= days),
                    "paired_positive_pixels": sum(row["paired_positive_pixels"] for row in records if 0 < row["post_day"] <= days),
                } for days in (30, 60)
            },
        }
    if len(all_records) != len(rows):
        raise RuntimeError("Not all audited patches were assigned to exactly one split")
    with (options.output / "pairs.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_records[0]))
        writer.writeheader()
        writer.writerows(all_records)
    with (options.output / "dataset.json").open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
