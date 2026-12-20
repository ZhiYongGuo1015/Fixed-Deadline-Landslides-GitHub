"""Summarize the registered transfer cohorts before running a detector."""

import argparse
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "italy-spectral"))
from audit_spectral_mechanism import date_pairs, read_patch


DEADLINES = (7, 14, 21, 30, 45, 60, 90)


def audit_cohort(settings, directory):
    selected = set(settings.get("only_ids", []))
    files = [file for name in settings["archives"] for file in (directory / name).glob("*.nc")
             if file.name.split("_s2_")[0] == settings["prefix"] and
             (not selected or file.name in selected)]
    if not files or (selected and {file.name for file in files} != selected):
        raise ValueError(f"Incomplete cohort {settings['event']}")
    onset, end = [date.fromisoformat(value) for value in settings["interval"]]
    supports = {day: [0, 0, 0, 0, 0] for day in DEADLINES}
    inventory, positives = 0, 0
    blocks, positive_blocks = set(), set()
    vegetation = []
    for path in sorted(files):
        dates, labels, valid, indices, block = read_patch(path)
        pos = int(labels.sum())
        inventory += pos
        positives += pos > 0
        blocks.add(block)
        if pos:
            positive_blocks.add(block)
        pre = [k for k, t in enumerate(dates) if t < onset and valid[k].mean() >= 0.5]
        if pre:
            vegetation.append(float(np.median(indices[0, pre[-1]][valid[pre[-1]]])))
        for day, values in supports.items():
            pairs = date_pairs(valid, dates, onset, end, day)
            if pairs is not None:
                ea, ep = pairs[0]
                ma, mp = pairs[-1]
                early, best = valid[ea] & valid[ep], valid[ma] & valid[mp]
                values[0] += int((early & labels).sum())
                values[1] += int((best & labels).sum())
                values[2] += int((early & best & labels).sum())
                values[3] += early.any()
                values[4] += best.any()
    return {"event": settings["event"], "patches": len(files), "positive_patches": positives,
            "blocks": len(blocks), "positive_blocks": len(positive_blocks),
            "inventory_pixels": inventory, "patches_with_pre": len(vegetation),
            "latest_eligible_pre_patch_median_ndvi_iqr": np.percentile(vegetation, [25,50,75]).tolist(),
            "deadlines": {str(day): dict(zip(("earliest_inventory_pixels", "maximum_inventory_pixels",
                                             "common_inventory_pixels", "earliest_patches",
                                             "maximum_patches"), [int(v) for v in counts]))
                          for day, counts in supports.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("netcdf", "registry", "output"):
        parser.add_argument("--" + opt, type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.registry.read_text(encoding="utf-8-sig"))
    stats = [audit_cohort(spec, args.netcdf) for spec in protocol["splits"]["independent"]]
    args.output.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
