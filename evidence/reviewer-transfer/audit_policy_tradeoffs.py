"""Quantify the locked selection policies' coverage and timing before model scoring."""

import argparse
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
DEADLINES = (7, 14, 21, 30, 45, 60, 90)


def cohort_files(spec, raw):
    keys = set(spec.get("only_ids", []))
    result = sorted(path for subfolder in spec["archives"] for path in (raw / subfolder).glob("*.nc")
                    if path.stem.split("_s2_")[0] == spec["prefix"] and
                    (not keys or path.name in keys))
    if not result or (keys and {p.name for p in result} != keys):
        raise ValueError(f"Incomplete cohort {spec['event']}")
    return result


def summarize_picks(files, interval, read, rules):
    start, end = [date.fromisoformat(x).toordinal() for x in interval]
    width = end - start
    audit = {str(d): {name: {"pixels": 0, "inventory": 0, "pre_gap": [], "post_lag": [],
                             "pair_interval": [], "exact_earliest": 0, "exact_maximum": 0}
                      for name in rules} for d in DEADLINES}
    inventory_total = 0
    for i, file in enumerate(files, 1):
        _, clear, days, slots, y, _, _ = read(file, start, end, DEADLINES, rules)
        inventory_total += int(y.sum())
        for j, d in enumerate(DEADLINES):
            e, m = (tuple(slots[rule][j, :, 0]) for rule in ("earliest", "maximum"))
            for name, stats in audit[str(d)].items():
                a, b = pick = tuple(slots[name][j, :, 0])
                if min(pick) < 0:
                    continue
                mask = clear[a] & clear[b]
                assert mask.any() and days[a] < 0 < days[b] <= d
                stats["pixels"] += int(mask.sum())
                stats["inventory"] += int((mask & y.astype(bool)).sum())
                stats["pre_gap"].append(-int(days[a]))
                stats["post_lag"].append(int(days[b]))
                stats["pair_interval"].append(int(days[b] - days[a] + width))
                stats["exact_earliest"] += pick == e
                stats["exact_maximum"] += pick == m
        if i % 100 == 0:
            print(f"AUDIT {i}/{len(files)}", flush=True)
    assert inventory_total > 0
    for table in audit.values():
        for stats in table.values():
            stats["paired"] = len(stats["post_lag"])
            stats["patch_fraction"] = stats["paired"] / len(files)
            stats["area_fraction"] = stats["pixels"] / (128 * 128 * len(files))
            stats["inventory_fraction"] = stats["inventory"] / inventory_total
            for key in ("pre_gap", "post_lag", "pair_interval"):
                values = stats.pop(key)
                stats[key + "_iqr_days"] = np.percentile(values, [25, 50, 75]).tolist() if values else None
    return {"patches": len(files), "inventory_pixels": inventory_total, "deadlines": audit}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("registry", "netcdf", "protocol-code", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    sys.path[:0] = [str(ROOT), str(args.protocol_code)]
    from reviewer_pair_inputs import RULES, read_tile

    registry = json.loads(args.registry.read_text(encoding="utf-8-sig"))
    specs = registry["splits"]["independent"] + [
        {"event": "italy", "prefix": "italy", "archives": ["s2_part14"],
         "interval": ["2023-05-01", "2023-05-17"]}]
    result = {}
    for spec in specs:
        name = spec["event"]
        print(name, flush=True)
        result[name] = summarize_picks(cohort_files(spec, args.netcdf), spec["interval"],
                                       read_tile, RULES)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for event, data in result.items():
        for rule, stats in data["deadlines"]["60"].items():
            print(event, rule, round(100 * stats["inventory_fraction"], 2), stats["post_lag_iqr_days"],
                  stats["pre_gap_iqr_days"])


if __name__ == "__main__":
    main()
