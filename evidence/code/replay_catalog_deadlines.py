"""Reconstruct observation coverage with independent Sentinel-2 L2A SCL assets."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import json
from pathlib import Path
import sys

from netCDF4 import Dataset, num2date
import numpy as np

import audit_catalog_scl_hokkaido as catalog


DEADLINES = (7, 14, 21, 30, 45, 60)
SETTINGS = {"hokkaido": (7, 196, "2018-09-06", "2018-09-06"),
            "itogon": (20, 223, "2018-09-13", "2018-09-15")}
SCREENS = {"strict": (4, 5, 6), "include_unclassified": (4, 5, 6, 7)}


def read_patches(project, event):
    number, count, _, _ = SETTINGS[event]
    sys.path.insert(0, str(project / "scripts/multitemporal_protocol"))
    from bitemporal_prepare import read_cube

    folder = project / "data/netcdf" / f"s2_part{number:02d}"
    patches = []
    for path in sorted(folder.glob(f"{event}_s2_*.nc")):
        with Dataset(path) as ds:
            ds.set_auto_maskandscale(False)
            x, y = (np.asarray(ds[axis][:]) for axis in ("x", "y"))
            bounds = (float(x.min()-5), float(y.min()-5), float(x.max()+5), float(y.max()+5))
            masks, scl = read_cube(ds["MASK"]), read_cube(ds["SCL"])
            label = masks[0] == 1
            if x[0] > x[-1]:
                label, scl = label[:, ::-1], scl[:, :, ::-1]
            if y[0] < y[-1]:
                label, scl = label[::-1], scl[:, ::-1]
            clock = ds["time"]
            times = num2date(clock[:], clock.units, getattr(clock, "calendar", "standard"))
            dates = [date(t.year, t.month, t.day) for t in times]
            patches.append((path.name, ds.crs, bounds, label, scl, dates))
    assert len(patches) == count
    return patches


def load_scenes(cache, reuse_catalog, patches, tiles, until):
    cache.mkdir(exist_ok=True, parents=True)
    missing = {}
    if reuse_catalog:
        previous = json.loads(reuse_catalog.read_text(encoding="utf-8"))
        listed = {name: (date.fromisoformat(name.split("_")[2][:8]), "") for name in previous["scene_ids_listed"]}
        listed = {name: data for name, data in listed.items() if data[0] <= until}
        local = []
        for name, (stamp, _) in listed.items():
            path = cache / f"{name}.tif"
            if path.is_file():
                local.append((stamp, path))
            else:
                missing[name] = previous["scene_ids_missing"].get(name, "Asset absent from cache")
    else:
        listed = catalog.search(patches)
        listed = {name: data for name, data in listed.items() if data[0] <= until}
        if tiles:
            listed = {name: data for name, data in listed.items() if name.split("_")[4] in tiles}
        listed = dict(sorted(listed.items(), key=lambda item: item[1][0]))
        try:
            token = catalog.get_json(catalog.BASE + "/sas/v1/token/" + catalog.COLLECTION)["token"].lstrip("?")
        except OSError:
            token = ""
        local = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            requests = {pool.submit(catalog.fetch_scene, entry, cache, token): entry[0] for entry in listed.items()}
            for future in as_completed(requests):
                try:
                    local.append(future.result())
                except OSError as error:
                    missing[requests[future]] = str(error)
    return listed, local, missing


def compare(patches, dates, catalog_masks, onset, end, deadlines):
    results = defaultdict(lambda: {"inventory_pixels": 0, "archive_supported": 0, "catalog_supported": 0, "union_supported": 0})
    for name, codes in SCREENS.items():
        for i, (_, _, _, label, scl, archive_days) in enumerate(patches):
            a_mask = np.isin(scl, codes)
            c_mask = catalog_masks[name][:, i]
            censored = np.array([t < onset for t in archive_days])
            for threshold in (0.25, 0.5):
                a_valid = a_mask.mean(axis=(1, 2)) >= threshold
                c_valid = c_mask.mean(axis=(1, 2)) >= threshold
                pre = a_mask[a_valid & censored].any(axis=0) & label
                for deadline in deadlines:
                    cutoff = end + timedelta(days=deadline)
                    archived = a_mask[a_valid & np.array([(end < t <= cutoff) for t in archive_days])].any(axis=0)
                    refreshed = c_mask[c_valid & np.array([(end < t <= cutoff) for t in dates])].any(axis=0)
                    row = results[name, threshold, deadline]
                    row["inventory_pixels"] += int(label.sum())
                    row["archive_supported"] += int((pre & archived).sum())
                    row["catalog_supported"] += int((pre & refreshed).sum())
                    row["union_supported"] += int((pre & (archived | refreshed)).sum())
    return [{"screen": k[0], "minimum_frame_fraction": k[1], "deadline_days": k[2], **v} for k, v in results.items()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--event", choices=SETTINGS, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--reuse-catalog", type=Path)
    parser.add_argument("--tiles", nargs="+")
    parser.add_argument("--max-deadline", type=int, choices=DEADLINES, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, _, onset, end = SETTINGS[args.event]
    onset, end = date.fromisoformat(onset), date.fromisoformat(end)
    catalog.ANCHOR = end
    patches = read_patches(args.project, args.event)
    deadlines = [d for d in DEADLINES if d <= args.max_deadline]
    listed, local, missing = load_scenes(args.cache, args.reuse_catalog, patches, args.tiles,
                                         end + timedelta(days=args.max_deadline))
    if not local:
        raise RuntimeError("No retrievable scenes for comparison")
    dates, masks = catalog.add_catalog_pixel_masks(patches, local, SCREENS)
    result = {"event": args.event, "onset": onset.isoformat(), "end": end.isoformat(), "patches": len(patches),
              "listed_scenes": sorted(listed), "retrieved_scenes": sorted(set(listed) - set(missing)),
              "selected_tiles": args.tiles,
              "maximum_catalogue_deadline": args.max_deadline,
              "missing_scenes": missing, "scope": "catalogue SCL replay; archive pre-event observations fixed",
              "results": compare(patches, dates, masks, onset, end, deadlines)}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(f"{args.event} {len(local)}/{len(listed)} scenes, {len(patches)} patches", flush=True)


if __name__ == "__main__":
    main()
