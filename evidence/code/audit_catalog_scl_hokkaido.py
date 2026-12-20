"""Compare archived SCL support with SCL from the complete returned STAC date set."""

from concurrent.futures import as_completed, ThreadPoolExecutor
import argparse
from collections import defaultdict
import csv
from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlparse

from netCDF4 import Dataset
import numpy as np
import requests
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling, transform_bounds


BASE = "https://planetarycomputer.microsoft.com/api"
COLLECTION = "sentinel-2-l2a"
REGION = "hokkaido"
ANCHOR = date(2018, 9, 6)


def read_patches(project):
    data = project / "data"
    sys.path.insert(0, str(project / "scripts/bitemporal_unet_pilot"))
    from prepare import read_cube

    with (data / "manifests/s2_multi_event_pilot_patch_audit.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["region"] == REGION]
    patches = []
    for row in rows:
        with Dataset(data / "netcdf" / row["path"]) as dataset:
            dataset.set_auto_maskandscale(False)
            x, y = (np.asarray(dataset[axis][:]) for axis in ("x", "y"))
            assert x[0] < x[-1] and y[0] > y[-1] and len(x) == len(y) == 128
            bounds = (float(x[0] - 5), float(y[-1] - 5), float(x[-1] + 5), float(y[0] + 5))
            label = read_cube(dataset["MASK"])[0] == 1
            scl = read_cube(dataset["SCL"])
            assert label.sum() == int(row["positive_pixels"])
            dates = [date.fromisoformat(day) for day in row["acquisition_dates"].split(";")]
            patches.append((row["path"], str(dataset.crs), bounds, label, scl, dates))
    return patches


def get_json(url, params=None):
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, timeout=(8, 14))
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            if attempt == 3:
                raise OSError(f"Metadata endpoint unavailable: {type(error).__name__}") from None


def search(patches):
    envelopes = np.array([transform_bounds(crs, "EPSG:4326", *bounds) for _, crs, bounds, *_ in patches])
    bbox = (*envelopes[:, :2].min(axis=0), *envelopes[:, 2:].max(axis=0))
    query = {"collections": COLLECTION, "bbox": ",".join(map(str, bbox)), "limit": 100,
             "datetime": f"{ANCHOR+timedelta(days=1)}T00:00:00Z/{ANCHOR+timedelta(days=60)}T23:59:59Z"}
    current = BASE + "/stac/v1/search"
    items = {}
    while current:
        assert urlparse(current).hostname == "planetarycomputer.microsoft.com"
        payload = get_json(current, query)
        for item in payload["features"]:
            href = item["assets"]["SCL"]["href"]
            stamp = date.fromisoformat(item["properties"]["datetime"][:10])
            items[item["id"]] = (stamp, href)
        current = next((k["href"] for k in payload.get("links", ()) if k["rel"] == "next"), None)
        query = None
    if not items:
        raise RuntimeError("No SCL scenes were listed")
    return items


def download_blob(signed, partial, use_curl):
    if use_curl:
        assert '"' not in signed and "\n" not in signed
        command = ["curl.exe", "-4", "--silent", "--fail", "--connect-timeout", "12", "--max-time", "55",
                   "--output", str(partial), "--write-out", "%{http_code} %{size_download}", "--config", "-"]
        result = subprocess.run(command, input=f'url = "{signed}"\n', text=True, capture_output=True, check=False)
        status, total = result.stdout.split() if result.stdout.count(" ") == 1 else ("000", "0")
        if result.returncode or status != "200" or int(total) != partial.stat().st_size:
            raise OSError(f"IPv4 fallback curl exit {result.returncode}, status {status}")
        return
    with requests.get(signed, timeout=(10, 23), stream=True) as response:
        if response.status_code != 200:
            raise OSError(f"Blob status {response.status_code}")
        length = int(response.headers["Content-Length"])
        with partial.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024**2):
                handle.write(chunk)
    if partial.stat().st_size != length:
        raise OSError("Incomplete SCL read")


def fetch_scene(entry, cache, token):
    name, (stamp, href) = entry
    path = cache / f"{name}.tif"
    if not path.exists():
        partial = path.with_suffix(".partial")
        entry_url = urlparse(href)
        assert entry_url.scheme == "https" and entry_url.hostname.endswith(".blob.core.windows.net")
        for attempt in range(3):
            try:
                signed = href + "?" + token
                if attempt == 1 or not token:
                    auth = requests.get(BASE + "/sas/v1/sign", params={"href": href}, timeout=12)
                    if auth.status_code != 200:
                        raise OSError(f"Signing status {auth.status_code}")
                    signed = auth.json()["href"]
                download_blob(signed, partial, use_curl=(attempt == 2))
                with rasterio.open(partial) as source:
                    if source.count != 1 or not source.crs:
                        raise OSError("Unexpected SCL raster structure")
                partial.rename(path)
                break
            except (OSError, requests.RequestException) as error:
                if attempt == 2:
                    reason = str(error) if type(error) is OSError else type(error).__name__
                    raise OSError(f"Failed to fetch SCL for {name}: {reason}") from None
    print(f"SCL {name} {path.stat().st_size}", flush=True)
    return stamp, path


def add_catalog_pixel_masks(patches, scenes, screens):
    dates = sorted({day for day, _ in scenes})
    masks = {screen: np.zeros((len(dates), len(patches), 128, 128), dtype=bool) for screen in screens}
    date_index = {day: i for i, day in enumerate(dates)}
    for day, scene in scenes:
        with rasterio.open(scene) as source:
            pixels = source.read(1)
            # Reproject classes nearest-neighbor; source zeros are outside valid coverage.
            for i, (_, crs, bounds, *_rest) in enumerate(patches):
                quality = np.zeros((128, 128), dtype=np.uint8)
                reproject(pixels, quality, src_transform=source.transform, src_crs=source.crs, src_nodata=0,
                          dst_transform=from_bounds(*bounds, 128, 128), dst_crs=crs, dst_nodata=0,
                          resampling=Resampling.nearest)
                for name, classes in screens.items():
                    masks[name][date_index[day], i] |= np.isin(quality, classes)
    return dates, masks


def summarize(patches, screens, dates, catalog, minimum):
    results = defaultdict(lambda: {"inventory": 0, "archive": 0, "catalog_post_only": 0, "merged": 0})
    for screen, classes in screens.items():
        for i, (_, _, _, label, scl, archived_dates) in enumerate(patches):
            archive = np.isin(scl, classes)
            matched = archive.mean(axis=(1, 2)) >= minimum
            pre = archive[matched & np.array([stamp < ANCHOR for stamp in archived_dates])].any(axis=0)
            always_archive_pre = label & pre
            candidate = catalog[screen][:, i]
            listed = candidate.mean(axis=(1, 2)) >= minimum
            for window in (30, 60):
                a_range = np.array([0 < (stamp - ANCHOR).days <= window for stamp in archived_dates])
                c_range = np.array([0 < (stamp - ANCHOR).days <= window for stamp in dates])
                archived_post = archive[matched & a_range].any(axis=0)
                catalog_post = candidate[listed & c_range].any(axis=0)
                result = results[f"{screen}_D{window}"]
                result["inventory"] += int(label.sum())
                result["archive"] += int((always_archive_pre & archived_post).sum())
                result["catalog_post_only"] += int((always_archive_pre & catalog_post).sum())
                result["merged"] += int((always_archive_pre & (archived_post | catalog_post)).sum())
    return dict(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-catalog", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    patches = read_patches(args.project)
    local, missing = [], {}
    if args.reuse_catalog:
        previous = json.loads(args.reuse_catalog.read_text(encoding="utf-8"))
        scenes = {scene: (date.fromisoformat(scene.split("_")[2][:8]), "") for scene in previous["scene_ids_listed"]}
        for name, (stamp, _) in scenes.items():
            cached = args.cache / f"{name}.tif"
            if cached.is_file():
                local.append((stamp, cached))
            else:
                missing[name] = previous["scene_ids_missing"].get(name, "Asset absent from cache")
    else:
        scenes = search(patches)
        try:
            token = get_json(BASE + "/sas/v1/token/" + COLLECTION)["token"].lstrip("?")
        except OSError:
            token = ""
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(fetch_scene, entry, args.cache, token): entry[0] for entry in scenes.items()}
            for future in as_completed(futures):
                try:
                    local.append(future.result())
                except OSError as error:
                    missing[futures[future]] = str(error)
                    print(str(error), flush=True)
    if not local:
        raise RuntimeError("No catalog SCL scenes could be retrieved")
    screens = {"strict": (4, 5, 6), "include_unclassified": (4, 5, 6, 7)}
    dates, catalog = add_catalog_pixel_masks(patches, local, screens)
    result = {"region": REGION, "reference_date": ANCHOR.isoformat(), "patches": len(patches),
              "catalog_search_endpoint": BASE + "/stac/v1/search", "collection": COLLECTION,
              "scene_ids_listed": sorted(scenes), "scene_ids_retrieved": sorted(set(scenes) - set(missing)),
              "scene_ids_missing": missing, "post_catalog_dates_retrieved": [d.isoformat() for d in dates],
              "post_catalog_dates_listed": sorted({stamp.isoformat() for stamp, _ in scenes.values()}),
              "screen_classes": screens, "minimum_clear_area": 0.5,
              "method": "SCL-only support; archived pre-event imagery fixed; available catalog post-event SCL mosaicked by date",
              "results": summarize(patches, screens, dates, catalog, 0.5),
              "frame_quality_sensitivity": {str(minimum): summarize(patches, screens, dates, catalog, minimum)
                                            for minimum in (0.0, 0.25)}}
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result["results"]), flush=True)


if __name__ == "__main__":
    main()
