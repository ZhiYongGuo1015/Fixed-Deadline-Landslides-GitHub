"""Prepare the registered Northern Italy confirmation cohort without fitting."""
import argparse
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path

from netCDF4 import Dataset

import prepare_multitemporal as protocol


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    register = json.loads(args.manifest.read_text(encoding="utf-8"))
    root = Path("data/netcdf/s2_part14")
    archive = Path("data/archives/s2_part14.tar.gz")
    extracted = json.loads(Path("data/manifests/s2_part14_extraction.json").read_text(encoding="utf-8"))
    if extracted["source_revision"] != register["source_revision"] or extracted["sha256"] != register["sha256"]:
        raise ValueError("Part14 extraction provenance differs from the registration")
    if sha256(archive) != register["sha256"]:
        raise ValueError("Part14 did not match the archived public digest")
    files = sorted(root.rglob("*.nc"))
    if len(files) != extracted["netcdf_files"] or len(files) != len({path.name for path in files}):
        raise ValueError("Incomplete or duplicate part14 sample IDs")
    cohort = [(path, "italy") for path in files if path.stem.rsplit("_s2_", 1)[0] == "italy"]
    if not cohort:
        raise ValueError("No Italy tiles in the registered archive")
    onset, end = (date.fromisoformat(value) for value in register["italy_window"])
    dates = Counter()
    for path, _ in cohort:
        with Dataset(path) as sample:
            value = str(getattr(sample, "event_date", ""))
        dates[value] += 1
        if value and not onset <= date.fromisoformat(value[:10]) <= end:
            raise ValueError(f"Unexpected event date in {path.name}: {value}")
    print("ITALY_COHORT", len(cohort), "FILE_DATES", dict(dates), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol.REGIONS["italy"] = (onset.isoformat(), end.isoformat())
    summary = protocol.write_split("independent", cohort, args.output)
    design = {
        "kind": "independent_confirmation",
        "cohort": summary,
        "event_date_range": protocol.REGIONS["italy"],
        "archive": archive.name,
        "source_revision": extracted["source_revision"],
        "archive_sha256": extracted["sha256"],
        "registration_sha256": sha256(args.manifest),
    }
    with (args.output / "design.json").open("x", encoding="utf-8") as handle:
        json.dump(design, handle, indent=2)
    print("ITALY_PACKED", json.dumps(design), flush=True)


if __name__ == "__main__":
    main()
