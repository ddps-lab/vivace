#!/usr/bin/env python3
"""Build or inspect the SpotLake AWS benchmark bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = REPO_ROOT / "experiments/eval_figures/02_athena_vivace_async_window_average"
SCD2_ROOT = FIG_DIR / "clickhouse_always_on/staging_local/scd2"
ICP_ROOT = FIG_DIR / "storage/icp_ref_normalized"
BOUNDED_SCD2_ROOT = FIG_DIR / "storage/bounded_scd2_source_polars_202503_202603"
CAMPAIGN_MONTHS = (
    "2025-03",
    "2025-04",
    "2025-05",
    "2025-06",
    "2025-07",
    "2025-08",
    "2025-09",
    "2025-10",
    "2025-11",
    "2025-12",
    "2026-01",
    "2026-02",
)


def _count_files(root: Path, pattern: str) -> dict[str, object]:
    files = sorted(root.glob(pattern))
    return {
        "root": str(root),
        "pattern": pattern,
        "exists": root.exists(),
        "files": len(files),
        "bytes": sum(path.stat().st_size for path in files if path.exists()),
    }


def _campaign_month_files(root: Path, *, form: str) -> dict[str, object]:
    if form == "scd2":
        files_by_month = {}
        for month in CAMPAIGN_MONTHS:
            hive_files = sorted((root / f"source_month={month}").glob("*.parquet"))
            flat_file = root / f"{month}.parquet"
            files_by_month[month] = hive_files or ([flat_file] if flat_file.exists() else [])
    elif form == "icp":
        files_by_month = {
            month: [path] if (path := root / f"{month}_INTERVAL.parquet").exists() else []
            for month in CAMPAIGN_MONTHS
        }
    else:
        raise ValueError(form)
    missing = [month for month, files in files_by_month.items() if not files]
    files = [path for paths in files_by_month.values() for path in paths]
    return {
        "root": str(root),
        "months": list(CAMPAIGN_MONTHS),
        "exists": root.exists(),
        "files": len(files),
        "bytes": sum(path.stat().st_size for path in files if path.exists()),
        "missing_months": missing,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-existing", action="store_true", help="Check local reference forms and print JSON.")
    args = parser.parse_args()

    payload = {
        "dataset_id": "spotlake_aws",
        "status": "existing_form_check" if args.check_existing else "planned",
        "window": {
            "start": "2025-03-01T00:00:00Z",
            "end": "2026-03-01T00:00:00Z",
        },
        "forms": {
            "scd2": _campaign_month_files(SCD2_ROOT, form="scd2")
            | {"notes": "Use months 2025-03 through 2026-02 for campaign runs."},
            "icp": _campaign_month_files(ICP_ROOT, form="icp"),
            "bounded_scd2_measurement_root": _count_files(BOUNDED_SCD2_ROOT, "source_month=*/*.parquet"),
            "all_local_scd2": _count_files(SCD2_ROOT, "*.parquet"),
            "all_local_icp": _count_files(ICP_ROOT, "*_INTERVAL.parquet"),
        },
        "build_notes": [
            "SpotLake raw/cold data is already registered in src/vivace_olap/core/config.py as dataset aws.",
            "The exactness SCD2 root is provenance-locked to the ICP corpus.",
            "The bounded SCD2 root is the window-scaling measurement root; q2 has a duration mismatch against ICP.",
        ],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.check_existing:
        scd2_ok = not payload["forms"]["scd2"]["missing_months"]
        icp_ok = not payload["forms"]["icp"]["missing_months"]
        return 0 if scd2_ok and icp_ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
