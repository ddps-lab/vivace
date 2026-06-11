#!/usr/bin/env python3
"""Build the CAISO benchmark SCD2/ICP forms via the existing materializer."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[3]
MATERIALIZER = (
    REPO_ROOT
    / "experiments/external_temporal_datasets/power_markets/caiso_oasis/materialize_caiso_lmp_forms.py"
)
OUT_ROOT = (
    REPO_ROOT
    / "datasets/EXTERNAL_TEMPORAL_DATASETS/POWER_MARKETS/caiso_oasis/derived/benchmark_campaign_202504_202604"
)
BUNDLE_ROOT = REPO_ROOT / "datasets/benchmark/caiso"
QUERY_OPTIONS_PATH = (
    REPO_ROOT / "experiments/external_temporal_datasets/power_markets/caiso_oasis/caiso_lmp_query_options_10q_panel256.json"
)
EXACTNESS_ARTIFACT = BUNDLE_ROOT / "local_exactness_202504_202604.json"
MATERIALIZATION_SUMMARY = OUT_ROOT / "materialization_summary.json"


def _command(overwrite: bool) -> list[str]:
    cmd = [
        "uv",
        "run",
        "python",
        str(MATERIALIZER),
        "--start",
        "2025-04-01",
        "--end",
        "2026-04-01",
        "--atom-count",
        "12",
        "--forms",
        "scd2",
        "interval",
        "--required-value-columns",
        "LMP",
        "MCC",
        "--out-root",
        str(OUT_ROOT),
    ]
    if overwrite:
        cmd.append("--overwrite")
    return cmd


def _form_summary(root: Path, pattern: str) -> dict[str, Any]:
    paths = sorted(root.rglob(pattern))
    return {
        "root": str(root),
        "pattern": pattern,
        "exists": root.exists(),
        "files": len(paths),
        "bytes": sum(path.stat().st_size for path in paths if path.is_file()),
    }


def _check_existing() -> dict[str, Any]:
    scd2 = _form_summary(OUT_ROOT / "scd2", "*.parquet")
    icp = _form_summary(OUT_ROOT / "interval", "*_INTERVAL.parquet")
    bundle_sufficient = (
        scd2["files"] == 12
        and icp["files"] == 12
        and MATERIALIZATION_SUMMARY.exists()
        and QUERY_OPTIONS_PATH.exists()
        and EXACTNESS_ARTIFACT.exists()
    )
    return {
        "dataset_id": "caiso_dam_lmp",
        "out_root": str(OUT_ROOT),
        "scd2_files": scd2["files"],
        "icp_files": icp["files"],
        "scd2_bytes": scd2["bytes"],
        "icp_bytes": icp["bytes"],
        "materialization_summary_exists": MATERIALIZATION_SUMMARY.exists(),
        "query_options_exists": QUERY_OPTIONS_PATH.exists(),
        "exactness_artifact_exists": EXACTNESS_ARTIFACT.exists(),
        "bundle_sufficient": bundle_sufficient,
        "forms": {
            "scd2": scd2,
            "icp": icp,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-command", action="store_true")
    parser.add_argument("--check-existing", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.check_existing:
        print(json.dumps(_check_existing(), indent=2))
        return 0

    cmd = _command(args.overwrite)
    payload = {
        "dataset_id": "caiso_dam_lmp",
        "command": cmd,
        "out_root": str(OUT_ROOT),
        "execute": bool(args.execute),
    }
    print(json.dumps(payload, indent=2))
    if args.execute:
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
