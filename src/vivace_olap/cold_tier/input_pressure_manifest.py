"""Query-agnostic input-pressure manifest for SCD2 cold roots.

The serverless OLAP planner sizes worker peak memory from the *materialized*
basis a worker holds after overlap, not from the compressed scan. For SCD2
source layouts the scan grows with history while the active overlap per month
stays bounded, so the planner needs the per-atom active overlap row count to
avoid over-estimating peak (which would force unnecessary PK shards).

This module materializes that information offline into a
``vivace_input_pressure.json`` file under the SCD2 cold root. The manifest is
keyed by monthly time-atom (query-agnostic): for each atom ``[m, m+1)`` it
records the active overlap row count, the scan bytes a worker would read, the
observed in-memory size, and a source checksum summary for staleness checks.
The planner sums the atoms that overlap a query window; it never stores a
per-query cross product.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from vivace_olap.core.config import DatasetSpec, resolve_dataset_spec_with_override
from vivace_olap.core.file_utils import get_scd2_source_files
from vivace_olap.core.interval import read_scd2_intervals
from vivace_olap.core.storage import (
    is_s3_uri,
    join_data_path,
    list_child_prefixes,
    list_parquet_files,
    path_exists,
    path_getsize,
    path_read_text,
    path_write_text,
)

INPUT_PRESSURE_MANIFEST_FILENAME = "vivace_input_pressure.json"
INPUT_PRESSURE_MANIFEST_VERSION = 1
# Nominal per-row width used for the planner basis. Kept equal to the pressure
# module default so SCD2/ICP/CP-AP basis are expressed in the same unit and a
# single working-set expansion factor stays comparable across forms. The real
# observed row width is recorded per atom for planner calibration.
DEFAULT_MANIFEST_ROW_WIDTH_BYTES = 128

_SOURCE_PARTITION_RE = re.compile(r"^source_month=(\d{4}-\d{2})$")


@dataclass(frozen=True)
class AtomInputPressure:
    ap_period: str
    start: str
    end: str
    source_months: tuple[str, ...]
    scan_bytes: int
    active_overlap_rows: int
    estimated_materialized_bytes: int
    observed_row_width_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ap_period": self.ap_period,
            "start": self.start,
            "end": self.end,
            "source_months": list(self.source_months),
            "scan_bytes": self.scan_bytes,
            "active_overlap_rows": self.active_overlap_rows,
            "estimated_materialized_bytes": self.estimated_materialized_bytes,
            "observed_row_width_bytes": self.observed_row_width_bytes,
        }


def manifest_path(root: str) -> str:
    return join_data_path(root, INPUT_PRESSURE_MANIFEST_FILENAME)


def _month_token(dt: datetime) -> str:
    return dt.strftime("%Y-%m")


def _month_start(token: str) -> datetime:
    return datetime.strptime(token, "%Y-%m").replace(tzinfo=timezone.utc)


def _next_month(dt: datetime) -> datetime:
    if dt.month == 12:
        return dt.replace(year=dt.year + 1, month=1)
    return dt.replace(month=dt.month + 1)


def _iter_atom_month_tokens(first: str, last: str) -> list[str]:
    cursor = _month_start(first)
    end = _month_start(last)
    tokens: list[str] = []
    while cursor <= end:
        tokens.append(_month_token(cursor))
        cursor = _next_month(cursor)
    return tokens


def _source_month_partitions(root: str) -> dict[str, dict[str, int]]:
    """Return ``{source_month: {file_count, total_bytes}}`` for a SCD2 root."""
    partitions: dict[str, dict[str, int]] = {}
    for child in list_child_prefixes(root):
        match = _SOURCE_PARTITION_RE.match(child)
        if match is None:
            continue
        files = list_parquet_files(join_data_path(root, child), recursive=True)
        partitions[match.group(1)] = {
            "file_count": len(files),
            "total_bytes": sum(_safe_size(path) for path in files),
        }
    return partitions


def _safe_size(path: str) -> int:
    try:
        return path_getsize(path) if path_exists(path) else 0
    except Exception:
        return 0


def source_checksum_summary(root: str) -> dict[str, Any]:
    """Cheap staleness fingerprint: per source_month file count and total bytes.

    Content hashing is intentionally avoided. A new ``source_month`` or a change
    in any month's file count / total bytes flips the summary, which is enough to
    detect that the manifest's overlap counts may no longer be exact.
    """
    partitions = _source_month_partitions(root)
    return {
        "source_months": partitions,
        "month_count": len(partitions),
        "total_bytes": sum(entry["total_bytes"] for entry in partitions.values()),
    }


def generate_scd2_input_pressure_manifest(
    dataset: str | DatasetSpec,
    *,
    data_path_override: str | None = None,
    row_width_bytes: int = DEFAULT_MANIFEST_ROW_WIDTH_BYTES,
    required_columns: list[str] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build the SCD2 input-pressure manifest dict (caller writes it).

    For each monthly atom spanning the corpus, the active overlap row count is
    computed exactly with ``read_scd2_intervals`` over ``[m, m+1)``.
    """
    spec = (
        dataset
        if isinstance(dataset, DatasetSpec)
        else resolve_dataset_spec_with_override(dataset, dedup_data_path=data_path_override)
    )
    root = spec.dedup_data_path
    partitions = _source_month_partitions(root)
    if not partitions:
        raise ValueError(
            f"No source_month=YYYY-MM partitions found under {root}; "
            "input-pressure manifest generation supports the SCD2 Hive layout."
        )
    months = sorted(partitions)
    atom_tokens = _iter_atom_month_tokens(months[0], months[-1])
    payload_columns = (
        required_columns
        if required_columns is not None
        else list(spec.interval_stable_columns or ())
    )
    atoms: list[AtomInputPressure] = []
    for token in atom_tokens:
        start_dt = _month_start(token)
        end_dt = _next_month(start_dt)
        start = start_dt.strftime("%Y-%m-%d")
        end = end_dt.strftime("%Y-%m-%d")
        # Scan bytes and source months come from the same file selection the
        # planner uses, so the manifest scan matches estimate_input_pressure.
        files = get_scd2_source_files(start, end, root)
        scan_bytes = sum(_safe_size(path) for path in files)
        source_months = tuple(
            sorted(
                {
                    part.split("=", 1)[1]
                    for path in files
                    for part in path.split("/")
                    if part.startswith("source_month=")
                }
            )
        )
        intervals, _stats = read_scd2_intervals(
            dataset=spec,
            start=start,
            end=end,
            required_columns=payload_columns or None,
        )
        overlap_rows = int(intervals.height)
        materialized_bytes = int(intervals.estimated_size("b"))
        observed_width = materialized_bytes // overlap_rows if overlap_rows else 0
        atoms.append(
            AtomInputPressure(
                ap_period=token,
                start=start,
                end=end,
                source_months=source_months,
                scan_bytes=scan_bytes,
                active_overlap_rows=overlap_rows,
                estimated_materialized_bytes=materialized_bytes,
                observed_row_width_bytes=observed_width,
            )
        )
    return {
        "version": INPUT_PRESSURE_MANIFEST_VERSION,
        "form": "scd2",
        "dataset_id": spec.id,
        "row_width_bytes": int(row_width_bytes),
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
        "source_checksum_summary": source_checksum_summary(root),
        "atom_pressure": [atom.to_dict() for atom in atoms],
    }


def write_input_pressure_manifest(root: str, manifest: dict[str, Any]) -> str:
    path = manifest_path(root)
    path_write_text(path, json.dumps(manifest, indent=2, sort_keys=True))
    return path


def load_input_pressure_manifest(root: str) -> dict[str, Any] | None:
    path = manifest_path(root)
    if not path_exists(path):
        return None
    try:
        return json.loads(path_read_text(path))
    except Exception:
        return None


def input_pressure_manifest_staleness(
    manifest: dict[str, Any],
    root: str,
) -> tuple[bool, str]:
    """Return ``(stale, reason)`` by comparing the recorded source fingerprint.

    Staleness fires on a new/removed ``source_month`` or any change to a month's
    file count or total bytes.
    """
    recorded = (manifest.get("source_checksum_summary") or {}).get("source_months") or {}
    current = source_checksum_summary(root)["source_months"]
    recorded_months = set(recorded)
    current_months = set(current)
    if recorded_months != current_months:
        added = sorted(current_months - recorded_months)
        removed = sorted(recorded_months - current_months)
        return True, f"source_month set changed (added={added}, removed={removed})"
    for month in sorted(current_months):
        if recorded[month] != current[month]:
            return True, f"source_month={month} fingerprint changed"
    return False, ""


def _build_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate the SCD2 input-pressure manifest (vivace_input_pressure.json)."
    )
    parser.add_argument("--dataset", required=True, help="Dataset id (e.g. mobilitydb_tpcds_sf1).")
    parser.add_argument(
        "--data-path",
        default=None,
        help="Override the SCD2 cold root (defaults to the dataset's dedup_data_path).",
    )
    parser.add_argument(
        "--row-width-bytes",
        type=int,
        default=DEFAULT_MANIFEST_ROW_WIDTH_BYTES,
        help="Nominal per-row width used for the planner basis.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the manifest summary without writing the file.",
    )
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()
    spec = resolve_dataset_spec_with_override(args.dataset, dedup_data_path=args.data_path)
    manifest = generate_scd2_input_pressure_manifest(
        spec,
        row_width_bytes=args.row_width_bytes,
    )
    atom_count = len(manifest["atom_pressure"])
    max_overlap = max((atom["active_overlap_rows"] for atom in manifest["atom_pressure"]), default=0)
    max_scan = max((atom["scan_bytes"] for atom in manifest["atom_pressure"]), default=0)
    if args.dry_run:
        print(json.dumps(manifest, indent=2, sort_keys=True))
        print(
            f"[dry-run] {spec.id}: {atom_count} atoms, max_overlap_rows={max_overlap}, "
            f"max_scan_bytes={max_scan}"
        )
        return 0
    written = write_input_pressure_manifest(spec.dedup_data_path, manifest)
    location = written if is_s3_uri(written) else written
    print(
        f"Wrote {location}: {atom_count} atoms, max_overlap_rows={max_overlap}, "
        f"max_scan_bytes={max_scan}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
