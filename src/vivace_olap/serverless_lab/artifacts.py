"""Artifact helpers for serverless OLAP artifact organization."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from vivace_olap.paths import REPO_ROOT, SERVERLESS_OLAP_ACTIVE_LOCAL_ROOT


LAB_ROOT = REPO_ROOT / "results" / "serverless_lab"
LAB_ARTIFACTS_ROOT = LAB_ROOT / "artifacts"
LAB_CATALOG_DIR = LAB_ARTIFACTS_ROOT / "catalog"
SERVERLESS_OLAP_RAW_DIR = SERVERLESS_OLAP_ACTIVE_LOCAL_ROOT / "raw"
SERVERLESS_OLAP_TABLES_DIR = SERVERLESS_OLAP_ACTIVE_LOCAL_ROOT / "tables"
SERVERLESS_OLAP_NOTES_DIR = SERVERLESS_OLAP_ACTIVE_LOCAL_ROOT / "notes"
LAB_RAW_DIR = SERVERLESS_OLAP_RAW_DIR
LAB_TABLES_DIR = SERVERLESS_OLAP_TABLES_DIR
LAB_NOTES_DIR = SERVERLESS_OLAP_NOTES_DIR
ARTIFACT_BUCKET_DIRS = {
    "canonical_core": LAB_ARTIFACTS_ROOT / "canonical" / "01_core_closure",
    "canonical_frontier": LAB_ARTIFACTS_ROOT / "canonical" / "02_execution_frontier",
    "canonical_planner": LAB_ARTIFACTS_ROOT / "canonical" / "03_planner_and_cost",
    "canonical_provider": LAB_ARTIFACTS_ROOT / "canonical" / "04_cross_provider_regimes",
    "canonical_cadence": LAB_ARTIFACTS_ROOT / "canonical" / "05_cadence_variants",
    "canonical_observability": LAB_ARTIFACTS_ROOT / "canonical" / "06_observability",
    "archive_local": LAB_ARTIFACTS_ROOT / "archive" / "01_local_prototypes",
    "archive_core": LAB_ARTIFACTS_ROOT / "archive" / "02_intermediate_probes" / "core_closure",
    "archive_frontier": LAB_ARTIFACTS_ROOT / "archive" / "02_intermediate_probes" / "execution_frontier",
    "archive_provider": LAB_ARTIFACTS_ROOT / "archive" / "02_intermediate_probes" / "cross_provider_regimes",
    "archive_cadence": LAB_ARTIFACTS_ROOT / "archive" / "02_intermediate_probes" / "cadence_variants",
    "archive_observability": LAB_ARTIFACTS_ROOT / "archive" / "02_intermediate_probes" / "observability",
    "archive_superseded": LAB_ARTIFACTS_ROOT / "archive" / "03_superseded" / "planner_and_cost",
}
DEFAULT_CSV_FIELDS = [
    "lab_mode",
    "dataset",
    "query_spec",
    "start",
    "end",
    "queries",
    "chunk_count",
    "max_workers",
    "sweep_max_workers",
    "inline_payload_limit_bytes",
    "status",
    "all_queries_exact",
    "end_to_end_s",
    "worker_time_s",
    "merge_time_s",
    "reference_time_s",
    "reference_compare_s",
    "reference_trial_maxrss_kb",
    "peak_worker_rss_kb",
    "spilled_queries",
    "spill_counts",
]


def ensure_lab_artifact_dirs() -> None:
    LAB_CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    for base_dir in ARTIFACT_BUCKET_DIRS.values():
        (base_dir / "notes").mkdir(parents=True, exist_ok=True)
        (base_dir / "raw").mkdir(parents=True, exist_ok=True)
        (base_dir / "tables").mkdir(parents=True, exist_ok=True)


def lab_artifact_path(bucket: str, kind: str, name: str) -> Path:
    ensure_lab_artifact_dirs()
    return ARTIFACT_BUCKET_DIRS[bucket] / kind / name


def classify_remote_artifact_bucket(stem: str) -> str:
    canonical_core_markers = (
        "cp1_smoke_retry2",
        "cp2_3m_c3_6mib",
        "cp2_3m_c3_inline64mib",
        "gcp_cp1_30d_single",
        "gcp_cp2_90d_monthly_c3_6mib",
        "coldsize_gcp_90d_single",
    )
    if any(marker in stem for marker in canonical_core_markers):
        return "canonical_core"
    if "cloudtrail" in stem or "s3log" in stem:
        return "canonical_observability"
    if "aws_weekly_q3" in stem:
        return "archive_cadence"
    if stem.startswith(
        (
            "lab_remote_single_azure_",
            "lab_remote_fanout_azure_",
            "lab_remote_single_azure_rebuilt_",
            "lab_remote_fanout_azure_rebuilt_",
            "serverless_olap_remote_single_azure_",
            "serverless_olap_remote_fanout_azure_",
            "serverless_olap_remote_single_azure_rebuilt_",
            "serverless_olap_remote_fanout_azure_rebuilt_",
        )
    ):
        return "archive_provider"
    return "archive_frontier"


def make_run_stem(
    *,
    prefix: str,
    dataset: str,
    start: str,
    end: str,
    stamp: str,
    suffix: str | None = None,
) -> str:
    start_token = start.replace("-", "")
    end_token = end.replace("-", "")
    parts = [prefix, dataset, f"{start_token}_{end_token}", stamp]
    if suffix:
        parts.append(suffix)
    return "_".join(parts)


def _json_default(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, tuple):
        return list(value)
    return str(value)


def to_jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=_json_default))


def write_json_artifact(path: Path, payload: dict[str, Any]) -> None:
    ensure_lab_artifact_dirs()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2))


def append_csv_rows(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    fieldnames: list[str] | None = None,
) -> None:
    if not rows:
        return
    ensure_lab_artifact_dirs()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    columns = fieldnames or DEFAULT_CSV_FIELDS
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({column: to_jsonable(row.get(column, "")) for column in columns})


def write_markdown_note(path: Path, text: str) -> None:
    ensure_lab_artifact_dirs()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def render_scaling_note(artifact: dict[str, Any]) -> str:
    sweep = artifact["sweep"]
    lines = [
        "# Serverless Lab Scaling Sweep",
        "",
        f"- dataset: `{artifact['request']['dataset']}`",
        f"- window: `{artifact['request']['start']} .. {artifact['request']['end']}`",
        f"- chunks: `{artifact['chunk_count']}`",
        f"- inline payload limit: `{artifact['request']['inline_payload_limit_bytes']}` bytes",
        f"- compare_reference: `{artifact['compare_reference']}`",
        "",
        "| concurrency | end_to_end_s | worker_time_s | merge_time_s | speedup_vs_1 | exact | spilled_queries | peak_worker_rss_kb |",
        "|---|---:|---:|---:|---:|---|---|---:|",
    ]
    baseline = None
    for item in sweep:
        if item["max_workers"] == 1:
            baseline = item["summary"]["end_to_end_s"]
            break
    for item in sweep:
        summary = item["summary"]
        end_to_end = summary["end_to_end_s"]
        speedup = (baseline / end_to_end) if baseline and end_to_end > 0 else 1.0
        lines.append(
            "| {workers} | {end_to_end:.3f} | {worker_time:.3f} | {merge_time:.3f} | {speedup:.2f} | {exact} | {spilled} | {rss} |".format(
                workers=item["max_workers"],
                end_to_end=end_to_end,
                worker_time=summary["worker_time_s"],
                merge_time=summary["merge_time_s"],
                speedup=speedup,
                exact="yes" if summary.get("all_queries_exact") else "no",
                spilled=",".join(summary.get("spilled_queries", [])) or "-",
                rss=summary.get("peak_worker_rss_kb") or 0,
            )
        )
    if baseline is not None:
        lines.extend(
            [
                "",
                f"Baseline concurrency-1 wall time: `{baseline:.3f}s`.",
            ]
        )
    return "\n".join(lines) + "\n"
