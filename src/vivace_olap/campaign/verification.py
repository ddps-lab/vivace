"""Campaign verification helpers for remote output artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vivace_olap.core.comparison import (
    coalesce_interval_results,
    dataframes_equal_exact,
    interval_count_delta,
    interval_coverage_jaccard,
    symmetric_difference_duration_seconds,
)
from vivace_olap.core.config import resolve_dataset_spec, resolve_query_spec
from vivace_olap.serverless_lab.contracts import compare_query_frames
from vivace_olap.lambda_exec.io import read_final_dataframe


@dataclass(frozen=True)
class RemoteOutputPairVerification:
    dataset: str
    query_name: str
    comparator: str
    equivalent: bool
    left_rows: int
    right_rows: int
    left_canonical_rows: int
    right_canonical_rows: int
    row_delta: int
    coverage_jaccard: float
    symmetric_difference_duration_s: float
    key_columns: tuple[str, ...]
    left_artifact: str
    right_artifact: str
    checked_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "query_name": self.query_name,
            "comparator": self.comparator,
            "equivalent": self.equivalent,
            "left_rows": self.left_rows,
            "right_rows": self.right_rows,
            "left_canonical_rows": self.left_canonical_rows,
            "right_canonical_rows": self.right_canonical_rows,
            "row_delta": self.row_delta,
            "coverage_jaccard": self.coverage_jaccard,
            "symmetric_difference_duration_s": self.symmetric_difference_duration_s,
            "key_columns": list(self.key_columns),
            "left_artifact": self.left_artifact,
            "right_artifact": self.right_artifact,
            "checked_at": self.checked_at,
        }


@dataclass(frozen=True)
class SqlAgainstRemoteVerification:
    dataset: str
    query_name: str
    comparator: str
    equivalent: bool
    sql_rows: int
    remote_rows: int
    comparison: dict[str, Any]
    sql_artifact: str
    remote_artifact: str
    checked_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "query_name": self.query_name,
            "comparator": self.comparator,
            "equivalent": self.equivalent,
            "sql_rows": self.sql_rows,
            "remote_rows": self.remote_rows,
            "comparison": self.comparison,
            "sql_artifact": self.sql_artifact,
            "remote_artifact": self.remote_artifact,
            "checked_at": self.checked_at,
        }


def _utc_now_z() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def _extract_final_ref(raw_artifact: Path | str, query_name: str) -> dict[str, Any]:
    payload = _read_json(raw_artifact)
    try:
        return payload["results"][0]["final_results"][query_name]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"{raw_artifact} does not contain final_results.{query_name}") from exc


def verify_interval_window_output_pair(
    *,
    dataset: str,
    query_name: str,
    left_artifact: Path | str,
    right_artifact: Path | str,
    tolerance_s: float = 0.0,
) -> RemoteOutputPairVerification:
    """Compare two remote interval-window outputs by canonical coverage.

    Async DAG final manifests can preserve different worker/shard boundaries for
    the same temporal coverage. Row counts are recorded as diagnostics, while
    exactness is decided by the normalized interval coverage over dataset PKs.
    """
    left_ref = _extract_final_ref(left_artifact, query_name)
    right_ref = _extract_final_ref(right_artifact, query_name)
    left = read_final_dataframe(left_ref)
    right = read_final_dataframe(right_ref)
    key_columns = tuple(resolve_dataset_spec(dataset).pk_columns)
    compare_columns = [*key_columns, "From", "To"]
    left_canonical = coalesce_interval_results(left.select(compare_columns), list(key_columns))
    right_canonical = coalesce_interval_results(right.select(compare_columns), list(key_columns))
    canonical_equal = dataframes_equal_exact(left_canonical, right_canonical, compare_columns)
    if canonical_equal:
        coverage_jaccard = 1.0
        symdiff_s = 0.0
    else:
        coverage_jaccard = interval_coverage_jaccard(left, right, key_columns=list(key_columns))
        symdiff_s = symmetric_difference_duration_seconds(left, right, key_columns=list(key_columns))
    equivalent = coverage_jaccard == 1.0 and symdiff_s <= tolerance_s
    return RemoteOutputPairVerification(
        dataset=dataset,
        query_name=query_name,
        comparator="interval_coverage",
        equivalent=equivalent,
        left_rows=left.height,
        right_rows=right.height,
        left_canonical_rows=left_canonical.height,
        right_canonical_rows=right_canonical.height,
        row_delta=interval_count_delta(left, right),
        coverage_jaccard=coverage_jaccard,
        symmetric_difference_duration_s=symdiff_s,
        key_columns=key_columns,
        left_artifact=str(left_artifact),
        right_artifact=str(right_artifact),
        checked_at=_utc_now_z(),
    )


def verify_sql_against_remote_output(
    *,
    dataset: str,
    query_name: str,
    sql_artifact: Path | str,
    remote_artifact: Path | str,
) -> SqlAgainstRemoteVerification:
    """Compare an Athena/BQ parquet result against a VIVACE remote final output."""
    import polars as pl

    sql = pl.read_parquet(sql_artifact)
    remote_ref = _extract_final_ref(remote_artifact, query_name)
    remote = read_final_dataframe(remote_ref)
    dataset_spec = resolve_dataset_spec(dataset)
    sql = _normalize_for_query_contract(sql, key_columns=dataset_spec.pk_columns)
    remote = _normalize_for_query_contract(remote, key_columns=dataset_spec.pk_columns)
    comparison = compare_query_frames(
        {query_name: sql},
        {query_name: remote},
        dataset_spec=dataset_spec,
        query_spec=resolve_query_spec(dataset_spec),
        queries=(query_name,),
    )[query_name]
    return SqlAgainstRemoteVerification(
        dataset=dataset,
        query_name=query_name,
        comparator="query_contract",
        equivalent=bool(comparison.get("equivalent")),
        sql_rows=sql.height,
        remote_rows=remote.height,
        comparison=comparison,
        sql_artifact=str(sql_artifact),
        remote_artifact=str(remote_artifact),
        checked_at=_utc_now_z(),
    )


def _normalize_for_query_contract(frame: Any, *, key_columns: tuple[str, ...]) -> Any:
    import polars as pl

    exprs = []
    for column in key_columns:
        if column in frame.columns:
            exprs.append(pl.col(column).cast(pl.Utf8).alias(column))
    for column, dtype in frame.schema.items():
        if not isinstance(dtype, pl.Datetime):
            continue
        expr = pl.col(column)
        if dtype.time_zone is not None:
            expr = expr.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
        exprs.append(expr.cast(pl.Datetime("us")).alias(column))
    if not exprs:
        return frame
    return frame.with_columns(exprs)


def write_verification_result(
    path: Path | str,
    result: RemoteOutputPairVerification | SqlAgainstRemoteVerification,
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n")
