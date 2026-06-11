"""Correctness verification against VIVACE golden output.

Comparison criteria:
  1. Row counts match.
  2. Sampled values match (stratified sample, e.g. 10 per Region).
  3. Optionally a full hash comparison for small results.

Golden output comes from the VIVACE Lambda path (`src/vivace_olap/lambda_exec/`).
The comparator is engine-neutral: Athena and BigQuery results are verified the
same way as long as they arrive with the same schema.

Usage (from a runner):

    from common.correctness import verify
    result = verify(
        candidate=bq_result_df,
        golden=vivace_golden_df,
        key_columns=['Region'],
        value_columns=['twa_SpotPrice'],
        tolerance=1e-6,  # float comparison
    )
    if not result.passed:
        print(result.report)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import polars as pl

from vivace_olap.core.config import resolve_dataset_spec, resolve_query_spec
from vivace_olap.serverless_lab.contracts import compare_query_frames


@dataclass
class VerifyResult:
    passed: bool
    report: str = ''

    # details
    row_count_match: bool = False
    sampled_value_match: bool = False
    golden_rows: int = 0
    candidate_rows: int = 0
    sampled_diffs: int = 0


def verify(
    *,
    candidate,      # polars.DataFrame or pandas.DataFrame
    golden,
    key_columns: list[str],
    value_columns: list[str],
    tolerance: float = 1e-6,
    sample_per_group: int = 10,
) -> VerifyResult:
    """Compare a candidate result with the VIVACE golden output.

    1. Row counts must match exactly.
    2. Sort by key order, sample per group, and compare values.
    3. Report the number of differences.

    Floats compare with `abs(a - b) <= tolerance * max(|a|, |b|, 1)`.
    """
    del sample_per_group
    cand = _as_polars(candidate)
    gold = _as_polars(golden)

    row_count_match = cand.height == gold.height
    if not key_columns:
        raise ValueError("key_columns must not be empty")

    missing_in_candidate = gold.select(key_columns).join(cand.select(key_columns), on=key_columns, how='anti')
    extra_in_candidate = cand.select(key_columns).join(gold.select(key_columns), on=key_columns, how='anti')
    key_sets_match = missing_in_candidate.height == 0 and extra_in_candidate.height == 0

    joined = cand.join(gold, on=key_columns, how='inner', suffix='_golden')
    diff_count = 0
    max_diffs: dict[str, Any] = {}
    for column in value_columns:
        rhs = f'{column}_golden'
        if column not in joined.columns or rhs not in joined.columns:
            diff_count += max(cand.height, gold.height)
            max_diffs[column] = 'missing column'
            continue

        dtype = joined.schema[column]
        if dtype.is_numeric():
            scale = pl.max_horizontal(pl.col(column).abs(), pl.col(rhs).abs(), pl.lit(1.0))
            diff_expr = (pl.col(column) - pl.col(rhs)).abs()
            mismatches = joined.filter(diff_expr > (pl.lit(tolerance) * scale))
            diff_count += mismatches.height
            max_diffs[column] = joined.select(diff_expr.max().alias('max_abs_diff')).item() if joined.height else 0.0
        else:
            equal_expr = (pl.col(column) == pl.col(rhs)) | (pl.col(column).is_null() & pl.col(rhs).is_null())
            mismatches = joined.filter(~equal_expr)
            diff_count += mismatches.height
            max_diffs[column] = mismatches.height

    passed = row_count_match and key_sets_match and diff_count == 0
    report = (
        f"rows candidate={cand.height} golden={gold.height}; "
        f"missing_keys={missing_in_candidate.height}; extra_keys={extra_in_candidate.height}; "
        f"value_diffs={diff_count}; max_diffs={max_diffs}"
    )
    return VerifyResult(
        passed=passed,
        report=report,
        row_count_match=row_count_match,
        sampled_value_match=diff_count == 0,
        golden_rows=gold.height,
        candidate_rows=cand.height,
        sampled_diffs=diff_count,
    )


def exact_hash_match(*, candidate, golden, key_columns: list[str]) -> bool:
    """Compare full sorted rows via Polars' stable row hashing."""
    cand = _as_polars(candidate)
    gold = _as_polars(golden)
    if cand.height != gold.height or set(cand.columns) != set(gold.columns):
        return False
    columns = key_columns + [column for column in cand.columns if column not in key_columns]
    return cand.select(columns).sort(key_columns).hash_rows().to_list() == gold.select(columns).sort(key_columns).hash_rows().to_list()


def verify_vivace_equivalence(
    *,
    candidate,
    golden,
    query: str,
    dataset: str = 'aws',
    query_spec: str | None = None,
) -> VerifyResult:
    """Verify a SQL result using the same query-family contract as VIVACE.

    This is the preferred checker for serverless SQL baselines because Q2 and
    Q4 have query-specific canonicalization rules that a generic key/value
    comparison cannot safely reconstruct.
    """
    cand = _normalize_datetime_for_contract(_as_polars(candidate))
    gold = _normalize_datetime_for_contract(_as_polars(golden))
    dataset_spec = resolve_dataset_spec(dataset)
    qspec = resolve_query_spec(dataset_spec, query_spec)
    comparison = compare_query_frames(
        {query: cand},
        {query: gold},
        dataset_spec=dataset_spec,
        query_spec=qspec,
        queries=(query,),
    )[query]
    passed = bool(comparison.get('equivalent'))
    report = json.dumps(comparison, sort_keys=True, default=str)
    return VerifyResult(
        passed=passed,
        report=report,
        row_count_match=cand.height == gold.height,
        sampled_value_match=passed,
        golden_rows=gold.height,
        candidate_rows=cand.height,
        sampled_diffs=0 if passed else 1,
    )


def _as_polars(frame) -> pl.DataFrame:
    if isinstance(frame, pl.DataFrame):
        return frame
    if hasattr(frame, 'to_pandas'):
        return pl.from_pandas(frame.to_pandas())
    return pl.from_pandas(frame)


def _normalize_datetime_for_contract(frame: pl.DataFrame) -> pl.DataFrame:
    """Normalize SQL engine timestamp types before VIVACE contract comparison.

    Athena CSV results are read as timezone-naive datetimes, while VIVACE
    Lambda transport preserves UTC-aware datetimes.  The benchmark timestamps
    are UTC values in both paths, so the comparison contract uses UTC wall time
    without timezone metadata.
    """
    exprs = []
    for column, dtype in frame.schema.items():
        if not isinstance(dtype, pl.Datetime):
            continue
        expr = pl.col(column)
        if dtype.time_zone is not None:
            expr = expr.dt.convert_time_zone('UTC').dt.replace_time_zone(None)
        exprs.append(expr.cast(pl.Datetime('us')).alias(column))
    if not exprs:
        return frame
    return frame.with_columns(exprs)
