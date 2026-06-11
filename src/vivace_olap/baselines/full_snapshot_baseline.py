"""DuckDB full-snapshot baseline over raw monthly parquet caches."""

from __future__ import annotations

import os
from datetime import datetime, timezone

import duckdb
import polars as pl

from vivace_olap.core.config import DatasetSpec, resolve_dataset_spec


def get_raw_parquet_files(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
) -> list[str]:
    """Return local raw monthly parquet files needed for the query range.

    For correctness, this baseline scans all locally available monthly raw
    parquet files up to the query end month. This preserves carry-in even
    for PKs that stayed unchanged across multiple months.
    """
    dataset_spec = resolve_dataset_spec(dataset or provider)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")

    raw_data_path = dataset_spec.raw_data_path
    raw_file_prefix = dataset_spec.raw_file_prefix

    end_dt = datetime.strptime(end, '%Y-%m-%d')
    end_month = end_dt.replace(day=1)
    candidates = sorted(
        filename
        for filename in os.listdir(raw_data_path)
        if filename.startswith(raw_file_prefix) and filename.endswith('.parquet')
    )

    files: list[str] = []
    for filename in candidates:
        month_str = filename.removeprefix(raw_file_prefix).removesuffix('.parquet')
        file_month = datetime.strptime(month_str, '%Y-%m').replace(day=1)
        if file_month <= end_month:
            files.append(os.path.join(raw_data_path, filename))

    return files


def build_full_snapshot_intervals(
    dataset: str | DatasetSpec | None = None,
    start: str | None = None,
    end: str | None = None,
    *,
    provider: str | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
    filter_sentinels: bool = True,
) -> pl.DataFrame:
    """Build intervals from dense full snapshots using DuckDB over raw parquet."""
    dataset_spec = resolve_dataset_spec(dataset or provider)
    if start is None or end is None:
        raise ValueError("Both start and end must be provided")
    if not dataset_spec.raw_rows_are_full_snapshots:
        note = dataset_spec.full_snapshot_baseline_note or (
            f"Dataset '{dataset_spec.id}' raw rows are not dense full snapshots."
        )
        raise ValueError(note)
    pk_columns = list(dataset_spec.pk_columns)

    files = get_raw_parquet_files(dataset_spec, start, end)
    if not files:
        raise FileNotFoundError(
            f"No raw parquet cache found for dataset={dataset_spec.id}, range=[{start}, {end}]"
        )

    start_dt = datetime.strptime(start, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(end, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    start_ts = start_dt.strftime('%Y-%m-%d %H:%M:%S')
    end_ts = end_dt.strftime('%Y-%m-%d %H:%M:%S')

    con = duckdb.connect()
    try:
        file_list_sql = ", ".join(f"'{path}'" for path in files)
        base_sql = f"read_parquet([{file_list_sql}], union_by_name=true)"

        schema_rows = con.execute(
            f"DESCRIBE SELECT * FROM {base_sql}"
        ).fetchall()
        all_columns = [row[0] for row in schema_rows]
        value_columns = [
            column
            for column in all_columns
            if column not in pk_columns and column != dataset_spec.time_column
        ]

        where_clauses = [f"CAST({dataset_spec.time_column} AS TIMESTAMP) < TIMESTAMP '{end_ts}'"]
        if instance_types:
            values = ", ".join(f"'{value}'" for value in instance_types)
            where_clauses.append(f"{dataset_spec.instance_type_column} IN ({values})")
        if regions:
            values = ", ".join(f"'{value}'" for value in regions)
            where_clauses.append(f"{dataset_spec.region_column} IN ({values})")
        where_sql = " AND ".join(where_clauses)

        pk_select_sql = ", ".join(
            f"COALESCE(CAST({column} AS VARCHAR), '{dataset_spec.pk_null_fill_value}') AS {column}"
            for column in pk_columns
        )
        pk_sql = ", ".join(pk_columns)
        value_sql = ", ".join(value_columns)
        query = f"""
            WITH raw AS (
                SELECT
                    CAST({dataset_spec.time_column} AS TIMESTAMP) AS {dataset_spec.time_column},
                    {pk_select_sql},
                    {value_sql}
                FROM {base_sql}
                WHERE {where_sql}
            ),
            timeline AS (
                SELECT
                    {pk_sql},
                    {value_sql},
                    {dataset_spec.time_column},
                    LEAD({dataset_spec.time_column}) OVER (
                        PARTITION BY {pk_sql}
                        ORDER BY {dataset_spec.time_column}
                    ) AS NextTime
                FROM raw
            )
            SELECT
                {pk_sql},
                GREATEST({dataset_spec.time_column}, TIMESTAMP '{start_ts}') AS From,
                LEAST(COALESCE(NextTime, TIMESTAMP '{end_ts}'), TIMESTAMP '{end_ts}') AS To,
                {value_sql}
            FROM timeline
            WHERE COALESCE(NextTime, TIMESTAMP '{end_ts}') > TIMESTAMP '{start_ts}'
              AND {dataset_spec.time_column} < TIMESTAMP '{end_ts}'
        """

        intervals = con.execute(query).pl()
    finally:
        con.close()

    intervals = intervals.with_columns(
        pl.col('From').dt.replace_time_zone('UTC'),
        pl.col('To').dt.replace_time_zone('UTC'),
    ).filter(pl.col('From') < pl.col('To'))

    if filter_sentinels:
        for column in dataset_spec.sentinel_columns:
            if column not in intervals.columns:
                continue
            dtype = intervals.schema[column]
            if dtype in (pl.Float64, pl.Float32):
                intervals = intervals.filter(pl.col(column) != -1.0)
            elif dtype in (pl.Int64, pl.Int32):
                intervals = intervals.filter(pl.col(column) != -1)

    return intervals.sort(pk_columns + ['From'])
