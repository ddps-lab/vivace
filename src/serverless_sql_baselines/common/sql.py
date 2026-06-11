"""SQL generation synced with the VIVACE OLAP runtime contracts.

The managed SQL baselines intentionally share the same logical contract as
``vivace_olap.lambda_exec``:

* query parameters come from ``DatasetSpec`` / ``QuerySpec``;
* carry-in is the ARG_MAX state at ``start`` and is re-timestamped to ``start``;
* interior AP files are represented as period-boundary events;
* sentinel and Ceased filtering matches ``build_intervals()`` defaults;
* interval-family outputs are coalesced like the serverless merge contract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Literal

from vivace_olap.core.config import DatasetSpec, QuerySpec, resolve_dataset_spec, resolve_query_spec
from vivace_olap.lambda_exec.protocol import ALIGNED_QUERY_NAMES, QUERY_NAMES
from vivace_olap.paths import REPO_ROOT


Dialect = Literal["athena", "bigquery", "clickhouse"]
SUPPORTED_SQL_QUERIES = QUERY_NAMES + ("aq_compare", "aq_count", "aq_winner", "aq_topk")
SQL_COLD_TIER_FORMS = (
    "cdc",
    "interval",
    "interval_duration",
    "interval_open",
    "scd2",
    "scd2_source",
    "scd2_bounded_source",
    "scd2_duration",
)
SQL_COLD_TIER_FORM_ALIASES = {
    "icp": "interval",
    "dicp": "interval_duration",
    "scd": "scd2",
    "dscd": "scd2_duration",
    "dscd2": "scd2_duration",
}


def normalize_cold_tier_form(form: str) -> str:
    normalized = SQL_COLD_TIER_FORM_ALIASES.get(str(form).lower(), str(form).lower())
    if normalized not in SQL_COLD_TIER_FORMS:
        available = ", ".join(SQL_COLD_TIER_FORMS + tuple(sorted(SQL_COLD_TIER_FORM_ALIASES)))
        raise ValueError(f"Unsupported cold_tier_form: {form}. Available: {available}")
    return normalized


@dataclass(frozen=True)
class WindowPeriods:
    start_period: str
    cp_periods: tuple[str, ...]
    interior_ap_periods: tuple[str, ...]


def normalize_table_prefix(dataset_id: str) -> str:
    """Return a conservative SQL table prefix for a VIVACE dataset id."""
    return re.sub(r"[^A-Za-z0-9_]", "_", dataset_id.lower())


def infer_window_periods(start: str, end: str) -> WindowPeriods:
    """Infer monthly cold-file periods touched by VIVACE for ``[start, end]``.

    This mirrors the current monthly cold layout used by the AWS/Azure/GCP
    benchmark corpora. The CP period list intentionally includes the
    end period, matching ``get_required_files()`` and boundary-event handling.
    """
    start_dt = parse_timestamp(start)
    end_dt = parse_timestamp(end)
    if not start_dt < end_dt:
        raise ValueError("start must be before end")

    start_period_dt = _month_floor(start_dt)
    end_period_dt = _month_floor(end_dt)

    cp_periods: list[str] = []
    current = start_period_dt
    while current <= end_period_dt:
        cp_periods.append(_period_token(current))
        current = _next_month(current)

    interior_aps: list[str] = []
    current = _next_month(start_period_dt)
    while current < end_dt:
        interior_aps.append(_period_token(current))
        current = _next_month(current)

    return WindowPeriods(
        start_period=_period_token(start_period_dt),
        cp_periods=tuple(cp_periods),
        interior_ap_periods=tuple(interior_aps),
    )


def parse_timestamp(value: str) -> datetime:
    raw = value.strip()
    if not raw:
        raise ValueError("timestamp value must not be empty")
    if "T" not in raw and " " not in raw:
        return datetime.strptime(raw, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def render_query_sql(
    *,
    dialect: Dialect,
    query: str,
    dataset: str | DatasetSpec = "aws",
    query_spec: str | QuerySpec | None = None,
    start: str,
    end: str,
    athena_database: str = "vivace_baseline",
    athena_s3_prefix: str | None = None,
    bigquery_project: str | None = None,
    bigquery_dataset: str | None = None,
    clickhouse_database: str = "spotlake",
    table_prefix: str | None = None,
    ap_boundary_period: str | None = None,
    cp_periods: list[str] | tuple[str, ...] | None = None,
    interior_ap_periods: list[str] | tuple[str, ...] | None = None,
    cohort_options: dict | None = None,
    query_options: dict | None = None,
    cold_tier_form: str = "cdc",
    interval_table: str | None = None,
    interval_duration_table: str | None = None,
    open_interval_table: str | None = None,
    scd2_table: str | None = None,
    scd2_duration_table: str | None = None,
    bigquery_native: bool = False,
) -> str:
    """Render an engine-specific SQL query for a VIVACE Q-family workload.

    ``bigquery_native=True`` targets a loaded native BigQuery table (managed
    storage) instead of an external/BigLake table: interval month selection uses
    a ``source_month`` column rather than the ``_FILE_NAME`` pseudo-column, which
    native tables do not expose.
    """
    query_name = query.lower()
    if query_name not in SUPPORTED_SQL_QUERIES:
        available = ", ".join(SUPPORTED_SQL_QUERIES)
        raise ValueError(f"Unsupported SQL baseline query '{query}'. Available: {available}")
    if dialect not in ("athena", "bigquery", "clickhouse"):
        raise ValueError(f"Unsupported SQL dialect: {dialect}")

    dataset_spec = resolve_dataset_spec(dataset)
    qspec = resolve_query_spec(dataset_spec, query_spec)
    periods = infer_window_periods(start, end)
    ap_period = ap_boundary_period or periods.start_period
    cp_period_list = tuple(cp_periods or periods.cp_periods)
    interior_ap_list = tuple(interior_ap_periods if interior_ap_periods is not None else periods.interior_ap_periods)
    prefix = table_prefix or normalize_table_prefix(dataset_spec.id)

    normalized_form = normalize_cold_tier_form(cold_tier_form)
    default_athena_s3_prefix = dataset_spec.s3_dedup_data_path or f"s3://vivace-spotlake-data/{dataset_spec.id}"

    context = _RenderContext(
        dialect=dialect,
        dataset_spec=dataset_spec,
        query_spec=qspec,
        query_name=query_name,
        start=start,
        end=end,
        athena_database=athena_database,
        athena_s3_prefix=_normalize_s3_prefix(athena_s3_prefix or default_athena_s3_prefix),
        bigquery_project=bigquery_project,
        bigquery_dataset=bigquery_dataset,
        clickhouse_database=clickhouse_database,
        table_prefix=prefix,
        ap_boundary_period=ap_period,
        cp_periods=cp_period_list,
        interior_ap_periods=interior_ap_list,
        cohort_options=cohort_options,
        query_options=query_options,
        cold_tier_form=normalized_form,
        interval_table=interval_table or f"{prefix}_intv_closure_eval",
        interval_duration_table=interval_duration_table or f"{prefix}_intv_duration_us",
        open_interval_table=open_interval_table or f"{prefix}_intv_open_fair",
        scd2_table=scd2_table or _default_scd2_table(prefix, normalized_form),
        scd2_duration_table=scd2_duration_table or f"{prefix}_scd2_duration_eval",
        bigquery_native=bigquery_native,
    )
    return context.render()


@dataclass(frozen=True)
class _RenderContext:
    dialect: Dialect
    dataset_spec: DatasetSpec
    query_spec: QuerySpec
    query_name: str
    start: str
    end: str
    athena_database: str
    athena_s3_prefix: str
    bigquery_project: str | None
    bigquery_dataset: str | None
    clickhouse_database: str
    table_prefix: str
    ap_boundary_period: str
    cp_periods: tuple[str, ...]
    interior_ap_periods: tuple[str, ...]
    cohort_options: dict | None = None
    query_options: dict | None = None
    cold_tier_form: str = "cdc"
    interval_table: str = ""
    interval_duration_table: str = ""
    open_interval_table: str = ""
    scd2_table: str = ""
    scd2_duration_table: str = ""
    bigquery_native: bool = False

    def render(self) -> str:
        ctes = self._base_ctes()
        query_sql = self._query_sql()
        return "\n".join(
            [
                f"-- VIVACE serverless SQL baseline: {self.dialect} {self.dataset_spec.id} {self.query_name}",
                f"-- Window: [{_sql_ts_text(self.start)}, {_sql_ts_text(self.end)}]",
                f"-- QuerySpec: {self.query_spec.id}",
                "WITH",
                ctes,
                query_sql,
            ]
        )

    def _base_ctes(self) -> str:
        if self.cold_tier_form == "interval":
            return self._interval_base_ctes()
        if self.cold_tier_form == "interval_duration":
            return self._interval_duration_base_ctes()
        if self.cold_tier_form == "interval_open":
            return self._interval_open_base_ctes()
        if self.cold_tier_form in {"scd2", "scd2_source", "scd2_bounded_source"}:
            return self._scd2_base_ctes()
        if self.cold_tier_form == "scd2_duration":
            return self._scd2_duration_base_ctes()
        event_inputs = ["carry_in", "in_range_cp"]
        ctes: list[str] = [
            f"ap_carryin_candidates AS (\n{self._ap_select(self.ap_boundary_period, self.start, source_priority=0)}\n)",
            f"cp_carryin_candidates AS (\n{self._cp_select([self.ap_boundary_period], source_priority=1, extra_predicates=[self._time_le(self.start)])}\n)",
            "carry_candidates AS (\n  SELECT * FROM ap_carryin_candidates\n  UNION ALL\n  SELECT * FROM cp_carryin_candidates\n)",
            "carry_ranked AS (\n"
            "  SELECT *,\n"
            "    ROW_NUMBER() OVER (\n"
            f"      PARTITION BY {', '.join(self._pk_cols())}\n"
            f"      ORDER BY {self._col('Time')} DESC, _source_priority DESC\n"
            "    ) AS _rn\n"
            "  FROM carry_candidates\n"
            ")",
            "carry_in AS (\n"
            f"  SELECT {', '.join(self._pk_cols())}, {self._ts(self.start)} AS {self._col('Time')}, "
            f"{', '.join(self._payload_cols())}, {self._col('Ceased')}, _source_priority\n"
            "  FROM carry_ranked\n"
            "  WHERE _rn = 1\n"
            ")",
            f"in_range_cp AS (\n{self._cp_select(self.cp_periods, source_priority=1, extra_predicates=[self._time_gt(self.start), self._time_le(self.end)])}\n)",
        ]

        if self.interior_ap_periods:
            event_inputs.append("in_range_ap")
            ap_selects = [
                self._ap_select(period, _period_start(period), source_priority=0)
                for period in self.interior_ap_periods
            ]
            ctes.append("in_range_ap AS (\n" + "\n  UNION ALL\n".join(ap_selects) + "\n)")

        ctes.extend(
            [
                "events AS (\n  "
                + "\n  UNION ALL\n  ".join(f"SELECT * FROM {name}" for name in event_inputs)
                + "\n)",
                "lifted AS (\n"
                f"  SELECT {', '.join(self._pk_cols())},\n"
                f"    {self._col('Time')} AS {self._col('From')},\n"
                "    COALESCE(\n"
                f"      {self._lead(self._col('Time'), partition=', '.join(self._pk_cols()), order=self._time_order_expr())},\n"
                f"      {self._ts(self.end)}\n"
                f"    ) AS {self._col('To')},\n"
                f"    {', '.join(self._payload_cols())}, {self._col('Ceased')}\n"
                "  FROM events\n"
                ")",
                "alive AS (\n"
                f"  SELECT {', '.join(self._pk_cols())}, {self._col('From')}, {self._col('To')}, "
                f"{', '.join(self._payload_cols())}\n"
                "  FROM lifted\n"
                f"  WHERE {self._col('From')} < {self._col('To')}\n"
                f"    AND COALESCE({self._col('Ceased')}, FALSE) = FALSE\n"
                f"{self._sentinel_filter_sql()}\n"
                ")",
            ]
        )

        return ",\n".join(_indent_cte(cte) for cte in ctes) + ","

    def _interval_table_ref(self) -> str:
        return self._qualified_table_ref(self.interval_table)

    def _interval_duration_table_ref(self) -> str:
        return self._qualified_table_ref(self.interval_duration_table)

    def _open_interval_table_ref(self) -> str:
        return self._qualified_table_ref(self.open_interval_table)

    def _scd2_table_ref(self) -> str:
        return self._qualified_table_ref(self.scd2_table)

    def _scd2_duration_table_ref(self) -> str:
        return self._qualified_table_ref(self.scd2_duration_table)

    def _qualified_table_ref(self, table: str) -> str:
        if self.dialect == "athena":
            return f"{self.athena_database}.{table}"
        if self.dialect == "clickhouse":
            return f"{self.clickhouse_database}.{table}"
        if not self.bigquery_project or not self.bigquery_dataset:
            raise ValueError("bigquery_project and bigquery_dataset are required for BigQuery SQL rendering")
        return f"`{self.bigquery_project}.{self.bigquery_dataset}.{table}`"

    def _interval_base_ctes(self) -> str:
        """alive CTE directly from materialized atom-closed INTERVAL table — no LEAD over PK."""
        from_col = self._col("From")
        to_col = self._col("To")
        ts_start = self._ts(self.start)
        ts_end = self._ts(self.end)
        ctes = [
            "alive AS (\n"
            f"  SELECT {', '.join(self._pk_cols())},\n"
            f"    GREATEST({from_col}, {ts_start}) AS {from_col},\n"
            f"    LEAST({to_col}, {ts_end}) AS {to_col},\n"
            f"    {', '.join(self._payload_cols())}\n"
            f"  FROM {self._interval_table_ref()}\n"
            f"  WHERE {self._interval_period_filter(self.cp_periods)}\n"
            f"    AND {from_col} < {ts_end}\n"
            f"    AND {to_col} > {ts_start}\n"
            f"{self._ceased_filter_sql()}\n"
            f"{self._sentinel_filter_sql()}\n"
            ")"
        ]
        return ",\n".join(_indent_cte(cte) for cte in ctes) + ","

    def _interval_duration_base_ctes(self) -> str:
        """alive CTE from duration-encoded ICP: restore ``To`` from ``From`` + duration_us."""
        from_col = self._col("From")
        to_col = self._col("To")
        duration_col = self._col("duration_us")
        ts_start = self._ts(self.start)
        ts_end = self._ts(self.end)
        restored_to = self._duration_to_expr(from_col, duration_col)
        ctes = [
            "duration_intervals AS (\n"
            f"  SELECT {', '.join(self._pk_cols())},\n"
            f"    {from_col},\n"
            f"    {restored_to} AS {to_col},\n"
            f"    {duration_col},\n"
            f"    {', '.join(self._payload_cols())}, {self._ceased_select_expr()}\n"
            f"  FROM {self._interval_duration_table_ref()}\n"
            f"  WHERE {self._duration_period_filter(self.cp_periods)}\n"
            f"    AND {from_col} < {ts_end}\n"
            f"    AND {restored_to} > {ts_start}\n"
            ")",
            "alive AS (\n"
            f"  SELECT {', '.join(self._pk_cols())},\n"
            f"    GREATEST({from_col}, {ts_start}) AS {from_col},\n"
            f"    LEAST({to_col}, {ts_end}) AS {to_col},\n"
            f"    {', '.join(self._payload_cols())}\n"
            "  FROM duration_intervals\n"
            f"  WHERE {from_col} < {to_col}\n"
            f"{self._ceased_filter_sql()}\n"
            f"{self._sentinel_filter_sql()}\n"
            ")",
        ]
        return ",\n".join(_indent_cte(cte) for cte in ctes) + ","

    def _interval_open_base_ctes(self) -> str:
        """alive from open INTERVAL + AP carry-in, stitched via LEAD over PK."""
        from_col = self._col("From")
        to_col = self._col("To")
        ts_start = self._ts(self.start)
        ts_end = self._ts(self.end)
        pk_cols_list = ", ".join(self._pk_cols())
        payload_cols_list = ", ".join(self._payload_cols())
        null_ts = "CAST(NULL AS timestamp)" if self.dialect == "athena" else "CAST(NULL AS TIMESTAMP)"
        ctes = [
            "ap_carry AS (\n"
            f"  SELECT {pk_cols_list},\n"
            f"    {ts_start} AS {from_col},\n"
            f"    {payload_cols_list},\n"
            f"    {self._null_bool()} AS {self._col('Ceased')},\n"
            f"    0 AS _src\n"
            f"  FROM {self.athena_database}.{self.table_prefix}_ap\n"
            f"  WHERE {self._period_filter('ap', [self.ap_boundary_period])}\n"
            ")",
            "in_range_open AS (\n"
            f"  SELECT {pk_cols_list}, {from_col}, {payload_cols_list}, {self._ceased_select_expr()}, {to_col}, 1 AS _src\n"
            f"  FROM {self._open_interval_table_ref()}\n"
            f"  WHERE {self._open_interval_period_filter(self.cp_periods)}\n"
            f"    AND {from_col} >= {ts_start}\n"
            f"    AND {from_col} < {ts_end}\n"
            ")",
            "unioned AS (\n"
            f"  SELECT {pk_cols_list}, {from_col}, {payload_cols_list}, {self._col('Ceased')}, {null_ts} AS {to_col}, _src\n"
            "  FROM ap_carry\n"
            "  UNION ALL\n"
            f"  SELECT {pk_cols_list}, {from_col}, {payload_cols_list}, {self._col('Ceased')}, {to_col}, _src\n"
            "  FROM in_range_open\n"
            ")",
            "stitched AS (\n"
            f"  SELECT {pk_cols_list}, {from_col},\n"
            "    COALESCE(\n"
            f"      {to_col},\n"
            f"      {self._lead(from_col, partition=pk_cols_list, order=f'{from_col}, _src')},\n"
            f"      {ts_end}\n"
            f"    ) AS {to_col},\n"
            f"    {payload_cols_list}, {self._col('Ceased')}\n"
            "  FROM unioned\n"
            ")",
            "alive AS (\n"
            f"  SELECT {pk_cols_list},\n"
            f"    GREATEST({from_col}, {ts_start}) AS {from_col},\n"
            f"    LEAST({to_col}, {ts_end}) AS {to_col},\n"
            f"    {payload_cols_list}\n"
            "  FROM stitched\n"
            f"  WHERE {from_col} < {ts_end}\n"
            f"    AND {to_col} > {ts_start}\n"
            f"{self._ceased_filter_sql()}\n"
            f"{self._sentinel_filter_sql()}\n"
            ")",
        ]
        return ",\n".join(_indent_cte(cte) for cte in ctes) + ","

    def _scd2_base_ctes(self) -> str:
        """alive CTE from natural SCD Type 2 intervals."""
        from_col = self._col("From")
        to_col = self._col("To")
        ts_start = self._ts(self.start)
        ts_end = self._ts(self.end)
        ctes = [
            "alive AS (\n"
            f"  SELECT {', '.join(self._pk_cols())},\n"
            f"    GREATEST({from_col}, {ts_start}) AS {from_col},\n"
            f"    LEAST({to_col}, {ts_end}) AS {to_col},\n"
            f"    {', '.join(self._payload_cols())}\n"
            f"  FROM {self._scd2_table_ref()}\n"
            f"  WHERE {self._scd2_source_month_filter()}\n"
            f"    AND {from_col} < {ts_end}\n"
            f"    AND {to_col} > {ts_start}\n"
            f"{self._ceased_filter_sql()}\n"
            f"{self._sentinel_filter_sql()}\n"
            ")"
        ]
        return ",\n".join(_indent_cte(cte) for cte in ctes) + ","

    def _scd2_duration_base_ctes(self) -> str:
        """alive CTE from duration-encoded SCD Type 2 intervals."""
        from_col = self._col("From")
        to_col = self._col("To")
        duration_col = self._col("duration_us")
        ts_start = self._ts(self.start)
        ts_end = self._ts(self.end)
        restored_to = self._duration_to_expr(from_col, duration_col)
        ctes = [
            "duration_scd2 AS (\n"
            f"  SELECT {', '.join(self._pk_cols())},\n"
            f"    {from_col},\n"
            f"    {restored_to} AS {to_col},\n"
            f"    {duration_col},\n"
            f"    {', '.join(self._payload_cols())}, {self._ceased_select_expr()}\n"
            f"  FROM {self._scd2_duration_table_ref()}\n"
            f"  WHERE {self._scd2_source_month_filter()}\n"
            f"    AND {from_col} < {ts_end}\n"
            f"    AND {restored_to} > {ts_start}\n"
            ")",
            "alive AS (\n"
            f"  SELECT {', '.join(self._pk_cols())},\n"
            f"    GREATEST({from_col}, {ts_start}) AS {from_col},\n"
            f"    LEAST({to_col}, {ts_end}) AS {to_col},\n"
            f"    {', '.join(self._payload_cols())}\n"
            "  FROM duration_scd2\n"
            f"  WHERE {from_col} < {to_col}\n"
            f"{self._ceased_filter_sql()}\n"
            f"{self._sentinel_filter_sql()}\n"
            ")",
        ]
        return ",\n".join(_indent_cte(cte) for cte in ctes) + ","

    def _query_sql(self) -> str:
        if self.query_name == "q2":
            return self._q2_sql()
        if self.query_name == "q4":
            return self._q4_sql()
        if self.query_name == "aq_count":
            return self._aq_count_sql()
        if self.query_name == "aq_compare":
            return self._aq_compare_sql()
        if self.query_name == "aq_winner":
            return self._aq_winner_sql()
        if self.query_name == "aq_topk":
            return self._aq_topk_sql()
        return self._interval_family_sql(self._interval_predicate())

    def _q2_sql(self) -> str:
        opts = self._options_for_current_query()
        group_columns = opts.get("group_columns")
        group_names = [str(column) for column in group_columns] if isinstance(group_columns, list) and group_columns else [
            str(opts.get("group_column", self.query_spec.group_column))
        ]
        group_cols = [self._col(column) for column in group_names]
        group_cols_sql = ", ".join(group_cols)
        value_name = str(opts.get("value_column", self.query_spec.aggregation_value_column))
        value_col = self._col(value_name)
        duration = self._duration_expr(self._col("From"), self._col("To"))
        where_sql = ""
        where_opts = opts.get("where") if isinstance(opts.get("where"), dict) else None
        if where_opts:
            where_sql = (
                "\n"
                f"    AND {self._predicate(str(where_opts['column']), float(where_opts['threshold']), str(where_opts.get('op', 'lt')))}"
            )
        return (
            "weighted AS (\n"
            f"  SELECT {group_cols_sql}, {value_col}, {duration} AS duration_s\n"
            "  FROM alive\n"
            f"  WHERE {value_col} IS NOT NULL\n"
            f"    AND {duration} > 0"
            f"{where_sql}\n"
            ")\n"
            "SELECT\n"
            f"  {group_cols_sql},\n"
            f"  SUM({value_col} * duration_s) * 1.0 / SUM(duration_s) AS twa_{value_name},\n"
            "  SUM(duration_s) AS total_duration_s,\n"
            f"  MIN({value_col}) AS min_{value_name},\n"
            f"  MAX({value_col}) AS max_{value_name},\n"
            "  COUNT(*) AS interval_count\n"
            "FROM weighted\n"
            f"GROUP BY {group_cols_sql}\n"
            f"ORDER BY {group_cols_sql};"
        )

    def _q4_sql(self) -> str:
        opts = self._options_for_current_query()
        group_name = str(opts.get("group_column", self.query_spec.group_column))
        group_col = self._col(group_name)
        group_literal_value = opts.get("group_literal_value")
        group_expr = self._sql_literal(group_literal_value) if group_literal_value is not None else group_col
        predicate = self._predicate(
            str(opts.get("value_column", self.query_spec.aggregation_value_column)),
            float(opts.get("value_threshold", self.query_spec.aggregation_value_threshold)),
            str(opts.get("value_op", self.query_spec.aggregation_value_op)),
        )
        from_col = self._col("From")
        to_col = self._col("To")
        count_threshold = int(opts.get("count_threshold", self.query_spec.count_threshold))
        count_alias = self._col("count")
        return (
            "filtered AS (\n"
            f"  SELECT {group_expr} AS {group_col}, {from_col}, {to_col}\n"
            "  FROM alive\n"
            f"  WHERE {predicate}\n"
            "),\n"
            "events_q4 AS (\n"
            f"  SELECT {group_col}, {from_col} AS t, 1 AS delta FROM filtered\n"
            "  UNION ALL\n"
            f"  SELECT {group_col}, {to_col} AS t, -1 AS delta FROM filtered\n"
            "),\n"
            "summed AS (\n"
            f"  SELECT {group_col}, t, SUM(delta) AS delta\n"
            "  FROM events_q4\n"
            f"  GROUP BY {group_col}, t\n"
            "),\n"
            "swept AS (\n"
            f"  SELECT {group_col}, t,\n"
            f"    SUM(delta) OVER (PARTITION BY {group_col} ORDER BY t) AS cnt\n"
            "  FROM summed\n"
            "),\n"
            "segments AS (\n"
            f"  SELECT {group_col},\n"
            f"    t AS {from_col},\n"
            f"    {self._lead('t', partition=group_col, order='t')} AS {to_col},\n"
            "    cnt\n"
            "  FROM swept\n"
            "),\n"
            "thresholded AS (\n"
            f"  SELECT {group_col}, {from_col}, {to_col}, cnt\n"
            "  FROM segments\n"
            f"  WHERE {to_col} IS NOT NULL\n"
            f"    AND {from_col} < {to_col}\n"
            f"    AND cnt > {count_threshold}\n"
            "),\n"
            "gap_flagged AS (\n"
            f"  SELECT {group_col}, {from_col}, {to_col}, cnt,\n"
            "    CASE\n"
            f"      WHEN {self._lag(to_col, partition=group_col, order=f'{from_col}, {to_col}')} = {from_col}\n"
            f"       AND {self._lag('cnt', partition=group_col, order=f'{from_col}, {to_col}')} = cnt\n"
            "      THEN 0 ELSE 1\n"
            "    END AS is_new_group\n"
            "  FROM thresholded\n"
            "),\n"
            "grouped AS (\n"
            f"  SELECT {group_col}, {from_col}, {to_col}, cnt,\n"
            f"    SUM(is_new_group) OVER (PARTITION BY {group_col} ORDER BY {from_col}, {to_col}) AS grp\n"
            "  FROM gap_flagged\n"
            ")\n"
            "SELECT\n"
            f"  {group_col},\n"
            f"  MIN({from_col}) AS {from_col},\n"
            f"  MAX({to_col}) AS {to_col},\n"
            f"  cnt AS {count_alias}\n"
            "FROM grouped\n"
            f"GROUP BY {group_col}, cnt, grp\n"
            f"ORDER BY {group_col}, {from_col};"
        )

    # ------ Aligned cohort SQL ------------------------------------------------

    def _sql_literal(self, value) -> str:
        if value is None:
            return "NULL"
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        if isinstance(value, (int, float)):
            return str(value)
        text = str(value).replace("'", "''")
        return f"'{text}'"

    def _cohort_row_in(self, keys: list[dict]) -> str:
        """Build a row-IN filter for a cohort of PK dicts."""
        pk_cols = self._pk_cols()
        pk_tuple = "(" + ", ".join(pk_cols) + ")"
        rows = []
        for entry in keys:
            vals = [self._sql_literal(entry[name]) for name in self.dataset_spec.pk_columns]
            rows.append("(" + ", ".join(vals) + ")")
        return f"{pk_tuple} IN ({', '.join(rows)})"

    def _cohort_ctes(self) -> str:
        """Build cohort_alive, segments, seg_values CTEs shared by aligned queries."""
        opts = self._options_for_current_query()
        value_col = self._col(opts["value_column"])
        pk_cols = self._pk_cols()
        partition = ", ".join(pk_cols)
        ref = opts.get("reference_key")
        cands = opts.get("candidate_keys") or []
        left = opts.get("left_key")
        right = opts.get("right_key")
        if left is not None or right is not None:
            if left is None or right is None:
                raise ValueError("aq_compare requires both left_key and right_key")
            cohort = [left, right]
        else:
            cohort = ([ref] + list(cands)) if ref is not None else list(cands)
        cohort_filter = self._cohort_row_in(cohort)
        ref_filter = self._cohort_row_in([ref]) if ref is not None else "FALSE"
        left_filter = self._cohort_row_in([left]) if left is not None else "FALSE"
        right_filter = self._cohort_row_in([right]) if right is not None else "FALSE"
        from_col = self._col("From")
        to_col = self._col("To")
        return (
            "cohort_alive AS (\n"
            f"  SELECT {partition}, {from_col}, {to_col}, {value_col} AS _val,\n"
            f"    CASE WHEN {ref_filter} THEN 1 ELSE 0 END AS _is_ref,\n"
            f"    CASE WHEN {left_filter} THEN 1 ELSE 0 END AS _is_left,\n"
            f"    CASE WHEN {right_filter} THEN 1 ELSE 0 END AS _is_right\n"
            "  FROM alive\n"
            f"  WHERE {cohort_filter}\n"
            f"    AND {value_col} IS NOT NULL\n"
            "),\n"
            "cohort_boundaries AS (\n"
            f"  SELECT {from_col} AS t FROM cohort_alive\n"
            "  UNION DISTINCT\n"
            f"  SELECT {to_col} AS t FROM cohort_alive\n"
            "),\n"
            "cohort_segments AS (\n"
            f"  SELECT t, {self._lead('t', order='t')} AS next_t FROM cohort_boundaries\n"
            "),\n"
            "cohort_seg_values AS (\n"
            + self._cohort_seg_values_body(pk_cols, from_col, to_col)
            + ")"
        )

    def _time_grid_cohort_cte(self) -> str:
        """Build cohort_alive only for datasets with a common time grid.

        This is an explicit Athena-only optimization for aligned workloads whose
        cohort entities share identical ``From``/``To`` boundaries. It avoids the
        generic interval-overlap join but keeps the query as a single SELECT.
        """
        opts = self._options_for_current_query()
        value_col = self._col(opts["value_column"])
        pk_cols = self._pk_cols()
        partition = ", ".join(pk_cols)
        ref = opts.get("reference_key")
        cands = opts.get("candidate_keys") or []
        left = opts.get("left_key")
        right = opts.get("right_key")
        if left is not None or right is not None:
            if left is None or right is None:
                raise ValueError("aq_compare requires both left_key and right_key")
            cohort = [left, right]
        else:
            cohort = ([ref] + list(cands)) if ref is not None else list(cands)
        cohort_filter = self._cohort_row_in(cohort)
        ref_filter = self._cohort_row_in([ref]) if ref is not None else "FALSE"
        left_filter = self._cohort_row_in([left]) if left is not None else "FALSE"
        right_filter = self._cohort_row_in([right]) if right is not None else "FALSE"
        from_col = self._col("From")
        to_col = self._col("To")
        return (
            "cohort_alive AS (\n"
            f"  SELECT {partition}, {from_col}, {to_col}, {value_col} AS _val,\n"
            f"    CASE WHEN {ref_filter} THEN 1 ELSE 0 END AS _is_ref,\n"
            f"    CASE WHEN {left_filter} THEN 1 ELSE 0 END AS _is_left,\n"
            f"    CASE WHEN {right_filter} THEN 1 ELSE 0 END AS _is_right\n"
            "  FROM alive\n"
            f"  WHERE {cohort_filter}\n"
            f"    AND {value_col} IS NOT NULL\n"
            ")"
        )

    def _use_athena_time_grid_aligned_sql(self) -> bool:
        return self._athena_aligned_sql_mode() == "time_grid"

    def _use_athena_boundary_state_aligned_sql(self) -> bool:
        return self._athena_aligned_sql_mode() == "boundary_state"

    def _athena_aligned_sql_mode(self) -> str:
        if self.dialect != "athena":
            return ""
        values: list[object] = []
        opts = self._options_for_current_query()
        if isinstance(opts, dict):
            values.append(opts.get("athena_aligned_sql_mode"))
        if isinstance(self.query_options, dict):
            values.append(self.query_options.get("athena_aligned_sql_mode"))
        for value in values:
            if value is None:
                continue
            mode = str(value).lower()
            if mode in {"time_grid", "boundary_state"}:
                return mode
        return ""

    def _cohort_segment_value_ctes(self) -> str:
        if self._use_athena_boundary_state_aligned_sql():
            return self._boundary_state_cohort_ctes()
        return self._cohort_ctes()

    def _boundary_state_cohort_ctes(self) -> str:
        """Build cohort_seg_values via equality joins and per-entity state fill.

        This Athena-only path is exact for non-overlapping per-entity intervals.
        It avoids the generic segment-to-interval range join by expanding the
        cohort to all shared boundaries, then applying start/end events with
        window functions.
        """
        opts = self._options_for_current_query()
        value_col = self._col(opts["value_column"])
        pk_cols = self._pk_cols()
        partition = ", ".join(pk_cols)
        ref = opts.get("reference_key")
        cands = opts.get("candidate_keys") or []
        left = opts.get("left_key")
        right = opts.get("right_key")
        if left is not None or right is not None:
            if left is None or right is None:
                raise ValueError("aq_compare requires both left_key and right_key")
            cohort = [left, right]
        else:
            cohort = ([ref] + list(cands)) if ref is not None else list(cands)
        cohort_filter = self._cohort_row_in(cohort)
        ref_filter = self._cohort_row_in([ref]) if ref is not None else "FALSE"
        left_filter = self._cohort_row_in([left]) if left is not None else "FALSE"
        right_filter = self._cohort_row_in([right]) if right is not None else "FALSE"
        from_col = self._col("From")
        to_col = self._col("To")
        grid_event_join = " AND ".join(f"g.{col} = e.{col}" for col in pk_cols)
        return (
            "cohort_alive AS (\n"
            f"  SELECT {partition}, {from_col}, {to_col}, {value_col} AS _val,\n"
            f"    CASE WHEN {ref_filter} THEN 1 ELSE 0 END AS _is_ref,\n"
            f"    CASE WHEN {left_filter} THEN 1 ELSE 0 END AS _is_left,\n"
            f"    CASE WHEN {right_filter} THEN 1 ELSE 0 END AS _is_right\n"
            "  FROM alive\n"
            f"  WHERE {cohort_filter}\n"
            f"    AND {value_col} IS NOT NULL\n"
            "),\n"
            "cohort_entities AS (\n"
            f"  SELECT DISTINCT {partition}, _is_ref, _is_left, _is_right\n"
            "  FROM cohort_alive\n"
            "),\n"
            "cohort_boundaries AS (\n"
            f"  SELECT {from_col} AS t FROM cohort_alive\n"
            "  UNION DISTINCT\n"
            f"  SELECT {to_col} AS t FROM cohort_alive\n"
            "),\n"
            "cohort_segments AS (\n"
            f"  SELECT t, {self._lead('t', order='t')} AS next_t FROM cohort_boundaries\n"
            "),\n"
            "boundary_grid AS (\n"
            f"  SELECT {', '.join('e.' + col for col in pk_cols)}, e._is_ref, e._is_left, e._is_right, s.t, s.next_t\n"
            "  FROM cohort_entities e\n"
            "  CROSS JOIN cohort_segments s\n"
            "  WHERE s.next_t IS NOT NULL AND s.t < s.next_t\n"
            "),\n"
            "interval_events AS (\n"
            f"  SELECT {partition}, {from_col} AS t, 1 AS start_count, 0 AS end_count, _val AS start_val\n"
            "  FROM cohort_alive\n"
            "  UNION ALL\n"
            f"  SELECT {partition}, {to_col} AS t, 0 AS start_count, 1 AS end_count, CAST(NULL AS DOUBLE) AS start_val\n"
            "  FROM cohort_alive\n"
            "),\n"
            "event_summary AS (\n"
            f"  SELECT {partition}, t,\n"
            "    SUM(start_count) AS start_count,\n"
            "    SUM(end_count) AS end_count,\n"
            "    MAX(start_val) AS start_val\n"
            "  FROM interval_events\n"
            f"  GROUP BY {partition}, t\n"
            "),\n"
            "boundary_events AS (\n"
            f"  SELECT {', '.join('g.' + col for col in pk_cols)}, g._is_ref, g._is_left, g._is_right, g.t, g.next_t,\n"
            "    COALESCE(e.start_count, 0) AS start_count,\n"
            "    COALESCE(e.end_count, 0) AS end_count,\n"
            "    e.start_val\n"
            "  FROM boundary_grid g\n"
            "  LEFT JOIN event_summary e\n"
            f"    ON {grid_event_join} AND g.t = e.t\n"
            "),\n"
            "boundary_state AS (\n"
            f"  SELECT {partition}, _is_ref, _is_left, _is_right, t, next_t, start_val,\n"
            f"    SUM(start_count - end_count) OVER (PARTITION BY {partition} ORDER BY t ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS active_count,\n"
            "    SUM(CASE WHEN start_val IS NOT NULL THEN 1 ELSE 0 END) "
            f"OVER (PARTITION BY {partition} ORDER BY t ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS value_group\n"
            "  FROM boundary_events\n"
            "),\n"
            "filled_state AS (\n"
            f"  SELECT {partition}, _is_ref, _is_left, _is_right, t, next_t, active_count,\n"
            f"    MAX(start_val) OVER (PARTITION BY {partition}, value_group) AS _val\n"
            "  FROM boundary_state\n"
            "),\n"
            "cohort_seg_values AS (\n"
            f"  SELECT t, next_t, {partition}, _val, _is_ref, _is_left, _is_right\n"
            "  FROM filled_state\n"
            "  WHERE active_count > 0 AND _val IS NOT NULL\n"
            ")"
        )

    def _cohort_seg_values_body(self, pk_cols: list[str], from_col: str, to_col: str) -> str:
        """The segment x cohort overlap join.

        ClickHouse rejects inequality-only ``JOIN ... ON`` by default, so it uses a
        ``CROSS JOIN`` with the overlap predicate in ``WHERE`` (the cohort is tiny —
        a handful of entities — so this is cheap and exact)."""
        select_head = (
            "  SELECT s.t, s.next_t,\n"
            f"    {', '.join('c.' + c for c in pk_cols)},\n"
            "    c._val, c._is_ref, c._is_left, c._is_right\n"
        )
        if self.dialect == "clickhouse":
            return (
                select_head
                + "  FROM cohort_segments s\n"
                "  CROSS JOIN cohort_alive c\n"
                "  WHERE s.next_t IS NOT NULL AND s.t < s.next_t\n"
                f"    AND c.{from_col} <= s.t AND s.t < c.{to_col}\n"
            )
        return (
            select_head
            + "  FROM cohort_segments s\n"
            "  JOIN cohort_alive c\n"
            f"    ON c.{from_col} <= s.t AND s.t < c.{to_col}\n"
            "  WHERE s.next_t IS NOT NULL AND s.t < s.next_t\n"
        )

    def _aq_count_sql(self) -> str:
        opts = self._options_for_current_query()
        # VIVACE semantics: cmp_fn(candidate_value, reference_value).
        # comparator="lt" means "candidates that are lt the reference"  → x < ref_val.
        op = {"lt": "<", "gt": ">", "le": "<=", "ge": ">=", "eq": "="}[opts.get("comparator", "lt")]
        if self._use_athena_time_grid_aligned_sql():
            return self._aq_count_time_grid_sql(op)
        from_col = self._col("From")
        to_col = self._col("To")
        # Step: cohort_ctes -> pivot -> raw -> coalesce adjacent same-count segments
        return (
            self._cohort_segment_value_ctes()
            + ",\n"
            "pivot AS (\n"
            "  SELECT t, next_t,\n"
            "    MAX(CASE WHEN _is_ref = 1 THEN _val END) AS ref_val,\n"
            f"    {self._candidate_array_agg_expr()} AS cand_vals\n"
            "  FROM cohort_seg_values\n"
            "  GROUP BY t, next_t\n"
            "),\n"
            "raw AS (\n"
            f"  SELECT t AS {from_col}, next_t AS {to_col},\n"
            f"    {self._array_count_expr('cand_vals', 'ref_val', op)} AS cnt\n"
            "  FROM pivot\n"
            "  WHERE ref_val IS NOT NULL\n"
            "),\n"
            "gap_flagged AS (\n"
            f"  SELECT {from_col}, {to_col}, cnt,\n"
            "    CASE\n"
            f"      WHEN {self._lag(to_col, order=f'{from_col}, {to_col}')} = {from_col}\n"
            f"       AND {self._lag('cnt', order=f'{from_col}, {to_col}')} = cnt\n"
            "      THEN 0 ELSE 1\n"
            "    END AS is_new_group\n"
            "  FROM raw\n"
            "),\n"
            "grouped AS (\n"
            f"  SELECT {from_col}, {to_col}, cnt,\n"
            f"    SUM(is_new_group) OVER (ORDER BY {from_col}, {to_col}) AS grp\n"
            "  FROM gap_flagged\n"
            ")\n"
            "SELECT\n"
            f"  MIN({from_col}) AS {from_col},\n"
            f"  MAX({to_col}) AS {to_col},\n"
            f"  cnt AS {self._col('count')}\n"
            "FROM grouped\n"
            f"GROUP BY cnt, grp\n"
            f"ORDER BY {from_col};"
        )

    def _aq_count_time_grid_sql(self, op: str) -> str:
        from_col = self._col("From")
        to_col = self._col("To")
        return (
            self._time_grid_cohort_cte()
            + ",\n"
            "ref_values AS (\n"
            f"  SELECT {from_col}, {to_col}, _val AS ref_val\n"
            "  FROM cohort_alive\n"
            "  WHERE _is_ref = 1\n"
            "),\n"
            "raw AS (\n"
            f"  SELECT c.{from_col} AS {from_col}, c.{to_col} AS {to_col},\n"
            f"    SUM(CASE WHEN c._is_ref = 0 AND c._val {op} r.ref_val THEN 1 ELSE 0 END) AS cnt\n"
            "  FROM cohort_alive c\n"
            "  JOIN ref_values r\n"
            f"    ON c.{from_col} = r.{from_col} AND c.{to_col} = r.{to_col}\n"
            f"  GROUP BY c.{from_col}, c.{to_col}\n"
            "),\n"
            "gap_flagged AS (\n"
            f"  SELECT {from_col}, {to_col}, cnt,\n"
            "    CASE\n"
            f"      WHEN {self._lag(to_col, order=f'{from_col}, {to_col}')} = {from_col}\n"
            f"       AND {self._lag('cnt', order=f'{from_col}, {to_col}')} = cnt\n"
            "      THEN 0 ELSE 1\n"
            "    END AS is_new_group\n"
            "  FROM raw\n"
            "),\n"
            "grouped AS (\n"
            f"  SELECT {from_col}, {to_col}, cnt,\n"
            f"    SUM(is_new_group) OVER (ORDER BY {from_col}, {to_col}) AS grp\n"
            "  FROM gap_flagged\n"
            ")\n"
            "SELECT\n"
            f"  MIN({from_col}) AS {from_col},\n"
            f"  MAX({to_col}) AS {to_col},\n"
            f"  cnt AS {self._col('count')}\n"
            "FROM grouped\n"
            f"GROUP BY cnt, grp\n"
            f"ORDER BY {from_col};"
        )

    def _aq_compare_sql(self) -> str:
        opts = self._options_for_current_query()
        # VIVACE semantics: cmp_fn(left_value, right_value).
        op = {"lt": "<", "gt": ">", "le": "<=", "ge": ">=", "eq": "="}[opts.get("comparator", "lt")]
        if self._use_athena_time_grid_aligned_sql():
            return self._aq_compare_time_grid_sql(op)
        from_col = self._col("From")
        to_col = self._col("To")
        return (
            self._cohort_segment_value_ctes()
            + ",\n"
            "pivot AS (\n"
            "  SELECT t, next_t,\n"
            "    MAX(CASE WHEN _is_left = 1 THEN _val END) AS left_val,\n"
            "    MAX(CASE WHEN _is_right = 1 THEN _val END) AS right_val\n"
            "  FROM cohort_seg_values\n"
            "  GROUP BY t, next_t\n"
            "),\n"
            "raw AS (\n"
            f"  SELECT t AS {from_col}, next_t AS {to_col}\n"
            "  FROM pivot\n"
            f"  WHERE left_val IS NOT NULL AND right_val IS NOT NULL AND left_val {op} right_val\n"
            "),\n"
            "gap_flagged AS (\n"
            f"  SELECT {from_col}, {to_col},\n"
            "    CASE\n"
            f"      WHEN {self._lag(to_col, order=f'{from_col}, {to_col}')} = {from_col}\n"
            "      THEN 0 ELSE 1\n"
            "    END AS is_new_group\n"
            "  FROM raw\n"
            "),\n"
            "grouped AS (\n"
            f"  SELECT {from_col}, {to_col},\n"
            f"    SUM(is_new_group) OVER (ORDER BY {from_col}, {to_col}) AS grp\n"
            "  FROM gap_flagged\n"
            ")\n"
            "SELECT\n"
            f"  MIN({from_col}) AS {from_col},\n"
            f"  MAX({to_col}) AS {to_col}\n"
            "FROM grouped\n"
            "GROUP BY grp\n"
            f"ORDER BY {from_col};"
        )

    def _aq_compare_time_grid_sql(self, op: str) -> str:
        from_col = self._col("From")
        to_col = self._col("To")
        return (
            self._time_grid_cohort_cte()
            + ",\n"
            "left_values AS (\n"
            f"  SELECT {from_col}, {to_col}, _val AS left_val\n"
            "  FROM cohort_alive\n"
            "  WHERE _is_left = 1\n"
            "),\n"
            "right_values AS (\n"
            f"  SELECT {from_col}, {to_col}, _val AS right_val\n"
            "  FROM cohort_alive\n"
            "  WHERE _is_right = 1\n"
            "),\n"
            "raw AS (\n"
            f"  SELECT l.{from_col} AS {from_col}, l.{to_col} AS {to_col}\n"
            "  FROM left_values l\n"
            "  JOIN right_values r\n"
            f"    ON l.{from_col} = r.{from_col} AND l.{to_col} = r.{to_col}\n"
            f"  WHERE l.left_val {op} r.right_val\n"
            "),\n"
            "gap_flagged AS (\n"
            f"  SELECT {from_col}, {to_col},\n"
            "    CASE\n"
            f"      WHEN {self._lag(to_col, order=f'{from_col}, {to_col}')} = {from_col}\n"
            "      THEN 0 ELSE 1\n"
            "    END AS is_new_group\n"
            "  FROM raw\n"
            "),\n"
            "grouped AS (\n"
            f"  SELECT {from_col}, {to_col},\n"
            f"    SUM(is_new_group) OVER (ORDER BY {from_col}, {to_col}) AS grp\n"
            "  FROM gap_flagged\n"
            ")\n"
            "SELECT\n"
            f"  MIN({from_col}) AS {from_col},\n"
            f"  MAX({to_col}) AS {to_col}\n"
            "FROM grouped\n"
            "GROUP BY grp\n"
            f"ORDER BY {from_col};"
        )

    def _aq_winner_sql(self) -> str:
        opts = self._options_for_current_query()
        order = "ASC" if opts.get("comparator", "lt") in {"lt", "le"} else "DESC"
        if self._use_athena_time_grid_aligned_sql():
            return self._aq_winner_time_grid_sql(order)
        from_col = self._col("From")
        to_col = self._col("To")
        partition = ", ".join(self._pk_cols())
        string_type = {"athena": "VARCHAR", "bigquery": "STRING", "clickhouse": "String"}[self.dialect]
        pk_key_expr = " || '/' || ".join(f"CAST({c} AS {string_type})" for c in self._pk_cols())
        return (
            self._cohort_segment_value_ctes()
            + ",\n"
            "ranked AS (\n"
            f"  SELECT t, next_t, {partition}, _val,\n"
            f"    ROW_NUMBER() OVER (PARTITION BY t, next_t ORDER BY _val {order}, {partition}) AS rk\n"
            "  FROM cohort_seg_values\n"
            "),\n"
            "raw AS (\n"
            f"  SELECT t AS {from_col}, next_t AS {to_col}, {partition}, _val AS winner_value,\n"
            f"    ({pk_key_expr}) AS _wk\n"
            "  FROM ranked\n"
            "  WHERE rk = 1\n"
            "),\n"
            "gap_flagged AS (\n"
            f"  SELECT {from_col}, {to_col}, {partition}, winner_value, _wk,\n"
            "    CASE\n"
            f"      WHEN {self._lag(to_col, order=f'{from_col}, {to_col}')} = {from_col}\n"
            f"       AND {self._lag('_wk', order=f'{from_col}, {to_col}')} = _wk\n"
            f"       AND {self._lag('winner_value', order=f'{from_col}, {to_col}')} = winner_value\n"
            "      THEN 0 ELSE 1\n"
            "    END AS is_new_group\n"
            "  FROM raw\n"
            "),\n"
            "grouped AS (\n"
            f"  SELECT {from_col}, {to_col}, {partition}, winner_value, _wk,\n"
            f"    SUM(is_new_group) OVER (ORDER BY {from_col}, {to_col}) AS grp\n"
            "  FROM gap_flagged\n"
            ")\n"
            "SELECT\n"
            f"  MIN({from_col}) AS {from_col},\n"
            f"  MAX({to_col}) AS {to_col},\n"
            f"  ANY_VALUE({self._pk_cols()[0]}) AS {self._pk_cols()[0]}"
            + ("".join(f",\n  ANY_VALUE({c}) AS {c}" for c in self._pk_cols()[1:]))
            + ",\n  winner_value\n"
            "FROM grouped\n"
            f"GROUP BY _wk, winner_value, grp\n"
            f"ORDER BY {from_col};"
        )

    def _aq_winner_time_grid_sql(self, order: str) -> str:
        from_col = self._col("From")
        to_col = self._col("To")
        partition = ", ".join(self._pk_cols())
        pk_key_expr = " || '/' || ".join(f"CAST({c} AS VARCHAR)" for c in self._pk_cols())
        return (
            self._time_grid_cohort_cte()
            + ",\n"
            "ranked AS (\n"
            f"  SELECT {from_col}, {to_col}, {partition}, _val,\n"
            f"    ROW_NUMBER() OVER (PARTITION BY {from_col}, {to_col} ORDER BY _val {order}, {partition}) AS rk\n"
            "  FROM cohort_alive\n"
            "),\n"
            "raw AS (\n"
            f"  SELECT {from_col}, {to_col}, {partition}, _val AS winner_value,\n"
            f"    ({pk_key_expr}) AS _wk\n"
            "  FROM ranked\n"
            "  WHERE rk = 1\n"
            "),\n"
            "gap_flagged AS (\n"
            f"  SELECT {from_col}, {to_col}, {partition}, winner_value, _wk,\n"
            "    CASE\n"
            f"      WHEN {self._lag(to_col, order=f'{from_col}, {to_col}')} = {from_col}\n"
            f"       AND {self._lag('_wk', order=f'{from_col}, {to_col}')} = _wk\n"
            f"       AND {self._lag('winner_value', order=f'{from_col}, {to_col}')} = winner_value\n"
            "      THEN 0 ELSE 1\n"
            "    END AS is_new_group\n"
            "  FROM raw\n"
            "),\n"
            "grouped AS (\n"
            f"  SELECT {from_col}, {to_col}, {partition}, winner_value, _wk,\n"
            f"    SUM(is_new_group) OVER (ORDER BY {from_col}, {to_col}) AS grp\n"
            "  FROM gap_flagged\n"
            ")\n"
            "SELECT\n"
            f"  MIN({from_col}) AS {from_col},\n"
            f"  MAX({to_col}) AS {to_col},\n"
            f"  ANY_VALUE({self._pk_cols()[0]}) AS {self._pk_cols()[0]}"
            + ("".join(f",\n  ANY_VALUE({c}) AS {c}" for c in self._pk_cols()[1:]))
            + ",\n  winner_value\n"
            "FROM grouped\n"
            f"GROUP BY _wk, winner_value, grp\n"
            f"ORDER BY {from_col};"
        )

    def _aq_topk_sql(self) -> str:
        opts = self._options_for_current_query()
        k = int(opts.get("k", 3))
        order = "ASC" if opts.get("comparator", "lt") in {"lt", "le"} else "DESC"
        if self._use_athena_time_grid_aligned_sql():
            return self._aq_topk_time_grid_sql(k, order)
        from_col = self._col("From")
        to_col = self._col("To")
        partition = ", ".join(self._pk_cols())
        # Raw per-segment top-K output. Coalescing happens in the VIVACE contract layer.
        return (
            self._cohort_segment_value_ctes()
            + ",\n"
            "ranked AS (\n"
            f"  SELECT t, next_t, {partition}, _val,\n"
            f"    ROW_NUMBER() OVER (PARTITION BY t, next_t ORDER BY _val {order}, {partition}) AS rk\n"
            "  FROM cohort_seg_values\n"
            ")\n"
            "SELECT\n"
            f"  t AS {from_col},\n"
            f"  next_t AS {to_col},\n"
            f"  rk AS {self._col('rank')},\n"
            "  _val AS selected_value,\n"
            f"  {partition}\n"
            "FROM ranked\n"
            f"WHERE rk <= {k}\n"
            "ORDER BY t, rk;"
        )

    def _aq_topk_time_grid_sql(self, k: int, order: str) -> str:
        from_col = self._col("From")
        to_col = self._col("To")
        partition = ", ".join(self._pk_cols())
        return (
            self._time_grid_cohort_cte()
            + ",\n"
            "ranked AS (\n"
            f"  SELECT {from_col}, {to_col}, {partition}, _val,\n"
            f"    ROW_NUMBER() OVER (PARTITION BY {from_col}, {to_col} ORDER BY _val {order}, {partition}) AS rk\n"
            "  FROM cohort_alive\n"
            ")\n"
            "SELECT\n"
            f"  {from_col},\n"
            f"  {to_col},\n"
            f"  rk AS {self._col('rank')},\n"
            "  _val AS selected_value,\n"
            f"  {partition}\n"
            "FROM ranked\n"
            f"WHERE rk <= {k}\n"
            f"ORDER BY {from_col}, rk;"
        )

    def _interval_family_sql(self, predicate: str) -> str:
        from_col = self._col("From")
        to_col = self._col("To")
        pk_cols = self._pk_cols()
        partition = ", ".join(pk_cols)
        return (
            "filtered AS (\n"
            f"  SELECT {partition}, {from_col}, {to_col}\n"
            "  FROM alive\n"
            f"  WHERE {predicate}\n"
            "),\n"
            "gap_flagged AS (\n"
            f"  SELECT {partition}, {from_col}, {to_col},\n"
            "    CASE\n"
            f"      WHEN {self._lag(to_col, partition=partition, order=f'{from_col}, {to_col}')} = {from_col}\n"
            "      THEN 0 ELSE 1\n"
            "    END AS is_new_group\n"
            "  FROM filtered\n"
            "),\n"
            "grouped AS (\n"
            f"  SELECT {partition}, {from_col}, {to_col},\n"
            f"    SUM(is_new_group) OVER (PARTITION BY {partition} ORDER BY {from_col}, {to_col}) AS grp\n"
            "  FROM gap_flagged\n"
            ")\n"
            "SELECT\n"
            f"  {partition},\n"
            f"  MIN({from_col}) AS {from_col},\n"
            f"  MAX({to_col}) AS {to_col}\n"
            "FROM grouped\n"
            f"GROUP BY {partition}, grp\n"
            f"ORDER BY {partition}, {from_col};"
        )

    def _interval_predicate(self) -> str:
        if self.query_name == "q1":
            opts = self._options_for_current_query()
            return self._predicate(
                str(opts.get("column", self.query_spec.selection_column)),
                float(opts.get("threshold", self.query_spec.selection_threshold)),
                str(opts.get("op", self.query_spec.selection_op)),
            )

        left_opts, right_opts = self._boolean_options()
        left = self._predicate(*left_opts)
        right = self._predicate(*right_opts)
        if self.query_name == "q3_i":
            return f"({left}) AND ({right})"
        if self.query_name == "q3_u":
            return f"({left}) OR ({right})"
        if self.query_name == "q3_d":
            return f"({left}) AND NOT ({right})"
        raise ValueError(f"Unsupported interval query: {self.query_name}")

    def _query_payload_columns(self) -> list[str]:
        q = self.query_name
        qs = self.query_spec
        if q == "q1":
            opts = self._options_for_current_query()
            return [str(opts.get("column", qs.selection_column))]
        if q == "q2":
            opts = self._options_for_current_query()
            columns = [str(opts.get("value_column", qs.aggregation_value_column))]
            group_columns = opts.get("group_columns")
            if isinstance(group_columns, list) and group_columns:
                columns.extend(str(column) for column in group_columns)
            else:
                columns.append(str(opts.get("group_column", qs.group_column)))
            where_opts = opts.get("where") if isinstance(opts.get("where"), dict) else None
            if where_opts:
                columns.append(str(where_opts["column"]))
            return columns
        if q in {"q3_i", "q3_u", "q3_d"}:
            left, right = self._boolean_options()
            return [left[0], right[0]]
        if q == "q4":
            opts = self._options_for_current_query()
            columns = [str(opts.get("value_column", qs.aggregation_value_column))]
            if opts.get("group_literal_value") is None:
                columns.append(str(opts.get("group_column", qs.group_column)))
            return columns
        if q in {"aq_compare", "aq_count", "aq_winner", "aq_topk"}:
            opts = self._options_for_current_query()
            if "value_column" not in opts:
                raise ValueError(f"{q} requires cohort_options.value_column")
            return [opts["value_column"]]
        raise ValueError(f"Unsupported query: {q}")

    def _options_for_current_query(self) -> dict:
        if isinstance(self.query_options, dict):
            scoped = self.query_options.get(self.query_name)
            if isinstance(scoped, dict):
                return scoped
        if isinstance(self.cohort_options, dict):
            return self.cohort_options
        return {}

    def _boolean_options(self) -> tuple[tuple[str, float, str], tuple[str, float, str]]:
        opts = self._options_for_current_query()
        left_opts = opts.get("left") if isinstance(opts.get("left"), dict) else {}
        right_opts = opts.get("right") if isinstance(opts.get("right"), dict) else {}
        return (
            (
                str(left_opts.get("column", self.query_spec.selection_column)),
                float(left_opts.get("threshold", self.query_spec.selection_threshold)),
                str(left_opts.get("op", self.query_spec.selection_op)),
            ),
            (
                str(right_opts.get("column", self.query_spec.secondary_condition_column)),
                float(right_opts.get("threshold", self.query_spec.secondary_condition_threshold)),
                str(right_opts.get("op", self.query_spec.secondary_condition_op)),
            ),
        )

    def _payload_column_names(self) -> list[str]:
        excluded = set(self.dataset_spec.pk_columns) | {self.dataset_spec.time_column, "Ceased"}
        names: list[str] = []
        for name in [*self._query_payload_columns(), *self.dataset_spec.sentinel_columns]:
            if name in excluded or name in names:
                continue
            names.append(name)
        return names

    def _payload_cols(self) -> list[str]:
        return [self._col(name) for name in self._payload_column_names()]

    def _pk_cols(self) -> list[str]:
        return [self._col(name) for name in self.dataset_spec.pk_columns]

    def _has_ceased_column(self) -> bool:
        return self.dataset_spec.id in {"aws", "gcp", "azure", "azure_rebuilt"}

    def _ceased_select_expr(self) -> str:
        if self._has_ceased_column():
            return self._col("Ceased")
        return f"{self._false_bool()} AS {self._col('Ceased')}"

    def _ceased_filter_sql(self) -> str:
        if not self._has_ceased_column():
            return ""
        false_bool = self._false_bool()
        return f"    AND COALESCE({self._col('Ceased')}, {false_bool}) = {false_bool}"

    def _ap_select(self, period: str, event_time: str, *, source_priority: int) -> str:
        columns = [
            *self._pk_cols(),
            f"{self._ts(event_time)} AS {self._col('Time')}",
            *self._payload_cols(),
            f"{self._null_bool()} AS {self._col('Ceased')}",
            f"{source_priority} AS _source_priority",
        ]
        return (
            "  SELECT\n    "
            + ",\n    ".join(columns)
            + f"\n  FROM {self._table_ref('ap')}\n"
            f"  WHERE {self._period_filter('ap', [period])}"
        )

    def _cp_select(
        self,
        periods: list[str] | tuple[str, ...],
        *,
        source_priority: int,
        extra_predicates: list[str],
    ) -> str:
        columns = [
            *self._pk_cols(),
            self._col("Time"),
            *self._payload_cols(),
            self._col("Ceased"),
            f"{source_priority} AS _source_priority",
        ]
        predicates = [self._period_filter("cp", periods), *extra_predicates]
        return (
            "  SELECT\n    "
            + ",\n    ".join(columns)
            + f"\n  FROM {self._table_ref('cp')}\n"
            "  WHERE "
            + "\n    AND ".join(predicates)
        )

    def _clickhouse_month_in_filter(self, periods: list[str] | tuple[str, ...]) -> str:
        """ClickHouse loaded tables prune by the materialized ``source_month`` column."""
        if not periods:
            return "1 = 0"
        months = ", ".join(f"'{period}'" for period in periods)
        return f"{self._col('source_month')} IN ({months})"

    def _period_filter(self, kind: Literal["cp", "ap"], periods: list[str] | tuple[str, ...]) -> str:
        if not periods:
            return "1 = 0"
        if self.dialect == "clickhouse":
            return self._clickhouse_month_in_filter(periods)
        if self.dialect == "athena":
            paths = [
                f"{self.athena_s3_prefix}/{period}.parquet"
                if kind == "cp"
                else f"{self.athena_s3_prefix}/{period}_AP.parquet"
                for period in periods
            ]
            quoted = ", ".join(f"'{path}'" for path in paths)
            return f'"$path" IN ({quoted})'

        suffixes = [
            f"%/{period}.parquet" if kind == "cp" else f"%/{period}_AP.parquet"
            for period in periods
        ]
        return "(" + " OR ".join(f"_FILE_NAME LIKE '{suffix}'" for suffix in suffixes) + ")"

    def _duration_period_filter(self, periods: list[str] | tuple[str, ...]) -> str:
        if not periods:
            return "1 = 0"
        if self.dialect == "clickhouse":
            return self._clickhouse_month_in_filter(periods)
        if self.dialect == "athena":
            paths = self._athena_layout_interval_paths(default_suffix="_INTERVAL_DURATION_US")
            if not paths:
                paths = [
                    self._athena_interval_path(
                        self.interval_duration_table,
                        period,
                        default_suffix="_INTERVAL_DURATION_US",
                    )
                    for period in periods
                ]
            quoted = ", ".join(f"'{path}'" for path in paths)
            return f'"$path" IN ({quoted})'
        suffixes = [f"%/{period}_INTERVAL_DURATION_US.parquet" for period in periods]
        return "(" + " OR ".join(f"_FILE_NAME LIKE '{suffix}'" for suffix in suffixes) + ")"

    def _interval_period_filter(self, periods: list[str] | tuple[str, ...]) -> str:
        if not periods:
            return "1 = 0"
        if self.dialect == "clickhouse":
            return self._clickhouse_month_in_filter(periods)
        if self.dialect == "athena":
            paths = self._athena_layout_interval_paths(default_suffix="_INTERVAL")
            if not paths:
                paths = [
                    self._athena_interval_path(self.interval_table, period, default_suffix="_INTERVAL")
                    for period in periods
                ]
            quoted = ", ".join(f"'{path}'" for path in paths)
            return f'"$path" IN ({quoted})'
        if self.bigquery_native:
            # Native (loaded) table: month selection via the source_month column,
            # which the load step derives from the file name. Native tables have
            # no _FILE_NAME pseudo-column.
            months = ", ".join(f"'{period}'" for period in periods)
            return f"{self._col('source_month')} IN ({months})"
        suffixes = [f"%/{period}_INTERVAL.parquet" for period in periods]
        return "(" + " OR ".join(f"_FILE_NAME LIKE '{suffix}'" for suffix in suffixes) + ")"

    def _open_interval_period_filter(self, periods: list[str] | tuple[str, ...]) -> str:
        if not periods:
            return "1 = 0"
        if self.dialect == "clickhouse":
            return self._clickhouse_month_in_filter(periods)
        if self.dialect == "athena":
            paths = [
                self._athena_interval_path(self.open_interval_table, period, default_suffix="_INTERVAL_OPEN")
                for period in periods
            ]
            quoted = ", ".join(f"'{path}'" for path in paths)
            return f'"$path" IN ({quoted})'
        suffixes = [f"%/{period}_INTERVAL_OPEN.parquet" for period in periods]
        return "(" + " OR ".join(f"_FILE_NAME LIKE '{suffix}'" for suffix in suffixes) + ")"

    def _athena_interval_path(self, table: str, period: str, *, default_suffix: str) -> str:
        known = {
            "aws_intv_closure_eval": ("s3://vivace-spotlake-data/aws", "_INTERVAL"),
            "aws_intv_closure_fair": ("s3://vivace-spotlake-data/test/v7_fair/intv_closure", ""),
            "aws_intv_open_fair": ("s3://vivace-spotlake-data/test/v7_fair/intv_open", ""),
            "aws_intervals_v7": ("s3://vivace-spotlake-data/test/aws_intervals_v7", "_INTERVAL"),
        }
        if table in known:
            prefix, suffix = known[table]
            return f"{prefix}/{period}{suffix}.parquet"
        if "{period}" in self.athena_s3_prefix:
            return self.athena_s3_prefix.format(period=period, suffix=default_suffix)
        return f"{self.athena_s3_prefix}/{period}{default_suffix}.parquet"

    def _athena_layout_interval_paths(self, *, default_suffix: str) -> list[str]:
        layout = self._local_interval_layout_manifest()
        if not layout:
            return []
        start_dt = parse_timestamp(self.start)
        end_dt = parse_timestamp(self.end)
        paths: list[str] = []
        for period in layout.get("periods", []):
            if not isinstance(period, dict):
                continue
            period_start = period.get("start")
            period_end = period.get("end")
            if not isinstance(period_start, str) or not isinstance(period_end, str):
                continue
            if not (parse_timestamp(period_start) < end_dt and parse_timestamp(period_end) > start_dt):
                continue
            file_name = self._layout_interval_file(period, default_suffix=default_suffix)
            if file_name:
                paths.append(f"{self.athena_s3_prefix}/{file_name.lstrip('/')}")
        return paths

    def _layout_interval_file(self, period: dict, *, default_suffix: str) -> str | None:
        pressure = period.get("pressure") if isinstance(period.get("pressure"), dict) else {}
        if default_suffix == "_INTERVAL_DURATION_US":
            value = pressure.get("interval_duration_file")
            return str(value) if value else None
        value = pressure.get("interval_file") or period.get("ap_file")
        if value:
            return str(value)
        cp_files = period.get("cp_files")
        if isinstance(cp_files, list) and cp_files:
            return str(cp_files[0])
        return None

    def _local_interval_layout_manifest(self) -> dict | None:
        candidates = self._local_interval_layout_candidates()
        for path in candidates:
            if not path.exists():
                continue
            try:
                loaded = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(loaded, dict) and isinstance(loaded.get("periods"), list):
                return loaded
        return None

    def _local_interval_layout_candidates(self) -> list[Path]:
        root = Path(self.dataset_spec.dedup_data_path)
        candidates: list[Path] = []
        prefix_candidate = self._local_layout_from_athena_prefix()
        if prefix_candidate is not None:
            candidates.append(prefix_candidate)
        candidates.append(root / "vivace_cold_layout.json")
        if root.name in {"scd2", "interval_duration", "interval_open"}:
            candidates.append(root.parent / "interval" / "vivace_cold_layout.json")
        return candidates

    def _local_layout_from_athena_prefix(self) -> Path | None:
        mappings = {
            "mediawiki_history/revision_size/forms_enwiki_202603_202605_month/interval": (
                REPO_ROOT
                / "datasets"
                / "EXTERNAL_TEMPORAL_DATASETS"
                / "MEDIAWIKI_HISTORY"
                / "derived"
                / "revision_size"
                / "forms_enwiki_202603_202605_month"
                / "interval"
                / "vivace_cold_layout.json"
            ),
            "mediawiki_history/revision_size/forms_enwiki_202208_202605_halfmonth/interval": (
                REPO_ROOT
                / "datasets"
                / "EXTERNAL_TEMPORAL_DATASETS"
                / "MEDIAWIKI_HISTORY"
                / "derived"
                / "revision_size"
                / "forms_enwiki_202208_202605_halfmonth"
                / "interval"
                / "vivace_cold_layout.json"
            ),
            "power_markets/caiso_oasis/benchmark_campaign_202504_202604/interval": (
                REPO_ROOT
                / "datasets"
                / "EXTERNAL_TEMPORAL_DATASETS"
                / "POWER_MARKETS"
                / "caiso_oasis"
                / "derived"
                / "benchmark_campaign_202504_202604"
                / "interval"
                / "vivace_cold_layout.json"
            ),
            "weather/noaa_isd_global_hourly/benchmark_campaign_202504_202604/interval": (
                REPO_ROOT
                / "datasets"
                / "EXTERNAL_TEMPORAL_DATASETS"
                / "WEATHER"
                / "noaa_isd_global_hourly"
                / "derived"
                / "benchmark_campaign_202504_202604"
                / "interval"
                / "vivace_cold_layout.json"
            ),
        }
        for marker, path in mappings.items():
            if marker in self.athena_s3_prefix:
                return path
        return None

    def _scd2_source_month_filter(self) -> str:
        end_dt = parse_timestamp(self.end)
        end_month = _month_floor(end_dt)
        exclusive_month = end_month if end_dt == end_month else _next_month(end_month)
        end_period = _period_token(exclusive_month)
        return f"{self._col('source_month')} < '{end_period}'"

    def _table_ref(self, kind: Literal["cp", "ap"]) -> str:
        table = f"{self.table_prefix}_{kind}"
        if self.dialect == "athena":
            return f"{self.athena_database}.{table}"
        if self.dialect == "clickhouse":
            return f"{self.clickhouse_database}.{table}"
        if not self.bigquery_project or not self.bigquery_dataset:
            raise ValueError("bigquery_project and bigquery_dataset are required for BigQuery SQL rendering")
        return f"`{self.bigquery_project}.{self.bigquery_dataset}.{table}`"

    def _predicate(self, column: str, threshold: float, op: str) -> str:
        operators = {
            "lt": "<",
            "gt": ">",
            "le": "<=",
            "ge": ">=",
            "eq": "=",
        }
        if op not in operators:
            raise ValueError(f"Unknown query predicate op: {op}")
        return f"{self._col(column)} {operators[op]} {_number_literal(threshold)}"

    def _sentinel_filter_sql(self) -> str:
        clauses = [
            f"    AND {self._col(column)} IS NOT NULL AND {self._col(column)} <> -1"
            for column in self.dataset_spec.sentinel_columns
            if column in self._payload_column_names()
        ]
        return "\n".join(clauses)

    def _duration_expr(self, start_col: str, end_col: str) -> str:
        if self.dialect == "athena":
            return f"date_diff('second', {start_col}, {end_col})"
        if self.dialect == "clickhouse":
            return f"dateDiff('second', {start_col}, {end_col})"
        return f"TIMESTAMP_DIFF({end_col}, {start_col}, SECOND)"

    def _duration_to_expr(self, from_col: str, duration_us_col: str) -> str:
        if self.dialect == "athena":
            return f"date_add('second', CAST({duration_us_col} / 1000000 AS bigint), {from_col})"
        if self.dialect == "clickhouse":
            # Mirror Athena's integer-second truncation of duration_us.
            return f"addSeconds({from_col}, intDiv({duration_us_col}, 1000000))"
        return f"TIMESTAMP_ADD({from_col}, INTERVAL {duration_us_col} MICROSECOND)"

    def _array_count_expr(self, array_name: str, ref_name: str, op: str) -> str:
        if self.dialect == "athena":
            return f"CARDINALITY(FILTER({array_name}, x -> x {op} {ref_name}))"
        if self.dialect == "clickhouse":
            return f"length(arrayFilter(x -> x {op} {ref_name}, {array_name}))"
        return f"ARRAY_LENGTH(ARRAY(SELECT x FROM UNNEST({array_name}) AS x WHERE x {op} {ref_name}))"

    def _candidate_array_agg_expr(self) -> str:
        if self.dialect == "athena":
            return "ARRAY_AGG(CASE WHEN _is_ref = 0 THEN _val END) FILTER (WHERE _is_ref = 0 AND _val IS NOT NULL)"
        if self.dialect == "clickhouse":
            # cohort_alive already filters _val IS NOT NULL, so aggregate skips NULLs implicitly.
            return "groupArrayIf(_val, _is_ref = 0)"
        return "ARRAY_AGG(IF(_is_ref = 0 AND _val IS NOT NULL, _val, NULL) IGNORE NULLS)"

    def _time_le(self, value: str) -> str:
        return f"{self._col('Time')} <= {self._ts(value)}"

    def _time_gt(self, value: str) -> str:
        return f"{self._col('Time')} > {self._ts(value)}"

    def _ts(self, value: str) -> str:
        text = _sql_ts_text(value)
        if self.dialect == "athena":
            return f"TIMESTAMP '{text}'"
        if self.dialect == "clickhouse":
            return f"toDateTime64('{text}', 6, 'UTC')"
        return f"TIMESTAMP '{text} UTC'"

    def _null_bool(self) -> str:
        if self.dialect == "athena":
            return "CAST(NULL AS BOOLEAN)"
        if self.dialect == "clickhouse":
            return "CAST(NULL AS Nullable(Bool))"
        return "CAST(NULL AS BOOL)"

    def _false_bool(self) -> str:
        if self.dialect == "clickhouse":
            return "0"
        return "FALSE"

    def _time_order_expr(self) -> str:
        return f"{self._col('Time')}, _source_priority"

    def _lead(self, expr: str, *, order: str, partition: str = "") -> str:
        """Dialect-aware LEAD. ClickHouse has no SQL ``LEAD``; use ``leadInFrame``
        over a full frame, wrapped in ``toNullable`` with a NULL default so the
        boundary row yields NULL (matching ANSI ``LEAD``)."""
        part = f"PARTITION BY {partition} " if partition else ""
        if self.dialect == "clickhouse":
            return (
                f"leadInFrame(toNullable({expr}), 1, NULL) OVER ("
                f"{part}ORDER BY {order} ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)"
            )
        return f"LEAD({expr}) OVER ({part}ORDER BY {order})"

    def _lag(self, expr: str, *, order: str, partition: str = "") -> str:
        """Dialect-aware LAG. ClickHouse uses ``lagInFrame`` over a full frame with
        a NULL default so the first row yields NULL (matching ANSI ``LAG``)."""
        part = f"PARTITION BY {partition} " if partition else ""
        if self.dialect == "clickhouse":
            return (
                f"lagInFrame(toNullable({expr}), 1, NULL) OVER ("
                f"{part}ORDER BY {order} ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)"
            )
        return f"LAG({expr}) OVER ({part}ORDER BY {order})"

    def _col(self, name: str) -> str:
        if self.dialect == "bigquery":
            return f"`{name}`"
        if name in {"IF", "From", "To", "count", "rank"}:
            if self.dialect == "clickhouse":
                return f"`{name}`"
            return f'"{name}"'
        return name


def _indent_cte(sql: str) -> str:
    return "  " + sql.replace("\n", "\n  ")


def _sql_ts_text(value: str) -> str:
    return parse_timestamp(value).strftime("%Y-%m-%d %H:%M:%S")


def _period_start(period: str) -> str:
    return f"{period}-01 00:00:00"


def _month_floor(dt: datetime) -> datetime:
    return datetime(dt.year, dt.month, 1, tzinfo=timezone.utc)


def _next_month(dt: datetime) -> datetime:
    year = dt.year + (1 if dt.month == 12 else 0)
    month = 1 if dt.month == 12 else dt.month + 1
    return datetime(year, month, 1, tzinfo=timezone.utc)


def _period_token(dt: datetime) -> str:
    return dt.strftime("%Y-%m")


def _normalize_s3_prefix(value: str) -> str:
    return value.rstrip("/")


def _default_scd2_table(prefix: str, cold_tier_form: str) -> str:
    if cold_tier_form == "scd2_bounded_source":
        return f"{prefix}_scd2_bounded_source_eval"
    if cold_tier_form == "scd2_source":
        return f"{prefix}_scd2_source_eval"
    return f"{prefix}_scd2_eval"


def _number_literal(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))
