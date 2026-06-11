"""Mutation-friendly DuckDB CP/AP SQL baseline for Experiment 2A/2B.

The intended execution path reads the same VIVACE CP/AP parquet inputs
directly and reconstructs temporal semantics inside DuckDB SQL:

- AP-bounded carry-in reconstruction
- half-open interval handling
- interval coalescing
- duration-weighted aggregation

The mutation toggles are kept explicit so Experiment 2B can inject
single-obligation failures into the same baseline shape.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
import time

import duckdb
import polars as pl

from vivace_olap.core.config import DatasetSpec, QuerySpec, resolve_dataset_spec, resolve_query_spec
from vivace_olap.core.file_utils import get_in_range_anchor_files, get_required_files
from vivace_olap.core.storage import is_s3_uri, path_exists


@dataclass(frozen=True)
class ManualSqlMutationConfig:
    """Query-side obligation toggles for the manual SQL baseline."""

    include_carry_in: bool = True
    carry_in_inclusive: bool = True
    boundary_mode: str = 'half_open'
    coalesce_union: bool = True
    duration_weighted: bool = True


@dataclass(frozen=True)
class ManualSqlContext:
    """Resolved input contract for manual CP/AP SQL execution."""

    dataset_spec: DatasetSpec
    query_spec: QuerySpec
    start: str
    end: str
    anchor_file: str
    carry_in_cp_file: str
    in_range_cp_files: tuple[str, ...]
    in_range_anchor_files: tuple[str, ...] = field(default_factory=tuple)
    instance_types: tuple[str, ...] = field(default_factory=tuple)
    regions: tuple[str, ...] = field(default_factory=tuple)


SUPPORTED_QUERIES = frozenset({'intervals', 'q1', 'q2', 'q3_u', 'q4', 'q4_full'})


def build_manual_sql_context(
    dataset: str | DatasetSpec,
    *,
    start: str,
    end: str,
    query_spec: str | QuerySpec | None = None,
    instance_types: list[str] | None = None,
    regions: list[str] | None = None,
) -> ManualSqlContext:
    """Resolve the same file-selection contract used by the interval path."""
    dataset_spec = resolve_dataset_spec(dataset)
    resolved_query_spec = resolve_query_spec(dataset_spec, query_spec)
    anchor_file, carry_in_cp_file, in_range_cp_files = get_required_files(
        start,
        end,
        dataset_spec.dedup_data_path,
    )
    in_range_anchor_files = get_in_range_anchor_files(start, end, dataset_spec.dedup_data_path)
    return ManualSqlContext(
        dataset_spec=dataset_spec,
        query_spec=resolved_query_spec,
        start=start,
        end=end,
        anchor_file=anchor_file,
        carry_in_cp_file=carry_in_cp_file,
        in_range_cp_files=tuple(in_range_cp_files),
        in_range_anchor_files=tuple(in_range_anchor_files),
        instance_types=tuple(instance_types or ()),
        regions=tuple(regions or ()),
    )


def build_contract_notes() -> list[str]:
    """Return the semantic obligations that the manual SQL path must honor."""
    return [
        'AP-bounded carry-in reconstruction',
        'in-range event loading on (start, end]',
        '[From, To) interval semantics after reconstruction',
        'timezone normalization to UTC when source timestamps are naive',
        'Ceased filtering consistent with the interval path',
        'sentinel filtering consistent with the dataset spec',
        'dataset-specific file selection from VIVACE CP/AP parquet',
    ]


def render_source_union_sql(files: list[str] | tuple[str, ...]) -> str:
    """Render a simple UNION ALL over `read_parquet(...)` sources."""
    if not files:
        raise ValueError("files must not be empty")
    return "\nUNION ALL\n".join(f"SELECT * FROM read_parquet('{path}')" for path in files)


def render_base_ctes(
    context: ManualSqlContext,
    *,
    mutations: ManualSqlMutationConfig | None = None,
) -> dict[str, str]:
    """Render reusable SQL fragments for a mutation-friendly manual baseline.

    This does not yet assemble a full query. It gives the baseline a stable
    shape that later query-specific SQL and mutations can build on.
    """
    mutations = mutations or ManualSqlMutationConfig()

    carry_in_sources = [context.anchor_file, context.carry_in_cp_file]
    in_range_sources = list(context.in_range_anchor_files) + list(context.in_range_cp_files)

    carry_in_sql = render_source_union_sql(carry_in_sources)
    in_range_sql = render_source_union_sql(in_range_sources)

    boundary_predicate = {
        'half_open': "Time > TIMESTAMP '{start}' AND Time <= TIMESTAMP '{end}'",
        'closed': "Time >= TIMESTAMP '{start}' AND Time <= TIMESTAMP '{end}'",
        'open_right': "Time > TIMESTAMP '{start}' AND Time < TIMESTAMP '{end}'",
    }.get(mutations.boundary_mode)
    if boundary_predicate is None:
        raise ValueError(f"Unknown boundary mode: {mutations.boundary_mode}")

    return {
        'carry_in_sources': carry_in_sql,
        'in_range_sources': in_range_sql,
        'carry_in_enabled': 'TRUE' if mutations.include_carry_in else 'FALSE',
        'carry_in_predicate': (
            "Time <= TIMESTAMP '{start}'" if mutations.carry_in_inclusive
            else "Time < TIMESTAMP '{start}'"
        ).format(start=context.start),
        'boundary_predicate': boundary_predicate.format(start=context.start, end=context.end),
        'coalesce_union': 'TRUE' if mutations.coalesce_union else 'FALSE',
        'duration_weighted': 'TRUE' if mutations.duration_weighted else 'FALSE',
    }


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _timestamp_literal(date_str: str) -> str:
    return f"TIMESTAMP {_quote_literal(date_str + ' 00:00:00')}"


def _file_list_sql(files: list[str] | tuple[str, ...]) -> str:
    return '[' + ', '.join(_quote_literal(path) for path in files) + ']'


def _existing_source_files(context: ManualSqlContext) -> tuple[list[str], list[str], list[str]]:
    carry_files = [
        path for path in (context.anchor_file, context.carry_in_cp_file)
        if path_exists(path)
    ]
    in_range_files = [
        path
        for path in (*context.in_range_anchor_files, *context.in_range_cp_files)
        if path_exists(path)
    ]
    schema_files = list(dict.fromkeys(carry_files + in_range_files))
    if not schema_files:
        raise FileNotFoundError(
            f"No CP/AP parquet files found for dataset={context.dataset_spec.id}, "
            f"range=[{context.start}, {context.end}]"
        )
    return carry_files, in_range_files, schema_files


def manual_sql_source_files(context: ManualSqlContext) -> dict[str, list[str]]:
    carry_files, in_range_files, schema_files = _existing_source_files(context)
    return {
        'carry_in_files': list(carry_files),
        'in_range_files': list(in_range_files),
        'in_range_anchor_files': [
            path for path in context.in_range_anchor_files if path_exists(path)
        ],
        'in_range_cp_files': [
            path for path in context.in_range_cp_files if path_exists(path)
        ],
        'schema_files': list(schema_files),
        'all_files': list(dict.fromkeys(carry_files + in_range_files)),
    }


def setup_duckdb_source_access(
    con: duckdb.DuckDBPyConnection,
    *,
    source_paths: list[str] | tuple[str, ...],
) -> None:
    if not any(is_s3_uri(path) for path in source_paths):
        return

    region = (
        os.environ.get('S3_REGION')
        or os.environ.get('AWS_REGION')
        or os.environ.get('AWS_DEFAULT_REGION')
        or 'us-west-2'
    )
    con.execute("SET home_directory='/tmp';")
    con.execute("INSTALL httpfs;")
    con.execute("LOAD httpfs;")
    con.execute(f"SET s3_region='{region}';")
    con.execute("SET s3_use_ssl=true;")


def _schema_rows(files: list[str]) -> list[tuple[str, str]]:
    con = duckdb.connect()
    try:
        setup_duckdb_source_access(con, source_paths=files)
        rows = con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({_file_list_sql(files)}, union_by_name=true)"
        ).fetchall()
    finally:
        con.close()
    return [(row[0], row[1]) for row in rows]


def _required_columns(
    context: ManualSqlContext,
    available_columns: list[str],
) -> list[str]:
    query_spec = context.query_spec
    required = list(context.dataset_spec.pk_columns)
    for column in (
        context.dataset_spec.time_column,
        query_spec.selection_column,
        query_spec.secondary_condition_column,
        query_spec.group_column,
        query_spec.aggregation_value_column,
        *context.dataset_spec.sentinel_columns,
        'Ceased',
    ):
        if column in available_columns and column not in required:
            required.append(column)
    return required


def _filter_sql(column: str, values: tuple[str, ...]) -> str:
    if not values:
        return ''
    value_list = ', '.join(_quote_literal(value) for value in values)
    return f" AND {_quote_identifier(column)} IN ({value_list})"


def _render_condition(column: str, threshold: float, op: str) -> str:
    if op not in {'lt', 'gt', 'le', 'ge', 'eq'}:
        raise ValueError(f"Unknown op: {op}")
    operator = {
        'lt': '<',
        'gt': '>',
        'le': '<=',
        'ge': '>=',
        'eq': '=',
    }[op]
    return f"{_quote_identifier(column)} {operator} {repr(threshold)}"


def _render_select_list(columns: list[str]) -> str:
    return ', '.join(_quote_identifier(column) for column in columns)


def _render_source_expr(files: list[str], schema_expr: str) -> str:
    if files:
        return f"read_parquet({_file_list_sql(files)}, union_by_name=true)"
    return f"(SELECT * FROM {schema_expr} WHERE 1=0)"


def _period_start_timestamp_literal(path: str) -> str:
    name = os.path.basename(path)
    token = name.removesuffix('_AP.parquet').removesuffix('.parquet')
    if len(token) == 7:
        return _timestamp_literal(token + '-01')
    return _timestamp_literal(token)


def _render_source_union_with_priority(
    files: list[tuple[str, int, str | None]],
    *,
    schema_expr: str,
    quoted_time: str,
    projected_sql: str,
    projected_columns: list[str] | None = None,
    schema_types: dict[str, str] | None = None,
) -> str:
    def _projected_sql_for_path(path: str) -> str:
        if projected_columns is None or schema_types is None:
            return projected_sql
        path_columns = {name for name, _ in _schema_rows([path])}
        items: list[str] = []
        for column in projected_columns:
            quoted = _quote_identifier(column)
            if column in path_columns:
                items.append(quoted)
            else:
                duck_type = schema_types.get(column, "VARCHAR")
                items.append(f"CAST(NULL AS {duck_type}) AS {quoted}")
        return ', '.join(items)

    if not files:
        return f"""
SELECT
    CAST({quoted_time} AS TIMESTAMP) AS {quoted_time},
    {projected_sql},
    0 AS _vivace_source_priority
FROM (SELECT * FROM {schema_expr} WHERE 1=0)
""".strip()

    selects: list[str] = []
    for path, source_priority, time_override in files:
        time_expr = time_override or f"CAST({quoted_time} AS TIMESTAMP)"
        path_projected_sql = _projected_sql_for_path(path)
        selects.append(
            f"""
SELECT
    {time_expr} AS {quoted_time},
    {path_projected_sql},
    {source_priority} AS _vivace_source_priority
FROM read_parquet({_file_list_sql([path])}, union_by_name=true)
""".strip()
        )
    return "\nUNION ALL\n".join(selects)


def _render_interval_sql(
    context: ManualSqlContext,
    *,
    mutations: ManualSqlMutationConfig,
    include_ceased: bool,
    filter_sentinels: bool,
    order_output: bool = True,
) -> tuple[str, list[str]]:
    carry_files, _, schema_files = _existing_source_files(context)
    in_range_anchor_files = [
        path for path in context.in_range_anchor_files if path_exists(path)
    ]
    in_range_cp_files = [
        path for path in context.in_range_cp_files if path_exists(path)
    ]
    schema_rows = _schema_rows(schema_files)
    available_columns = [name for name, _ in schema_rows]
    schema_types = {name: dtype for name, dtype in schema_rows}
    selected_columns = _required_columns(context, available_columns)
    projected_columns = [column for column in selected_columns if column != context.dataset_spec.time_column]

    schema_expr = f"read_parquet({_file_list_sql(schema_files)}, union_by_name=true)"
    time_col = context.dataset_spec.time_column
    quoted_time = _quote_identifier(time_col)
    pk_columns = list(context.dataset_spec.pk_columns)
    projected_sql = _render_select_list(projected_columns)
    carry_source_files: list[tuple[str, int, str | None]] = []
    if context.anchor_file in carry_files:
        carry_source_files.append((context.anchor_file, 0, None))
    if context.carry_in_cp_file in carry_files:
        carry_source_files.append((context.carry_in_cp_file, 1, None))
    in_range_source_files = [
        (path, 0, _period_start_timestamp_literal(path))
        for path in in_range_anchor_files
    ] + [
        (path, 1, None)
        for path in in_range_cp_files
    ]
    carry_source_sql = _render_source_union_with_priority(
        carry_source_files,
        schema_expr=schema_expr,
        quoted_time=quoted_time,
        projected_sql=projected_sql,
        projected_columns=projected_columns,
        schema_types=schema_types,
    )
    in_range_source_sql = _render_source_union_with_priority(
        in_range_source_files,
        schema_expr=schema_expr,
        quoted_time=quoted_time,
        projected_sql=projected_sql,
        projected_columns=projected_columns,
        schema_types=schema_types,
    )
    carry_filters = (
        _filter_sql(context.dataset_spec.instance_type_column, context.instance_types)
        + _filter_sql(context.dataset_spec.region_column, context.regions)
    )
    in_range_filters = carry_filters

    base_ctes = render_base_ctes(context, mutations=mutations)
    boundary_predicate = base_ctes['boundary_predicate'].replace('Time', quoted_time)

    sentinel_predicates: list[str] = []
    if filter_sentinels:
        for column in context.dataset_spec.sentinel_columns:
            if column in projected_columns:
                sentinel_predicates.append(
                    f"({_quote_identifier(column)} IS NULL OR {_quote_identifier(column)} <> -1)"
                )

    interval_predicates: list[str] = []
    if not include_ceased and 'Ceased' in projected_columns:
        interval_predicates.append('("Ceased" IS NULL OR NOT "Ceased")')
    interval_predicates.extend(sentinel_predicates)

    interval_where_sql = ''
    if interval_predicates:
        interval_where_sql = 'WHERE ' + ' AND '.join(interval_predicates)

    partition_by_pk = ', '.join(_quote_identifier(column) for column in pk_columns)
    selected_with_time = ', '.join(
        [_quote_identifier(time_col)] + [_quote_identifier(column) for column in projected_columns]
    )
    selected_with_priority = selected_with_time + ', _vivace_source_priority'
    non_pk_projection = [
        _quote_identifier(column) for column in projected_columns if column not in pk_columns
    ]
    interval_select_items = [
        partition_by_pk,
        f'{quoted_time} AS "From"',
        'COALESCE("NextTime", end_ts) AS "To"',
        *non_pk_projection,
    ]

    order_by_sql = ''
    if order_output:
        order_by_sql = (
            f'ORDER BY {", ".join(_quote_identifier(column) for column in pk_columns)}, "From"'
        )

    sql = f"""
WITH params AS (
    SELECT
        {_timestamp_literal(context.start)} AS start_ts,
        {_timestamp_literal(context.end)} AS end_ts
	),
	carry_source AS (
	    {carry_source_sql}
	),
	in_range_source AS (
	    {in_range_source_sql}
	),
	carry_filtered AS (
	    SELECT {selected_with_priority}
	    FROM carry_source, params
	    WHERE {base_ctes['carry_in_predicate'].replace('Time', quoted_time)}
	    {carry_filters}
),
carry_ranked AS (
    SELECT
	        *,
	        ROW_NUMBER() OVER (
	            PARTITION BY {partition_by_pk}
	            ORDER BY {quoted_time} DESC, _vivace_source_priority DESC
	        ) AS _rn
	    FROM carry_filtered
	),
	carry_in AS (
	    SELECT
	        start_ts AS {quoted_time},
	        {projected_sql},
	        1 AS _vivace_source_priority
	    FROM carry_ranked, params
	    WHERE _rn = 1
	      AND {base_ctes['carry_in_enabled']}
	),
	in_range AS (
	    SELECT {selected_with_priority}
	    FROM in_range_source, params
	    WHERE {boundary_predicate}
	    {in_range_filters}
	),
	timeline AS (
	    SELECT {selected_with_priority} FROM carry_in
	    UNION ALL
	    SELECT {selected_with_priority} FROM in_range
	),
	ordered AS (
	    SELECT
	        *,
	        LEAD({quoted_time}) OVER (
	            PARTITION BY {partition_by_pk}
	            ORDER BY {quoted_time}, _vivace_source_priority
	        ) AS "NextTime"
	    FROM timeline
	),
intervals_raw AS (
    SELECT
        {', '.join(interval_select_items)}
    FROM ordered, params
    WHERE {quoted_time} < COALESCE("NextTime", end_ts)
),
intervals AS (
    SELECT *
    FROM intervals_raw
    {interval_where_sql}
)
SELECT *
FROM intervals
{order_by_sql}
"""
    return sql.strip(), projected_columns


def render_manual_query_sql(
    context: ManualSqlContext,
    query: str,
    *,
    mutations: ManualSqlMutationConfig | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
) -> str:
    """Render the DuckDB SQL for one manual baseline query."""
    query_name = query.lower()
    if query_name not in SUPPORTED_QUERIES:
        available = ', '.join(sorted(SUPPORTED_QUERIES))
        raise ValueError(f"Unsupported manual SQL query: {query}. Available: {available}")

    mutations = mutations or ManualSqlMutationConfig()
    interval_sql, _ = _render_interval_sql(
        context,
        mutations=mutations,
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
    )
    if query_name == 'intervals':
        return interval_sql
    return render_interval_query_sql(
        context.query_spec,
        list(context.dataset_spec.pk_columns),
        query_name,
        intervals_source_sql=f"(\n{interval_sql}\n)",
        mutations=mutations,
    )


def render_interval_query_sql(
    query_spec: QuerySpec,
    pk_columns: list[str],
    query: str,
    *,
    intervals_source_sql: str = 'intervals',
    mutations: ManualSqlMutationConfig | None = None,
) -> str:
    """Render one SQL query against an already materialized interval source."""
    query_name = query.lower()
    if query_name not in SUPPORTED_QUERIES:
        available = ', '.join(sorted(SUPPORTED_QUERIES))
        raise ValueError(f"Unsupported interval query: {query}. Available: {available}")

    pk_columns = list(pk_columns)
    pk_sql = ', '.join(_quote_identifier(column) for column in pk_columns)
    mutations = mutations or ManualSqlMutationConfig()

    if query_name == 'intervals':
        return f"""
SELECT *
FROM {intervals_source_sql}
ORDER BY {pk_sql}, "From"
""".strip()

    if query_name == 'q1':
        predicate = _render_condition(
            query_spec.selection_column,
            query_spec.selection_threshold,
            query_spec.selection_op,
        )
        return f"""
WITH intervals AS (
    SELECT * FROM {intervals_source_sql}
)
SELECT {pk_sql}, "From", "To"
FROM intervals
WHERE {predicate}
ORDER BY {pk_sql}, "From"
""".strip()

    if query_name == 'q2':
        duration_s = """(date_diff('microseconds', "From", "To") / 1000000.0)"""
        if mutations.duration_weighted:
            value_expr = (
                f"(SUM({_quote_identifier(query_spec.aggregation_value_column)} * {duration_s}) "
                f"/ NULLIF(SUM({duration_s}), 0))"
            )
        else:
            value_expr = f"AVG({_quote_identifier(query_spec.aggregation_value_column)})"
        return f"""
WITH intervals AS (
    SELECT * FROM {intervals_source_sql}
)
SELECT
    {_quote_identifier(query_spec.group_column)},
    {value_expr} AS {_quote_identifier(f'twa_{query_spec.aggregation_value_column}')},
    SUM({duration_s}) AS "total_duration_s",
    MIN({_quote_identifier(query_spec.aggregation_value_column)}) AS {_quote_identifier(f'min_{query_spec.aggregation_value_column}')},
    MAX({_quote_identifier(query_spec.aggregation_value_column)}) AS {_quote_identifier(f'max_{query_spec.aggregation_value_column}')},
    COUNT(*) AS "interval_count"
FROM intervals
WHERE {_quote_identifier(query_spec.aggregation_value_column)} IS NOT NULL
  AND {duration_s} > 0
GROUP BY {_quote_identifier(query_spec.group_column)}
ORDER BY {_quote_identifier(query_spec.group_column)}
""".strip()

    if query_name == 'q3_u':
        predicate_a = _render_condition(
            query_spec.selection_column,
            query_spec.selection_threshold,
            query_spec.selection_op,
        )
        predicate_b = _render_condition(
            query_spec.secondary_condition_column,
            query_spec.secondary_condition_threshold,
            query_spec.secondary_condition_op,
        )
        filtered_sql = f"""
WITH intervals AS (
    SELECT * FROM {intervals_source_sql}
),
filtered AS (
    SELECT {pk_sql}, "From", "To"
    FROM intervals
    WHERE ({predicate_a}) OR ({predicate_b})
)
"""
        if not mutations.coalesce_union:
            return (
                filtered_sql
                + f"""
SELECT {pk_sql}, "From", "To"
FROM filtered
ORDER BY {pk_sql}, "From"
""".strip()
            )
        return (
            filtered_sql
            + f"""
, ordered AS (
    SELECT
        *,
        LAG("To") OVER (
            PARTITION BY {pk_sql}
            ORDER BY "From", "To"
        ) AS _prev_to
    FROM filtered
),
grouped AS (
    SELECT
        *,
        SUM(
            CASE
                WHEN _prev_to IS NULL OR "From" <> _prev_to THEN 1
                ELSE 0
            END
        ) OVER (
            PARTITION BY {pk_sql}
            ORDER BY "From", "To"
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS _group_id
    FROM ordered
)
SELECT
    {pk_sql},
    MIN("From") AS "From",
    MAX("To") AS "To"
FROM grouped
GROUP BY {pk_sql}, _group_id
ORDER BY {pk_sql}, "From"
""".strip()
        )

    predicate = _render_condition(
        query_spec.aggregation_value_column,
        query_spec.aggregation_value_threshold,
        query_spec.aggregation_value_op,
    )
    group_col = _quote_identifier(query_spec.group_column)
    threshold = query_spec.count_threshold
    q6_prefix = f"""
WITH intervals AS (
    SELECT * FROM {intervals_source_sql}
),
filtered AS (
    SELECT {group_col}, "From", "To"
    FROM intervals
    WHERE {predicate}
),
events AS (
    SELECT {group_col}, "From" AS "Time", 1 AS delta FROM filtered
    UNION ALL
    SELECT {group_col}, "To" AS "Time", -1 AS delta FROM filtered
),
collapsed AS (
    SELECT {group_col}, "Time", SUM(delta) AS delta
    FROM events
    GROUP BY {group_col}, "Time"
),
count_timeline_raw AS (
    SELECT
        {group_col},
        "Time",
        SUM(delta) OVER (
            PARTITION BY {group_col}
            ORDER BY "Time"
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS count,
        LEAD("Time") OVER (
            PARTITION BY {group_col}
            ORDER BY "Time"
        ) AS "NextTime"
    FROM collapsed
),
count_timeline AS (
    SELECT
        {group_col},
        "Time" AS "From",
        "NextTime" AS "To",
        CAST(count AS BIGINT) AS count
    FROM count_timeline_raw
    WHERE "NextTime" IS NOT NULL
      AND "Time" < "NextTime"
)
"""
    if query_name == 'q4_full':
        if not mutations.coalesce_union:
            return (
                q6_prefix
                + f"""
SELECT {group_col}, "From", "To", count
FROM count_timeline
ORDER BY {group_col}, "From"
""".strip()
            )
        return (
            q6_prefix
            + f"""
, ordered AS (
    SELECT
        *,
        LAG("To") OVER (
            PARTITION BY {group_col}
            ORDER BY "From", "To"
        ) AS _prev_to,
        LAG(count) OVER (
            PARTITION BY {group_col}
            ORDER BY "From", "To"
        ) AS _prev_count
    FROM count_timeline
),
grouped AS (
    SELECT
        *,
        SUM(
            CASE
                WHEN _prev_to IS NULL OR "From" <> _prev_to OR count <> _prev_count THEN 1
                ELSE 0
            END
        ) OVER (
            PARTITION BY {group_col}
            ORDER BY "From", "To"
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS _group_id
    FROM ordered
)
SELECT
    {group_col},
    MIN("From") AS "From",
    MAX("To") AS "To",
    MIN(count) AS count
FROM grouped
GROUP BY {group_col}, _group_id
ORDER BY {group_col}, "From"
""".strip()
        )

    q6_prefix += f"""
, above AS (
    SELECT *
    FROM count_timeline
    WHERE count > {threshold}
)
"""
    if not mutations.coalesce_union:
        return (
            q6_prefix
            + f"""
SELECT {group_col}, "From", "To", count
FROM above
ORDER BY {group_col}, "From"
""".strip()
        )
    return (
        q6_prefix
        + f"""
, ordered AS (
    SELECT
        *,
        LAG("To") OVER (
            PARTITION BY {group_col}
            ORDER BY "From", "To"
        ) AS _prev_to,
        LAG(count) OVER (
            PARTITION BY {group_col}
            ORDER BY "From", "To"
        ) AS _prev_count
    FROM above
),
grouped AS (
    SELECT
        *,
        SUM(
            CASE
                WHEN _prev_to IS NULL OR "From" <> _prev_to OR count <> _prev_count THEN 1
                ELSE 0
            END
        ) OVER (
            PARTITION BY {group_col}
            ORDER BY "From", "To"
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS _group_id
    FROM ordered
)
SELECT
    {group_col},
    MIN("From") AS "From",
    MAX("To") AS "To",
    MIN(count) AS count
FROM grouped
GROUP BY {group_col}, _group_id
ORDER BY {group_col}, "From"
""".strip()
    )


def _normalize_time_columns(df: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    expressions: list[pl.Expr] = []
    for column in columns:
        if column not in df.columns:
            continue
        dtype = df.schema[column]
        if isinstance(dtype, pl.Datetime):
            if dtype.time_zone is None:
                expressions.append(pl.col(column).dt.replace_time_zone('UTC'))
            elif dtype.time_zone != 'UTC':
                expressions.append(pl.col(column).dt.convert_time_zone('UTC'))
    if expressions:
        df = df.with_columns(expressions)
    return df


def _sort_result_for_query(
    result: pl.DataFrame,
    query: str,
    *,
    pk_columns: list[str],
    group_column: str,
) -> pl.DataFrame:
    query_name = query.lower()
    if query_name == 'intervals':
        sort_columns = pk_columns + ['From']
    elif query_name in {'q1', 'q3_u'}:
        sort_columns = pk_columns + ['From']
        result = result.select(sort_columns[:-1] + ['From', 'To'])
    elif query_name == 'q2':
        sort_columns = [group_column]
    else:
        sort_columns = [group_column, 'From']

    if all(column in result.columns for column in sort_columns):
        result = result.sort(sort_columns)
    return result


def execute_sql_on_connection(
    con: duckdb.DuckDBPyConnection,
    context: ManualSqlContext,
    query: str,
    sql: str,
) -> pl.DataFrame:
    """Execute one SQL statement and normalize the result to the benchmark contract."""
    cursor = con.execute(sql)
    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description]
    result = pl.DataFrame(rows, schema=columns, orient='row') if columns else pl.DataFrame()
    result = _normalize_time_columns(result, ['From', 'To'])
    return _sort_result_for_query(
        result,
        query,
        pk_columns=list(context.dataset_spec.pk_columns),
        group_column=context.query_spec.group_column,
    )


def _render_interval_relation_query_sql(
    context: ManualSqlContext,
    query: str,
    *,
    relation_name: str,
    mutations: ManualSqlMutationConfig | None = None,
) -> str:
    return render_interval_query_sql(
        context.query_spec,
        list(context.dataset_spec.pk_columns),
        query,
        intervals_source_sql=_quote_identifier(relation_name),
        mutations=mutations,
    )


def _execute_interval_queries_on_connection(
    con: duckdb.DuckDBPyConnection,
    context: ManualSqlContext,
    queries: list[str] | tuple[str, ...],
    *,
    relation_name: str,
    mutations: ManualSqlMutationConfig | None = None,
    collect_timings: bool = False,
) -> tuple[dict[str, pl.DataFrame], dict[str, float]]:
    results: dict[str, pl.DataFrame] = {}
    timings: dict[str, float] = {}
    for query in queries:
        sql = _render_interval_relation_query_sql(
            context,
            query,
            relation_name=relation_name,
            mutations=mutations,
        )
        if collect_timings:
            t0 = time.perf_counter()
            results[query] = execute_sql_on_connection(con, context, query, sql)
            timings[query] = time.perf_counter() - t0
        else:
            results[query] = execute_sql_on_connection(con, context, query, sql)
    return results, timings


def execute_manual_sql_query(
    context: ManualSqlContext,
    query: str,
    *,
    mutations: ManualSqlMutationConfig | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
) -> pl.DataFrame:
    """Execute one manual SQL baseline query in DuckDB and return Polars output."""
    sql = render_manual_query_sql(
        context,
        query,
        mutations=mutations,
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
    )
    con = duckdb.connect()
    try:
        setup_duckdb_source_access(con, source_paths=manual_sql_source_files(context)['all_files'])
        result = execute_sql_on_connection(con, context, query, sql)
    finally:
        con.close()
    return result


def materialize_manual_sql_intervals(
    con: duckdb.DuckDBPyConnection,
    context: ManualSqlContext,
    *,
    relation_name: str = 'manual_sql_intervals',
    mutations: ManualSqlMutationConfig | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
) -> str:
    """Materialize exact CP/AP-derived intervals into a DuckDB temp table."""
    interval_sql, _ = _render_interval_sql(
        context,
        mutations=mutations or ManualSqlMutationConfig(),
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
        order_output=False,
    )
    quoted_relation = _quote_identifier(relation_name)
    con.execute(f'DROP TABLE IF EXISTS {quoted_relation}')
    setup_duckdb_source_access(con, source_paths=manual_sql_source_files(context)['all_files'])
    con.execute(f'CREATE TEMP TABLE {quoted_relation} AS {interval_sql}')
    return relation_name


def execute_materialized_manual_sql_query(
    context: ManualSqlContext,
    query: str,
    *,
    relation_name: str = 'manual_sql_intervals',
    mutations: ManualSqlMutationConfig | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
) -> pl.DataFrame:
    """Execute one query after materializing exact intervals inside DuckDB."""
    return execute_materialized_manual_sql_queries(
        context,
        (query,),
        relation_name=relation_name,
        mutations=mutations,
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
    )[query]


def execute_materialized_manual_sql_queries(
    context: ManualSqlContext,
    queries: list[str] | tuple[str, ...],
    *,
    relation_name: str = 'manual_sql_intervals',
    mutations: ManualSqlMutationConfig | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
) -> dict[str, pl.DataFrame]:
    """Execute multiple queries against one DuckDB temp table of exact intervals."""
    con = duckdb.connect()
    try:
        materialize_manual_sql_intervals(
            con,
            context,
            relation_name=relation_name,
            mutations=mutations,
            include_ceased=include_ceased,
            filter_sentinels=filter_sentinels,
        )
        results, _ = _execute_interval_queries_on_connection(
            con,
            context,
            queries,
            relation_name=relation_name,
            mutations=mutations,
        )
        return results
    finally:
        con.close()


def execute_materialized_manual_sql_queries_timed(
    context: ManualSqlContext,
    queries: list[str] | tuple[str, ...],
    *,
    relation_name: str = 'manual_sql_intervals',
    mutations: ManualSqlMutationConfig | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
) -> tuple[dict[str, pl.DataFrame], dict[str, float], float]:
    """Execute multiple queries after one exact DuckDB temp-table materialization."""
    con = duckdb.connect()
    try:
        setup_start = time.perf_counter()
        materialize_manual_sql_intervals(
            con,
            context,
            relation_name=relation_name,
            mutations=mutations,
            include_ceased=include_ceased,
            filter_sentinels=filter_sentinels,
        )
        setup_time = time.perf_counter() - setup_start
        results, timings = _execute_interval_queries_on_connection(
            con,
            context,
            queries,
            relation_name=relation_name,
            mutations=mutations,
            collect_timings=True,
        )
        return results, timings, setup_time
    finally:
        con.close()


def execute_materialized_interval_query(
    context: ManualSqlContext,
    intervals: pl.DataFrame,
    query: str,
    *,
    relation_name: str = 'materialized_intervals',
    mutations: ManualSqlMutationConfig | None = None,
) -> pl.DataFrame:
    """Execute a query against an already materialized interval relation in DuckDB."""
    con = duckdb.connect()
    try:
        con.register(relation_name, intervals.to_arrow())
        sql = _render_interval_relation_query_sql(
            context,
            query,
            relation_name=relation_name,
            mutations=mutations,
        )
        result = execute_sql_on_connection(con, context, query, sql)
        con.unregister(relation_name)
    finally:
        con.close()
    return result


def execute_materialized_interval_queries(
    context: ManualSqlContext,
    intervals: pl.DataFrame,
    queries: list[str] | tuple[str, ...],
    *,
    relation_name: str = 'materialized_intervals',
    mutations: ManualSqlMutationConfig | None = None,
) -> dict[str, pl.DataFrame]:
    """Execute multiple queries against one registered materialized interval relation."""
    con = duckdb.connect()
    try:
        con.register(relation_name, intervals.to_arrow())
        results, _ = _execute_interval_queries_on_connection(
            con,
            context,
            queries,
            relation_name=relation_name,
            mutations=mutations,
        )
        con.unregister(relation_name)
        return results
    finally:
        con.close()


def execute_materialized_interval_queries_timed(
    context: ManualSqlContext,
    intervals: pl.DataFrame,
    queries: list[str] | tuple[str, ...],
    *,
    relation_name: str = 'materialized_intervals',
    mutations: ManualSqlMutationConfig | None = None,
) -> tuple[dict[str, pl.DataFrame], dict[str, float], float]:
    """Execute multiple queries against one registered relation and return per-query times."""
    con = duckdb.connect()
    try:
        setup_start = time.perf_counter()
        arrow_table = intervals.to_arrow()
        con.register(relation_name, arrow_table)
        setup_time = time.perf_counter() - setup_start
        results, timings = _execute_interval_queries_on_connection(
            con,
            context,
            queries,
            relation_name=relation_name,
            mutations=mutations,
            collect_timings=True,
        )
        con.unregister(relation_name)
        return results, timings, setup_time
    finally:
        con.close()


def build_manual_sql_intervals(
    context: ManualSqlContext,
    *,
    mutations: ManualSqlMutationConfig | None = None,
    include_ceased: bool = False,
    filter_sentinels: bool = True,
) -> pl.DataFrame:
    """Execute the manual CP/AP SQL interval reconstruction path."""
    return execute_manual_sql_query(
        context,
        'intervals',
        mutations=mutations,
        include_ceased=include_ceased,
        filter_sentinels=filter_sentinels,
    )


__all__ = [
    'ManualSqlContext',
    'ManualSqlMutationConfig',
    'SUPPORTED_QUERIES',
    'build_contract_notes',
    'build_manual_sql_context',
    'build_manual_sql_intervals',
    'execute_materialized_manual_sql_query',
    'execute_materialized_manual_sql_queries',
    'execute_materialized_manual_sql_queries_timed',
    'execute_materialized_interval_query',
    'execute_materialized_interval_queries',
    'execute_materialized_interval_queries_timed',
    'execute_manual_sql_query',
    'execute_sql_on_connection',
    'manual_sql_source_files',
    'materialize_manual_sql_intervals',
    'render_interval_query_sql',
    'render_base_ctes',
    'render_manual_query_sql',
    'render_source_union_sql',
    'setup_duckdb_source_access',
]
