"""Mutation definitions and execution helpers for Experiment 2B."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import polars as pl

from vivace_olap.baselines.manual_sql_baseline import (
    ManualSqlContext,
    ManualSqlMutationConfig,
    execute_manual_sql_query,
    render_manual_query_sql,
)


@dataclass(frozen=True)
class MutationSpec:
    id: str
    description: str
    affected_queries: tuple[str, ...]
    body_priority: str


MUTATION_SPECS: dict[str, MutationSpec] = {
    'M1': MutationSpec(
        id='M1',
        description='omit last-known-state carry-in reconstruction',
        affected_queries=('q1', 'q2', 'q3_u', 'q4', 'q4_full'),
        body_priority='body',
    ),
    'M2': MutationSpec(
        id='M2',
        description='strict-before carry-in at the query start boundary',
        affected_queries=('q1', 'q3_u', 'q4', 'q4_full'),
        body_priority='conditional',
    ),
    'M3': MutationSpec(
        id='M3',
        description='UNION ALL the predicate branches for Q4 without overlap normalization',
        affected_queries=('q3_u',),
        body_priority='appendix',
    ),
    'M4': MutationSpec(
        id='M4',
        description='replace duration-weighted aggregate with plain AVG',
        affected_queries=('q2',),
        body_priority='body',
    ),
}


def supported_mutations(include_appendix: bool = False) -> tuple[str, ...]:
    """Return the default mutation set for fragility studies."""
    if include_appendix:
        return tuple(MUTATION_SPECS.keys())
    return tuple(
        mutation_id for mutation_id, spec in MUTATION_SPECS.items()
        if spec.body_priority != 'appendix'
    )


def execute_manual_sql_mutation(
    context: ManualSqlContext,
    mutation_id: str,
    query: str,
) -> pl.DataFrame:
    """Execute one mutation/query pair and return the mutated result."""
    sql = render_manual_sql_mutation_sql(context, mutation_id, query)
    con = duckdb.connect()
    try:
        result = con.execute(sql).pl()
    finally:
        con.close()

    if result.height == 0:
        return result
    return result.with_columns(
        *[
            pl.col(column).dt.replace_time_zone('UTC')
            for column in ('From', 'To')
            if column in result.columns and isinstance(result.schema[column], pl.Datetime)
            and result.schema[column].time_zone is None
        ]
    ).sort(
        (
            list(context.dataset_spec.pk_columns) + ['From']
            if query.lower() in {'q1', 'q3_u', 'intervals'}
            else [context.query_spec.group_column, 'From']
            if query.lower() in {'q4', 'q4_full'}
            else [context.query_spec.group_column]
        )
    )


def render_manual_sql_mutation_sql(
    context: ManualSqlContext,
    mutation_id: str,
    query: str,
) -> str:
    """Render the SQL for one mutation/query pair without executing it."""
    spec = MUTATION_SPECS.get(mutation_id)
    if spec is None:
        available = ', '.join(sorted(MUTATION_SPECS))
        raise ValueError(f"Unknown mutation: {mutation_id}. Available: {available}")
    if query not in spec.affected_queries:
        raise ValueError(f"Mutation {mutation_id} does not apply to query {query}")

    if mutation_id == 'M3':
        if query != 'q3_u':
            raise ValueError("M3 is defined only for q3_u")
        return _render_m3_q4_sql(context)

    mutations = {
        'M1': ManualSqlMutationConfig(include_carry_in=False),
        'M2': ManualSqlMutationConfig(carry_in_inclusive=False),
        'M4': ManualSqlMutationConfig(duration_weighted=False),
    }[mutation_id]
    return render_manual_query_sql(context, query, mutations=mutations)


def _render_m3_q4_sql(context: ManualSqlContext) -> str:
    """Render the overlap-prone Q4 mutant without union normalization."""
    interval_sql = render_manual_query_sql(context, 'intervals')
    pk_columns = list(context.dataset_spec.pk_columns)
    pk_sql = ', '.join(f'"{column}"' for column in pk_columns)
    query_spec = context.query_spec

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
    sql = f"""
WITH intervals AS (
    {interval_sql}
),
branch_a AS (
    SELECT {pk_sql}, "From", "To"
    FROM intervals
    WHERE {predicate_a}
),
branch_b AS (
    SELECT {pk_sql}, "From", "To"
    FROM intervals
    WHERE {predicate_b}
)
SELECT {pk_sql}, "From", "To"
FROM branch_a
UNION ALL
SELECT {pk_sql}, "From", "To"
FROM branch_b
ORDER BY {pk_sql}, "From"
"""
    return sql


def _render_condition(column: str, threshold: float, op: str) -> str:
    operator = {
        'lt': '<',
        'gt': '>',
        'le': '<=',
        'ge': '>=',
        'eq': '=',
    }.get(op)
    if operator is None:
        raise ValueError(f"Unknown op: {op}")
    return f'"{column}" {operator} {repr(threshold)}'


__all__ = [
    'MUTATION_SPECS',
    'MutationSpec',
    'execute_manual_sql_mutation',
    'render_manual_sql_mutation_sql',
    'supported_mutations',
]
