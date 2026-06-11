"""Vivace temporal OLAP: interval-history representation for temporal analytics."""

from __future__ import annotations


_LAZY_EXPORTS = {
    "DatasetSpec": ("vivace_olap.core.config", "DatasetSpec"),
    "QuerySpec": ("vivace_olap.core.config", "QuerySpec"),
    "get_dataset_spec": ("vivace_olap.core.config", "get_dataset_spec"),
    "get_query_spec": ("vivace_olap.core.config", "get_query_spec"),
    "build_intervals": ("vivace_olap.core.interval", "build_intervals"),
    "count_timeline_from_intervals": ("vivace_olap.core.queries", "count_timeline_from_intervals"),
    "q1_predicate_windows": ("vivace_olap.core.queries", "q1_predicate_windows"),
    "q2_duration_weighted_aggregation": ("vivace_olap.core.queries", "q2_duration_weighted_aggregation"),
    "q3_i_intersection_windows": ("vivace_olap.core.queries", "q3_i_intersection_windows"),
    "q3_u_union_windows": ("vivace_olap.core.queries", "q3_u_union_windows"),
    "q3_d_difference_windows": ("vivace_olap.core.queries", "q3_d_difference_windows"),
    "q4_count_timeline": ("vivace_olap.core.queries", "q4_count_timeline"),
    "threshold_count_timeline": ("vivace_olap.core.queries", "threshold_count_timeline"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module 'vivace_olap' has no attribute {name!r}")
    module_name, attribute_name = _LAZY_EXPORTS[name]
    from importlib import import_module

    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


__all__ = list(_LAZY_EXPORTS)
