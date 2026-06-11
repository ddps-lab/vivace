"""Physical basis replay evaluators for AP-seeded transition carriers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import polars as pl

from vivace_olap.carriers.sinks import WindowFilterSink
from vivace_olap.planner.physical import basis_replay_expected_dispatch_plan


DataFrameWithMetrics = tuple[pl.DataFrame, dict[str, Any]]


def basis_evaluator_key_for_strategy(query_name: str, query_strategy: str | None) -> str | None:
    """Resolve legacy replay strategy names to basis evaluator keys."""
    if query_strategy in {
        "predicate_window_from_boundary_basis",
        "boolean_window_from_boundary_basis",
        "duration_additive_partial",
        "bucketed_duration_additive_partial",
        "count_threshold_from_boundary_basis",
    }:
        return query_strategy
    if query_strategy == "window_from_observable_basis":
        if query_name == "q1":
            return "predicate_window_from_boundary_basis"
        if query_name in {"q3_i", "q3_u", "q3_d"}:
            return "boolean_window_from_boundary_basis"
        if query_name == "q2":
            return "duration_additive_partial"
        if query_name == "q4":
            return "count_threshold_from_boundary_basis"
    return None


@dataclass
class BasisReplayEvaluator:
    """Evaluate typed basis replay sinks over a materialized basis carrier.

    The evaluator owns the operator/sink dispatch. Replay orchestration still
    supplies loading, coalescing, and Q4 finalization callbacks so this is a
    behavior-preserving step toward a full physical-node executor.
    """

    basis: pl.LazyFrame
    pk_columns: list[str]
    q2_options: dict[str, Any]
    q4_group_column: str
    q4_count_threshold: int
    q4_threshold_pushdown: bool
    q4_lazy_count_threshold: int | None
    q4_can_reuse_q1: bool
    carriers: dict[str, pl.DataFrame]
    collect_carrier: Callable[[pl.LazyFrame], pl.DataFrame]
    coalesce_window_frame: Callable[[str, pl.DataFrame], tuple[pl.DataFrame, float, str]]
    q2_basis_partials_lazy: Callable[..., pl.LazyFrame]
    count_step_lazy: Callable[..., pl.LazyFrame]
    compute_q4_from_q1_frame: Callable[..., DataFrameWithMetrics]
    finalize_q4_count_frame: Callable[..., tuple[pl.DataFrame, float, dict[str, Any]]]

    def evaluate_physical_visit(self, query_name: str, physical_visit: dict[str, Any]) -> DataFrameWithMetrics:
        """Evaluate a basis replay query from a typed physical visit artifact."""
        evaluator_key = self._validated_evaluator_key(query_name, physical_visit)
        frame, metrics = self.evaluate(query_name, evaluator_key)
        metrics["physical_dispatch_validated"] = True
        metrics["physical_dispatch_sink_ids"] = list(physical_visit.get("sink_ids", ()))
        metrics["physical_dispatch_required_carriers"] = list(
            (physical_visit.get("dispatch_plan") or {}).get("required_carriers", ())
        )
        return frame, metrics

    def evaluate(self, query_name: str, evaluator_key: str) -> DataFrameWithMetrics:
        if evaluator_key == "predicate_window_from_boundary_basis":
            return self._predicate_window_from_basis(query_name)
        if evaluator_key == "boolean_window_from_boundary_basis":
            return self._boolean_window_from_basis(query_name)
        if evaluator_key in {"duration_additive_partial", "bucketed_duration_additive_partial"}:
            return self._duration_partial_from_basis(query_name)
        if evaluator_key == "count_threshold_from_boundary_basis":
            return self._count_threshold_from_basis(query_name)
        raise ValueError(f"Unsupported basis replay evaluator key: {evaluator_key}")

    def _validated_evaluator_key(self, query_name: str, physical_visit: dict[str, Any]) -> str:
        if physical_visit.get("status") != "visited":
            raise ValueError(f"Physical visit for query '{query_name}' is not executable: {physical_visit}")
        evaluator_key = physical_visit.get("evaluator_key")
        if not isinstance(evaluator_key, str) or not evaluator_key:
            raise ValueError(f"Physical visit for query '{query_name}' has no evaluator key: {physical_visit}")
        dispatch_plan = physical_visit.get("dispatch_plan")
        if not isinstance(dispatch_plan, dict):
            raise ValueError(f"Physical visit for query '{query_name}' has no dispatch plan: {physical_visit}")
        if dispatch_plan.get("evaluator_key") != evaluator_key:
            raise ValueError(
                f"Physical visit evaluator mismatch for query '{query_name}': "
                f"visit={evaluator_key}, dispatch_plan={dispatch_plan.get('evaluator_key')}"
            )
        expected_dispatch_plan = basis_replay_expected_dispatch_plan(evaluator_key)
        expected_sink_ids = tuple(expected_dispatch_plan.get("sink_ids") or ())
        actual_sink_ids = tuple(physical_visit.get("sink_ids") or ())
        dispatch_sink_ids = tuple(dispatch_plan.get("sink_ids") or ())
        if actual_sink_ids != expected_sink_ids:
            raise ValueError(
                f"Physical visit sink mismatch for query '{query_name}': "
                f"expected={expected_sink_ids}, actual={actual_sink_ids}"
            )
        if dispatch_sink_ids != expected_sink_ids:
            raise ValueError(
                f"Physical dispatch plan sink mismatch for query '{query_name}': "
                f"expected={expected_sink_ids}, actual={dispatch_sink_ids}"
            )
        expected_required_carriers = tuple(expected_dispatch_plan.get("required_carriers") or ())
        required_carriers = tuple(dispatch_plan.get("required_carriers") or ())
        if required_carriers != expected_required_carriers:
            raise ValueError(
                f"Physical dispatch plan required carrier mismatch for query '{query_name}': "
                f"expected={expected_required_carriers}, actual={required_carriers}"
            )
        return evaluator_key

    def _window_from_basis(self, query_name: str, predicate: pl.Expr) -> DataFrameWithMetrics:
        t0 = perf_counter()
        collect_t0 = perf_counter()
        frame = self.collect_carrier(
            WindowFilterSink(
                predicate=predicate,
                pk_columns=tuple(self.pk_columns),
                select_columns=tuple(self.pk_columns + ["From", "To"]),
            ).apply_lazy(self.basis)
        )
        collect_time = perf_counter() - collect_t0
        before_rows = frame.height
        frame, coalesce_time, strategy = self.coalesce_window_frame(query_name, frame)
        return frame, {
            "time_s": perf_counter() - t0,
            "collect_time_s": collect_time,
            "coalesce_time_s": coalesce_time,
            "rows": frame.height,
            "partial": False,
            "carrier_replay": True,
            "transition_replay": True,
            "transition_basis": True,
            "coalesced": frame.height != before_rows,
            "coalesce_strategy": strategy,
        }

    def _predicate_window_from_basis(self, query_name: str) -> DataFrameWithMetrics:
        if query_name != "q1":
            raise ValueError(f"Predicate-window basis evaluator does not support query '{query_name}'")
        return self._window_from_basis("q1", pl.col("_tr_q1"))

    def _boolean_window_from_basis(self, query_name: str) -> DataFrameWithMetrics:
        if query_name not in {"q3_i", "q3_u", "q3_d"}:
            raise ValueError(f"Boolean-window basis evaluator does not support query '{query_name}'")
        left = pl.col(f"_tr_{query_name}_left")
        right = pl.col(f"_tr_{query_name}_right")
        if query_name == "q3_i":
            predicate = left & right
        elif query_name == "q3_u":
            predicate = left | right
        else:
            predicate = left & ~right
        return self._window_from_basis(query_name, predicate)

    def _duration_partial_from_basis(self, query_name: str) -> DataFrameWithMetrics:
        if query_name != "q2":
            raise ValueError(f"Duration-partial basis evaluator does not support query '{query_name}'")
        t0 = perf_counter()
        q2_basis = self.basis
        if self.q2_options["where"] is not None:
            q2_basis = q2_basis.filter(pl.col("_tr_q2_where"))
        collect_t0 = perf_counter()
        frame = self.collect_carrier(
            self.q2_basis_partials_lazy(
                q2_basis,
                value_column=self.q2_options["value_column"],
                group_columns=self.q2_options["group_columns"],
            )
        )
        return frame, {
            "time_s": perf_counter() - t0,
            "collect_time_s": perf_counter() - collect_t0,
            "coalesce_time_s": 0.0,
            "rows": frame.height,
            "partial": True,
            "carrier_replay": True,
            "transition_replay": True,
            "transition_basis": True,
            "coalesced": False,
        }

    def _count_threshold_from_basis(self, query_name: str) -> DataFrameWithMetrics:
        if query_name != "q4":
            raise ValueError(f"Count-threshold basis evaluator does not support query '{query_name}'")
        if "q1" in self.carriers and self.q4_can_reuse_q1:
            frame, metrics = self.compute_q4_from_q1_frame(
                self.carriers["q1"],
                group_column=self.q4_group_column,
                count_threshold=self.q4_count_threshold,
                threshold_pushdown=self.q4_threshold_pushdown,
                lazy_count_threshold=self.q4_lazy_count_threshold,
            )
            metrics["transition_basis"] = True
            return frame, metrics

        t0 = perf_counter()
        collect_t0 = perf_counter()
        frame = self.collect_carrier(
            self.count_step_lazy(
                self.basis.filter(pl.col("_tr_q4")),
                group_column=self.q4_group_column,
                count_threshold=self.q4_lazy_count_threshold,
            )
        )
        collect_time = perf_counter() - collect_t0
        before_rows = frame.height
        frame, coalesce_time, finalize_metrics = self.finalize_q4_count_frame(
            frame,
            group_column=self.q4_group_column,
            count_threshold=self.q4_count_threshold,
            threshold_pushdown=self.q4_threshold_pushdown,
            prethresholded=self.q4_lazy_count_threshold is not None,
        )
        return frame, {
            "time_s": perf_counter() - t0,
            "collect_time_s": collect_time,
            "coalesce_time_s": coalesce_time,
            "rows": frame.height,
            "partial": True,
            "carrier_replay": True,
            "transition_replay": True,
            "transition_basis": True,
            "coalesced": frame.height != before_rows,
            **finalize_metrics,
        }
