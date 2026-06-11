"""Regret helpers for measured serverless OLAP candidate surfaces."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MeasuredCandidate:
    candidate_id: str
    dataset: str
    start: str
    end: str
    queries: str
    strategy: str
    wall_time_s: float
    cost_usd: float
    exact: bool
    rescue_count: int

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key)
    if value in {None, ""}:
        return default
    return float(value)


def _int(row: dict[str, str], key: str, default: int = 0) -> int:
    value = row.get(key)
    if value in {None, ""}:
        return default
    return int(float(value))


def load_measured_candidates_csv(
    path: str | Path,
    *,
    candidate_column: str = "planner_selected_candidate_ids",
) -> list[MeasuredCandidate]:
    rows: list[MeasuredCandidate] = []
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            exact = int(row.get("exact_runs") or 0) > 0 and int(row.get("ok_runs") or 0) > 0
            selected = row.get(candidate_column) or row.get("planner_selected_candidate_ids") or row.get("case_id") or "unknown"
            rows.append(
                MeasuredCandidate(
                    candidate_id=selected,
                    dataset=row.get("dataset", ""),
                    start=row.get("start", ""),
                    end=row.get("end", ""),
                    queries=row.get("queries", ""),
                    strategy=row.get("chunking_strategy", ""),
                    wall_time_s=_float(row, "remote_wall_p50_s"),
                    cost_usd=_float(row, "query_e2e_actual_usd_p50"),
                    exact=exact,
                    rescue_count=_int(row, "rescue_count_p50"),
                )
            )
    return rows


def regret_against_surface(
    candidates: list[MeasuredCandidate],
    *,
    chosen_candidate_id: str,
    require_exact: bool = True,
    require_no_rescue: bool = True,
) -> dict[str, Any]:
    eligible = [
        candidate
        for candidate in candidates
        if (candidate.exact or not require_exact) and (candidate.rescue_count == 0 or not require_no_rescue)
    ]
    if not eligible:
        return {
            "status": "no_eligible_candidates",
            "candidate_count": len(candidates),
            "eligible_candidate_count": 0,
        }
    chosen = next((candidate for candidate in eligible if candidate.candidate_id == chosen_candidate_id), None)
    if chosen is None:
        chosen = next((candidate for candidate in eligible if candidate.strategy == chosen_candidate_id), None)
    fastest = min(eligible, key=lambda candidate: candidate.wall_time_s)
    cheapest = min(eligible, key=lambda candidate: candidate.cost_usd)
    if chosen is None:
        return {
            "status": "chosen_candidate_missing",
            "candidate_count": len(candidates),
            "eligible_candidate_count": len(eligible),
            "fastest_exact": fastest.to_dict(),
            "cheapest_exact": cheapest.to_dict(),
        }
    return {
        "status": "ok",
        "candidate_count": len(candidates),
        "eligible_candidate_count": len(eligible),
        "chosen": chosen.to_dict(),
        "fastest_exact": fastest.to_dict(),
        "cheapest_exact": cheapest.to_dict(),
        "latency_regret": chosen.wall_time_s / fastest.wall_time_s if fastest.wall_time_s else None,
        "cost_regret": chosen.cost_usd / cheapest.cost_usd if cheapest.cost_usd else None,
    }
