"""Summarize MobilityDB value-native latency against current window-average figure baselines.

The output uses the window-average figure aggregation rule:

1. median latency per query over repeats
2. arithmetic mean of the ten query medians per window

Athena/VIVACE rows are read from the already-rendered window-average figure average CSV.
ClickHouse rows are aggregated from the EC2 warm 5x matrix. MobilityDB rows are
aggregated from value-native matrix files produced by run_matrix.py.
"""
from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
FIG_DIR = ROOT / "experiments/eval_figures/02_athena_vivace_async_window_average"
PROBE_DIR = FIG_DIR / "mobilitydb_always_on_probe"
OUT_DIR = PROBE_DIR / "out"

FIGURE_AVERAGES = ROOT / "results/recorded/window_average/reference_average_points.csv"
CLICKHOUSE_EC2 = ROOT / "results/recorded/always_on/clickhouse_ec2_5x.csv"

MOBDB_MATRIX_FILES = [
    OUT_DIR / "mobdb_spotlake_matrix_value_native.csv",
    OUT_DIR / "mobdb_spotlake_matrix_value_native_icp_1m3m6m12m.csv",
    OUT_DIR / "mobdb_spotlake_matrix_value_native_scd2_1m3m6m12m.csv",
]

QUERY_SET = {
    "q1",
    "q2",
    "q3_i",
    "q3_u",
    "q3_d",
    "q4",
    "aq_compare",
    "aq_count",
    "aq_winner",
    "aq_topk",
}
WINDOW_TO_MONTHS = {"1m": 1, "3m": 3, "6m": 6, "12m": 12}
CLICKHOUSE_FORMS = {
    "interval": ("ClickHouse ICP", "interval"),
    "scd2_source": ("ClickHouse SCD2", "scd2_source"),
}
MOBILITYDB_FORMS = {
    "icp": ("MobilityDB value-native ICP", "interval"),
    "scd2": ("MobilityDB value-native SCD2", "scd2"),
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _finite_float(value: str) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _figure_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in _read_csv(FIGURE_AVERAGES):
        system = row.get("system", "")
        if not (system.startswith("Athena ") or system.startswith("VIVACE ")):
            continue
        months = int(row["months"])
        if months not in {1, 3, 6, 12}:
            continue
        rows.append(
            {
                "system": system,
                "runtime": row.get("runtime", ""),
                "input_form": row.get("input_form", ""),
                "months": months,
                "latency_s": float(row["latency_s"]),
                "query_count": int(row.get("query_count", 9)),
                "repeats_total": int(row.get("repeats_total", 0)),
                "source": str(FIGURE_AVERAGES.relative_to(ROOT)),
            }
        )
    return rows


def _clickhouse_rows() -> list[dict[str, object]]:
    grouped: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for row in _read_csv(CLICKHOUSE_EC2):
        if row.get("status") != "ok":
            continue
        query = row.get("query", "")
        if query not in QUERY_SET:
            continue
        form = row.get("form", "")
        if form not in CLICKHOUSE_FORMS:
            continue
        months = WINDOW_TO_MONTHS.get(row.get("window", ""))
        latency_ms = _finite_float(row.get("wall_ms", ""))
        if months is None or latency_ms is None:
            continue
        grouped[(form, months, query)].append(latency_ms / 1000.0)

    by_form_window: dict[tuple[str, int], list[float]] = defaultdict(list)
    repeats_total: dict[tuple[str, int], int] = defaultdict(int)
    for (form, months, query), values in grouped.items():
        if not values:
            continue
        by_form_window[(form, months)].append(statistics.median(values))
        repeats_total[(form, months)] += len(values)

    rows: list[dict[str, object]] = []
    for (form, months), medians in sorted(by_form_window.items()):
        system, input_form = CLICKHOUSE_FORMS[form]
        rows.append(
            {
                "system": system,
                "runtime": "clickhouse_always_on_ec2_warm",
                "input_form": input_form,
                "months": months,
                "latency_s": statistics.fmean(medians),
                "query_count": len(medians),
                "repeats_total": repeats_total[(form, months)],
                "source": str(CLICKHOUSE_EC2.relative_to(ROOT)),
            }
        )
    return rows


def _mobilitydb_rows() -> list[dict[str, object]]:
    latest: dict[tuple[str, str, str], tuple[float, str, bool]] = {}
    for path in MOBDB_MATRIX_FILES:
        for row in _read_csv(path):
            query = row.get("query", "")
            form = row.get("form", "")
            window = row.get("window", "")
            if query not in QUERY_SET or form not in MOBILITYDB_FORMS:
                continue
            wall_ms = _finite_float(row.get("wall_ms", ""))
            if wall_ms is None:
                continue
            correct = row.get("correct", "").lower() == "true"
            latest[(form, window, query)] = (wall_ms / 1000.0, str(path.relative_to(ROOT)), correct)

    by_form_window: dict[tuple[str, int], list[float]] = defaultdict(list)
    sources: dict[tuple[str, int], set[str]] = defaultdict(set)
    correct_count: dict[tuple[str, int], int] = defaultdict(int)
    for (form, window, query), (latency_s, source, correct) in latest.items():
        months = WINDOW_TO_MONTHS.get(window)
        if months is None:
            continue
        key = (form, months)
        by_form_window[key].append(latency_s)
        sources[key].add(source)
        correct_count[key] += int(correct)

    rows: list[dict[str, object]] = []
    for (form, months), medians in sorted(by_form_window.items()):
        system, input_form = MOBILITYDB_FORMS[form]
        rows.append(
            {
                "system": system,
                "runtime": "mobilitydb_value_native_docker",
                "input_form": input_form,
                "months": months,
                "latency_s": statistics.fmean(medians),
                "query_count": len(medians),
                "repeats_total": len(medians),
                "correct_queries": correct_count[(form, months)],
                "source": ";".join(sorted(sources[(form, months)])),
            }
        )
    return rows


def main() -> None:
    rows = _figure_rows() + _clickhouse_rows() + _mobilitydb_rows()
    rows.sort(key=lambda r: (str(r["system"]), int(r["months"])))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "mobdb_vs_current_systems_10query_average.csv"
    fields = [
        "system",
        "runtime",
        "input_form",
        "months",
        "latency_s",
        "query_count",
        "repeats_total",
        "correct_queries",
        "source",
    ]
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
