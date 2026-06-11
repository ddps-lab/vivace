"""Render a fixed-size archive-query break-even model.

The figure follows Lambada's economic structure: a reference query has a fixed
scan size, query-scoped systems pay per query, and provisioned systems pay an
hourly floor. The default reference query scans 1 GiB of compressed interval
history.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


ROOT = Path(__file__).resolve().parents[1]
RECORDED = ROOT / "results" / "recorded" / "motivation_break_even"
OUT_DIR = ROOT / "results" / "figures"
DEFAULT_FIGURE_BASE = OUT_DIR / "motivation_serverless_break_even"
DEFAULT_ARTIFACT_PREFIX = OUT_DIR / "motivation_serverless_break_even"
OVERLEAF_FIGURE = OUT_DIR / "motivation_serverless.pdf"
DEFAULT_FAAS_COST_SOURCE = RECORDED / "async_dag_remote_measurements.csv"
DEFAULT_SCAN_SOURCE = RECORDED / "aws_scd2_source_scan_summary.csv"
DEFAULT_LOCAL_ENGINE_MEMORY_SOURCE = RECORDED / "local_engine_memory_probe.csv"
DEFAULT_LOADED_DUCKDB_SOURCE = RECORDED / "loaded_duckdb_indexed_probe_summary.json"


@dataclass(frozen=True)
class Pricing:
    qaas_scan_usd_per_tib: float = 5.12


@dataclass(frozen=True)
class Scenario:
    measured_faas_request_usd: float
    measured_scan_gib: float
    file_scan_peak_rss_mib: float
    file_scan_memory_probe_gib: float
    archive_query_scan_gib: float = 1.0
    billing_hours_per_month: float = 730.0
    file_scan_memory_multiplier: float = 4.0
    file_scan_instance_type: str = "r6i.large"
    file_scan_instance_memory_gib: float = 16.0
    file_scan_instance_hourly_usd: float = 0.126
    loaded_db_gib: float = 5.976085662841797
    loaded_db_probe_gib: float = 0.8532637059688568
    loaded_db_query_peak_rss_mib: float = 1840.19140625
    loaded_db_memory_multiplier: float = 4.0
    loaded_db_instance_type: str = "r6i.2xlarge"
    loaded_db_instance_memory_gib: float = 64.0
    loaded_db_instance_hourly_usd: float = 0.504

    @property
    def faas_scan_usd_per_gib(self) -> float:
        return self.measured_faas_request_usd / self.measured_scan_gib

    @property
    def faas_archive_query_usd(self) -> float:
        return self.faas_scan_usd_per_gib * self.archive_query_scan_gib

    @property
    def file_scan_peak_rss_gib(self) -> float:
        return self.file_scan_peak_rss_mib / 1024.0

    @property
    def file_scan_peak_rss_gib_per_scan_gib(self) -> float:
        return self.file_scan_peak_rss_gib / self.file_scan_memory_probe_gib

    @property
    def file_scan_memory_required_gib(self) -> float:
        return (
            self.file_scan_peak_rss_gib_per_scan_gib
            * self.archive_query_scan_gib
            * self.file_scan_memory_multiplier
        )

    @property
    def file_scan_instance_count(self) -> int:
        return math.ceil(self.file_scan_memory_required_gib / self.file_scan_instance_memory_gib)

    @property
    def file_scan_hourly_usd(self) -> float:
        return self.file_scan_instance_count * self.file_scan_instance_hourly_usd

    @property
    def loaded_db_gib_per_scan_gib(self) -> float:
        return self.loaded_db_gib / self.loaded_db_probe_gib

    @property
    def loaded_db_query_peak_rss_gib(self) -> float:
        return self.loaded_db_query_peak_rss_mib / 1024.0

    @property
    def loaded_db_query_peak_rss_gib_per_scan_gib(self) -> float:
        return self.loaded_db_query_peak_rss_gib / self.loaded_db_probe_gib

    @property
    def loaded_db_memory_required_gib(self) -> float:
        loaded_state = self.loaded_db_gib_per_scan_gib * self.archive_query_scan_gib
        query_working = self.loaded_db_query_peak_rss_gib_per_scan_gib * self.archive_query_scan_gib
        return (loaded_state + query_working) * self.loaded_db_memory_multiplier

    @property
    def loaded_db_instance_count(self) -> int:
        return max(1, math.ceil(self.loaded_db_memory_required_gib / self.loaded_db_instance_memory_gib))

    @property
    def loaded_db_hourly_usd(self) -> float:
        return self.loaded_db_instance_count * self.loaded_db_instance_hourly_usd

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data.update(
            {
                "faas_scan_usd_per_gib": self.faas_scan_usd_per_gib,
                "faas_archive_query_usd": self.faas_archive_query_usd,
                "file_scan_peak_rss_gib": self.file_scan_peak_rss_gib,
                "file_scan_peak_rss_gib_per_scan_gib": self.file_scan_peak_rss_gib_per_scan_gib,
                "file_scan_memory_required_gib": self.file_scan_memory_required_gib,
                "file_scan_instance_count": self.file_scan_instance_count,
                "file_scan_hourly_usd": self.file_scan_hourly_usd,
                "loaded_db_gib_per_scan_gib": self.loaded_db_gib_per_scan_gib,
                "loaded_db_query_peak_rss_gib": self.loaded_db_query_peak_rss_gib,
                "loaded_db_query_peak_rss_gib_per_scan_gib": self.loaded_db_query_peak_rss_gib_per_scan_gib,
                "loaded_db_memory_required_gib": self.loaded_db_memory_required_gib,
                "loaded_db_instance_count": self.loaded_db_instance_count,
                "loaded_db_hourly_usd": self.loaded_db_hourly_usd,
            }
        )
        return data


@dataclass(frozen=True)
class ServiceEnvelope:
    key: str
    label: str
    hourly_usd: float
    query_usd: float
    scan_usd_per_gib: float
    description: str


def powers_of_two(start: int, stop: int) -> list[int]:
    values: list[int] = []
    current = start
    while current <= stop:
        values.append(current)
        current *= 2
    return values


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot compute quantile of an empty list")
    index = math.ceil((len(ordered) - 1) * q)
    return ordered[index]


def measured_faas_summary(path: Path, provider: str, workload_role: str | None, q: float) -> dict[str, Any]:
    rows = list(csv.DictReader(path.open()))
    costs: list[float] = []
    latencies: list[float] = []
    for row in rows:
        if row.get("provider") != provider:
            continue
        if workload_role and row.get("workload_role") != workload_role:
            continue
        try:
            costs.append(float(row["measured_execution_service_usd"]))
            latencies.append(float(row["remote_wall_time_s"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not costs:
        raise ValueError(f"no measured cost rows for provider={provider} workload_role={workload_role} in {path}")
    return {
        "source_csv": str(path),
        "provider": provider,
        "workload_role": workload_role,
        "row_count": len(costs),
        "cost_quantile": q,
        "cost_usd": quantile(costs, q),
        "cost_min_usd": min(costs),
        "cost_median_usd": quantile(costs, 0.5),
        "cost_max_usd": max(costs),
        "wall_time_median_s": quantile(latencies, 0.5),
        "wall_time_p75_s": quantile(latencies, 0.75),
    }


def measured_local_engine_memory_summary(path: Path, engine: str, q: float) -> dict[str, Any]:
    rows = list(csv.DictReader(path.open()))
    entries: list[dict[str, Any]] = []
    for row in rows:
        if row.get("engine") != engine:
            continue
        try:
            entries.append(
                {
                    "wall_seconds": float(row["wall_seconds"]),
                    "ru_maxrss_mib": float(row["ru_maxrss_mib"]),
                    "sampled_peak_rss_mib": float(row["sampled_peak_rss_mib"]),
                    "gib_scanned": float(row["gib_scanned"]),
                    "bytes_scanned": int(row["bytes_scanned"]),
                    "overlap_rows": int(float(row["overlap_rows"])),
                    "predicate_rows": int(float(row["predicate_rows"])),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    if not entries:
        raise ValueError(f"no local engine memory rows for engine={engine} in {path}")
    peak_values = [float(entry["sampled_peak_rss_mib"]) for entry in entries]
    ru_values = [float(entry["ru_maxrss_mib"]) for entry in entries]
    wall_values = [float(entry["wall_seconds"]) for entry in entries]
    selected_peak = quantile(peak_values, q)
    selected_candidates = [entry for entry in entries if float(entry["sampled_peak_rss_mib"]) >= selected_peak]
    selected = min(selected_candidates, key=lambda entry: float(entry["sampled_peak_rss_mib"]))
    return {
        "source_csv": str(path),
        "engine": engine,
        "row_count": len(entries),
        "peak_rss_quantile": q,
        "sampled_peak_rss_mib": selected_peak,
        "sampled_peak_rss_min_mib": min(peak_values),
        "sampled_peak_rss_median_mib": quantile(peak_values, 0.5),
        "sampled_peak_rss_max_mib": max(peak_values),
        "ru_maxrss_median_mib": quantile(ru_values, 0.5),
        "wall_seconds_median": quantile(wall_values, 0.5),
        "wall_seconds_min": min(wall_values),
        "wall_seconds_max": max(wall_values),
        "gib_scanned": float(selected["gib_scanned"]),
        "bytes_scanned": int(selected["bytes_scanned"]),
        "overlap_rows": int(selected["overlap_rows"]),
        "predicate_rows": int(selected["predicate_rows"]),
    }


def measured_loaded_duckdb_summary(path: Path, q: float) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    queries = payload.get("queries") or []
    if not queries:
        raise ValueError(f"no loaded DuckDB query rows in {path}")
    peaks = [float(row["sampled_peak_rss_mib"]) for row in queries]
    walls = [float(row["wall_seconds"]) for row in queries]
    selected_peak = quantile(peaks, q)
    selected_candidates = [row for row in queries if float(row["sampled_peak_rss_mib"]) >= selected_peak]
    selected = min(selected_candidates, key=lambda row: float(row["sampled_peak_rss_mib"]))
    return {
        "source_json": str(path),
        "create_indexes": bool(payload.get("create_indexes", False)),
        "parquet_gib": float(payload["parquet_gib"]),
        "parquet_bytes": int(payload["parquet_bytes"]),
        "db_gib": float(payload["db_gib"]),
        "db_bytes": int(payload["db_bytes"]),
        "db_to_parquet_gib_ratio": float(payload["db_gib"]) / float(payload["parquet_gib"]),
        "query_peak_rss_quantile": q,
        "query_sampled_peak_rss_mib": selected_peak,
        "query_sampled_peak_rss_min_mib": min(peaks),
        "query_sampled_peak_rss_median_mib": quantile(peaks, 0.5),
        "query_sampled_peak_rss_max_mib": max(peaks),
        "query_wall_seconds_median": quantile(walls, 0.5),
        "query_wall_seconds_min": min(walls),
        "query_wall_seconds_max": max(walls),
        "overlap_rows": int(selected["overlap_rows"]),
        "predicate_rows": int(selected["predicate_rows"]),
        "load_wall_seconds": float((payload.get("load") or {}).get("wall_seconds", 0.0)),
        "load_sampled_peak_rss_mib": float((payload.get("load") or {}).get("sampled_peak_rss_mib", 0.0)),
    }


def measured_scan_summary(path: Path, engine: str, source_files_scanned: int | None) -> dict[str, Any]:
    rows = list(csv.DictReader(path.open()))
    candidates: list[dict[str, Any]] = []
    for row in rows:
        if engine and row.get("engine") != engine:
            continue
        try:
            files = int(row["source_files_scanned"])
            bytes_scanned = int(row["bytes_scanned"])
            gib_scanned = float(row["gib_scanned"])
        except (KeyError, TypeError, ValueError):
            continue
        if source_files_scanned is not None and files != source_files_scanned:
            continue
        candidate = dict(row)
        candidate["source_files_scanned"] = files
        candidate["bytes_scanned"] = bytes_scanned
        candidate["gib_scanned"] = gib_scanned
        candidates.append(candidate)
    if not candidates:
        raise ValueError(f"no scan rows for engine={engine} source_files_scanned={source_files_scanned} in {path}")
    selected = max(candidates, key=lambda row: int(row["source_files_scanned"]))
    return {
        "source_csv": str(path),
        "engine": selected.get("engine", engine),
        "window_start": selected.get("window_start", ""),
        "window_end": selected.get("window_end", ""),
        "source_files_scanned": int(selected["source_files_scanned"]),
        "bytes_scanned": int(selected["bytes_scanned"]),
        "gib_scanned": float(selected["gib_scanned"]),
        "scan_seconds_median": float(selected["scan_seconds_median"]),
        "overlap_rows": int(selected["overlap_rows"]),
    }


def default_services(scenario: Scenario, pricing: Pricing) -> list[ServiceEnvelope]:
    qaas_scan_usd_per_gib = pricing.qaas_scan_usd_per_tib / 1024.0
    return [
        ServiceEnvelope(
            key="vivace_faas",
            label="FaaS (S3)",
            hourly_usd=0.0,
            query_usd=scenario.faas_archive_query_usd,
            scan_usd_per_gib=scenario.faas_scan_usd_per_gib,
            description="measured async DAG Lambda fan-out, normalized to a 1 GiB compressed interval-history query",
        ),
        ServiceEnvelope(
            key="qaas_scan",
            label="QaaS (S3)",
            hourly_usd=0.0,
            query_usd=qaas_scan_usd_per_gib * scenario.archive_query_scan_gib,
            scan_usd_per_gib=qaas_scan_usd_per_gib,
            description="Athena/BigQuery-style serverless SQL scan pricing for the same 1 GiB query",
        ),
        ServiceEnvelope(
            key="always_on_loaded_db",
            label="Always-on",
            hourly_usd=scenario.loaded_db_hourly_usd,
            query_usd=0.0,
            scan_usd_per_gib=0.0,
            description=f"DuckDB persistent table with From/To indexes sized from {scenario.loaded_db_memory_required_gib:.1f} GiB loaded-state/query envelope on {scenario.loaded_db_instance_type}",
        ),
        ServiceEnvelope(
            key="always_on_file_scan",
            label="Always-on (S3)",
            hourly_usd=scenario.file_scan_hourly_usd,
            query_usd=0.0,
            scan_usd_per_gib=0.0,
            description=f"DuckDB/Polars-style scan service sized from {scenario.file_scan_memory_required_gib:.1f} GiB local RSS envelope on {scenario.file_scan_instance_type}",
        ),
    ]


def break_even_queries_per_hour(reference: ServiceEnvelope, service: ServiceEnvelope) -> float | None:
    slope_gap = reference.query_usd - service.query_usd
    if service.hourly_usd <= reference.hourly_usd or slope_gap <= 0:
        return None
    return (service.hourly_usd - reference.hourly_usd) / slope_gap


def cost_rows(query_rates: list[int], services: list[ServiceEnvelope], *, hours_per_month: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for query_rate in query_rates:
        row: dict[str, object] = {
            "archive_queries_per_hour": query_rate,
            "billing_hours_per_month": hours_per_month,
        }
        for service in services:
            hourly_usd = service.hourly_usd + query_rate * service.query_usd
            row[f"{service.key}_hourly_usd"] = hourly_usd
            row[f"{service.key}_monthly_usd"] = hourly_usd * hours_per_month
            row[f"{service.key}_query_usd"] = service.query_usd
            row[f"{service.key}_scan_usd_per_gib"] = service.scan_usd_per_gib
        rows.append(row)
    return rows


def project_cost_rows(
    rows: list[dict[str, object]],
    services: list[ServiceEnvelope],
    *,
    mode: str,
) -> list[dict[str, object]]:
    projected: list[dict[str, object]] = []
    for row in rows:
        item: dict[str, object] = {"archive_queries_per_hour": row["archive_queries_per_hour"]}
        if mode == "monthly":
            item["billing_hours_per_month"] = row["billing_hours_per_month"]
        for service in services:
            if mode == "hourly":
                item[f"{service.key}_hourly_usd"] = row[f"{service.key}_hourly_usd"]
            elif mode == "monthly":
                item[f"{service.key}_monthly_usd"] = row[f"{service.key}_monthly_usd"]
            else:
                raise ValueError(f"unsupported cost row mode: {mode}")
            item[f"{service.key}_query_usd"] = row[f"{service.key}_query_usd"]
            item[f"{service.key}_scan_usd_per_gib"] = row[f"{service.key}_scan_usd_per_gib"]
        projected.append(item)
    return projected


def service_rows(services: list[ServiceEnvelope]) -> list[dict[str, object]]:
    return [asdict(service) for service in services]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def cost_tick_label(value: float, _: object) -> str:
    if value >= 1:
        return f"{value:g}"
    return f"{value:.3g}"


def query_rate_label(value: float) -> str:
    if value >= 1000:
        return f"{value / 1000:.1f}K/h"
    return f"{value:.0f}/h"


def render_figure(
    rows: list[dict[str, object]],
    services: list[ServiceEnvelope],
    break_even: dict[str, float | None],
    hours_per_month: float,
    figure_base: Path,
) -> None:
    figure_base.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 14.0,
            "axes.labelsize": 14.6,
            "xtick.labelsize": 13.5,
            "ytick.labelsize": 13.5,
            "legend.fontsize": 12.2,
            "axes.titlesize": 14.6,
        }
    )
    fig, ax = plt.subplots(figsize=(3.55, 2.66))
    fig.subplots_adjust(left=0.23, right=0.985, bottom=0.20, top=0.66)
    query_rates = [int(row["archive_queries_per_hour"]) for row in rows]
    colors = {
        "vivace_faas": "#0072b2",
        "qaas_scan": "#d55e00",
        "always_on_loaded_db": "#009e73",
        "always_on_file_scan": "#4d4d4d",
    }
    linestyles = {
        "vivace_faas": "-",
        "qaas_scan": "--",
        "always_on_loaded_db": "-",
        "always_on_file_scan": "-",
    }
    for service in services:
        ax.plot(
            query_rates,
            [float(row[f"{service.key}_monthly_usd"]) for row in rows],
            color=colors[service.key],
            linestyle=linestyles[service.key],
            linewidth=3.8 if service.hourly_usd else 4.0,
            label=service.label,
        )

    for service in services:
        q_star = break_even.get(service.key)
        if q_star is None:
            continue
        color = colors[service.key]
        ax.axvline(q_star, color=color, linestyle=":", linewidth=2.4)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(min(query_rates), max(query_rates))
    readable_ticks = [value for value in [1, 4, 16, 64, 256, 1024, 4096, 8192] if value in query_rates]
    ax.xaxis.set_major_locator(FixedLocator(readable_ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value)}" if value < 1000 else f"{int(value / 1000)}K"))
    y_ticks = [0.1, 1, 10, 100, 1000, 10000]
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(cost_tick_label))
    ax.set_xlabel("Queries Per Hour")
    ax.set_ylabel("Monthly Cost (USD)")
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.85, which="major")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.3)
    ax.tick_params(width=1.2, length=4.5, pad=2.0)
    ax.legend(
        frameon=True,
        loc="lower center",
        bbox_to_anchor=(0.40, 1.02),
        ncol=2,
        facecolor="white",
        edgecolor="#c7c7c7",
        framealpha=0.94,
        handlelength=2.2,
        columnspacing=0.85,
        borderpad=0.28,
        labelspacing=0.28,
    )
    fig.savefig(figure_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.075)
    fig.savefig(figure_base.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.075)
    OVERLEAF_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OVERLEAF_FIGURE, bbox_inches="tight", pad_inches=0.075)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a fixed-size archive-query break-even model")
    parser.add_argument("--figure-base", type=Path, default=DEFAULT_FIGURE_BASE)
    parser.add_argument("--artifact-prefix", type=Path, default=DEFAULT_ARTIFACT_PREFIX)
    parser.add_argument("--max-archive-queries-per-hour", type=int, default=1024)
    parser.add_argument("--archive-query-scan-gib", type=float, default=1.0)
    parser.add_argument("--billing-hours-per-month", type=float, default=730.0)
    parser.add_argument("--faas-cost-source", type=Path, default=DEFAULT_FAAS_COST_SOURCE)
    parser.add_argument("--faas-cost-provider", default="aws")
    parser.add_argument("--faas-workload-role", default="q1_selectivity_probe")
    parser.add_argument("--faas-cost-quantile", type=float, default=0.75)
    parser.add_argument("--faas-request-usd", type=float, default=None)
    parser.add_argument("--scan-source", type=Path, default=DEFAULT_SCAN_SOURCE)
    parser.add_argument("--scan-engine", default="polars")
    parser.add_argument("--scan-source-files", type=int, default=12)
    parser.add_argument("--scan-gib", type=float, default=None)
    parser.add_argument("--local-engine-memory-source", type=Path, default=DEFAULT_LOCAL_ENGINE_MEMORY_SOURCE)
    parser.add_argument("--local-engine-memory-engine", default="polars")
    parser.add_argument("--local-engine-memory-quantile", type=float, default=0.5)
    parser.add_argument("--file-scan-peak-rss-mib", type=float, default=None)
    parser.add_argument("--file-scan-memory-probe-gib", type=float, default=None)
    parser.add_argument("--file-scan-memory-multiplier", type=float, default=4.0)
    parser.add_argument("--loaded-duckdb-source", type=Path, default=DEFAULT_LOADED_DUCKDB_SOURCE)
    parser.add_argument("--loaded-duckdb-query-quantile", type=float, default=0.5)
    parser.add_argument("--loaded-db-memory-multiplier", type=float, default=4.0)
    args = parser.parse_args()

    pricing = Pricing()
    measured_faas: dict[str, Any] | None = None
    if args.faas_request_usd is None:
        measured_faas = measured_faas_summary(
            args.faas_cost_source,
            args.faas_cost_provider,
            args.faas_workload_role,
            args.faas_cost_quantile,
        )
        faas_request_usd = float(measured_faas["cost_usd"])
    else:
        faas_request_usd = args.faas_request_usd

    measured_scan: dict[str, Any] | None = None
    if args.scan_gib is None:
        measured_scan = measured_scan_summary(args.scan_source, args.scan_engine, args.scan_source_files)
        scan_gib = float(measured_scan["gib_scanned"])
    else:
        scan_gib = args.scan_gib

    measured_local_memory: dict[str, Any] | None = None
    if args.file_scan_peak_rss_mib is None or args.file_scan_memory_probe_gib is None:
        measured_local_memory = measured_local_engine_memory_summary(
            args.local_engine_memory_source,
            args.local_engine_memory_engine,
            args.local_engine_memory_quantile,
        )
        file_scan_peak_rss_mib = float(measured_local_memory["sampled_peak_rss_mib"])
        file_scan_memory_probe_gib = float(measured_local_memory["gib_scanned"])
    else:
        file_scan_peak_rss_mib = args.file_scan_peak_rss_mib
        file_scan_memory_probe_gib = args.file_scan_memory_probe_gib

    measured_loaded_db = measured_loaded_duckdb_summary(
        args.loaded_duckdb_source,
        args.loaded_duckdb_query_quantile,
    )

    scenario = Scenario(
        measured_faas_request_usd=faas_request_usd,
        measured_scan_gib=scan_gib,
        file_scan_peak_rss_mib=file_scan_peak_rss_mib,
        file_scan_memory_probe_gib=file_scan_memory_probe_gib,
        archive_query_scan_gib=args.archive_query_scan_gib,
        billing_hours_per_month=args.billing_hours_per_month,
        file_scan_memory_multiplier=args.file_scan_memory_multiplier,
        loaded_db_gib=float(measured_loaded_db["db_gib"]),
        loaded_db_probe_gib=float(measured_loaded_db["parquet_gib"]),
        loaded_db_query_peak_rss_mib=float(measured_loaded_db["query_sampled_peak_rss_mib"]),
        loaded_db_memory_multiplier=args.loaded_db_memory_multiplier,
    )
    services = default_services(scenario, pricing)
    vivace = next(service for service in services if service.key == "vivace_faas")
    query_rates = powers_of_two(1, args.max_archive_queries_per_hour)
    rows = cost_rows(query_rates, services, hours_per_month=scenario.billing_hours_per_month)
    break_even = {service.key: break_even_queries_per_hour(vivace, service) for service in services}

    hourly_cost_rows = project_cost_rows(rows, services, mode="hourly")
    monthly_cost_rows = project_cost_rows(rows, services, mode="monthly")
    write_csv(args.artifact_prefix.with_name(args.artifact_prefix.name + "_services.csv"), service_rows(services))
    write_csv(args.artifact_prefix.with_name(args.artifact_prefix.name + "_hourly_cost.csv"), hourly_cost_rows)
    write_csv(args.artifact_prefix.with_name(args.artifact_prefix.name + "_monthly_cost.csv"), monthly_cost_rows)
    write_json(
        args.artifact_prefix.with_name(args.artifact_prefix.name + "_parameters.json"),
        {
            "description": "Fixed-size archive-query monthly break-even model for cold interval-history analytics.",
            "archive_query_definition": "One archive query scans 1 GiB of compressed interval-history Parquet input.",
            "pricing": asdict(pricing),
            "scenario": scenario.to_dict(),
            "measured_faas_summary": measured_faas,
            "measured_scan_summary": measured_scan,
            "measured_local_engine_memory_summary": measured_local_memory,
            "measured_loaded_db_summary": measured_loaded_db,
            "break_even_archive_queries_per_hour_against_vivace_faas": break_even,
            "pricing_sources": {
                "athena": "https://aws.amazon.com/athena/pricing/",
                "ec2": "https://aws.amazon.com/ec2/pricing/on-demand/",
                "lambda": "https://aws.amazon.com/lambda/pricing/",
                "s3": "https://aws.amazon.com/s3/pricing/",
            },
            "notes": [
                "One archive query is fixed at 1 GiB of compressed interval-history input.",
                "Monthly cost uses the configured billing hours per month.",
                "VIVACE FaaS query cost is measured async DAG request cost divided by measured compressed Parquet bytes scanned.",
                "Always-on file scan is sized from measured local Polars peak RSS with 4x service headroom.",
                "Always-on indexed DB is sized from measured DuckDB persistent-table size with From/To indexes plus measured indexed-table query RSS, with 4x service headroom.",
                "QaaS uses Athena/BigQuery-style scan pricing for the same fixed-size archive query.",
            ],
        },
    )
    render_figure(rows, services, break_even, scenario.billing_hours_per_month, args.figure_base)


if __name__ == "__main__":
    main()
