"""Render the aq_winner motivation figure from the recorded measurements.

The figure is intentionally scoped to the aq_winner evidence:

* K=10K latency breakdown compares a generic time-range repartition plan
  against VIVACE's worker-local carrier path.  The breakdown separates the
  winner sweep from scan and state movement so query-time replication does not
  disappear into a generic "compute" bucket.
* A state-movement panel shows how much intermediate state each path moves
  through shared storage at the same K=10K point.

VIVACE K=10K component extraction filters async task retry tails so transient
runtime behavior does not enter the structural breakdown.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from statistics import median
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


EXPERIMENT_ROOT = Path(__file__).resolve().parent
ROOT = EXPERIMENT_ROOT.parent
RECORDED = ROOT / "results" / "recorded" / "aq_winner"
OUT_DIR = ROOT / "results" / "figures"

DEFAULT_COMBINED = RECORDED / "sweep_summary.csv"
DEFAULT_TIME_RANGE_K10K = RECORDED / "generic_time_range_k10k_stage_summary.csv"
DEFAULT_VIVACE_K10K_REPEATS = RECORDED / "vivace_k10k_repeats.csv"
DEFAULT_COMPONENT_CSV = OUT_DIR / "aq_winner_figure_components.csv"
DEFAULT_OUTPUT_BASE = OUT_DIR / "aq_winner_latency_exchange"
DEFAULT_OVERLEAF_PDF = OUT_DIR / "motivation_aq_winner_latency_exchange.pdf"

STAGES = (
    ("scan", "Scan", "#5b6f8c", "//"),
    ("movement", "Exchange", "#b85c5c", "\\\\"),
    ("sweep", "Sweep", "#d39b46", "xx"),
)
BAR_WIDTH = 0.52
BAR_XS = (0.0, 0.94)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key)
    if value in (None, ""):
        return default
    return float(value)


def _first_row(path: Path) -> dict[str, str]:
    rows = _read_csv(path)
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows[0]


def _allocate(total_wall: float, parts: dict[str, float]) -> dict[str, float]:
    total = sum(parts.values())
    if total <= 0:
        return {key: 0.0 for key in parts}
    values = {key: total_wall * value / total for key, value in parts.items()}
    residual = total_wall - sum(values.values())
    values["sweep"] = values.get("sweep", 0.0) + residual
    return values


def _absorb_finalize(values: dict[str, float]) -> dict[str, float]:
    plotted = {stage: values.get(stage, 0.0) for stage, _label, _color, _hatch in STAGES}
    plotted["sweep"] += values.get("finalize", 0.0)
    return plotted


def generic_time_range_k10k_components(summary_csv: Path) -> dict[str, float]:
    row = _first_row(summary_csv)
    prepare_wall = _float(row, "prepare_wall_s_median")
    reduce_wall = _float(row, "reduce_wall_s_median")

    prepare_parts = {
        "scan": _float(row, "input_read_build_s_sum_median")
        + _float(row, "prepare_operator_s_sum_median"),
        "movement": _float(row, "partition_s_sum_median")
        + _float(row, "exchange_write_s_sum_median"),
        "sweep": 0.0,
        "finalize": 0.0,
    }
    reduce_parts = {
        "scan": 0.0,
        "movement": _float(row, "exchange_read_s_sum_median"),
        "sweep": _float(row, "reduce_compute_s_sum_median"),
        "finalize": _float(row, "final_write_s_sum_median"),
    }
    prepare = _allocate(prepare_wall, prepare_parts)
    reduce_ = _allocate(reduce_wall, reduce_parts)
    return _absorb_finalize(
        {stage: prepare.get(stage, 0.0) + reduce_.get(stage, 0.0) for stage in {*prepare, *reduce_}}
    )


def vivace_filtered_k10k_components(table_csv: Path) -> dict[str, float]:
    rows = [
        row
        for row in _read_csv(table_csv)
        if row.get("status") == "complete"
        and int(float(row["task_attempt_count"])) == int(float(row["stage_expected_task_total"]))
        and int(float(row["poll_count"])) == 1
    ]
    if not rows:
        raise ValueError(f"No tail-filtered VIVACE rows in {table_csv}")

    component_rows: list[dict[str, float]] = []
    for row in rows:
        wall = _float(row, "remote_wall_time_s")
        parts = {
            "scan": _float(row, "vivace_input_read_build_s_sum"),
            "movement": _float(row, "vivace_partial_carrier_write_s_sum")
            + _float(row, "vivace_partial_carrier_read_s_sum"),
            "sweep": _float(row, "vivace_local_compute_s_sum")
            + _float(row, "vivace_reduce_compute_s_sum")
            + _float(row, "vivace_unattributed_s_sum"),
            "finalize": _float(row, "vivace_final_write_s_sum"),
        }
        component_rows.append(_allocate(wall, parts))
    return {
        stage: median(_absorb_finalize(row)[stage] for row in component_rows)
        for stage, _label, _color, _hatch in STAGES
    }


def exchange_rows(combined_csv: Path) -> list[dict[str, float | str]]:
    rows = _read_csv(combined_csv)
    selected: list[dict[str, float | str]] = []
    for system in ("generic_time_range", "vivace_async_dag_retry_free"):
        for row in rows:
            if row["system"] != system:
                continue
            k = int(float(row["cohort_k"]))
            if system == "vivace_async_dag_retry_free" and k != 10000:
                continue
            selected.append(
                {
                    "system": system,
                    "cohort_k": k,
                    "exchange_mb": _float(row, "exchange_bytes_median") / 1_000_000.0,
                    "latency_s": _float(row, "e2e_wall_s_median"),
                    "cost_musd": _float(row, "cost_usd_median") * 1000.0,
                }
            )
    for system in ("vivace_async_dag",):
        for row in rows:
            if row["system"] == system and int(float(row["cohort_k"])) in {100, 1000}:
                selected.append(
                    {
                        "system": "vivace_async_dag_retry_free",
                        "cohort_k": int(float(row["cohort_k"])),
                        "exchange_mb": _float(row, "exchange_bytes_median") / 1_000_000.0,
                        "latency_s": _float(row, "e2e_wall_s_median"),
                        "cost_musd": _float(row, "cost_usd_median") * 1000.0,
                    }
                )
    return sorted(selected, key=lambda row: (int(row["cohort_k"]), str(row["system"])))


def build_components(
    *,
    combined_csv: Path,
    time_range_k10k_csv: Path,
    vivace_k10k_csv: Path,
) -> tuple[list[dict[str, float | str]], list[dict[str, float | str]]]:
    generic = generic_time_range_k10k_components(time_range_k10k_csv)
    vivace = vivace_filtered_k10k_components(vivace_k10k_csv)
    component_rows: list[dict[str, float | str]] = []
    for system, values in (
        ("time_range", generic),
        ("worker_local", vivace),
    ):
        total = sum(values.values())
        for stage, _label, _color, _hatch in STAGES:
            component_rows.append(
                {
                    "system": system,
                    "stage": stage,
                    "latency_s": values[stage],
                    "total_latency_s": total,
                    "note": "K=10000",
                }
            )
    return component_rows, exchange_rows(combined_csv)


def _write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _component(rows: list[dict[str, float | str]], system: str, stage: str) -> float:
    for row in rows:
        if row["system"] == system and row["stage"] == stage:
            return float(row["latency_s"])
    raise KeyError((system, stage))


def _format_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_linewidth(1.15)
    ax.spines["bottom"].set_linewidth(1.15)
    ax.tick_params(width=1.0, length=4.0, pad=1.5)


def render(
    component_rows: list[dict[str, float | str]],
    moved_rows: list[dict[str, float | str]],
    *,
    output_base: Path,
) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11.0,
            "axes.labelsize": 11.0,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 11.5,
            "hatch.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(3.28, 2.20))
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.30, top=0.76, wspace=0.58)

    # Left: K=10K latency breakdown.
    ax = axes[0]
    xs = list(BAR_XS)
    systems = ("time_range", "worker_local")
    labels = ("Coupled", "Independent")
    bottoms = {system: 0.0 for system in systems}
    for stage, _label, color, hatch in STAGES:
        for system, x in zip(systems, xs):
            value = _component(component_rows, system, stage)
            ax.bar(
                x,
                value,
                width=BAR_WIDTH,
                bottom=bottoms[system],
                color=color,
                hatch=hatch,
                edgecolor="#222222",
                linewidth=0.45,
            )
            bottoms[system] += value
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", labelrotation=22)
    ax.set_xlim(-0.45, 1.39)
    ax.set_ylim(0, 40.0)
    ax.set_ylabel("Latency (s)")
    _format_axis(ax)
    for system, x in zip(systems, xs):
        total = bottoms[system]
        ax.text(x, total + 0.8, f"{total:.1f}", ha="center", va="bottom", fontsize=10.5)

    # Right: intermediate state movement at the same K=10K point.
    ax = axes[1]
    movement_values = []
    for system in ("generic_time_range", "vivace_async_dag_retry_free"):
        match = [
            row
            for row in moved_rows
            if row["system"] == system and int(row["cohort_k"]) == 10000
        ]
        if not match:
            raise ValueError(f"Missing K=10000 state movement row for {system}")
        movement_values.append(float(match[0]["exchange_mb"]))
    for x, value in zip(xs, movement_values):
        ax.bar(
            x,
            value,
            width=BAR_WIDTH,
            color="#b85c5c",
            hatch="\\\\",
            edgecolor="#222222",
            linewidth=0.45,
        )
        ax.text(
            x,
            value + 0.35,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            color="#222222",
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", labelrotation=22)
    ax.set_xlim(-0.45, 1.39)
    ax.set_ylim(0, 14.0)
    ax.set_ylabel("State moved (MB)")
    ax.yaxis.set_label_coords(-0.26, 0.42)
    _format_axis(ax)

    handles = [
        Patch(facecolor=color, edgecolor="#222222", hatch=hatch, linewidth=0.45, label=label)
        for _stage, label, color, hatch in STAGES
    ]
    legend = fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.535, 1.015),
        ncol=3,
        frameon=True,
        borderpad=0.34,
        handlelength=1.12,
        handleheight=0.92,
        handletextpad=0.42,
        columnspacing=0.75,
        labelspacing=0.28,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#9b9b9b")
    legend.get_frame().set_linewidth(0.9)
    legend.get_frame().set_alpha(1.0)

    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(output_base.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined-csv", type=Path, default=DEFAULT_COMBINED)
    parser.add_argument("--time-range-k10k-csv", type=Path, default=DEFAULT_TIME_RANGE_K10K)
    parser.add_argument("--vivace-k10k-csv", type=Path, default=DEFAULT_VIVACE_K10K_REPEATS)
    parser.add_argument("--component-csv", type=Path, default=DEFAULT_COMPONENT_CSV)
    parser.add_argument("--output-base", type=Path, default=DEFAULT_OUTPUT_BASE)
    parser.add_argument("--overleaf-pdf", type=Path, default=DEFAULT_OVERLEAF_PDF)
    parser.add_argument("--skip-overleaf", action="store_true")
    args = parser.parse_args()

    components, moved = build_components(
        combined_csv=args.combined_csv,
        time_range_k10k_csv=args.time_range_k10k_csv,
        vivace_k10k_csv=args.vivace_k10k_csv,
    )
    _write_csv(args.component_csv, components)
    _write_csv(args.component_csv.with_name(args.component_csv.stem + "_state_moved.csv"), moved)
    render(components, moved, output_base=args.output_base)

    pdf_path = args.output_base.with_suffix(".pdf")
    png_path = args.output_base.with_suffix(".png")
    print(f"Wrote {args.component_csv}")
    print(f"Wrote {args.component_csv.with_name(args.component_csv.stem + '_state_moved.csv')}")
    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")
    if not args.skip_overleaf:
        args.overleaf_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pdf_path, args.overleaf_pdf)
        print(f"Wrote {args.overleaf_pdf}")


if __name__ == "__main__":
    main()
