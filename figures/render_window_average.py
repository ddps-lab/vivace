"""Render the SpotLake window-scaling figure from the recorded measurements.

Reads the unified per-repeat measurement table
(results/recorded/window_average/points_unified.csv), aggregates per-query
medians and the ten-query arithmetic mean, verifies the aggregation against
the recorded reference tables, and renders
results/figures/eval_athena_vivace_async_window_average.pdf.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RECORDED = ROOT / "results" / "recorded" / "window_average"
OUT_DIR = ROOT / "results" / "figures"

WINDOW_MONTHS = [1, 3, 6, 12]
QUERY_SET = [
    "q1", "q2", "q3_i", "q3_u", "q3_d", "q4",
    "aq_compare", "aq_count", "aq_winner", "aq_topk",
]
EXPECTED_REPEATS = 5
SYSTEM_ORDER = [
    "Athena ICP",
    "Athena SCD2",
    "VIVACE ICP async",
    "VIVACE SCD2 async",
    "VIVACE ICP cold",
]
SYSTEM_COLORS = {
    "Athena ICP": "#dd8452",
    "Athena SCD2": "#8c564b",
    "VIVACE ICP async": "#1f77b4",
    "VIVACE SCD2 async": "#2ca02c",
    "VIVACE ICP cold": "#17becf",
}
SYSTEM_MARKERS = {
    "Athena ICP": "o",
    "Athena SCD2": "P",
    "VIVACE ICP async": "s",
    "VIVACE SCD2 async": "D",
    "VIVACE ICP cold": "*",
}
SYSTEM_MARKER_SIZES = {
    "VIVACE ICP async": 11.5,
    "VIVACE SCD2 async": 10.9,
    "VIVACE ICP cold": 16.0,
}
SYSTEM_LEGEND_MARKER_SIZES = {
    "VIVACE ICP cold": 16.0,
}
SYSTEM_LEGEND_MARKER_EDGE_WIDTHS = {
    "VIVACE ICP cold": 0.55,
}
SYSTEM_LEGEND_LABELS = {
    "Athena ICP": "Athena ICP",
    "Athena SCD2": "Athena SCD2",
    "VIVACE ICP async": "Vivace ICP",
    "VIVACE SCD2 async": "Vivace SCD2",
    "VIVACE ICP cold": "Vivace ICP cold",
}


def _draw_legend_border_overlay(fig: plt.Figure, legend) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = legend.get_window_extent(renderer=renderer)
    (x0, y0), (x1, y1) = fig.transFigure.inverted().transform(bbox.get_points())
    border = FancyBboxPatch(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        boxstyle="round,pad=0.0,rounding_size=0.006",
        transform=fig.transFigure,
        facecolor="none",
        edgecolor="#c7c7c7",
        linewidth=1.0,
        clip_on=False,
        zorder=1000,
    )
    border.set_in_layout(False)
    fig.add_artist(border)


def aggregate(points: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_query = (
        points.groupby(["system", "runtime", "input_form", "months", "query"], as_index=False)
        .agg(
            latency_s=("latency_s", "median"),
            cost_usd=("cost_usd", "median"),
            start=("start", "first"),
            end=("end", "first"),
            repeats=("latency_s", "size"),
        )
        .sort_values(["system", "months", "query"])
    )
    summary = (
        per_query.groupby(["system", "runtime", "input_form", "months"], as_index=False)
        .agg(
            latency_s=("latency_s", "mean"),
            cost_usd=("cost_usd", "mean"),
            query_count=("query", "nunique"),
            repeats_total=("repeats", "sum"),
        )
        .sort_values(["system", "months"])
    )
    bad_cov = summary[summary["query_count"] != len(QUERY_SET)]
    if not bad_cov.empty:
        raise RuntimeError(f"missing query coverage: {bad_cov.to_dict('records')}")
    bad_rep = per_query[per_query["repeats"] != EXPECTED_REPEATS]
    if not bad_rep.empty:
        raise RuntimeError(f"unexpected repeat coverage: {len(bad_rep)} cells")
    summary["cost_musd"] = summary["cost_usd"] * 1000.0
    return per_query, summary


def verify_against_reference(per_query: pd.DataFrame, summary: pd.DataFrame) -> None:
    ref_pq = pd.read_csv(RECORDED / "reference_per_query_points.csv")
    ref_s = pd.read_csv(RECORDED / "reference_average_points.csv")
    key_pq = ["system", "runtime", "input_form", "months", "query"]
    merged = ref_pq.merge(per_query, on=key_pq, suffixes=("_ref", "_new"), how="outer", indicator=True)
    if not (merged["_merge"] == "both").all():
        raise SystemExit("per-query rows differ from the recorded reference")
    for col in ["latency_s", "cost_usd"]:
        if (merged[f"{col}_ref"] - merged[f"{col}_new"]).abs().max() > 1e-9:
            raise SystemExit(f"per-query {col} differs from the recorded reference")
    key_s = ["system", "runtime", "input_form", "months"]
    merged_s = ref_s.merge(summary, on=key_s, suffixes=("_ref", "_new"), how="outer", indicator=True)
    if not (merged_s["_merge"] == "both").all():
        raise SystemExit("summary rows differ from the recorded reference")
    for col in ["latency_s", "cost_usd", "cost_musd"]:
        if (merged_s[f"{col}_ref"] - merged_s[f"{col}_new"]).abs().max() > 1e-9:
            raise SystemExit(f"summary {col} differs from the recorded reference")
    print(f"verified: {len(per_query)} per-query and {len(summary)} summary rows match the recorded reference")


def draw(summary: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13.0,
            "axes.labelsize": 14.1,
            "legend.fontsize": 11.4,
            "xtick.labelsize": 12.6,
            "ytick.labelsize": 12.6,
            "axes.linewidth": 1.0,
            "figure.dpi": 220,
            "savefig.dpi": 300,
        }
    )

    fig, ax = plt.subplots(figsize=(5.35, 3.00))
    fig.subplots_adjust(left=0.18, right=0.985, bottom=0.20, top=0.72)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for system in SYSTEM_ORDER:
        sub = summary[summary["system"] == system].sort_values("months")
        if sub.empty:
            continue
        ax.plot(
            sub["cost_musd"],
            sub["latency_s"],
            color=SYSTEM_COLORS[system],
            linewidth=2.35,
            marker=SYSTEM_MARKERS[system],
            markersize=SYSTEM_MARKER_SIZES.get(system, 12.0),
            label=SYSTEM_LEGEND_LABELS[system],
            markeredgecolor="white",
            markeredgewidth=1.15,
            zorder=4,
        )

    ax.set_xlabel("Mean cost/query (milli-USD)", labelpad=7)
    ax.set_ylabel("Mean latency (s)", labelpad=8)
    max_x = float(summary["cost_musd"].max())
    max_y = float(summary["latency_s"].max())
    ax.set_xlim(0, max_x * 1.15)
    ax.set_ylim(0, max_y * 1.14)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=6))
    ax.tick_params(axis="both", which="major", width=1.0, length=4.2, colors="#111111", pad=3)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#111111")
        spine.set_linewidth(1.0)
    ax.grid(True, which="major", color="#d0d4d8", linewidth=0.62, alpha=0.7)
    legend_systems = [system for system in SYSTEM_ORDER if not summary[summary["system"] == system].empty]
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=SYSTEM_COLORS[system],
            linewidth=2.35,
            marker=SYSTEM_MARKERS[system],
            markersize=SYSTEM_LEGEND_MARKER_SIZES.get(system, SYSTEM_MARKER_SIZES.get(system, 12.0)),
            markeredgecolor="white",
            markeredgewidth=SYSTEM_LEGEND_MARKER_EDGE_WIDTHS.get(system, 1.0),
            label=SYSTEM_LEGEND_LABELS[system],
        )
        for system in legend_systems
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.525, 0.736),
        bbox_transform=fig.transFigure,
        ncol=3,
        frameon=True,
        facecolor="none",
        edgecolor="none",
        framealpha=0.0,
        borderpad=0.35,
        labelspacing=0.36,
        handlelength=1.65,
    )
    _draw_legend_border_overlay(fig, legend)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(
            OUT_DIR / f"eval_athena_vivace_async_window_average.{ext}",
            bbox_inches="tight",
            pad_inches=0.08,
            facecolor="white",
        )
    plt.close(fig)


def main() -> None:
    points = pd.read_csv(RECORDED / "points_unified.csv")
    per_query, summary = aggregate(points)
    verify_against_reference(per_query, summary)
    draw(summary)
    print(f"wrote {OUT_DIR / 'eval_athena_vivace_async_window_average.pdf'}")


if __name__ == "__main__":
    main()
