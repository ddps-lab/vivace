r"""Per-dataset latency|cost panels + shared legend for the final 3-dataset benchmark.

Outputs, into both the canonical figures dir and overleaf/figures:
  - eval_final_legend.pdf            : horizontal legend (Athena SCD2 / Vivace ICP)
  - eval_final_spotlake_latency_cost.pdf
  - eval_final_caiso_latency_cost.pdf
  - eval_final_wiki_latency_cost.pdf

Each per-dataset PDF is latency (left) | cost (right), Athena vs Vivace, with no
x-axis labels (the bars are identified by the shared legend rendered separately).
LaTeX places the legend on its own row above the three (a)/(b)/(c) \subfloat
columns in a single-column figure.

Source table: results/.../final_3dataset_2system_10query_20260610/tables/
final_paper_facing_3dataset_2system.csv (paper-facing canonical aggregate).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results/recorded/final_3dataset/final_paper_facing_3dataset_2system.csv"
OUT_DIR = ROOT / "results/figures"
OVERLEAF_DIR = OUT_DIR

DATASETS = [
    ("spotlake_aws", "eval_final_spotlake_latency_cost", "12-month"),
    ("caiso_dam_lmp", "eval_final_caiso_latency_cost", "12-month"),
    ("wiki_enwiki_revision_size", "eval_final_wiki_latency_cost", "3-month"),
]
SYSTEMS = ["Athena SCD2", "VIVACE ICP"]
DISPLAY_LABELS = {"Athena SCD2": "Athena SCD2", "VIVACE ICP": "Vivace ICP"}
COLORS = {"Athena SCD2": "#8c564b", "VIVACE ICP": "#1f77b4"}
HATCHES = {"Athena SCD2": "//", "VIVACE ICP": "\\\\"}


def _save(fig, basename: str, dpi: int = 320, pad_inches: float = 0.1) -> None:
    pdf = OUT_DIR / f"{basename}.pdf"
    png = OUT_DIR / f"{basename}.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(png, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)


def render_legend() -> None:
    fig = plt.figure(figsize=(3.0, 0.3))
    handles = [
        Patch(
            facecolor=COLORS[s],
            edgecolor="#222222",
            linewidth=0.35,
            hatch=HATCHES[s],
            label=DISPLAY_LABELS[s],
        )
        for s in SYSTEMS
    ]
    leg = fig.legend(
        handles=handles, loc="center", ncol=2, frameon=True,
        fontsize=13, handlelength=1.3, handleheight=1.1, columnspacing=1.8, borderpad=0.45,
    )
    # Gray box around the legend.
    frame = leg.get_frame()
    frame.set_edgecolor("#999999")
    frame.set_facecolor("white")
    frame.set_linewidth(0.8)
    # Tight crop: drop the default 0.1in vertical whitespace that otherwise
    # bakes a large gap between this legend strip and the subfloat row in LaTeX.
    # Keep a hair of pad so the gray border itself is not clipped.
    _save(fig, "eval_final_legend", pad_inches=0.03)


def _panel(ax, values, *, ylabel, ratio_text, value_fmt):
    x = range(len(SYSTEMS))
    ax.bar(
        x,
        values,
        color=[COLORS[s] for s in SYSTEMS],
        edgecolor="#222222",
        linewidth=0.35,
        hatch=[HATCHES[s] for s in SYSTEMS],
        width=0.70,
    )
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", color="#dddddd", linewidth=0.4)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, fontsize=8, labelpad=1.5)
    ax.set_ylim(top=max(values) * 1.40)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    top = max(values)
    for i, v in enumerate(values):
        ax.text(i, v + top * 0.035, value_fmt(v), ha="center", va="bottom", fontsize=7.5)
    ax.text(
        0.5, 1.0, ratio_text, transform=ax.transAxes, ha="center", va="top", fontsize=8,
        bbox={"boxstyle": "round,pad=0.13", "facecolor": "white", "edgecolor": "#cccccc"},
    )


def render() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OVERLEAF_DIR.mkdir(parents=True, exist_ok=True)
    render_legend()
    df = pd.read_csv(TABLE)

    for dataset_id, basename, window_label in DATASETS:
        sub = df[df["dataset"].eq(dataset_id)].set_index("system").loc[SYSTEMS]
        latency = list(sub["sum_median_latency_s"])
        cost_musd = list(sub["sum_median_cost_usd"] * 1000.0)
        lat_speedup = latency[0] / latency[1]
        cost_cheaper = cost_musd[0] / cost_musd[1]

        fig, axes = plt.subplots(
            1, 2, figsize=(1.95, 1.30),
            gridspec_kw={"wspace": 0.58, "left": 0.17, "right": 0.985, "top": 0.85, "bottom": 0.05},
        )
        _panel(axes[0], latency, ylabel="Latency (s)",
               ratio_text=f"{lat_speedup:.2f}x", value_fmt=lambda v: f"{v:.0f}")
        _panel(axes[1], cost_musd, ylabel="Cost (mUSD)",
               ratio_text=f"{cost_cheaper:.2f}x", value_fmt=lambda v: f"{v:.1f}")
        _save(fig, basename)
        print(f"{dataset_id:>28}: lat {lat_speedup:.2f}x / cost {cost_cheaper:.2f}x [{window_label}] -> {basename}.pdf")


if __name__ == "__main__":
    render()
