r"""Version 2 of the final benchmark figure: grouped by metric.

Two panels, each a grouped bar chart over the three datasets:
  - eval_final_v2_latency_group.pdf : latency (s),  x = datasets, bars = systems
  - eval_final_v2_cost_group.pdf    : cost (mUSD),  x = datasets, bars = systems
Systems (Athena SCD2 / Vivace ICP) are identified by the shared legend
(eval_final_legend.pdf) rendered by render_final_3dataset_panels.py.

Source table: results/.../final_3dataset_2system_10query_20260610/tables/
final_paper_facing_3dataset_2system.csv (paper-facing canonical aggregate).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results/recorded/final_3dataset/final_paper_facing_3dataset_2system.csv"
OUT_DIR = ROOT / "results/figures"
OVERLEAF_DIR = OUT_DIR

DATASETS = [
    ("spotlake_aws", "SpotLake"),
    ("caiso_dam_lmp", "CAISO"),
    ("wiki_enwiki_revision_size", "Wiki"),
]
SYSTEMS = ["Athena SCD2", "VIVACE ICP"]
COLORS = {"Athena SCD2": "#8c564b", "VIVACE ICP": "#1f77b4"}
HATCHES = {"Athena SCD2": "//", "VIVACE ICP": "\\\\"}


def _save(fig, basename: str) -> None:
    pdf = OUT_DIR / f"{basename}.pdf"
    png = OUT_DIR / f"{basename}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=320, bbox_inches="tight")
    plt.close(fig)


def _group_panel(values_by_system, *, ylabel, ratios, value_fmt, basename, ylabel_fontsize=12):
    fig, ax = plt.subplots(figsize=(2.30, 1.42),
                           gridspec_kw={"left": 0.155, "right": 0.99, "top": 0.86, "bottom": 0.15})
    n = len(DATASETS)
    centers = range(n)
    w = 0.38
    athena = values_by_system["Athena SCD2"]
    vivace = values_by_system["VIVACE ICP"]
    ax.bar(
        [c - w / 2 for c in centers],
        athena,
        width=w,
        color=COLORS["Athena SCD2"],
        edgecolor="#222222",
        linewidth=0.35,
        hatch=HATCHES["Athena SCD2"],
    )
    ax.bar(
        [c + w / 2 for c in centers],
        vivace,
        width=w,
        color=COLORS["VIVACE ICP"],
        edgecolor="#222222",
        linewidth=0.35,
        hatch=HATCHES["VIVACE ICP"],
    )
    ax.set_xticks(list(centers))
    ax.set_xticklabels([lbl for _, lbl in DATASETS], fontsize=10.5)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.grid(axis="y", color="#dddddd", linewidth=0.4)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, fontsize=ylabel_fontsize, labelpad=1.5)
    top = max(max(athena), max(vivace))
    ax.set_ylim(top=top * 1.12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    trans = ax.get_xaxis_transform()  # x in data coords, y in axes fraction
    for i in centers:
        ax.text(i - w / 2, athena[i] + top * 0.02, value_fmt(athena[i]), ha="center", va="bottom",
                fontsize=8.6, color=COLORS["Athena SCD2"])
        ax.text(i + w / 2, vivace[i] + top * 0.02, value_fmt(vivace[i]), ha="center", va="bottom",
                fontsize=8.6, color=COLORS["VIVACE ICP"])
        # ratio pinned to a consistent top row across all groups (commented out per request)
        # ax.text(i, 0.96, ratios[i], transform=trans, ha="center", va="top",
        #         fontsize=10.3, color="#333333")
    _save(fig, basename)


def render() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OVERLEAF_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TABLE)
    by = {ds: df[df["dataset"].eq(ds)].set_index("system").loc[SYSTEMS] for ds, _ in DATASETS}

    lat = {s: [by[ds]["sum_median_latency_s"][s] for ds, _ in DATASETS] for s in SYSTEMS}
    cost = {s: [by[ds]["sum_median_cost_usd"][s] * 1000.0 for ds, _ in DATASETS] for s in SYSTEMS}
    lat_ratio = [f"{lat['Athena SCD2'][i] / lat['VIVACE ICP'][i]:.1f}x" for i in range(len(DATASETS))]
    cost_ratio = [f"{cost['Athena SCD2'][i] / cost['VIVACE ICP'][i]:.1f}x" for i in range(len(DATASETS))]

    _group_panel(lat, ylabel="Latency (s)", ratios=lat_ratio, ylabel_fontsize=13.2,
                 value_fmt=lambda v: f"{v:.0f}", basename="eval_final_v2_latency_group")
    _group_panel(cost, ylabel="Cost (mUSD)", ratios=cost_ratio,
                 value_fmt=lambda v: f"{v:.0f}", basename="eval_final_v2_cost_group")
    print("v2 latency ratios:", lat_ratio, "| cost ratios:", cost_ratio)


if __name__ == "__main__":
    render()
