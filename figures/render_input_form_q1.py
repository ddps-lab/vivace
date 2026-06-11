from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FIG_DIR = Path(__file__).resolve().parent
ROOT = FIG_DIR.parent
DATA_DIR = ROOT / "results" / "recorded" / "input_form_q1"
OUT_DIR = ROOT / "results" / "figures"
FIGURE_DIR = OUT_DIR
OVERLEAF_FIGURE_DIR = OUT_DIR
OVERLEAF_EVAL_Q1_LATENCY = OVERLEAF_FIGURE_DIR / "eval_q1_input_form_latency.pdf"

REPEATS = DATA_DIR / "remote_lambda_repeats.csv"
SUMMARY = DATA_DIR / "remote_lambda_summary.csv"

FORM_ORDER = ["scd2", "interval"]
FORM_LABELS = {
    "scd2": "SCD2 source",
    "interval": "Vivace ICP",
    "interval_duration": "dICP",
}
FORM_COLORS = {
    "scd2": "#d55e00",
    "interval": "#0072b2",
    "interval_duration": "#009e73",
}
FORM_HATCHES = {
    "scd2": "//",
    "interval": "\\\\",
    "interval_duration": "xx",
}
FORM_MARKERS = {
    "scd2": "o",
    "interval": "s",
    "interval_duration": "^",
}
PRESENTATION_SOURCE_FILE_COUNTS = {1, 3, 5, 7, 9, 11, 13}


def _to_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _read_measurements() -> pd.DataFrame:
    if REPEATS.exists():
        df = pd.read_csv(REPEATS)
        df = df[df["status"].eq("ok")].copy()
        for column in [
            "lambda_duration_s",
            "carry_in_s",
            "in_range_s",
            "build_intervals_s",
            "input_read_build_s",
            "q1_operator_s",
            "transport_s",
            "other_lambda_s",
            "files_touched",
        ]:
            if column in df.columns:
                df[column] = _to_float(df[column])
            else:
                df[column] = 0.0
        if "input_read_build_s" not in df.columns or float(df["input_read_build_s"].max()) == 0.0:
            df["input_read_build_s"] = df["carry_in_s"] + df["in_range_s"] + df["build_intervals_s"]
        df["other_lambda_s"] = (
            df["lambda_duration_s"] - df["input_read_build_s"] - df["q1_operator_s"] - df["transport_s"]
        ).clip(lower=0.0)
        return df

    df = pd.read_csv(SUMMARY)
    rows: list[dict[str, object]] = []
    for rec in df.to_dict("records"):
        rows.append(
            {
                "form": rec["form"],
                "window_start": rec["window_start"],
                "window_end": rec["window_end"],
                "repeat": 0,
                "status": "ok",
                "lambda_duration_s": rec["lambda_duration_s_median"],
                "carry_in_s": rec.get("carry_in_s_median", 0.0),
                "in_range_s": rec.get("in_range_s_median", 0.0),
                "build_intervals_s": rec["build_intervals_s_median"],
                "input_read_build_s": rec.get("input_read_build_s_median", rec["build_intervals_s_median"]),
                "files_touched": rec["files_touched"],
                "q1_operator_s": rec.get("q1_operator_s_median", 0.0),
                "transport_s": rec.get("transport_s_median", 0.0),
                "other_lambda_s": rec.get("other_lambda_s_median", 0.0),
            }
        )
    df = pd.DataFrame(rows)
    df["other_lambda_s"] = (
        _to_float(df["lambda_duration_s"])
        - _to_float(df["input_read_build_s"])
        - _to_float(df["q1_operator_s"])
        - _to_float(df["transport_s"])
    ).clip(lower=0.0)
    return df


def build_plot_points() -> pd.DataFrame:
    df = _read_measurements()
    df = df[df["form"].isin(FORM_ORDER)].copy()
    if df.empty:
        raise ValueError("No supported input-form measurements found")

    scd2_files = (
        df[df["form"].eq("scd2")]
        .groupby("window_start", as_index=False)
        .agg(scd2_source_files_read=("files_touched", "median"))
    )
    if scd2_files.empty:
        raise ValueError("SCD2 rows are required to define the x-axis")

    df = df.merge(scd2_files, on="window_start", how="inner")
    grouped = (
        df.groupby(["form", "window_start", "window_end", "scd2_source_files_read"], as_index=False)
        .agg(
            lambda_median_s=("lambda_duration_s", "median"),
            lambda_min_s=("lambda_duration_s", "min"),
            lambda_max_s=("lambda_duration_s", "max"),
            build_median_s=("build_intervals_s", "median"),
            build_min_s=("build_intervals_s", "min"),
            build_max_s=("build_intervals_s", "max"),
            input_read_build_median_s=("input_read_build_s", "median"),
            input_read_build_min_s=("input_read_build_s", "min"),
            input_read_build_max_s=("input_read_build_s", "max"),
            q1_operator_median_s=("q1_operator_s", "median"),
            transport_median_s=("transport_s", "median"),
            other_lambda_median_s=("other_lambda_s", "median"),
            files_read_median=("files_touched", "median"),
            repeats=("lambda_duration_s", "size"),
        )
        .sort_values(["scd2_source_files_read", "form"])
    )
    grouped["form_label"] = grouped["form"].map(FORM_LABELS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(OUT_DIR / "plot_points.csv", index=False)
    return grouped


def presentation_points(points: pd.DataFrame) -> pd.DataFrame:
    selected = points[
        points["scd2_source_files_read"].round().astype(int).isin(PRESENTATION_SOURCE_FILE_COUNTS)
    ].copy()
    selected.to_csv(OUT_DIR / "plot_points_presentation_step2.csv", index=False)
    return selected


def _plot_series(
    ax: plt.Axes,
    data: pd.DataFrame,
    *,
    median_col: str,
    min_col: str,
    max_col: str,
    ylabel: str,
) -> None:
    for form in FORM_ORDER:
        sub = data[data["form"].eq(form)].sort_values("scd2_source_files_read")
        if sub.empty:
            continue
        x = sub["scd2_source_files_read"].to_numpy(dtype=float)
        y = sub[median_col].to_numpy(dtype=float)
        y_low = y - sub[min_col].to_numpy(dtype=float)
        y_high = sub[max_col].to_numpy(dtype=float) - y
        ax.errorbar(
            x,
            y,
            yerr=np.vstack([y_low, y_high]),
            color=FORM_COLORS[form],
            marker=FORM_MARKERS[form],
            markersize=4.5,
            linewidth=1.55,
            elinewidth=0.8,
            capsize=2.2,
            label=FORM_LABELS[form],
            zorder=3 if form == "scd2" else 4,
        )
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)


def draw(points: pd.DataFrame) -> None:
    points = presentation_points(points)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 16.4,
            "axes.labelsize": 16.9,
            "legend.fontsize": 15.4,
            "xtick.labelsize": 15.6,
            "ytick.labelsize": 15.8,
            "axes.linewidth": 0.75,
            "figure.dpi": 180,
        }
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    OVERLEAF_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    windows = (
        points[["window_start", "scd2_source_files_read"]]
        .drop_duplicates()
        .sort_values("window_start")
        .reset_index(drop=True)
    )
    by_key = {(row.form, row.window_start): row for row in points.itertuples(index=False)}
    group_x = np.arange(len(windows), dtype=float)
    width = 0.32
    offsets = {"scd2": -width / 2, "interval": width / 2}

    fig, ax = plt.subplots(figsize=(7.1, 2.44))
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.28, top=0.76)

    for form in FORM_ORDER:
        xs: list[float] = []
        totals: list[float] = []
        for idx, window in enumerate(windows["window_start"]):
            row = by_key.get((form, window))
            if row is None:
                continue
            xs.append(group_x[idx] + offsets[form])
            totals.append(float(row.lambda_median_s))
        ax.bar(
            xs,
            totals,
            width=width * 0.92,
            color=FORM_COLORS[form],
            edgecolor="#222222",
            linewidth=0.35,
            hatch=FORM_HATCHES[form],
            label=FORM_LABELS[form],
            zorder=3,
        )

    ax.set_ylabel("Latency (s)")
    ax.set_xlabel("One-month query window")
    ax.grid(True, axis="y", color="#d9d9d9", linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.06),
        frameon=True,
        ncols=2,
        borderpad=0.35,
        handlelength=1.4,
        columnspacing=1.4,
    )

    tick_idx = np.arange(len(windows))
    bottom_labels = []
    for value in windows.loc[tick_idx, "window_start"]:
        ts = pd.to_datetime(value)
        bottom_labels.append(f"{ts:%Y}\n{ts:%m}")
    ax.set_xticks(group_x[tick_idx])
    ax.set_xticklabels(bottom_labels)
    ax.set_xlim(-0.58, len(windows) - 0.42)

    for ext in ["pdf", "png"]:
        fig.savefig(OUT_DIR / f"eval_scd2_vs_closed_input_forms_q1.{ext}", bbox_inches="tight")
        fig.savefig(FIGURE_DIR / f"eval_scd2_vs_closed_input_forms_q1_e2e_bar.{ext}", bbox_inches="tight")
        fig.savefig(OUT_DIR / f"eval_scd2_vs_closed_input_forms_q1_e2e_bar.{ext}", bbox_inches="tight")
    fig.savefig(OVERLEAF_EVAL_Q1_LATENCY, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    points = build_plot_points()
    draw(points)


if __name__ == "__main__":
    main()
