"""Figure 2. Monthly cost and Athena latency."""

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

W, HT = 117.72, 82.0
LEFT, RIGHT, BOTTOM, TOP = 28.6, 6.4, 21.6, 22.6  # points
TICK, LABEL, LEGEND, VALUE = 8.0, 8.45, 7.5, 7.75


def frame():
    fig = plt.figure(figsize=(W / 72, HT / 72))
    ax = fig.add_axes([LEFT / W, BOTTOM / HT, (W - LEFT - RIGHT) / W, (HT - BOTTOM - TOP) / HT])
    ax.set_axisbelow(True)
    return fig, ax


def finish(out, fig, handles, name, xlabel, ylabel, xmid=None, ncol=1, extend_ylabel=False):
    # The longer cost label spans the plot and the x-axis title band.
    ymid = (HT - TOP + 1.6) / 2 if extend_ylabel else (HT - TOP + BOTTOM) / 2 - 0.6
    fig.text(
        (xmid or LEFT + (W - LEFT - RIGHT) / 2) / W,
        2.6 / HT,
        xlabel,
        ha="center",
        va="baseline",
        fontsize=LABEL,
    )
    fig.text(
        10.2 / W,
        ymid / HT,
        ylabel,
        rotation=90,
        ha="right",
        va="center",
        rotation_mode="default",
        fontsize=LABEL,
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.503, 1 - 1.2 / HT),
        ncol=ncol,
        frameon=False,
        handlelength=10.2 / LEGEND,
        handletextpad=2.8 / LEGEND,
        columnspacing=3.0 / LEGEND,
        labelspacing=0.2,
        borderaxespad=0,
        borderpad=0,
    )
    fig.savefig(out / (name + "_82pt.pdf"), dpi=300, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def cost(rows, out):
    q = [r["queries_per_hour"] for r in rows]
    monthly_rate = rows[0]["serverless_usd"] / q[0]
    fig, ax = frame()
    hs = []
    # the two always-on costs are flat, so there are no grid lines here, each line has its own dash, and a dot marks where the serverless line meets it
    for key, label, c, ls, lw, z in (
        ("serverless_usd", "Serverless (S3)", "#2a78d6", "-", 2.0, 4),
        ("file_scan_usd", "Always-on (S3)", "#7b3fb8", (0, (1.1, 0.9)), 1.8, 3),
        ("local_usd", "Always-on", "#0f7a54", (0, (2.4, 0.9)), 1.8, 3),
    ):
        hs += ax.plot(q, [r[key] for r in rows], color=c, lw=lw, ls=ls, label=label, zorder=z)
        if key != "serverless_usd":
            y = rows[0][key]
            b = y / monthly_rate
            ax.vlines(b, 0.4, y, color="#555555", lw=0.6, zorder=2)
            ax.plot(
                [b], [y], "o", ms=4.6, color=c, markeredgecolor="black", markeredgewidth=0.4, zorder=5
            )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1, 4, 16, 64, 256, 1024]))
    ax.set_xticklabels(["1", "4", "16", "64", "256", "1K"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax.set_yticklabels(["1", "10", "100", "1K"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(1, 1024)
    ax.set_ylim(0.4, 6000)
    finish(
        out,
        fig,
        hs,
        "vivace_cost_by_query_frequency",
        "Queries per hour",
        "Monthly cost (\\$)",
        ncol=2,
        extend_ylabel=True,
    )


def athena(rows, out):
    fig, ax = frame()
    ax.grid(axis="y", color="#dddddd", linewidth=0.4)
    hs = []
    x = [int(r["scale"][1:]) for r in rows]
    for arm, label, c, m in (
        ("base_s", "Baseline SQL", "#2a78d6", "o"),
        ("time_s", "Time-partitioned SQL", "#eb6834", "s"),
    ):
        y = [r[arm] for r in rows]
        hs += ax.plot(
            x,
            y,
            marker=m,
            ms=3.9 if m == "o" else 3.6,
            lw=1.4,
            color=c,
            markeredgecolor="black",
            markeredgewidth=0.4,
            label=label,
            zorder=3,
        )
        low = arm == "time_s"
        label_style = dict(
            textcoords="offset points",
            ha="right",
            fontsize=VALUE,
            color="#333333",
            bbox=dict(boxstyle="square,pad=0.03", fc="white", ec="none"),
            zorder=2.5,
        )
        ax.annotate(
            f"{y[0]:.1f} s",
            (x[0], y[0]),
            xytext=(-4.8, 1.5 if low else 5.3),
            va="center" if low else "bottom",
            **label_style,
        )
        ax.annotate(
            f"{y[-1]:.1f} s",
            (x[-1], y[-1]),
            xytext=(0, 2.85) if low else (-4.8, -2.5),
            va="bottom",
            **label_style,
        )
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8]))
    ax.set_xticklabels(["1×", "2×", "4×", "8×"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.35, 9.8)
    ax.set_ylim(0, 86)
    ax.yaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80]))
    finish(
        out,
        fig,
        hs,
        "vivace_athena_sql_latency",
        "Data scale (orders history)",
        "Latency (s)",
        xmid=68.5,
    )


def draw(tables, out):

    plt.rcParams.update(
        {
            "font.family": "Linux Libertine O",
            "font.size": LABEL,
            "axes.labelsize": LABEL,
            "xtick.labelsize": TICK,
            "ytick.labelsize": TICK,
            "legend.fontsize": LEGEND,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.major.pad": 1.8,
            "ytick.major.pad": 1.6,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    cost(tables["fig2-cost"], out)
    athena(tables["fig2-latency"], out)
