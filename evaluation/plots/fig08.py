"""Figure 8. Total latency across TPC-BiH scale factors."""

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

COL = 3.337
INK = "#151515"
VLINE = "#b4b4b4"
HGRID = "#ceced0"


def setup():
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 7.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.64,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 2,
            "ytick.major.size": 2.0,
            "xtick.major.width": 0.45,
            "ytick.major.width": 0.45,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "hatch.linewidth": 0.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.compression": 9,
        }
    )


LEGEND_LENGTH = 23.5  # points


def legend_line(key, stroke):
    """Keep each sample centered on its marker, drawing whole dashes at both ends."""
    if stroke["linestyle"] == "-":
        return stroke
    n = {"athena": 5, "single": 4, "mobility": 7}[key]
    on, off = stroke["linestyle"][1]
    scale = LEGEND_LENGTH / (stroke["linewidth"] * (n * on + (n - 1) * off))
    return dict(stroke, linestyle=(0, (on * scale, off * scale)))


def draw(tables, out):
    setup()
    rows = tables["fig8"]
    # Scale the panel and keep legend and type sizes in points.
    original_height, height_scale = 1.72, 0.90
    h = original_height * height_scale
    fig = plt.figure(figsize=(COL, h), dpi=350)
    left, right, bottom, top = 0.49, 0.05, 0.325, 0.35
    plot_height = (original_height - bottom - top) * height_scale
    ax = fig.add_axes([left / COL, bottom / h, (COL - left - right) / COL, plot_height / h])
    ax.set_yscale("log")
    ax.set_ylim(1, 1500)
    ax.set_xlim(-0.4, 4.4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#cdd2d8", linewidth=0.45)
    for i in range(1, 5):
        ax.axvline(i - 0.5, color="#e1e4ea", linewidth=0.4, zorder=0)
    series = [
        ("L", "Vivace L", "#2058a4", "o", 5.75, True, "-", 1.62),
        ("athena", "Athena Best", "#858991", "s", 4.8, False, (0, (3.3, 1.8)), 1.1),
        ("single", "DuckDB (Lambda)", "#20916f", "^", 6.6, True, (0, (4.75, 1.8)), 1.27),
        ("ebs", "DuckDB (EC2)", "#dc7031", "D", 4.4, False, "-", 1.2),
        ("mobility", "MobilityDB", "#b35e91", "v", 5.3, False, (0, (1.5, 1.4)), 1.2),
    ]
    xs = range(5)
    handles = {}
    for key, label, colour, marker, size, filled, dash, lw in series:
        transform = ax.transData
        stroke = dict(linewidth=lw, linestyle=dash, solid_capstyle="round")
        dot = dict(
            marker=marker,
            markersize=size,
            markerfacecolor=colour if filled else "white",
            markeredgecolor="white" if filled else colour,
            markeredgewidth=0.55 if filled else 1,
        )
        y = [r["L_total_s" if key == "L" else key + "_s"] for r in rows]
        assert min(y) > 1 and max(y) < 1500
        ax.plot(xs, y, color=colour, transform=transform, zorder=2, **stroke)
        ax.plot(xs, y, color=colour, transform=transform, zorder=3, linestyle="none", **dot)
        handles[key] = Line2D([], [], label=label, color=colour, **legend_line(key, stroke), **dot)
    ax.set_xticks(xs, [r["scale"] for r in rows], fontsize=8.25)
    ax.tick_params(axis="x", length=2, pad=1.75)
    ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.yaxis.set_minor_locator(FixedLocator([2, 5, 20, 50, 200, 500]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="major", labelsize=8.2, length=2.5, pad=2)
    ax.tick_params(axis="y", which="minor", length=1.4)
    ax.set_xlabel("TPC-BiH scale", fontsize=8.5, labelpad=1.7)
    ax.set_ylabel("Total latency (s)", fontsize=8.4, labelpad=2)
    # Increasing latency at h16. Keep the draw order above for overlapping markers.
    for keys, y in ((("L", "ebs", "athena"), 0.993), (("single", "mobility"), 0.916)):
        fig.legend(
            handles=[handles[key] for key in keys],
            loc="upper center",
            bbox_to_anchor=(0.5, 1 - (1 - y) / height_scale),
            ncol=len(keys),
            frameon=False,
            fontsize=7.75,
            handlelength=LEGEND_LENGTH / 7.75,
            handletextpad=0.37,
            columnspacing=1.16,
            borderpad=0,
            borderaxespad=0,
        )
    fig.savefig(
        out / "vivace_tpcbih_scaling_compact_l15.pdf",
        dpi=600,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
