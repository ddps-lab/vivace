"""Figure 7. Per-query results at h16."""

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

INK = "#161718"

SERIES = {
    "L": ("Vivace L", "#2058a4", "#123c78", "", "o"),
    "C": ("Vivace C", "#9bc7ec", "#123b65", "////", "o"),
    "athena": ("Athena Best", "#858991", "#171a1e", "----", "s"),
    "single": ("DuckDB (Lambda)", "#20916f", "#03281c", "\\\\\\\\", "^"),
    "ebs": ("DuckDB (EC2)", "#dc7031", "#361402", "....", "D"),
    "mobility": ("MobilityDB", "#b35e91", "#300820", "xxxx", "v"),
}
WIDTH, HEIGHT = 240.264, 111.456  # PDF points


def draw(tables, out):

    mpl.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 8.25,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "hatch.linewidth": 0.5,
            "xtick.major.size": 0,
            "ytick.major.size": 2.15,
            "ytick.major.width": 0.5,
            "pdf.compression": 9,
            "svg.fonttype": "none",
            "axes.formatter.useoffset": False,
        }
    )

    height = HEIGHT
    rows = sorted(tables["fig7"], key=lambda r: r["query"])

    assert [row["query"] for row in rows] == "R1 R2 R3a R3b R4 R5 R6 R7".split()
    methods = list(SERIES)
    fig = plt.figure(figsize=(WIDTH / 72, height / 72), dpi=288, facecolor="white")
    for keys, offset, spacing in ((methods[:3], 1.0, 1.5), (methods[3:], 10.7, 1.35)):
        handles = []
        for key in keys:
            label, color, edge, hatch, _ = SERIES[key]
            handles.append(Patch(label=label, facecolor=color, edgecolor=edge, lw=0.5, hatch=hatch))
        fig.legend(
            handles=handles,
            ncol=len(handles),
            loc="upper center",
            bbox_to_anchor=(0.5, (height - offset) / height),
            frameon=False,
            handleheight=0.77,
            fontsize=7.95,
            columnspacing=spacing,
            handlelength=1.25,
            handletextpad=0.40,
            borderaxespad=0,
            borderpad=0,
        )

    left = 33.0
    width = WIDTH - left - 1.55
    # The lower panel stays fixed. Only the top of the latency axis follows the legend.
    for cost, (bottom, top) in enumerate(((47.5, height - 22.5), (12, 42))):
        ax = fig.add_axes([left / WIDTH, bottom / height, width / WIDTH, (top - bottom) / height])
        ax.set_xlim(-0.52, len(rows) - 0.48)
        ax.set_yscale("log")
        if cost:
            low, high = 0.01, 3.0
            ticks, labels = [0.01, 0.1, 1], ["0.01", "0.1", "1"]
            keys, dx = methods[:4], 0.202
        else:
            low, high = 0.1, 2000
            ticks, labels = [0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"]
            keys, dx = methods, 0.137
        ax.set_ylim(low, high)
        ax.set_yticks(ticks, labels)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="y", length=2.2, direction="in", labelsize=7.7, pad=2.0)
        ax.set_xticks(range(len(rows)), [row["query"] if cost else "" for row in rows])
        ax.tick_params(axis="x", length=0, labelsize=8.45, pad=1.85)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle=(0, (1.5, 1.7)), lw=0.47, color="#c9cdd2")
        ax.set_ylabel("Cost (¢)" if cost else "Latency (s)", fontsize=8.5)
        ax.yaxis.set_label_coords((10.1 - left) / width, 0.5)
        for x, row in enumerate(rows):
            for i, key in enumerate(keys):
                center = x + dx * (i - (len(keys) - 1) / 2)
                _, color, edge, hatch, _ = SERIES[key]
                value = (
                    row[key + "_cents"]
                    if cost
                    else row[key + ("_total_s" if key in ("L", "C") else "_s")]
                )
                assert low < value < high
                ax.bar(
                    center,
                    value - low,
                    bottom=low,
                    width=dx - 0.025,
                    color=color,
                    edgecolor=edge,
                    linewidth=0.35,
                    hatch=hatch,
                    align="center",
                    zorder=3,
                )

    assert [len(ax.patches) for ax in fig.axes] == [48, 32]
    fig.savefig(
        out / "vivace_tpcbih_h16_ordered_compact_l15.pdf",
        metadata={
            "CreationDate": None,
            "ModDate": None,
            "Title": "TPC-BiH latency and cost by query at h16",
        },
    )
    plt.close(fig)
