"""Figure 9. SpotLake latency and cost for AWS and Azure."""

import math

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

INK = "#161718"
STYLE = {
    "L": ("Vivace L", "#2058a4", "#123c78", ""),
    "C": ("Vivace C", "#9bc7ec", "#123b65", "////"),
    "athena": ("Athena Best", "#858991", "#171a1e", "----"),
}
# Match the sizes of the three files included by the manuscript, in PostScript points.
W = 240.264
LEG = 9.57731
H = 77
SPLIT = 133.308
Y = [(43.2872142857, 30.96), (8.5832142857, 27.504)]
XS = list(range(9))
CASES = [("AWS", 29.16), ("Azure", 3.06)]
WIDTH = 101.088
STEP = 0.273
BAR = 0.240


def canvas(w, h):
    return plt.figure(figsize=(w / 72, h / 72), dpi=360, facecolor="white")


def legend(fig, y):
    ht = fig.get_figheight() * 72
    handles = [
        Patch(label=label, facecolor=fill, edgecolor=edge, lw=0.5, hatch=hatch)
        for label, fill, edge, hatch in STYLE.values()
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, (y + LEG - 1) / ht),
        frameon=False,
        handleheight=0.77,
        fontsize=7.95,
        columnspacing=1.6,
        handlelength=1.25,
        handletextpad=0.40,
        borderaxespad=0,
        borderpad=0,
    )


def panel(fig, p, rows):
    x0 = y0 = 0
    w, h = (n * 72 for n in fig.get_size_inches())
    region, pad = CASES[p]
    r = [row for row in rows if row["source"] == region]
    assert [t["query"] for t in r] == [f"S{i}" for i in range(1, 10)]
    for fee, (bot, high) in enumerate(Y):
        ax = fig.add_axes(((x0 + pad) / w, (y0 + bot) / h, WIDTH / w, high / h))
        ax.set_xlim(-0.51, XS[-1] + 0.51)
        if fee:
            low, top = 0, 1.57
            ticks = [0, 0.5, 1.0, 1.5]
            names = ["0", "0.5", "1", "1.5"]
        else:
            ax.set_yscale("log")
            low, top = 0.17, 40.0
            ticks = [1.0, 10.0]
            names = ["1", "10"]
        ax.set_ylim(low, top)
        ax.set_yticks(ticks, names if p == 0 else [""] * len(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="y", length=2.15, direction="in", labelsize=7.3, pad=1.83)
        ax.set_xticks(XS, [v["query"] for v in r] if fee else [""] * 9)
        ax.tick_params(axis="x", length=0, labelsize=7.0, pad=1.24)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle=(0, (1.5, 1.7)), lw=0.46, color="#c9cdd2")
        if not p:
            ax.set_ylabel("Cost (¢)" if fee else "Latency (s)", fontsize=7.65)
            ax.yaxis.set_label_coords((8.9 - pad) / WIDTH, 0.5)
        for i, row in enumerate(r):
            for j, (k, (_, fill, edge, hatch)) in enumerate(STYLE.items()):
                value = row[k + "_cents"] if fee else row[k + ("_s" if k == "athena" else "_total_s")]
                assert low < value < top
                x = XS[i] + (j - 1) * STEP
                b = ax.bar(
                    x,
                    value - low,
                    bottom=low,
                    width=BAR,
                    color=fill,
                    edgecolor=edge,
                    linewidth=0.32,
                    hatch=hatch,
                    align="center",
                    zorder=3,
                ).patches[0]
                assert math.isclose(value, b.get_height() + b.get_y(), abs_tol=1e-12)
        if fee:
            val = math.ceil(100 * max(float(t[k + "_cents"]) for t in r[-3:] for k in STYLE)) / 100
            assert val == [0.05, 0.15][p]
            limit_y = 0.225
            ax.hlines(limit_y, XS[6] - 0.41, XS[8] + 0.41, colors="#414348", lw=0.46, zorder=5)
            ax.text(
                XS[7],
                0.25,
                f"≤{val:.2f}¢",
                color="#303136",
                fontsize=6.9,
                ha="center",
                va="bottom",
                bbox=None,
            )
        assert len(ax.patches) == 27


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
            "axes.linewidth": 0.57,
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

    def save(fig, name):
        fig.savefig(
            out / (name + ".pdf"),
            metadata={
                "CreationDate": None,
                "ModDate": None,
                "Title": "SpotLake latency and cost per query",
            },
        )
        plt.close(fig)

    fig = canvas(W, LEG)
    legend(fig, 0)
    save(fig, "vivace_spotlake_legend")
    for p, (region, _) in enumerate(CASES):
        fig = canvas([SPLIT, W - SPLIT][p], H)
        panel(fig, p, tables["spotlake"])
        save(fig, "vivace_spotlake_" + region.lower() + "_ordered_l15")
