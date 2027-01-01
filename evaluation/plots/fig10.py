"""Figure 10. Replanning ratios and fixed-memory measurements at h16."""

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text

ROW_HEIGHTS = (10, 16, 10)
TICK_BAND = 10
INK = "#121619"
STAGES = (
    ("Leaf", "leaf_client_s", "#2a8246", "#124925", "///"),
    ("Reducer", "reducer_s", "#394ea9", "#192967", ""),
    ("Root", "root_s", "#d7842d", "#733d0e", chr(92) * 3),
)


def canvas(w, h):
    return plt.figure(figsize=(w / 72, h / 72), facecolor="white")


def save(f, out, name):
    f.canvas.draw()
    renderer = f.canvas.get_renderer()
    boxes = []
    for label in f.findobj(Text):
        if not label.get_visible() or not label.get_text().strip():
            continue
        b = label.get_window_extent(renderer)
        assert f.bbox.contains(b.x0, b.y0) and f.bbox.contains(b.x1, b.y1), (name, label.get_text(), b)
        assert not any(b.overlaps(other) for other in boxes), (name, label.get_text())
        boxes.append(b)
    f.savefig(
        out / (name + ".pdf"),
        metadata={"Creator": "Vivace", "Title": name, "CreationDate": None, "ModDate": None},
    )
    plt.close(f)


def bars(out, rows, field, title, left, width, right, domain, ticks, filename):
    # Original 240.264 bp column, same row baselines, scale limits, hatches and legend.
    w, h = left + width + right, 86
    fig = canvas(w, h)
    ax = fig.add_axes([left / w, 20 / h, width / w, 62.8 / h], xlim=(0, domain), ylim=(-0.5, 3.5))
    ax.set_xticks(ticks, labels=[str(t) for t in ticks], fontsize=6.8)
    ax.set_yticks([])
    ax.tick_params(axis="x", pad=1.25)
    ax.grid(axis="x", color="#cdd1d4", lw=0.37)
    labels = ("Vivace L", "w/o time\nexchange", "w/o partial\nstate transfer", "w/o early\nreduction")
    for i, row in enumerate(rows):
        y = 3 - i
        value = row[field]
        if field == "input_GB":
            ax.annotate(
                labels[i],
                (0, y),
                xytext=(-2.25, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=6.75 if i == 2 else 7.45,
                linespacing=0.92,
                weight="bold" if i == 0 else "normal",
            )
        if field == "seconds":
            offset = 0
            for _, col, face, edge, hatch in STAGES:
                size = float(row[col])
                ax.barh(
                    y,
                    size,
                    height=0.635,
                    left=offset,
                    facecolor=face,
                    edgecolor=edge,
                    hatch=hatch,
                    linewidth=0.31,
                )
                offset += size
            assert abs(offset - value) < 1e-7
        else:
            ax.barh(
                y,
                value,
                height=0.635,
                facecolor="#383838" if not i else "#d5d5d5",
                edgecolor="#383838",
                hatch="" if not i else "///",
                linewidth=0.32,
            )
        ax.annotate(
            f"{value:.2f}",
            (value, y),
            xytext=(1.07, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=6.75,
            bbox={"facecolor": "white", "edgecolor": "none", "boxstyle": "square,pad=0.025"},
        )
    ax.set_xlabel(title, fontsize=7.25, labelpad=1.3)
    if field == "seconds":
        handles = [
            Patch(label=label, facecolor=face, edgecolor=edge, hatch=hatch, lw=0.35)
            for label, _, face, edge, hatch in STAGES
        ]
        ax.legend(
            handles=handles,
            loc="upper right",
            frameon=True,
            facecolor="white",
            framealpha=1,
            edgecolor="none",
            fancybox=False,
            borderpad=0.16,
            borderaxespad=0.12,
            fontsize=7.25,
            handlelength=1.24,
            handleheight=0.73,
            labelspacing=0.28,
            handletextpad=0.36,
        )
    save(fig, out, filename)


def draw(tables, out):

    mpl.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 320,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.linewidth": 0.54,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 2,
            "xtick.major.width": 0.46,
            "hatch.linewidth": 0.38,
        }
    )

    def dist(measure, span, ticks, colors, filename):
        w, h = 38, TICK_BAND + sum(ROW_HEIGHTS)
        fig = plt.figure(figsize=(w / 72, h / 72), facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(0, h))
        ax.set_axis_off()
        fill, edge, median = colors

        def x(v):
            a, b = np.log(span)
            left = 2.2 if measure == "usd" else 1.0
            return left + (np.log(v) - a) / (b - a) * (w - left - 1.0)

        for k in ticks:
            ref = k == 1
            ax.plot(
                [x(k)] * 2,
                [TICK_BAND, h],
                color="#364555" if ref else "#abb9c5",
                lw=0.62 if ref else 0.4,
                ls=(0, (2, 1.6)) if ref else (0, (1, 1.4)),
            )
            ax.plot([x(k)] * 2, [TICK_BAND, TICK_BAND - 1.6], color=INK, lw=0.42)
            ax.text(
                x(k),
                3.85,
                f"{k:g}",
                ha="center",
                va="center",
                weight="bold" if ref else "normal",
                fontsize=6.6,
                color=INK,
            )
        row_top = h
        for arm, row_height in zip("BCD", ROW_HEIGHTS, strict=True):
            y = row_top - row_height / 2
            row_top -= row_height
            values = [row[measure + "_ratio"] for row in tables["removal-pairs"] if row["arm"] == arm]
            points = np.quantile(values, [0, 0.25, 0.5, 0.75, 1], method="linear")
            lo, q1, mid, q3, hi = x(points)
            assert 0.5 < lo <= q1 <= mid <= q3 <= hi < w - 0.5
            ax.plot([lo, hi], [y, y], color="#303a43", lw=0.66, solid_capstyle="butt")
            for val in (lo, hi):
                ax.plot([val] * 2, [y - 2, y + 2], color="#26303a", lw=0.68, solid_capstyle="butt")
            ax.add_patch(Rectangle((q1, y - 2.975), q3 - q1, 5.95, fc=fill, ec=edge, lw=0.53, zorder=3))
            ax.plot(
                [mid] * 2,
                [y - 3.09, y + 3.09],
                lw=1.03,
                color=median if q3 - q1 > 1.4 else edge,
                solid_capstyle="butt",
                zorder=4,
            )
        save(fig, out, filename)

    dist(
        "seconds",
        (0.55, 48),
        (1, 4, 16),
        ("#2a6199", "#103762", "#ffffff"),
        "vivace_replanning_time_58_compact_l15",
    )
    dist(
        "usd",
        (0.16, 6),
        (0.25, 1, 4),
        ("#a1c4e3", "#215888", "#132f48"),
        "vivace_replanning_cost_58_compact_l15",
    )

    rows = tables["fig10b"]
    assert [row["arm"] for row in rows] == list("ABCD")
    assert [row["stages"] for row in rows] == ["32+16+1", "128+4+1", "32+16+1", "32+16+1"]
    bars(out, rows, "input_GB", "Read (GB)", 37.3, 47.9, 2.207, 7.4, (0, 2, 4, 6), "vivace_r3b_read")
    bars(
        out,
        rows,
        "exchange_GB",
        "Exchange (GB)",
        3,
        49,
        2.207,
        3.65,
        (0, 1, 2, 3),
        "vivace_r3b_exchange",
    )
    bars(
        out,
        rows,
        "seconds",
        "Execution time (s)",
        3,
        92.1,
        3.55,
        20.1,
        (0, 5, 10, 15, 20),
        "vivace_r3b_execution",
    )
