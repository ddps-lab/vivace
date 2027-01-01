"""Figure 11. Memory estimates and the latency tolerance sweep."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import NullLocator

PANEL_HEIGHT = 82.0
PLOT_TOP = 20.5
PLOT_BOTTOM = 19.24


def memory(rows, out):
    mpl.rcdefaults()
    inst = rows
    assert len(inst) == 23
    red = "#A32620"
    darkred = "#651511"
    ink = "#151515"
    W, H = 133.58678, PANEL_HEIGHT
    mpl.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 7.5,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.linewidth": 0.62,
            "axes.edgecolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.major.width": 0.45,
            "ytick.major.width": 0.45,
            "xtick.major.pad": 1.65,
            "ytick.major.pad": 1.65,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.compression": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    # Align the category labels with the x-axis title in (b), one text row below its ticks.
    left, bottom, right, top = 25.47, PLOT_BOTTOM - 7.984375, 3.12, PLOT_TOP
    f = plt.figure(figsize=(W / 72, H / 72), dpi=360)
    a = f.add_axes([left / W, bottom / H, (W - right - left) / W, (H - top - bottom) / H])
    a.set_yscale("log")
    a.yaxis.set_minor_locator(NullLocator())
    a.set_ylim(0.3, 25000)
    a.axhspan(9, 25000, color="#F9E9E5", lw=0, zorder=0)
    a.axhline(9, color=ink, lw=0.55, ls=(0, (4, 2)), zorder=1)
    a.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1k", "10k"])
    a.tick_params(length=2, labelsize=7.4, pad=1.8)
    a.set_ylabel("Peak memory (GiB)", fontsize=7.6, labelpad=0.8)
    # Extend the y title toward the category labels, keeping it clear of the legend.
    a.yaxis.label.set_y(0.5 - 3.5 / (H - top - bottom))
    sty = [
        ("footer_gib", "^", red, darkred, 2.55, "Est. without histogram"),
        ("histogram_gib", "o", "#273440", "#273440", 2.12, "Est. with histogram"),
        ("warm_gib", "s", "white", ink, 2.06, "Actual usage"),
    ]
    i = 0
    groups = []
    for dataset in ("TPC-BiH", "SpotLake"):
        group = sorted(
            [
                x
                for x in inst
                if ("SpotLake" if x["source"] in ("AWS", "Azure") else "TPC-BiH") == dataset
            ],
            key=lambda v: v["footer_gib"],
        )
        groups.append((i + (len(group) - 1) / 2, dataset))
        for r in group:
            y = [r[k] for k, *_ in sty]
            a.plot([i, i], [min(y), max(y)], color="#696c70", lw=0.44, zorder=2)
            for value, (_, m, fill, edge, size, _) in reversed(list(zip(y, sty, strict=True))):
                (mark,) = a.plot(
                    i, value, m, mfc=fill, mec=edge, ms=size, mew=0.46 if m == "s" else 0.35, zorder=3
                )
                assert mark.get_ydata()[0] == value
            i += 1
        if dataset == "TPC-BiH":
            assert len(group) == 15
            a.axvline(i, color="#b4b4b4", lw=0.48, ls=(0, (2.8, 1.8)), zorder=0)
            i += 1
    assert i == 24 and max(r["footer_gib"] for r in inst) < 25000
    a.set_xlim(-0.9, i - 0.1)
    a.set_xticks([x for x, _ in groups], [t for _, t in groups])
    a.text(
        0.02,
        0.965,
        "Above the 9 GiB limit",
        va="top",
        transform=a.transAxes,
        fontsize=7.2,
        style="italic",
        color=red,
    )
    handles = [
        Line2D([], [], marker=m, mfc=fill, mec=edge, ms=size + 0.65, ls="", mew=0.52, label=t)
        for _, m, fill, edge, size, t in sty
    ]
    args = {
        "loc": "upper left",
        "fontsize": 7,
        "frameon": False,
        "borderpad": 0,
        "borderaxespad": 0,
        "handlelength": 0.9,
        "handletextpad": 0.25,
        "labelspacing": 0.22,
    }
    f.legend(handles=handles[:1], bbox_to_anchor=(0.014, 0.986), **args)
    f.legend(
        handles=handles[1:], ncol=2, columnspacing=1.0, bbox_to_anchor=(0.014, 0.986 - 9 / H), **args
    )
    f.canvas.draw()
    runner = f.canvas.get_renderer()
    bbs = []
    for t in f.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        box = t.get_window_extent(runner).transformed(mpl.transforms.Affine2D().scale(72 / f.dpi))
        assert -0.4 < box.x0 and box.x1 < W + 0.4 and -0.4 < box.y0 and box.y1 < H + 0.4, (
            "outside",
            t.get_text(),
            list(box.extents),
        )
        for label, b in bbs:
            assert not (
                min(b.x1, box.x1) - max(b.x0, box.x0) > 0.25
                and min(b.y1, box.y1) - max(b.y0, box.y0) > 0.25
            ), ("collision", t.get_text(), label)
        bbs.append((t.get_text(), box))
    f.savefig(
        out / "vivace_histogram_fixed_23_82pt_aligned_l15.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(f)


def tolerance(rows, out):
    """Plot execution latency with graph construction, as in Table 5."""
    mpl.rcdefaults()
    INK = "#151515"
    column = 240.264
    W, H = 0.444 * column, PANEL_HEIGHT
    mpl.rcParams.update(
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
    C = {r["epsilon_pct"]: (r["relative_time"], r["relative_cost"]) for r in rows}
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=350)
    bx = fig.add_axes(
        [0.096 * column / W, PLOT_BOTTOM / H, 0.325 * column / W, (H - PLOT_TOP - PLOT_BOTTOM) / H]
    )
    E = sorted(C)
    X = [C[e][0] for e in E]
    Y = [C[e][1] for e in E]
    bx.plot(X, Y, "-", color="#52595C", lw=0.8, zorder=2)
    w = max(X) - 1
    for e in E:
        c = {15: "#2058a4", 100: "#8ab9df"}.get(e)
        bx.plot(
            *C[e],
            marker={15: "o", 100: "D"}.get(e, "o"),
            mfc=c or "white",
            mec={15: "#103d77", 100: "#123f70"}.get(e, "#343638"),
            ms={15: 2.8, 100: 3.8}.get(e, 1.8),
            mew=0.37,
            zorder=4,
        )
    for e, (dx, dy, ha, c) in {
        0: (5, -1, "left", INK),
        15: (-4.5, -3.6, "right", "#2058a4"),
        50: (3, 5.15, "left", INK),
        100: (0, -7.15, "center", "#123f70"),
        200: (5, 3.6, "right", INK),
    }.items():
        bx.annotate(
            f"{e}%",
            C[e],
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center" if e != 200 else "bottom",
            fontsize=7.4,
            color=c,
            fontweight="bold" if e in (15, 100) else "normal",
            zorder=5,
        )
    bx.set_xlim(1 - 0.31 * w, 1 + 1.07 * w)
    bx.set_ylim(0.4, 1.075)
    assert all(bx.get_ylim()[0] < y < bx.get_ylim()[1] for y in Y)
    ticks_x = [t for t in (1, 1.5, 2, 2.5) if t < 1 + 1.07 * w]
    bx.set_xticks(ticks_x, [f"{t:.1f}" for t in ticks_x])
    bx.set_yticks([0.4, 0.6, 0.8, 1], ["0.4", "0.6", "0.8", "1.0"])
    bx.tick_params(length=2, labelsize=7.4, pad=1.8)
    bx.set_xlabel("Relative latency", fontsize=7.6, labelpad=1)
    bx.set_ylabel("Relative cost", fontsize=7.6, labelpad=1.2)
    handles = [
        Line2D([], [], marker="o", color="#2058a4", ms=4.2, ls="", label="Vivace L"),
        Line2D(
            [], [], marker="D", mfc="#8ab9df", mec="#123f70", mew=0.6, ms=3.8, ls="", label="Vivace C"
        ),
    ]
    opts = {
        "fontsize": 7,
        "frameon": False,
        "borderpad": 0,
        "borderaxespad": 0,
        "handlelength": 0.9,
        "handletextpad": 0.25,
        "labelspacing": 0.22,
    }
    three = fig.legend(
        handles=handles,
        ncol=1,
        loc="upper right",
        bbox_to_anchor=(1 - 0.022 * column / W, 1 - 1.7064 / H),
        **opts,
    )
    fig.canvas.draw()
    x0, y0, x1, y1 = 0, 0, W, H
    R = fig.canvas.get_renderer()
    s = 72 / fig.dpi
    seen = []
    for t in [t for o in (bx, three) for t in o.findobj(Text)]:
        if not t.get_visible() or not t.get_text().strip():
            continue
        b = t.get_window_extent(R)
        b = [b.x0 * s, b.y0 * s, b.x1 * s, b.y1 * s]
        assert b[0] > x0 - 0.3 and b[1] > y0 - 0.3 and b[2] < x1 + 0.3 and b[3] < y1 + 0.3, (
            "outside",
            t.get_text(),
            b,
            (x0, y0, x1, y1),
        )
        for o_txt, c in seen:
            assert (
                min(b[2], c[2]) - max(b[0], c[0]) <= 0.4 or min(b[3], c[3]) - max(b[1], c[1]) <= 0.4
            ), ("overlap", o_txt, t.get_text())
        seen.append((t.get_text(), b))
    fig.savefig(
        out / "vivace_latency_tolerance_58_82pt_l15.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def draw(tables, out):
    memory(tables["fig11a"], out)
    tolerance(tables["fig11b"], out)
