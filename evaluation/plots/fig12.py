"""Figure 12. First runs, break-even frequency and concurrent queries."""

from decimal import ROUND_HALF_UP, Decimal

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath
from matplotlib.ticker import FixedLocator, NullFormatter

W = 240.264
AB = 134
CD = 123.3
CD_HEIGHT = 58
B = "#2058a4"
C = "#246594"
G = "#49566c"
D = "#a54714"
H = "#b84900"
WARM = "#9b3022"
WARM_FILL = "#ca4732"
WARM_STRIPE = "#fff3ed"
COLD = "#235493"
INK = "#16181a"
GREY = "#56636d"
FACE = "Linux Libertine O"


def fig(w, h):
    f = plt.figure(figsize=(w / 72, h / 72), dpi=360, facecolor="white")
    f.W = w
    f.H = h
    return f


def box(f, x, y, w, h):
    a = f.add_axes([x / f.W, 1 - (y + h) / f.H, w / f.W, h / f.H])
    a.set_axisbelow(True)
    return a


def txt(f, x, y, s, fs=7.7, ha="center", bold=False, color=INK):
    return f.text(
        x / f.W,
        1 - y / f.H,
        s,
        ha=ha,
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=color,
    )


def segment(f, x, y, x1, c, lw=0.98, ls="-", marker=None, face=None, ms=3.8):
    line = Line2D(
        [x / f.W, x1 / f.W],
        [1 - y / f.H, 1 - y / f.H],
        transform=f.transFigure,
        c=c,
        lw=lw,
        ls=ls,
        solid_capstyle="butt",
        dash_capstyle="butt",
    )
    f.add_artist(line)
    if marker is not None:
        mk = Line2D(
            [(x + x1) * 0.5 / f.W],
            [1 - y / f.H],
            transform=f.transFigure,
            c=c,
            ms=ms,
            marker=marker,
            mfc=face,
            mec=c,
            mew=0.77,
            ls="none",
        )
        f.add_artist(mk)


def labelwidth(s, fs):
    return TextToPath().get_text_width_height_descent(
        s, FontProperties(family=FACE, size=fs), ismath=False
    )[0]


def legend_ab(f, x, y):
    for dx, cap, co, fc, hatch in [
        (0, "Warm run", WARM, WARM_FILL, "////"),
        (52.4, "First run after 11 h idle", COLD, COLD, None),
    ]:
        f.add_artist(
            Rectangle(
                ((x + dx + 46.3) / f.W, 1 - (y + 7.25) / f.H),
                8 / f.W,
                4.9 / f.H,
                transform=f.transFigure,
                facecolor=fc,
                edgecolor=WARM_STRIPE if hatch else co,
                hatch=hatch,
                lw=0 if hatch else 0.5,
            )
        )
        if hatch:
            f.add_artist(
                Rectangle(
                    ((x + dx + 46.3) / f.W, 1 - (y + 7.25) / f.H),
                    8 / f.W,
                    4.9 / f.H,
                    transform=f.transFigure,
                    facecolor="none",
                    edgecolor=co,
                    lw=0.4,
                )
            )
        txt(f, x + dx + 56.7, y + 4.8, cap, 7.7, "left")


def bars(f, x, y, idx, idle_58):
    offset = 43 if idx == 0 else 9.5
    a = box(f, x + offset, y + 1, 89 if idx == 0 else 94, 33)
    a.set(xlim=(0, 7.20 if idx == 0 else 32.9), ylim=(0, 3), xticks=[], yticks=[])
    a.spines["bottom"].set_visible(False)
    field = ["median_latency_s", "total_cost_cents"][idx]
    for i, (name, pos) in enumerate([("Vivace L", 2.5), ("Vivace C", 1.5), ("Athena Best", 0.5)]):
        if idx == 0:
            txt(f, x + 39.93, y + 1 + (3 - pos) * 11, name, 7.75, "right")
        for k, r in enumerate(idle_58[2 * i : 2 * i + 2]):
            assert r["engine"] == name
            value = float(r[field])
            delta = 0 if i == 2 else (0.186 if k == 0 else -0.186)
            face = GREY if i == 2 else COLD if k else WARM_FILL
            edge = WARM if k == 0 and i < 2 else face
            a.barh(
                pos + delta,
                value,
                height=0.535 if i == 2 else 0.285,
                fc=face,
                ec=WARM_STRIPE if k == 0 and i < 2 else edge,
                lw=0 if k == 0 and i < 2 else 0.35,
                hatch="////" if k == 0 and i < 2 else None,
            )
            if k == 0 and i < 2:
                a.barh(pos + delta, value, height=0.285, fc="none", ec=edge, lw=0.36, zorder=1.8)
            v = str(Decimal(str(r[field])).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))
            a.annotate(
                v,
                (value, pos + delta),
                xytext=(3.25 if idx == 0 and k == 1 else 1.45, 0.1 if i == 2 else -0.37 if k else 0.78),
                ha="left",
                va="center",
                textcoords="offset points",
                fontsize=7.55,
                color=INK if i == 2 else edge,
            )


KEYS = {
    "C": ("Vivace C", C, "D", "#91c5ec", "-"),
    "S": ("Always-on server", H, None, None, "-"),
    "A": ("Athena", G, "s", "white", (0, (2.1, 1.15))),
    "L": ("Vivace L", B, "o", B, "-"),
    "D": ("DuckDB (EBS)", D, "^", D, "-"),
}


def strip(f, x, y, width, codes, fs=7.35, sw=8.1, space=1.6, markers=False):
    letter = [labelwidth(KEYS[c][0], fs) for c in codes]
    spans = [(4.1 if markers and KEYS[c][2] else sw) for c in codes]
    margin = (width - sum(letter) - sum(spans) - space * len(codes)) / (len(codes) + 1)
    assert margin > 0
    start = x + margin
    for c, sw0, tl in zip(codes, spans, letter, strict=True):
        lab, color, mark, face, ls = KEYS[c]
        segment(
            f,
            start,
            y + 5,
            start + sw0,
            color,
            lw=0 if markers and mark else 1.0,
            ls="-" if markers and mark else ls,
            marker=mark,
            face=face,
            ms=(4.35 if c == "D" else (3.84 if c == "L" else 3.45)),
        )
        txt(f, start + sw0 + space, y + 5, lab, fs, ha="left")
        start += sw0 + space + tl + margin


def rates_plot(f, x, y, h, rates, server):
    for ix, work in enumerate(["TPC-BiH", "SpotLake"]):
        a = box(f, x + 23.8 + ix * 50.8, y + 10.4, 43.3, h - 30.8)
        a.set(
            xlim=(0, 345),
            ylim=(0, 0.85),
            xticks=[0, 150, 300],
            yticks=[0, 0.4, 0.8],
            yticklabels=["0", "0.4", "0.8"] if not ix else [],
        )
        a.tick_params(axis="x", labelsize=7.1)
        txt(f, x + 45.45 + ix * 50.8, y + 5.2, work, fs=7.7)
        if ix == 0:
            a.set_ylabel("Hourly cost ($)", fontsize=7.86, y=(h / 2 - 20.4) / (h - 30.8))
        a.axhline(server, c=H, lw=1.04)
        # Offset the labels independently of the intersections, without leader lines.
        offsets = {
            "A": (-5.3 if ix == 0 else -1.5, 3.7),
            "L": (-1.0 if ix == 0 else -1.3, -4.1),
            "C": (4.8 if ix == 0 else 6.4, -4.1),
        }
        for code in "ALC":
            label, co, mk, fc, lin = KEYS[code]
            r = rates[work, "Athena Best" if code == "A" else label]
            a.plot([0, 345], [0, 345 * server / r], c=co, lw=1.02, ls=(0, (2.55, 1.35)) if code == "A" else lin)
            a.plot(
                r,
                server,
                ls="none",
                marker=mk,
                mfc=fc,
                mec=co,
                mew=0.68,
                ms=3.5 if code == "L" else 3.4,
                zorder=4,
            )
            a.annotate(
                str(round(r)),
                (r, server),
                xytext=offsets[code],
                textcoords="offset points",
                ha="center",
                va="bottom" if code == "A" else "top",
                color=co,
                fontsize=7.08,
                fontweight="bold",
                zorder=5,
                bbox={"fc": "white", "ec": "none", "pad": 0.06},
            )
    txt(f, x + 70.5, y + h - 4.68, "Queries per hour", fs=8.2)


def concurrent(f, x, y, h, cpu):
    a = box(f, x + 22, y + 2.4, W - CD - 24, h - 24.55)
    queries = [r["queries"] for r in cpu]
    assert queries == [1, 2, 4, 8]
    ticks = range(len(queries))
    # A linear axis puts L and C less than a point apart in this half-column panel.
    major_seconds = [1, 4, 16]
    a.set_yscale("log", base=2)
    a.set(
        xlim=(-0.23, 4.08),
        ylim=(0.66, 25),
        xticks=ticks,
        xticklabels=queries,
        yticks=major_seconds,
        yticklabels=[str(value) for value in major_seconds],
    )
    a.yaxis.set_minor_locator(FixedLocator([2, 8]))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.tick_params(axis="y", which="minor", length=1.12, width=0.4)
    a.hlines(major_seconds, -0.23, 4.08, colors="#d7dbdf", lw=0.47, zorder=0)
    a.tick_params(axis="x", pad=1.05)
    a.set_ylabel("Execution time (s)", fontsize=7.25, y=(h / 2 - 22.15) / (h - 24.55))
    a.spines["bottom"].set_position(("outward", 1.75))
    txt(f, x + 65.7, y + h - 4.68, "Concurrent queries", fs=8.2)
    sizes = {"A": 2.8, "D": 3.5, "L": 2.65, "C": 2.1}
    offsets = {"A": 0.0, "D": -0.5, "L": -1.18, "C": 3.25}
    for code, field in [("A", "Athena_s"), ("D", "DuckDB_s"), ("L", "Vivace_L_s"), ("C", "Vivace_C_s")]:
        _lab, co, mk, fc, ls = KEYS[code]
        vals = [float(r[field]) for r in cpu]
        a.plot(
            ticks,
            vals,
            color=co,
            ls=ls,
            lw=1.04,
            zorder=2,
            clip_on=False,
        )
        a.plot(
            ticks,
            vals,
            ls="none",
            marker=mk,
            ms=sizes[code],
            mfc=fc,
            mec=co if code in ("A", "C") else "white",
            mew=0.5 if code in ("A", "C") else 0.30,
            zorder=3,
            clip_on=False,
        )
        a.annotate(
            f"{vals[-1]:.2f}",
            xy=(ticks[-1], vals[-1]),
            xytext=(3.65, offsets[code]),
            textcoords="offset points",
            fontsize=7.36,
            ha="left",
            va="center",
            color=co,
            fontweight="bold",
            annotation_clip=False,
            clip_on=False,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.08},
        )


def save(f, out):
    f.canvas.draw()
    bb = f.get_tightbbox(f.canvas.get_renderer()).transformed(matplotlib.transforms.Affine2D().scale(72))
    margin = min(bb.x0, bb.y0, f.W - bb.x1, f.H - bb.y1)
    assert margin > 0, (out, margin)
    out.parent.mkdir(parents=True, exist_ok=True)
    f.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(f)


def draw(tables, out):

    matplotlib.rcdefaults()
    matplotlib.rcParams.update(
        {
            "font.family": FACE,
            "font.size": 8.4,
            "axes.labelsize": 8.18,
            "xtick.labelsize": 7.55,
            "ytick.labelsize": 7.55,
            "axes.linewidth": 0.54,
            "xtick.major.width": 0.51,
            "ytick.major.width": 0.5,
            "xtick.major.size": 1.9,
            "ytick.major.size": 1.9,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.4,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.labelpad": 1.06,
            "hatch.linewidth": 0.51,
        }
    )

    # Preserve the original legends and embed TrueType outlines in all four panels.
    from . import font_faces

    font_cache, ttf_face = font_faces.install()
    rows = tables["fig12ab"]
    idle = []
    for row in rows:
        for state in ("warm", "first"):
            idle.append(
                dict(
                    engine="Vivace " + row["goal"],
                    median_latency_s=row["median_" + state + "_s"],
                    total_cost_cents=row[state + "_cents"],
                )
            )
    idle.append(
        dict(
            engine="Athena Best",
            median_latency_s=rows[0]["median_athena_s"],
            total_cost_cents=rows[0]["athena_cents"],
        )
    )
    matplotlib.rcParams["font.family"] = ttf_face
    for i, w in enumerate((AB, W - AB)):
        f = fig(w, 37)
        bars(f, 0, 1.5, i, idle)
        save(f, out / ("vivace_idle_latency_58_l15" if i == 0 else "vivace_idle_cost_58_l15"))
    matplotlib.rcParams["font.family"] = FACE
    f = fig(W, 10)
    legend_ab(f, 0, 0.45)
    save(f, out / "vivace_idle_legend")
    matplotlib.rcParams["font.family"] = ttf_face
    f = fig(CD, CD_HEIGHT)
    rates = {(r["workload"], r["engine"]): r["queries_per_hour"] for r in tables["fig12c"]}
    rates_plot(f, 0, 0, CD_HEIGHT, rates, tables["fig12c"][0]["hourly_usd"])
    save(f, out / "vivace_break_even_by_workload_58pt")
    f = fig(W - CD, CD_HEIGHT)
    concurrent(f, 0, 0, CD_HEIGHT, tables["fig12d"])
    save(f, out / "vivace_concurrent_queries_exec_time_58pt_l15")
    matplotlib.rcParams["font.family"] = FACE
    f = fig(W, 10)
    strip(f, 0, 0, W, "LCASD", fs=7.55, sw=7.9, space=1.98, markers=True)
    save(f, out / "vivace_intermittent_legend")
