"""Figure 6. Latency and cost distributions over 40 TPC-BiH configurations."""

import math

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Label, fill, outline, median rule.
series = {
    "L": ("Vivace L", "#2058a4", "#123c78", "#ffffff"),
    "C": ("Vivace C", "#9bc7ec", "#123b65", "#132c4b"),
    "base": ("Athena Base", "#cdd0d2", "#555960", "#282d31"),
    "athena": ("Athena Best", "#858991", "#171a1e", "#ffffff"),
    "single": ("DuckDB (Lambda)", "#20916f", "#03281c", "#ffffff"),
    "ebs": ("DuckDB (EC2)", "#dc7031", "#361402", "#ffffff"),
    "mobility": ("MobilityDB", "#b35e91", "#300820", "#ffffff"),
}
hatches = {
    "L": "",
    "C": "////",
    "base": "",
    "athena": "----",
    "single": "\\\\\\\\",
    "ebs": "....",
    "mobility": "xxxx",
}


def log_axis(left, right, lower, upper):
    def position(value):
        return left + (right - left) * math.log(value / lower) / math.log(upper / lower)

    return position


def draw(tables, out):
    mpl.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 7.6,
            "text.color": "#161718",
            "hatch.linewidth": 0.44,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.compression": 9,
            "lines.solid_capstyle": "butt",
        }
    )

    summaries = {(r["engine"], r["unit"]): r for r in tables["fig6"]}

    def dist(key, fee):
        label = {"single": "DuckDB on Lambda", "ebs": "DuckDB on EC2"}.get(key, series[key][0])
        row = summaries.get((label, "cents" if fee else "seconds"))
        if row is None:
            return None
        return [row[field] for field in ("minimum", "q1", "median", "q3", "maximum", "total")]

    keys = list(series)
    W = 240.25
    pitch = 9.7
    head = 20.7
    start = head + 1.25
    base = start + pitch * len(keys) + 1.25
    H = base + 11.5
    ink = "#141619"
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=288, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()

    def line(x, y, x2, y2, color=ink, lw=0.49, ls="-", z=1):
        ax.plot([x, x2], [y, y2], c=color, lw=lw, linestyle=ls, solid_capstyle="butt", zorder=z)

    def txt(x, y, s, sz=7.5, col=ink, align="center", bold=False):
        ax.text(
            x, y, s, ha=align, va="center", size=sz, c=col, weight="bold" if bold else "normal", zorder=5
        )

    txt(0.6, 15.25, "Engine", 7.5, align="left", bold=True)
    for i, k in enumerate(keys):
        txt(0.60, start + (i + 0.5) * pitch, series[k][0], 7.35, align="left")
    panels = [
        (60.7, 101.3, 120.3, 149.3, "Latency (s)", 0.1, 500, [0.1, 1, 10, 100]),
        (154.9, 199.55, 220.0, 239.5, "Cost (¢)", 0.001, 1.6, [0.001, 0.01, 0.1, 1]),
    ]
    for fee, (left, right, median, total, title, lower, upper, ticks) in enumerate(panels):
        fx = log_axis(left, right, lower, upper)
        txt((left + total) / 2 - 1, 4.8, title, 8.1, bold=True)
        line(left - 1.5, 9.9, total + 0.4, 9.9, lw=0.40)
        txt((left + right) / 2 - 1.9, 15.3, "Distribution", 7.10)
        txt(median + 1.65, 15.3, "Median", 7.12, align="right")
        txt(total, 15.3, "Total", 7.12, align="right")

        bottom = base
        for value in ticks:
            xp = fx(value)
            line(xp, head, xp, bottom, "#bfc3ca", 0.36, (0, (0.9, 1.1)))
            line(xp, base, xp, base + 1.35, lw=0.4)
            txt(xp - (1.15 if value == 0.001 else 0), base + 6.7, f"{value:g}", 6.55)
        minsum = min(dist(k, fee)[-1] for k in keys if dist(k, fee) is not None)
        for i, k in enumerate(keys):
            yc = start + pitch * (i + 0.5)
            values = dist(k, fee)
            if values is None:
                txt(median - 6, yc, "—", 7.55, "#51565d")
                txt(total - 3.2, yc, "—", 7.55, "#51565d")
                continue
            assert lower < values[0] <= values[4] < upper
            lo, q1, mid, q3, hi = map(fx, values[:5])
            _, color, edge, median_col = series[k]
            line(lo, yc, hi, yc, "#2c3034", 0.54)
            for v in (lo, hi):
                line(v, yc - 1.65, v, yc + 1.65, "#2c3034", 0.54)
            ax.add_patch(
                Rectangle(
                    (q1, yc - 2.42),
                    q3 - q1,
                    4.84,
                    fc=color,
                    ec=edge,
                    lw=0.48,
                    hatch=hatches[k],
                    zorder=2,
                )
            )
            line(mid, yc - 2.4, mid, yc + 2.4, median_col, 0.82, z=4)
            txt(median, yc, format(values[2], ".3f" if fee else ".2f"), 7.35, ink, align="right")
            txt(total, yc, format(values[-1], ",.2f"), 7.35, align="right", bold=values[-1] == minsum)
    line(0.4, head, 239.8, head, lw=0.55)
    line(0.4, base, 239.8, base, lw=0.55)
    fig.savefig(
        out / "vivace_tpcbih_distributions_log_l15.pdf",
        metadata={
            "CreationDate": None,
            "ModDate": None,
            "Title": "Latency and cost across 40 TPC-BiH configurations",
        },
    )
    plt.close(fig)
