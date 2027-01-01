"""Walk the four orders through the February and March reducers, in integer days.

Day numbers start at zero on 1 January of a non-leap year. The second coordinate
is non-NULL support. It distinguishes a sum of 0 from an empty input.
"""

from collections import Counter
from itertools import product

from .common import require

FILES = (((9, 59, 10), (68, 90, 20)), ((14, 40, 30), (50, 90, 10)))
MONTHS = ((31, 59), (59, 90))


def signed(rows):
    s, n = Counter(), Counter()
    for a, b, x in rows:
        require(a < b, "positive order length")
        for t, direction in ((a, 1), (b, -1)):
            s[t] += direction * x
            n[t] += direction
    return [(t, s[t], n[t]) for t in sorted(s) if s[t] or n[t]]


def current(stream, instant, include=True):
    prefix = [item for item in stream if item[0] < instant or (item[0] == instant and include)]
    return sum(r[1] for r in prefix), sum(r[2] for r in prefix)


def cut(stream, a, b):
    start = current(stream, a)
    left, count = current(stream, b, False)
    return [(a, *start), *(r for r in stream if a < r[0] < b), (b, -left, -count)]


def clipped(rows, a, b):
    return [(max(a, lo), min(b, hi), v) for lo, hi, v in rows if hi > a and lo < b]


def timeline(stream, a, b):
    times = sorted({a, b} | {r[0] for r in stream if a < r[0] < b})
    return [(lo, r, *current(stream, lo)) for lo, r in zip(times, times[1:])]


def coalesced_deltas(streams):
    sums, counts = Counter(), Counter()
    for changes in streams:
        for t, s, n in changes:
            sums[t] += s
            counts[t] += n
    return [(t, sums[t], counts[t]) for t in sorted(sums) if sums[t] or counts[t]]


def example(files=FILES):
    flows, states = [], []
    for name, (a, b) in zip(("February", "March"), MONTHS):
        pieces = []
        for i, rows in enumerate(files, 1):
            full = signed(clipped(rows, 31, 90))
            piece = cut(full, a, b)
            require(timeline(piece, a, b) == timeline(signed(clipped(rows, a, b)), a, b), name)
            pieces.append(piece)
            for t, s, n in piece:
                kind = "start" if t == a else ("close" if t == b else "change")
                flows.append(dict(file=i, month=name, day=t, kind=kind, amount_change=s, count_change=n))
        merged = coalesced_deltas(pieces)
        periods = timeline(merged, a, b)
        peak = max(s for _, _, s, n in periods if n)
        states.extend(
            dict(month=name, start=x, end=y, total=s, count=n, local_max=peak) for x, y, s, n in periods
        )
    return flows, states


def check():
    flows, periods = example()
    require([x["total"] for x in periods] == [40, 10, 20, 10, 30], "monthly timeline")
    require([x["local_max"] for x in periods] == [40, 40, 40, 30, 30], "early reduction")
    require(sum(max(v for _, _, v in file) for file in FILES) == 50, "disjoint peaks")
    require(sum(r["month"] == "February" for r in flows) == 6, "February received")
    # Illustrative Jan–Feb bucket includes two starts before February.
    events = [t for rows in FILES for a, b, _ in rows for t in (a, b) if 0 <= t < 59]
    require(len(events) == 4 and len(set(events)) == 4, "Jan-Feb endpoint counts")
    # Shift k4 to k3's right boundary. Four occurrences, three distinct times
    # across both files, one net February change and the same February maximum.
    altered, small = example((FILES[0], ((14, 40, 30), (40, 90, 10))))
    require(
        [r["amount_change"] for r in altered if r["month"] == "February" and r["kind"] == "change"]
        == [-20],
        "simultaneous changes",
    )
    require([r["total"] for r in small if r["month"] == "February"] == [40, 20], "February variant")
    samples = [(a, b, v) for a in range(4) for b in range(a + 1, 5) for v in (-1, 0, 2)]
    worlds = [[], *[[v] for v in samples]]
    tests = 0
    for x, y in product(worlds, repeat=2):
        for a, b in ((0, 1), (1, 3), (3, 4)):
            first = coalesced_deltas([cut(signed(z), a, b) for z in (x, y)])
            after = cut(signed(x + y), a, b)
            expected = signed(clipped(x + y, a, b))
            for instant in range(a, b):
                truth = [v for lo, hi, v in x + y if lo <= instant < hi]
                obs = sum(truth), len(truth)
                require(
                    current(first, instant) == current(after, instant) == current(expected, instant) == obs,
                    "restriction",
                )
            tests += 1
    return flows, periods, tests


def february_bounds():
    """Upper bounds for one reducer in the worked example in Section 5.1 of the supplement."""
    a, b = MONTHS[0]
    out = []
    for simultaneous in (False, True):
        inputs = FILES
        if simultaneous:
            _, end, amount = FILES[1][1]
            inputs = (FILES[0], (FILES[1][0], (FILES[1][0][1], end, amount)))
        messages, periods = example(inputs)
        received = [m for m in messages if m["month"] == "February"]
        totals = [r for r in periods if r["month"] == "February"]
        for separate in (False, True):
            lower = a if separate else 0
            entry = dict(
                bucket="Feb" if separate else "Jan-Feb",
                last_order_opens="Feb 10" if simultaneous else "Feb 20",
            )
            for number, records in enumerate(inputs, 1):
                points = sorted(
                    (time, sign)
                    for begin, finish, _ in records
                    for time, sign in ((begin, "open"), (finish, "close"))
                    if lower <= time < b
                )
                dates = [
                    f"{'Jan ' + str(t + 1) if t < a else 'Feb ' + str(t - a + 1)} {action}"
                    for t, action in points
                ]
                entry[f"file{number}_events"] = ", ".join(dates) or "None"
                entry[f"file{number}_times"] = len({t for t, _ in points})
            cuts = entry["file1_times"] + entry["file2_times"]
            entry.update(
                read_bound=0,
                read_rows=0,
                received_bound=2 * len(inputs) + cuts,
                received_rows=len(received),
                built_bound=1 + cuts,
                built_rows=len(totals),
                sent_bound=1,
                sent_rows=1,
                peak=max(r["total"] for r in totals),
            )
            for name in ("read", "received", "built", "sent"):
                require(entry[name + "_bound"] >= entry[name + "_rows"], (name, entry))
            out.append(entry)
    return out
