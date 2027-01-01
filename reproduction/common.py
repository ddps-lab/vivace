"""Small, dependency-free utilities. Checks stay enabled under python -O."""

import csv
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "records"


class EvidenceError(ValueError):
    """An observation or a cross-check failed."""


def require(ok, context):
    if not ok:
        raise EvidenceError(str(context))


def near(found, expected, context, *, digits=None):
    if digits is None:
        ok = math.isclose(found, expected, abs_tol=1e-10, rel_tol=1e-9)
    else:
        ok = round(found, digits) == expected
    require(ok, f"{context} expected {expected}, got {found:.12g}")


def end_to_end(preparation_s, execution_s):
    """Round preparation and execution to milliseconds separately."""
    return round(round(preparation_s, 3) + round(execution_s, 3), 3)


def number(value):
    x = float(value)
    require(math.isfinite(x) and x >= 0, f"Expected a finite nonnegative value, found {value}")
    return x


@lru_cache(maxsize=1)
def record_files():
    """The CSV stem identifies a table independent of its folder."""
    found = {}
    for line in (RECORDS / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        _, name = line.split("  ", 1)
        if name.startswith("records/") and name.endswith(".csv"):
            path = ROOT / name
            require(path.stem not in found and ".." not in path.parts, name)
            found[path.stem] = path
    return found


def read(name):
    path = record_files()[name]
    with path.open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    require(data and all(None not in r and None not in r.values() for r in data), name)
    return data


def group(records, *keys):
    groups = defaultdict(list)
    for record in records:
        k = record[keys[0]] if len(keys) == 1 else tuple(record[column] for column in keys)
        groups[k].append(record)
    return dict(groups)


def unique(records, *keys):
    groups = group(records, *keys)
    for k, g in groups.items():
        require(len(g) == 1, f"Duplicate key {k} for {keys}")
    return {k: g[0] for k, g in groups.items()}


def med(rows, col):
    return median(number(row[col]) for row in rows)


def total(rows, col):
    return math.fsum(number(r[col]) for r in rows)


def p90(a):
    ordered = sorted(a)
    # Linear interpolation between order statistics, as in numpy.percentile.
    i = 0.9 * (len(a) - 1)
    lo = math.floor(i)
    return ordered[lo] + (i - lo) * (ordered[math.ceil(i)] - ordered[lo])


def digest(s):
    require(re.fullmatch("[a-f0-9]{64}", s), f"Invalid digest {s!r}")


def save(path, records):
    records = list(records)
    require(records, f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        for r in records:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in r.items()})
