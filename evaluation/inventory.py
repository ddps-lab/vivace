"""Inputs to the published tables. The catalog and worker have their own integrity checks."""

from hashlib import sha256
from pathlib import Path

from reproduction.common import ROOT, digest, require

MANIFEST = "records/checksums.sha256"


def files(base, records):
    inputs = {p.relative_to(base).as_posix() for p in records}
    for pattern in ("queries/**/*.sql", "system/footer/*.json"):
        inputs.update(p.relative_to(base).as_posix() for p in base.glob(pattern))
    inputs.update((
        "system/query-bindings.csv", "system/orders.csv", "system/control-selections.csv",
        "system/source-map.csv", "system/plan-counts.tsv", "system/catalog.sha256",
        "system/planner-identity.json", "system/cloud/worker-inputs.json", "system/uv.lock",
    ))
    return sorted(inputs)


def content(base, records):
    return "".join(f"{sha256((base / name).read_bytes()).hexdigest()}  {name}\n" for name in files(base, records))


def check_inputs(base=ROOT, records=None):
    entries = {}
    for line in (base / MANIFEST).read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        digest(h)
        require(name not in entries and not Path(name).is_absolute() and ".." not in Path(name).parts, name)
        entries[name] = h
    if records is not None:
        names = set(files(base, records))
        require(entries.keys() == names, f"Unexpected input inventory {sorted(names ^ entries.keys())[:4]}")
    for name, expected in entries.items():
        path = base / name
        require(path.resolve().is_relative_to(base) and not path.is_symlink(), name)
        require(sha256(path.read_bytes()).hexdigest() == expected, "Changed input " + name)
    return len(entries)
