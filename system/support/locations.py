"""Resolve source labels for a chosen case without changing its file identities."""

import csv
import hashlib
from pathlib import Path

from evaluation.histories import inventory
from reproduction.common import require

LEGACY_AZURE_DIRECTORY = "azure_rebuilt"

TABLES = {
    "R1": ["customer_nation_app"],
    "R2": ["orders"],
    "R3a": ["orders"],
    "R3b": ["orders"],
    "R4": ["partsupp_availqty"],
    "R5": ["orders", "customer_balance"],
    "R6": ["orders", "customer_balance"],
    "R7": ["partsupp_supplycost_app"],
}


def sources(cases):
    files = inventory()
    keys = set()
    for c in cases:
        if c["source"] in ("AWS", "Azure"):
            prefix = "aws/" if c["source"] == "AWS" else "azure/"
            keys.update(k for k in files if k.startswith(prefix))
        else:
            scale = int(c["source"][1:])
            keys.update(f"h{scale}_m{scale * 10}/state/{t}_state.parquet" for t in TABLES[c["query"]])
    with (Path(__file__).resolve().parents[1] / "source-map.csv").open(newline="", encoding="utf-8") as f:
        rows = [dict(r, **files[r["name"]]) for r in csv.DictReader(f) if r["name"] in keys]
    require({r["name"] for r in rows} == keys, "Missing source binding")
    return rows


def relative(name):
    """Normalize input names before resolving local files or object keys."""
    if name.startswith(LEGACY_AZURE_DIRECTORY + "/"):
        name = "azure/" + name.split("/", 1)[1]
    return name if name.endswith(".parquet") else name + "_INTERVAL.parquet"


def azure_directory(root):
    """Prefer the public Azure directory when both layouts are present."""
    root = Path(root)
    current, legacy = root / "azure", root / LEGACY_AZURE_DIRECTORY
    return legacy if not current.is_dir() and legacy.is_dir() else current


def input_file(root, name):
    path = Path(relative(name))
    if path.parts[0] == "azure":
        return azure_directory(root) / path.relative_to("azure")
    return root / path


def local(root, records):
    """Read each physical file once, including a file with two historical path labels."""
    paths = {}
    visited = set()
    for r in records:
        file = input_file(root, r["name"]).resolve()
        if file not in visited:
            require(file.is_file(), f"Supply {file}")
            with file.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            require(
                file.stat().st_size == int(r["bytes"]) and digest == r["sha256"],
                f"{file.name} differs from the registered file. Try the independent SQL check with ./run.sh data.",
            )
            visited.add(file)
        require(paths.setdefault(r["local_label"], str(file)) == str(file), "Source label collision")
    return paths


def cloud(config, records):
    """The logical names in the catalog become object keys under the deployment prefix."""
    base = "s3://" + config["source_bucket"] + "/" + config["prefix"] + "/inputs/"
    return {r["uri"]: base + relative(r["name"]) for r in records}
