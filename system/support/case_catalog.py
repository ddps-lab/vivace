"""Resolve registered metadata, case parameters and the SQL plan before any execution."""

import csv
import gc
import json
from pathlib import Path
import tempfile

from support.offline import BASE
from support.catalog_io import Catalog, validate
from planner_fast import environment
from support.planning_checks import OBJECTIVES
from reproduction.common import read, require, unique
from evaluation.scope import workload
from support.workload import histories, statement
from vivace.interval_sql import SQLSession


def bind(catalog, key, params):
    recorded = catalog.query(key)
    provider = recorded.get("dataset") or "aws"
    input_sql = statement(params["query"], provider, window=(params["start"], params["end"]))
    prepared = SQLSession(histories(provider)).prepare(*input_sql)
    doc = prepared.document(
        name=recorded["name"], label=recorded["query"].label, source_set=recorded.get("source_set")
    )
    for field in (set(recorded) | set(doc)) - {"arm", "window"}:
        require(doc.get(field) == recorded.get(field), (key, "logical query", field))
    # Some archived annual requests held the first file's dates. All physical
    # layouts cover the same union. Verify that union against the SQL.
    if doc["window"] != recorded["window"]:
        source = catalog.store.documents.get(("layout_source", recorded["source_set"]))
        require(source["family"] == "physical_copies", key)
        spans = {
            (
                min(f["start"] for f in spec["sources"].values()),
                max(f["end"] for f in spec["sources"].values()),
            )
            for spec in source["layouts"]
        }
        require(spans == {doc["window"]}, (key, spans, doc["window"]))
    return doc


def from_csv(filename):
    with (BASE / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def catalogs(folder, requested, *, objects=None, reference_rows=None):
    validate(folder)
    environment.preload()
    if reference_rows is None:
        reference_rows = read("selections") + from_csv("control-selections.csv")
    references = unique(reference_rows, "choice")
    bindings = unique(from_csv("query-bindings.csv"), "case")
    groups = json.loads((folder / "groups.json").read_bytes())
    require(groups.keys() == bindings.keys(), "case inventory")
    require(
        {k + g for k in workload() for g in OBJECTIVES} <= references.keys(), "incomplete main references"
    )
    cases = sorted(workload()) if requested is None else requested
    require(
        {k + g for k in cases for g in OBJECTIVES} <= references.keys(),
        "Choose IDs from records/cases.csv or the window controls",
    )
    require(
        len(cases) == len(set(cases)) and set(cases) <= groups.keys(),
        "Use distinct IDs such as q36 from records/cases.csv",
    )
    for family in sorted({groups[k] for k in cases}):
        require(
            family in {"tpcbih-h16-application", "tpcbih-h1-h8", "tpcbih-h16", "tpcbih-yearly", "spotlake"}, family
        )
        with tempfile.TemporaryDirectory(prefix="vivace-") as tmp:
            catalog = Catalog(folder / family, Path(tmp), objects=objects)
            for k in cases:
                if groups[k] == family:
                    yield k, catalog, bind(catalog, k, bindings[k]), references, bindings[k]["query"]
            del catalog
            gc.collect()
