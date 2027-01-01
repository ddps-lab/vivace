"""Portable snapshot reader. Only declared types, numeric arrays and plain data.

A .vcat.xz file starts with a JSON line describing the object tree. The remaining
bytes are a pool of typed arrays. Array slices can share storage on disk.
"""

import array
import hashlib
import json
import lzma
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from planner_fast import environment, facts, settings, terms

from vivace.observation_exec import algebra, cost, key_ranges, planner
from vivace.planner_v5 import model, time_form, value_histogram

CLASSES = {
    c.__name__: c
    for c in (
        facts.FileTable,
        facts.PlainTable,
        facts.BinSums,
        facts.StackedSums,
        facts.StatSums,
        terms.ReaderRule,
        value_histogram.ColumnIndex,
        time_form.TimeForm,
        model.Accounting,
        cost.CostModel,
        algebra.Expr,
        algebra.Input,
        algebra.Op,
        algebra.Query,
        algebra.Transition,
        planner.Tile,
        planner.Layout,
        key_ranges.KeyRangeOwnership,
    )
}


def study_settings(registered):
    """Use the paper objectives for both local planning and the AWS client."""
    from dataclasses import replace
    from evaluation.scope import GOALS

    path = Path(settings.__file__).parent / "profiles/default/planner_profile.json"
    arms = dict(registered.arms)
    for name, goal in (("planner", "L"), ("cost_first", "C")):
        arm = arms[name]
        options = dict(arm["select_options"], latency_bound_factor=1 + GOALS[goal] / 100)
        arms[name] = dict(arm, select_options=options)
    return settings.with_profile(replace(registered, arms=arms), path)


def validate(folder):
    """Verify the fixed catalog blocks before decoding any data."""
    from support.offline import BASE

    checks = (BASE / "catalog.sha256").read_text(encoding="ascii").splitlines()
    inventory = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    expected = {}
    for line in checks:
        h, name = line.split("  ", 1)
        if name in expected or ".." in Path(name).parts or Path(name).is_absolute():
            raise ValueError("unexpected catalog path")
        expected[name] = h
    if inventory != expected.keys():
        raise ValueError(f"Catalog file set mismatch {sorted(inventory ^ expected.keys())[:5]}")
    for name, h in expected.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != h:
            raise ValueError(f"Checksum mismatch for catalog member {name}")


def load(path, aliases=None):
    if sys.byteorder != "little":
        raise RuntimeError("The recorded array data require a little-endian machine.")
    with lzma.open(path) as f:
        envelope = json.loads(f.readline())
        if envelope.get("version") != 1:
            raise ValueError("Unknown catalog format")
        pool = f.read()

    known = {}

    def decode(x):
        if isinstance(x, dict):
            return {decode(key): decode(v) for key, v in x.items()}
        if aliases and isinstance(x, str):
            return aliases.get(x, x)
        if not isinstance(x, list):
            return x
        tag, *items = x
        if tag == "bind":
            index, value = items
            known[index] = decode(value)
            return known[index]
        if tag == "use":
            return known[items[0]]
        if tag == "map":
            return {decode(k): decode(v) for k, v in items}
        if tag in ("list", "tuple", "set", "frozenset"):
            return {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}[tag](
                decode(v) for v in items
            )
        if tag == "ratio":
            return Fraction(*items)
        if tag == "bytes":
            offset, length = items
            return pool[offset : offset + length]
        if tag == "array":
            letter, data = items
            result = array.array(letter)
            result.frombytes(decode(data))
            return result
        if tag == "float":
            return float(*items)
        if tag in ("numpy", "differences"):
            dtype, shape, blob = items
            fmt = np.dtype(dtype)
            if fmt.kind not in "biuf" or fmt.itemsize > 8:
                raise ValueError(f"Expected a numeric type, got {dtype}")
            a = np.frombuffer(decode(blob), dtype=fmt).reshape(shape).copy()
            if tag == "differences":
                np.cumsum(a, axis=-1, out=a)
            return a
        if tag == "record":
            name, state = items
            cls = CLASSES[name]
            state = decode(state)
            if not isinstance(state, dict) or any(k.startswith("__") for k in state):
                raise ValueError(name)
            if cls is facts.StackedSums:
                state["token"] = tuple((edge.dtype.str, edge.tobytes()) for edge in state["grid"])
            obj = cls.__new__(cls)
            if hasattr(obj, "__setstate__"):
                obj.__setstate__(state)
            else:
                vars(obj).update(state)
            return obj
        raise ValueError(f"Unknown catalog item {tag}")

    return decode(envelope["root"])


def put_metadata(directory, files):
    """Reconstruct reference documents and sparse footer-only files inside scratch storage."""
    for relative, (length, body) in files.items():
        key = Path(relative)
        if key.is_absolute() or ".." in key.parts:
            raise ValueError("Non-local reference")
        path = directory / key
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            if length:
                if not (len(body) < length <= 2**31 and body.endswith(b"PAR1")):
                    raise ValueError("Invalid footer")
                out.write(b"PAR1")
                out.seek(length - len(body))
            out.write(body)


class Catalog:
    def __init__(self, source, work, *, objects=None):
        directory = work / source.name
        directory.mkdir(parents=True)
        self.source = source
        # Width and read planning consult the registered key ranges.
        # An object name in a few documents was anonymized. Bind the new digest
        # everywhere that the same range is referenced, including the row indices.
        ranges = load(source.parent / "ranges.vcat.xz")[source.name]
        # The footer-only experiment reopens key-range cut documents that
        # normal planning serves entirely from cached per-key statistics.
        for path in (Path(__file__).resolve().parents[1] / "footer").glob("*.json"):
            ranges[path.stem] = path.read_bytes()
        self.aliases = {old: hashlib.sha256(raw).hexdigest() for old, raw in ranges.items()}
        # Bind verified input locations before selecting a plan. Keep the
        # registered schema, checksums, ETags and key ownership rules.
        if objects:
            self.aliases.update(objects)
        data = load(source / "catalog.vcat.xz", self.aliases)
        for old, raw in ranges.items():
            digest = self.aliases[old]
            name = "ranges/" + digest + ".json"
            data["files"][name] = (0, raw)
            data["locations"]["by_sha"][digest] = name
        put_metadata(directory, data["files"])
        paths = {
            name: {k: str(directory / p) for k, p in mapping.items()}
            for name, mapping in data["locations"].items()
        }
        self.paths = environment.install(paths)
        self.setup = settings.Settings(
            arms=data["arms"],
            memory_constants=(directory / "memory_constants.json").read_bytes(),
            memory_constants_origin={
                "sha256": hashlib.sha256((directory / "memory_constants.json").read_bytes()).hexdigest()
            },
            stats_directory=str(directory / "statistics"),
            engine={},
            locations=paths,
            policies=dict(
                data["policies"], price_existence_probes=True, wide_closer=True, planned_reads=True
            ),
            profile=data["profile"],
            directory=directory,
        )
        for arm in self.setup.arms.values():
            arm["select_options"]["stats_directory"] = self.setup.stats_directory
        # The catalogs carry the original registration settings. Load the
        # measured time model and check both objectives and the memory constants.
        self.registered = self.setup
        self.setup = study_settings(self.registered)
        self.store = facts.FileStore(data_path=self.paths.data)
        self.store.probes.update(data["probes"])
        self.store.index = data["index"]
        self.store.tables.names = data["names"]
        self.store.tables.ranges = data["ranges"]
        self.store.documents.loaded.update(data["documents"])
        self.requests = data["queries"]

    def query(self, key):
        query, tables = self.requests[key]
        for index in tables:
            if index not in self.store.tables.loaded:
                p = self.source / f"table-{index:03}.vcat.xz"
                self.store.tables.loaded[index] = load(p, self.aliases)
        return query
