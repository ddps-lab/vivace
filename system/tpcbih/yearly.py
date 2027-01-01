"""Create and verify the schema-preserving yearly copies for §6.4.3."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support.offline import install

install()

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from evaluation.scope import paper
from reproduction.common import group, require, unique


def boundary(year):
    return datetime(year, 1, 1, tzinfo=timezone.utc)


def micros(year):
    return int(boundary(year).timestamp()) * 1_000_000


def split_app(table, year):
    """Keep application timestamps. Clip the physical coverage columns only."""
    lo, hi = (
        boundary(year),
        boundary(year + 1) if year < 2010 else datetime(9999, 12, 31, tzinfo=timezone.utc),
    )
    a, b = (pa.scalar(x, type=table["From"].type) for x in (lo, hi))
    part = table.filter(pc.and_(pc.less(table["From"], b), pc.greater(table["To"], a)))
    for key, bound, compare in (("From", a, pc.less), ("To", b, pc.greater)):
        clipped = pc.if_else(compare(part[key], bound), bound, part[key])
        part = part.set_column(table.schema.get_field_index(key), key, clipped)
    return part


def split_system(db, src, year, target):
    lo, hi = micros(year), micros(year + 1)
    db.read_parquet(str(src), hive_partitioning=False).create_view("original", replace=True)
    db.execute(f"""CREATE OR REPLACE TEMPORARY TABLE slice_data AS
              SELECT * REPLACE(greatest(sys_start,{lo}::BIGINT) AS sys_start,
                               least(sys_end,{hi}::BIGINT) AS sys_end)
              FROM original WHERE sys_start<{hi} AND sys_end>{lo}""")
    db.execute(
        "COPY slice_data TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880)", [str(target)]
    )
    db.execute("DROP TABLE slice_data")


def batches(file):
    for batch in pq.ParquetFile(file).iter_batches(batch_size=122880, use_threads=False):
        yield pa.Table.from_batches([batch])


def verify_slices(original, files):
    """Check every row in order using a second implementation of clipping."""
    pieces = {year: iter(batches(file)) for year, file in files.items()}
    pending = {}
    for block in batches(original):
        for year in files:
            lo, hi = micros(year), micros(year + 1)
            take = pc.and_(pc.less(block["sys_start"], hi), pc.greater(block["sys_end"], lo))
            expected = block.filter(take)
            if not len(expected):
                continue
            for name, limit, op in (
                ("sys_start", lo, pc.max_element_wise),
                ("sys_end", hi, pc.min_element_wise),
            ):
                field = expected.schema.get_field_index(name)
                expected = expected.set_column(
                    field, expected.schema.field(field), op(expected[name], limit)
                )
            while len(expected):
                actual = pending.pop(year, None)
                if actual is None:
                    actual = next(pieces[year], None)
                require(actual is not None, (year, "short file"))
                n = min(len(expected), len(actual))
                require(actual.slice(0, n).equals(expected.slice(0, n)), (year, "clipped row mismatch"))
                if n < len(actual):
                    pending[year] = actual.slice(n)
                expected = expected.slice(n)
    require(not pending and all(next(it, None) is None for it in pieces.values()), "Extra yearly rows")


def run(root, out, scale, verify_only, strict):
    label = f"h{scale}_m{scale * 10}"
    refs = group([r for r in paper("yearly-files") if r["scale"] == label], "relation")
    require(len(refs) == 5, "Five input histories")
    dest = out / label
    if not verify_only:
        dest.mkdir(parents=True, exist_ok=False)
    matches = total = rows = 0
    with (
        TemporaryDirectory(prefix="vivace-copy-") as tmp,
        duckdb.connect(
            config={
                "threads": 1,
                "memory_limit": "512MB",
                "preserve_insertion_order": True,
                "temp_directory": tmp,
            }
        ) as db,
    ):
        for name, records in refs.items():
            src = root / label / "state" / (name + ".parquet")
            schema = pq.ParquetFile(src).schema_arrow
            files = {}
            table = pq.read_table(src, use_threads=False) if "_app_" in name else None
            for year, rec in sorted(unique(records, "year").items()):
                target = dest / name / (year + ".parquet")
                files[int(year)] = target
                part = split_app(table, int(year)) if table is not None else None
                if not verify_only:
                    target.parent.mkdir(exist_ok=True)
                    if part is not None:
                        pq.write_table(
                            part,
                            target,
                            compression="zstd",
                            compression_level=3,
                            row_group_size=131072,
                            write_statistics=True,
                        )
                    else:
                        split_system(db, src, int(year), target)
                pf = pq.ParquetFile(target)
                require(
                    pf.schema_arrow == schema and pf.metadata.num_rows == int(rec["rows"]),
                    (name, year, "schema or row count"),
                )
                if part is not None:
                    require(part.equals(pf.read(use_threads=False)), (name, year, "application time"))
                with target.open("rb") as f:
                    same = hashlib.file_digest(f, "sha256").hexdigest() == rec["sha256"]
                if strict:
                    require(same, (name, year, "file bytes"))
                matches += same
                total += 1
                rows += pf.metadata.num_rows
            if table is None:
                verify_slices(src, files)
            print(label, name, len(files), "files checked", flush=True)
            del table, part
    print(f"{label} · {rows:,} rows checked, {matches}/{total} file digests match the recorded encoding.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path, help="Parent of h4_m40 and h8_m80")
    cli.add_argument("--out", type=Path, required=True, help="Creates a new subdirectory per scale")
    cli.add_argument("--scale", type=int, choices=(4, 8), required=True)
    cli.add_argument("--strict", action="store_true", help="Also require byte-for-byte identity")
    cli.add_argument("--verify-only", action="store_true")
    opt = cli.parse_args()
    run(opt.inputs, opt.out, opt.scale, opt.verify_only, opt.strict)
