"""Build per-key MobilityDB value-temporal tables for SpotLake.

This is the slow-path workaround for a MobilityDB 1.3 executor crash observed
when many large `merge(tfloat)` / `merge(tint)` groups are finalized in a single
statement. It inserts one key per backend connection, so each aggregate has an
isolated memory context.

The resulting table stores the fair always-on value form:

  (InstanceType, Region, AZ, price tfloat STEP, sps tint STEP)

Query predicates such as `price #< 0.05` and `sps #>= 3` are evaluated at query
time. Scalar q2 partials are stored alongside the values to keep q2 comparable to
the existing matrix output contract.

Smoke:
  uv run --with psycopg2-binary python materialize_value_native.py --form icp --limit 100 --suffix _100
"""
from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from typing import Iterable

import psycopg2

FORMS = {"icp": "aws_icp", "scd2": "aws_scd2"}

ALIVE = """COALESCE("Ceased",false)=false
  AND "SPS" IS NOT NULL AND "SPS"<>-1 AND "IF" IS NOT NULL AND "IF"<>-1
  AND "SpotPrice" IS NOT NULL AND "SpotPrice"<>-1 AND "Savings" IS NOT NULL AND "Savings"<>-1"""

DDL = """
{drop}
CREATE {unlogged} TABLE IF NOT EXISTS {out} (
  "InstanceType" text NOT NULL,
  "Region" text NOT NULL,
  "AZ" text NOT NULL,
  price tfloat,
  sps tint,
  q2num double precision,
  q2den bigint,
  q2min double precision,
  q2max double precision,
  q2n int,
  PRIMARY KEY ("InstanceType","Region","AZ")
);
"""

KEY_SQL_FROM_NATIVE = """
SELECT "InstanceType","Region","AZ", q2n
FROM {nat}
ORDER BY q2n DESC, "InstanceType","Region","AZ"
{limit}
"""

KEY_SQL_FROM_RAW = """
SELECT "InstanceType","Region","AZ", count(*)::int AS q2n
FROM {raw}
WHERE {alive} AND "From" < "To"
GROUP BY "InstanceType","Region","AZ"
ORDER BY q2n DESC, "InstanceType","Region","AZ"
{limit}
"""

INSERT_ONE = """
INSERT INTO {out} (
  "InstanceType","Region","AZ", price, sps,
  q2num, q2den, q2min, q2max, q2n
)
SELECT
  %s, %s, %s,
  merge(setInterp(format('[%%s@%%s, %%s@%%s)', "SpotPrice", "From", "SpotPrice", "To")::tfloat, 'Step')),
  merge(setInterp(format('[%%s@%%s, %%s@%%s)', "SPS", "From", "SPS", "To")::tint, 'Step')),
  sum("SpotPrice" * EXTRACT(EPOCH FROM ("To"-"From"))),
  sum(EXTRACT(EPOCH FROM ("To"-"From")))::bigint,
  min("SpotPrice"),
  max("SpotPrice"),
  count(*)::int
FROM {raw}
WHERE "InstanceType"=%s AND "Region"=%s AND "AZ"=%s
  AND {alive} AND "From" < "To"
ON CONFLICT ("InstanceType","Region","AZ") DO UPDATE SET
  price=EXCLUDED.price,
  sps=EXCLUDED.sps,
  q2num=EXCLUDED.q2num,
  q2den=EXCLUDED.q2den,
  q2min=EXCLUDED.q2min,
  q2max=EXCLUDED.q2max,
  q2n=EXCLUDED.q2n
"""


@dataclass(frozen=True)
class Key:
    instance_type: str
    region: str
    az: str
    intervals: int


def _safe_ident(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"unsafe SQL identifier: {name!r}")
    return name


def _connect(args: argparse.Namespace):
    conn = psycopg2.connect(
        host=args.host,
        port=args.port,
        user="postgres",
        dbname="postgres",
        password="postgres",
    )
    conn.autocommit = True
    return conn


def _fetch_keys(args: argparse.Namespace, raw: str) -> list[Key]:
    native_table = f"{raw}_native"
    limit = f"LIMIT {args.limit}" if args.limit else ""
    with _connect(args) as conn:
        cur = conn.cursor()
        cur.execute("SELECT to_regclass(%s)", (native_table,))
        has_native = cur.fetchone()[0] is not None
        if has_native:
            sql = KEY_SQL_FROM_NATIVE.format(nat=native_table, limit=limit)
        else:
            sql = KEY_SQL_FROM_RAW.format(raw=raw, alive=ALIVE, limit=limit)
        cur.execute(sql)
        rows = cur.fetchall()
        cur.close()
    return [Key(str(r[0]), str(r[1]), str(r[2]), int(r[3])) for r in rows]


def _chunks(keys: list[Key], start_at: int, stop_after: int | None) -> Iterable[tuple[int, Key]]:
    selected = keys[start_at:]
    if stop_after is not None:
        selected = selected[:stop_after]
    for idx, key in enumerate(selected, start=start_at + 1):
        yield idx, key


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--form", choices=list(FORMS), default="icp")
    ap.add_argument("--suffix", default="", help="append to aws_<form>_value_native, e.g. _100")
    ap.add_argument("--out-table", default=None)
    ap.add_argument("--limit", type=int, default=None, help="build only the largest N keys")
    ap.add_argument("--start-at", type=int, default=0, help="zero-based offset into the sorted key list")
    ap.add_argument("--stop-after", type=int, default=None, help="process at most this many keys after start-at")
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--init-only", action="store_true",
                    help="create/replace the output table and exit without inserting keys")
    ap.add_argument("--no-finalize", action="store_true",
                    help="skip index/analyze/count at the end; useful for parallel range workers")
    ap.add_argument("--logged", action="store_true", help="use a logged table instead of UNLOGGED")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=55432)
    ap.add_argument("--progress-every", type=int, default=10)
    args = ap.parse_args()

    raw = FORMS[args.form]
    out = _safe_ident(args.out_table or f"{raw}_value_native{args.suffix}")
    keys = _fetch_keys(args, raw)
    if args.start_at >= len(keys):
        raise SystemExit(f"start-at {args.start_at} >= key count {len(keys)}")

    with _connect(args) as conn:
        cur = conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS mobilitydb CASCADE;")
        cur.execute(
            DDL.format(
                out=out,
                drop=f"DROP TABLE IF EXISTS {out};" if args.replace else "",
                unlogged="" if args.logged else "UNLOGGED",
            )
        )
        cur.close()
    if args.init_only:
        print(f"[value-mat] initialized {out}")
        return

    t0 = time.perf_counter()
    attempted = 0
    inserted = 0
    insert_sql = INSERT_ONE.format(out=out, raw=raw, alive=ALIVE)
    total = len(list(_chunks(keys, args.start_at, args.stop_after)))

    for attempted, key in _chunks(keys, args.start_at, args.stop_after):
        kt = time.perf_counter()
        # One backend per key avoids the multi-group MobilityDB aggregate crash.
        with _connect(args) as conn:
            cur = conn.cursor()
            cur.execute("SET statement_timeout = 0;")
            cur.execute(
                insert_sql,
                (
                    key.instance_type,
                    key.region,
                    key.az,
                    key.instance_type,
                    key.region,
                    key.az,
                ),
            )
            inserted += cur.rowcount
            cur.close()
        done = attempted - args.start_at
        if done == 1 or done % args.progress_every == 0 or done == total:
            elapsed = time.perf_counter() - t0
            rate = done / elapsed if elapsed else 0.0
            print(
                f"[value-mat] {done}/{total} key={key.instance_type}/{key.region}/{key.az} "
                f"intervals={key.intervals} last={time.perf_counter()-kt:.2f}s rate={rate:.2f}/s",
                flush=True,
            )

    if args.no_finalize:
        print(
            f"[value-mat] {out}: range inserted={inserted}, "
            f"total={time.perf_counter()-t0:.1f}s"
        )
        return

    with _connect(args) as conn:
        cur = conn.cursor()
        cur.execute(f'CREATE INDEX IF NOT EXISTS {out}_region ON {out} ("Region");')
        cur.execute(f"ANALYZE {out};")
        cur.execute(
            f"SELECT count(*), sum(q2n), pg_size_pretty(pg_total_relation_size(%s)) FROM {out}",
            (out,),
        )
        nkeys, nint, size = cur.fetchone()
        cur.close()

    print(
        f"[value-mat] {out}: rows={nkeys}, source_intervals={nint}, size={size}, "
        f"inserted={inserted}, total={time.perf_counter()-t0:.1f}s"
    )


if __name__ == "__main__":
    main()
