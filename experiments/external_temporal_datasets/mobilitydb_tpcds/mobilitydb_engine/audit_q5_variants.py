"""Independent Q5 correctness audit: VIVACE vs the official benchmark's THREE Q5
formulations (MobDB, TDW, SCD), judged by an independent interval-difference oracle.

Q5 = "time when an item is in brand B and its price is NOT greater than 80",
gated (like the official inner join) to items that have at least one price>80 record.
The correct answer is  coalesce(brandB) - union(price>80)  per item.

The oracle here is a deliberately simple, hand-rolled interval sweep built directly
from scd_item.csv. It does NOT use VIVACE interval primitives, so checking the
VIVACE reference against it is non-circular. The three official views are exported
by run/export from the live MobilityDB engine (sf100):
  out/<sf>/sf100_q5_mobdb.csv   (datespanset spanUnion variant)
  out/<sf>/sf100_q5_tdw.csv     (SQL temporal-difference variant, Ahmed et al.)
  out/<sf>/sf100_q5_scd.csv     (Kimball SCD variant)

Verified result (sf100, 94 qualifying items):
  VIVACE    94/94 exact
  Q5_MobDB  93/94  (1 item with >=2 *consecutive distinct* prices>80: per-price
                    spanUnion computes brand - INTERSECTION of the price windows
                    instead of brand - UNION, so it fails to subtract one sub-window)
  Q5_TDW    75/94  (case-split difference does not clip results to the brand-B
                    boundaries in EITHER direction: 9 lower/left leaks (Case 2:
                    price window ends before brand-B starts) + 10 upper/right leaks
                    (Case 1: price window starts after brand-B ends) = 19 items)
  Q5_SCD    75/94  (identical to TDW)
=> Among the four audited implementations under the benchmark's gated Q5
   semantics, VIVACE is the only one correct on every item; the benchmark's own
   three Q5 formulations disagree with each other and with the correct answer.

  uv run python audit_q5_variants.py --sf sf100
  uv run python audit_q5_variants.py --sf sf100 --export-variants \
      --psql "docker exec -u postgres vivace-mdb-sim psql"
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import shlex
import subprocess
from collections import defaultdict
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[4]
SCD_CSV_TMPL = "datasets/MOBILITYDB_TPCDS/{sf}/scd_item.csv"
BRAND_B = 5004001
PRICE_THR = 80.0

Interval = tuple[dt.date, dt.date]


def _coalesce(ivs: list[Interval]) -> list[Interval]:
    out: list[Interval] = []
    for s, e in sorted(ivs):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _difference(a: list[Interval], b: list[Interval]) -> list[Interval]:
    """a - union(b); a and b are coalesced, sorted, half-open [s, e)."""
    res: list[Interval] = []
    for s, e in a:
        cur = s
        for bs, be in b:
            if be <= cur or bs >= e:
                continue
            if bs > cur:
                res.append((cur, min(bs, e)))
            cur = max(cur, be)
            if cur >= e:
                break
        if cur < e:
            res.append((cur, e))
    return res


def independent_oracle(sf: str) -> dict[str, list[Interval]]:
    """brand_B - union(price>80) per item, gated to items having a price>80 record.
    Hand-rolled from scd_item.csv; no VIVACE primitives (non-circular ground truth)."""
    df = pl.read_csv(ROOT / SCD_CSV_TMPL.format(sf=sf), try_parse_dates=True).select(
        "i_item_id", "i_brand_id", "i_current_price", "i_rec_start_date", "i_rec_end_date"
    )
    brand: dict[str, list[Interval]] = defaultdict(list)
    price: dict[str, list[Interval]] = defaultdict(list)
    for item, bid, prc, s, e in df.iter_rows():
        if bid == BRAND_B:
            brand[item].append((s, e))
        if prc is not None and prc > PRICE_THR:
            price[item].append((s, e))
    oracle: dict[str, list[Interval]] = {}
    for item in brand:
        if item not in price:  # official inner join gates to items with price>80
            continue
        diff = _difference(_coalesce(brand[item]), _coalesce(price[item]))
        if diff:
            oracle[item] = sorted(diff)
    return oracle


def _read_variant(path: Path) -> dict[str, list[Interval]]:
    d: dict[str, list[Interval]] = defaultdict(list)
    with path.open() as fh:
        r = csv.reader(fh)
        next(r)  # header: i_item_id,From,To
        for item, frm, to in r:
            d[item].append((dt.date.fromisoformat(frm), dt.date.fromisoformat(to)))
    return {k: sorted(v) for k, v in d.items()}


def _psql(base: list[str], sql: str) -> str:
    return subprocess.run(
        base + ["-v", "ON_ERROR_STOP=1", "-tA", "-c", sql],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _export_variant_csvs(base: list[str], out_dir: Path, sf: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    mobdb_sql = """
COPY (
  SELECT i_item_id::text AS i_item_id, lower(s)::date AS "From", upper(s)::date AS "To"
  FROM (
    SELECT i_item_id, unnest(spans(i_brandbandnotpricegt80_vt)) AS s
    FROM q5_mobdb
  ) t
  ORDER BY i_item_id, "From"
) TO STDOUT WITH CSV HEADER
"""
    dated_sql = """
COPY (
  SELECT i_item_id::text AS i_item_id, fromdate AS "From", todate AS "To"
  FROM {view}
  ORDER BY i_item_id, "From"
) TO STDOUT WITH CSV HEADER
"""
    variants = {
        "mobdb": mobdb_sql,
        "tdw": dated_sql.format(view="q5_tdw"),
        "scd": dated_sql.format(view="q5_scd"),
    }
    for tag, sql in variants.items():
        dst = out_dir / f"{sf}_q5_{tag}.csv"
        dst.write_text(_psql(base, sql))
        nrows = max(0, sum(1 for _ in dst.open()) - 1)
        print(f"[audit_q5] exported {dst.name}: {nrows} rows")


def _vivace_variant(sf: str) -> dict[str, list[Interval]]:
    """VIVACE reference (its own interval_difference), exported as dated intervals."""
    import check_equivalence as ce  # noqa: E402

    q5 = ce.vivace_reference(sf)["q5"]
    d: dict[str, list[Interval]] = defaultdict(list)
    for item, frm, to in q5.select(["i_item_id", "From", "To"]).iter_rows():
        d[item].append((frm.date(), to.date()))
    return {k: sorted(v) for k, v in d.items()}


def _tally(name: str, res: dict[str, list[Interval]], oracle: dict[str, list[Interval]]) -> dict:
    items = set(oracle) | set(res)
    wrong = sorted(it for it in items if oracle.get(it, []) != res.get(it, []))
    print(f"  {name:9s}: correct {len(items) - len(wrong):>3}/{len(items):<3}  "
          f"wrong={len(wrong)}  e.g. {wrong[:3]}")
    return {"variant": name, "items": len(items), "correct": len(items) - len(wrong), "wrong": len(wrong)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sf", default="sf100")
    ap.add_argument("--mobdb-dir", type=Path, default=None)
    ap.add_argument("--export-variants", action="store_true", help="Export q5_mobdb/q5_tdw/q5_scd CSVs from a live MobilityDB before auditing.")
    ap.add_argument("--psql", default="docker exec -u postgres vivace-mdb-sim psql", help="psql command used with --export-variants.")
    args = ap.parse_args()
    mobdb_dir = args.mobdb_dir or (Path(__file__).resolve().parent / "out" / args.sf)

    if args.export_variants:
        _export_variant_csvs(shlex.split(args.psql), mobdb_dir, args.sf)

    oracle = independent_oracle(args.sf)
    print(f"[audit_q5] {args.sf}: independent oracle qualifying items = {len(oracle)}")
    rows = [_tally("VIVACE", _vivace_variant(args.sf), oracle)]
    for tag in ("mobdb", "tdw", "scd"):
        p = mobdb_dir / f"{args.sf}_q5_{tag}.csv"
        if p.exists():
            rows.append(_tally(f"Q5_{tag.upper()}", _read_variant(p), oracle))
        else:
            print(f"  Q5_{tag.upper()}: (missing {p})")

    out = mobdb_dir / f"q5_variant_audit_{args.sf}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["variant", "items", "correct", "wrong"])
        w.writeheader()
        w.writerows(rows)
    print(f"[audit_q5] wrote {out}")
    vivace_exact = next(r for r in rows if r["variant"] == "VIVACE")["wrong"] == 0
    print("VIVACE exact vs independent oracle:" , vivace_exact)
    if not vivace_exact:
        raise SystemExit(1)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
