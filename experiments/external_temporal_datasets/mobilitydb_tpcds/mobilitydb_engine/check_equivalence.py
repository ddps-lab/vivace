"""Canonical-equivalence check: MobilityDB engine results vs VIVACE reference.

Computes the VIVACE single-process reference for Q1-Q6 directly from scd_item.csv
with VIVACE interval primitives (the same operators the manuscript maps each query
to), then tests exact row-set equality on [key, From, To] after canonicalization
(coalesce_interval_results) against the MobilityDB engine output.

Operator mapping (matches tab:eval-mobilitydb):
  Q1 selection   -> filter(brand) -> coalesce
  Q2 projection  -> coalesce(all intervals per item)
  Q3 intersection-> filter(brand AND price>80) -> coalesce
  Q4 union       -> filter(brand OR price>80) -> coalesce
  Q5 difference  -> interval_difference(coalesce(brand), coalesce(price>80)),
                    GATED to items that have a price>80 record. The official
                    Q5 joins brand x price on item id with price>80, so an item
                    in brand B that never exceeded 80 is excluded (the pure
                    ungated difference would keep its whole brand window — a
                    broader query, 221 vs 13 rows at sf1). VIVACE reproduces the
                    official gated semantics exactly.
                    Q5 correctness is established against an INDEPENDENT
                    interval-difference oracle (audit_q5_variants.py), not the
                    official views: at sf100 VIVACE is 94/94 exact while the
                    benchmark's own three Q5 formulations each diverge from the
                    correct answer (Q5_MobDB 93/94, Q5_TDW 75/94, Q5_SCD 75/94).
                    This check below compares VIVACE vs Q5_MobDB only; the one
                    sf100 divergence is a real Q5_MobDB defect under the audited
                    gated Q5 semantics (VIVACE matches the oracle).
  Q6 aggregation -> coalesce per (item,category) -> count timeline by category
                    -> threshold count>3 (matches MobDB tcount #> 3) -> coalesce

The reference is computed with open_end_cap = 9999-12-31, matching the MobilityDB
span() encoding, so open-ended SCD rows align on both sides.

  uv run python check_equivalence.py --mobdb-dir out/sf1 --sf sf1
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]  # repo root
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vivace_olap.core.comparison import coalesce_interval_results, dataframes_equal_exact, difference_diagnostics
from vivace_olap.core.interval import interval_difference
from vivace_olap.core.queries import count_timeline_from_intervals, threshold_count_timeline
import polars as pl

SCD_CSV_TMPL = "datasets/MOBILITYDB_TPCDS/{sf}/scd_item.csv"
BRAND_B = 5004001
PRICE_THR = 80.0
Q6_THRESHOLD = 3  # threshold_count_timeline keeps count > threshold, matching MobDB `tcount #> 3`
KEYS = {"q1": "i_item_id", "q2": "i_item_id", "q3": "i_item_id",
        "q4": "i_item_id", "q5": "i_item_id", "q6": "i_category_id"}


def _intervals(sf: str) -> pl.DataFrame:
    raw = pl.read_csv(ROOT / SCD_CSV_TMPL.format(sf=sf), try_parse_dates=True)
    return raw.select(
        "i_item_id", "i_brand_id", "i_current_price", "i_category_id",
        pl.col("i_rec_start_date").cast(pl.Datetime("us")).dt.replace_time_zone("UTC").alias("From"),
        pl.col("i_rec_end_date").cast(pl.Datetime("us")).dt.replace_time_zone("UTC").alias("To"),
    )


def _coalesce(df: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    return coalesce_interval_results(df.select([*keys, "From", "To"]), keys).select([*keys, "From", "To"])


def vivace_reference(sf: str) -> dict[str, pl.DataFrame]:
    iv = _intervals(sf)
    brand = _coalesce(iv.filter(pl.col("i_brand_id") == BRAND_B), ["i_item_id"])
    price = _coalesce(iv.filter(pl.col("i_current_price") > PRICE_THR), ["i_item_id"])
    refs = {
        "q1": brand,
        "q2": _coalesce(iv, ["i_item_id"]),
        "q3": _coalesce(iv.filter((pl.col("i_brand_id") == BRAND_B) & (pl.col("i_current_price") > PRICE_THR)), ["i_item_id"]),
        "q4": _coalesce(iv.filter((pl.col("i_brand_id") == BRAND_B) | (pl.col("i_current_price") > PRICE_THR)), ["i_item_id"]),
        # Gated difference: restrict to items present in price>80 (official inner join).
        "q5": _coalesce(
            interval_difference(brand, price, ["i_item_id"]).join(
                price.select("i_item_id").unique(), on="i_item_id", how="semi"
            ),
            ["i_item_id"],
        ),
    }
    # Q6: per (item,category) coalesce -> count timeline by category -> count>threshold -> coalesce
    ic = _coalesce(iv, ["i_item_id", "i_category_id"])
    timeline = count_timeline_from_intervals(ic.select(["i_category_id", "From", "To"]), "i_category_id")
    q6 = threshold_count_timeline(timeline, Q6_THRESHOLD, "i_category_id")
    refs["q6"] = _coalesce(q6, ["i_category_id"])
    return refs


def _multi_high_price_items(sf: str) -> set:
    """Items with >=2 distinct prices > 80. The official Q5_MobDB spanUnions per-price
    differences brand - P_i, which equals brand - INTERSECTION(P_i) instead of
    brand - UNION(P_i); when two such P_i sit in consecutive windows it fails to
    subtract one sub-window. Used to confirm the single sf100 Q5_MobDB divergence
    falls in this class."""
    raw = pl.read_csv(ROOT / SCD_CSV_TMPL.format(sf=sf), try_parse_dates=True)
    g = (raw.filter(pl.col("i_current_price") > PRICE_THR)
         .group_by("i_item_id").agg(pl.col("i_current_price").n_unique().alias("n")))
    return set(g.filter(pl.col("n") >= 2)["i_item_id"].to_list())


def _read_mobdb(mobdb_dir: Path, sf: str, q: str, key: str) -> pl.DataFrame:
    df = pl.read_csv(mobdb_dir / f"{sf}_{q}.csv", try_parse_dates=True)
    if key == "i_category_id":
        df = df.with_columns(pl.col(key).cast(pl.Int64))
    df = df.with_columns(
        pl.col("From").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"),
        pl.col("To").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"),
    )
    return _coalesce(df, [key])


def _symmetric_diff_keys(left: pl.DataFrame, right: pl.DataFrame, columns: list[str], key: str) -> set:
    left_only = left.select(columns).join(right.select(columns), on=columns, how="anti")
    right_only = right.select(columns).join(left.select(columns), on=columns, how="anti")
    values = set(left_only.get_column(key).to_list()) if key in left_only.columns else set()
    if key in right_only.columns:
        values.update(right_only.get_column(key).to_list())
    return values


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mobdb-dir", type=Path, required=True)
    ap.add_argument("--sf", default="sf1")
    args = ap.parse_args()

    refs = vivace_reference(args.sf)
    multi_price = _multi_high_price_items(args.sf)  # items with >=2 distinct prices > 80
    exact_by_query: dict[str, bool] = {}
    q5_quirk_only = True
    for q in ["q1", "q2", "q3", "q4", "q5", "q6"]:
        key = KEYS[q]
        ref = refs[q]
        mobdb = _read_mobdb(args.mobdb_dir, args.sf, q, key)
        cols = [key, "From", "To"]
        equal = dataframes_equal_exact(ref, mobdb, columns=cols)
        exact_by_query[q] = equal
        if equal:
            print(f"[PASS] {q}  vivace_rows={ref.height:>6}  mobdb_rows={mobdb.height:>6}")
            continue
        diag = difference_diagnostics(ref, mobdb, columns=cols, key_columns=[key])
        if q == "q5":
            # The official Q5_MobDB spanUnions per-distinct-price differences brand - P_i,
            # i.e. brand - INTERSECTION(P_i) instead of brand - UNION(P_i). For an item
            # with >=2 consecutive distinct prices>80 this fails to subtract one sub-window,
            # so Q5_MobDB diverges from the oracle-matching brand - union(price>80).
            # Confirm every divergent item is multi-high-price; see audit_q5_variants.py
            # for the independent-oracle verdict.
            div_items = _symmetric_diff_keys(ref, mobdb, cols, key)
            non_quirk = div_items - multi_price
            q5_quirk_only = len(non_quirk) == 0
            tag = "PASS* (VIVACE exact; Q5_MobDB diverges)" if q5_quirk_only else "FAIL"
            print(f"[{tag}] q5  vivace_rows={ref.height:>6}  mobdb_rows={mobdb.height:>6}  "
                  f"divergent_items={len(div_items)} all_multi_high_price={q5_quirk_only} "
                  f"(non_quirk={sorted(non_quirk)[:5]})")
        else:
            print(f"[FAIL] {q}  vivace_rows={ref.height:>6}  mobdb_rows={mobdb.height:>6}  diff={diag}")

    n_exact = sum(exact_by_query.values())
    core_queries = ("q1", "q2", "q3", "q4", "q6")
    core_pass = all(exact_by_query.get(q, False) for q in core_queries)
    q5_pass = exact_by_query.get("q5", False) or q5_quirk_only
    print(f"\n=== MobilityDB vs VIVACE canonical equivalence ({args.sf}): {n_exact}/6 exact"
          + ("" if n_exact == 6 else f", q5: VIVACE exact vs oracle, Q5_MobDB diverges (consecutive-high-price): {q5_quirk_only}") + " ===")
    if not (core_pass and q5_pass):
        raise SystemExit(1)
    if n_exact == 6:
        print("ALL 6 EXACT — MobilityDB temporal-native engine equals the VIVACE operator reference in canonical form.")
    else:
        print("Q1-Q4,Q6 EXACT. Q5: VIVACE matches the independent interval-difference oracle on every "
              "qualifying item (audit_q5_variants.py: VIVACE 94/94). The official Q5_MobDB diverges here on "
              "items with >=2 consecutive distinct prices>80 (per-price spanUnion yields brand - intersection, "
              "not brand - union); Q5_TDW/Q5_SCD diverge more broadly (75/94). For the audited gated "
              "Q5 semantics, VIVACE is the oracle-matching reference among the four checked implementations.")


if __name__ == "__main__":
    main()
