"""Always-on cost/query vs query rate (n), with break-even points vs per-query engines.

ClickHouse's per-query cost is a fixed monthly infra figure divided by the
monthly query count n, so it scales as 1/n: expensive per query when queries are
sporadic, cheap when frequent. This script reports the ClickHouse cost/query
across a range of n and the break-even n where it crosses the measured Athena and
VIVACE per-query costs — the honest way to place an always-on baseline against
per-query-billed systems (the same argument as the motivation figure).

  uv run python breakeven_clickhouse.py \
      --matrix measurements/clickhouse_5x/tables/<file>.csv

Prints a table and optional measured ClickHouse warm latency by window.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_COST_MODEL = HERE / "config" / "clickhouse_cost_model.json"


def monthly_fixed_usd(model: dict) -> float:
    return model["hours_per_month"] * model["ec2_hourly_usd"] + model["ebs_monthly_usd"]


def clickhouse_latency_by_window(matrix_csv: Path) -> dict:
    """mean over queries of (median over reps) wall latency, per (form, months)."""
    from collections import defaultdict

    per_cell = defaultdict(list)  # (form, window) -> [wall_ms per rep]
    months_of = {"1m": 1, "3m": 3, "6m": 6, "12m": 12}
    with matrix_csv.open() as fh:
        for row in csv.DictReader(fh):
            if row.get("status") != "ok":
                continue
            per_cell[(row["form"], row["window"], row["query"])].append(float(row["wall_ms"]))
    # median per (form,window,query), then mean over queries
    by_fw = defaultdict(list)
    for (form, window, _q), walls in per_cell.items():
        by_fw[(form, window)].append(statistics.median(walls))
    out = {}
    for (form, window), meds in by_fw.items():
        out[(form, months_of.get(window, window))] = sum(meds) / len(meds) / 1000.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matrix", type=Path, default=None, help="ClickHouse matrix CSV (latency)")
    ap.add_argument("--cost-model", type=Path, default=DEFAULT_COST_MODEL)
    ap.add_argument("--athena-musd", type=float, default=4.61, help="Athena SCD2 12m cost/query (mUSD)")
    ap.add_argument("--vivace-musd", type=float, default=1.42, help="VIVACE ICP 12m cost/query (mUSD)")
    args = ap.parse_args()

    model = json.loads(args.cost_model.read_text())
    fixed = monthly_fixed_usd(model)
    print(f"Always-on fixed monthly cost: {fixed:.2f} USD "
          f"(= 730 x {model['ec2_hourly_usd']} EC2 + {model['ebs_monthly_usd']} EBS)\n")

    print(f"{'n (queries/mo)':>16} | {'CH cost/query (mUSD)':>22}")
    print("-" * 42)
    for n in [1_000, 10_000, 100_000, 500_000, 1_000_000, 5_000_000]:
        musd = fixed / n * 1000
        print(f"{n:>16,} | {musd:>22.4f}")

    # break-even n where CH cost/query == per-query cost
    be_athena = fixed / (args.athena_musd / 1000)
    be_vivace = fixed / (args.vivace_musd / 1000)
    print(f"\nBreak-even vs Athena SCD2 ({args.athena_musd} mUSD): n = {be_athena:,.0f} queries/mo")
    print(f"Break-even vs VIVACE ICP  ({args.vivace_musd} mUSD): n = {be_vivace:,.0f} queries/mo")
    print("Below break-even, the always-on cluster costs MORE per query; above, less.")

    if args.matrix and args.matrix.exists():
        lat = clickhouse_latency_by_window(args.matrix)
        print("\nMeasured warm latency (mean over queries, median of reps):")
        for (form, months) in sorted(lat):
            print(f"  {form:20} {months:>3}m : {lat[(form, months)]:.3f} s")


if __name__ == "__main__":
    main()
