"""Evaluate Query Q on four orders and select plans using the registered catalogs."""

import gc
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from statistics import median

EXAMPLES = Path(__file__).resolve().parent
sys.path.insert(0, str(EXAMPLES.parent / "system"))
from support.offline import BASE, install

install()

from evaluation.scope import case_ids, paper
from reproduction.common import require

DATA = EXAMPLES / "data"
WINDOW = ("2001-02-01", "2001-04-01")


def duckdb_peaks():
    import duckdb

    with duckdb.connect(config={"threads": 1}) as con:
        zone, view, *queries = con.extract_statements((EXAMPLES / "r3b.sql").read_text())
        con.execute(zone)
        con.execute(view)
        return [con.execute(sql).fetchone()[0] for sql in queries]


def athena_times():
    """Figure 2b reports the median of three runs per Athena statement."""
    (case,) = case_ids(["h8/R3b"])
    runs = [r for r in paper("athena") if r["case"] == case]
    return [median(float(r["table_seconds"]) for r in runs if r["form"] == form)
            for form in ("base", "time")]


def query(db, name, **overrides):
    from support.workload import statement

    sql, params = statement(name, window=WINDOW)
    return db.sql(sql, {**params, **overrides})


def compare_sql():
    import polars as pl
    from support.workload import histories, statement
    from vivace import SQLSession

    db = SQLSession(histories(), rows={
        "orders": pl.read_parquet(DATA / "orders_file*.parquet"),
        "cust": pl.read_parquet(DATA / "customers.parquet"),
        "spot": pl.read_parquet(DATA / "spot_prices.parquet"),
    })
    naive, baseline, monthly = duckdb_peaks()
    vivace = query(db, "R3b")[0]["peak_amount"]
    require(naive == baseline == monthly == vivace == 40, "Query Q disagrees")
    sweep_s, monthly_s = athena_times()
    print("1   Query Q (R3b)   |   Peak value of open orders   |   §2.2, Fig. 2b")
    print("    Formulation            peak_amount   Method                       Athena h8")
    methods = [
        ("Naïve SQL", naive, "Interval join O(N²)", "—"),
        ("Baseline SQL", baseline, "Sweep ±price O(N log N)", f"{sweep_s:.1f} s"),
        ("Time-partitioned SQL", monthly, "Monthly sweep + manual offset", f"{monthly_s:.1f} s"),
        ("Vivace SQL", vivace, "GROUP BY VALID_TIME (7 lines)", "—"),
    ]
    for name, peak, method, time in methods:
        print(f"    {name:<25} ${int(peak):<9} {method:<29} {time:>8}")
    print("    Four orders, Feb–Mar 2001. DuckDB runs the first three formulations.\n")

    low_balance = query(db, "R6")[0]["peak_amount"]
    regions = sorted(query(db, "S5"), key=lambda r: r["Region"])
    prices = "   ".join(
        f"{r['Region']} ${float(r['average_price']):.4f} ({r['seconds'] / 86400}d)" for r in regions
    )
    winners = query(db, "S8", cohort=sorted({r.key for r in db.rows["spot"]}))
    changes = " → ".join(
        f"{r['instance_id']} ({datetime.fromtimestamp(int(r['valid_from']), timezone.utc):%b %d})"
        for r in winners
    )
    print(f"    R6   Peak for balances < $100   ${low_balance}")
    print(f"    S5   TWAVG and instance-days    {prices}")
    print(f"    S8   Cheapest instance          {changes}", flush=True)
    return db.tables["orders"], db.prepare(*statement("R3b", window=WINDOW))


def exchange(history, prepared):
    from query_dag import trace

    files = sorted(DATA.glob("orders_file*.parquet"))
    local, months, peak = trace(files, history, prepared)
    require(local == [20, 30] and months == [40, 30] and peak == 40, "Query Q tree")
    print("\n2   Compact state exchange   |   Query Q   |   §2.2.1, Fig. 1")
    print(f"    File maxima   ${local[0]} + ${local[1]} = ${sum(local)}   The maxima occur in different months.")
    print(f"    {len(files)} leaves      One read per file, with partial sums partitioned by month")
    print(f"    {len(months)} reducers    February ${months[0]}, March ${months[1]}   One scalar per month to the root")
    print(f"    1 root        peak_amount = max(${months[0]}, ${months[1]}) = ${peak}", flush=True)


def memory_comparison(catalog, doc):
    from checks.instant_check import fixed, footer_plan, shape
    from support.planning_checks import decision

    # Count all admitted candidates. Compare peak memory on the same graph
    # with the same worker tiers in both searches (Figure 11a).
    result, _, tiers = decision(catalog, doc, "L", bound=False)
    selected = result.row
    full = result.planner
    footer = footer_plan(catalog, doc)
    graph = shape(full, selected.plan)
    (match,) = [plan for plan in footer.plans if shape(footer, plan) == graph]
    rows = []
    for planner, plan in ((footer, match), (full, selected.plan)):
        gib, fits = fixed(planner, plan, tiers, selected)
        rows.append((gib, fits, len(planner.rows)))
    require(not rows[0][1] and rows[1][1], "Expected the histogram to admit this graph")
    return rows


def plan_example(label):
    from support.case_catalog import catalogs
    from support.planning_checks import complete_pair

    for _, catalog, doc, _, _ in catalogs(BASE / "catalog", case_ids([label])):
        if label == "Azure/S6":
            return memory_comparison(catalog, doc)
        pair = complete_pair(catalog, doc)
        return [pair[goal][1]["shape"].replace("+", " → ") for goal in ("L", "C")]


def main():
    # Keep each catalog's file mappings in a separate short-lived process.
    # The worker exits with its catalog, so it can skip cyclic GC during loading.
    with ProcessPoolExecutor(
        max_workers=2, mp_context=get_context("spawn"), initializer=gc.disable
    ) as pool:
        orders = pool.submit(plan_example, "h16/R3b")
        prices = pool.submit(plan_example, "Azure/S6")
        history, prepared = compare_sql()
        exchange(history, prepared)
        latency, cost = orders.result()
        print("\n    h16/R3b   Selected plans   |   leaves → reducers → root")
        print(f"    Vivace L   {latency}      Vivace C   {cost}", flush=True)
        estimates = prices.result()

    print("\n3   Plan-aware memory estimation   |   Azure/S6   |   §2.2.2, Fig. 11a")
    print("    Metadata                   Peak worker    Fits L    Admitted candidates")
    for name, (gib, fits, count) in zip(("Parquet footers", "+ endpoint histograms"), estimates):
        print(f"    {name:<25} {gib:7.3f} GiB       {'yes' if fits else 'no ':3}     {count:>12,}")
    print("    Both estimates use the same Vivace L plan and worker memory allocations.")
    print("    Planning uses registered metadata without data scans or trial runs.")


if __name__ == "__main__":
    main()
