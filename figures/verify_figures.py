"""Verify the manuscript's evaluation numbers against the recorded tables.

Recomputes the inline evaluation numbers (motivation coupled-vs-independent,
RQ1 chunk-factor equivalence counts, RQ2 input-preparation and storage,
RQ3 mapper-ceiling calibration, RQ4 3-dataset aggregates and ratios,
window-scaling endpoints, forced-cold comparison, ClickHouse break-even,
MobilityDB 10-query average, BigQuery exclusion costs) from the recorded
measurement tables shipped under results/recorded/ and the storage manifests
shipped under datasets/benchmark/, and compares each with the value printed
in the paper.

Run: uv run python figures/verify_figures.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RECORDED = ROOT / "results" / "recorded"

CHECKS: list[tuple[str, float, float, float]] = []


def check(name: str, computed: float, paper: float, tol: float) -> None:
    CHECKS.append((name, computed, paper, tol))


def main() -> None:
    final = pd.read_csv(RECORDED / "final_3dataset/final_paper_facing_3dataset_2system.csv")
    ratios = pd.read_csv(RECORDED / "final_3dataset/final_paper_facing_ratios.csv")
    f = final.set_index(["dataset", "system"])
    r = ratios.set_index("dataset")
    vivace = "VIVACE ICP"

    check("spotlake Athena latency sum (s)", f.loc[("spotlake_aws", "Athena SCD2"), "sum_median_latency_s"], 162.68, 0.005)
    check("spotlake Vivace latency sum (s)", f.loc[("spotlake_aws", vivace), "sum_median_latency_s"], 29.91, 0.005)
    check("spotlake Athena cost sum (mUSD)", f.loc[("spotlake_aws", "Athena SCD2"), "sum_median_cost_usd"] * 1000, 75.43, 0.005)
    check("spotlake Vivace cost sum (mUSD)", f.loc[("spotlake_aws", vivace), "sum_median_cost_usd"] * 1000, 12.12, 0.005)
    check("caiso Athena latency sum (s)", f.loc[("caiso_dam_lmp", "Athena SCD2"), "sum_median_latency_s"], 109.83, 0.005)
    check("caiso Vivace latency sum (s)", f.loc[("caiso_dam_lmp", vivace), "sum_median_latency_s"], 50.50, 0.005)
    check("wiki Athena latency sum (s)", f.loc[("wiki_enwiki_revision_size", "Athena SCD2"), "sum_median_latency_s"], 76.37, 0.005)
    check("wiki Vivace latency sum (s)", f.loc[("wiki_enwiki_revision_size", vivace), "sum_median_latency_s"], 31.25, 0.005)

    ratio_col = "latency_speedup_vivace_vs_athena"
    cost_col = "cost_ratio_vivace_over_athena"
    storage_col = "storage_ratio_vivace_over_athena"
    check("spotlake latency speedup (x)", r.loc["spotlake_aws", ratio_col], 5.44, 0.005)
    check("spotlake cost reduction (x)", 1.0 / r.loc["spotlake_aws", cost_col], 6.23, 0.005)
    check("caiso latency speedup (x)", r.loc["caiso_dam_lmp", ratio_col], 2.17, 0.005)
    check("caiso cost ratio (x)", r.loc["caiso_dam_lmp", cost_col], 0.70, 0.005)
    check("wiki latency speedup (x)", r.loc["wiki_enwiki_revision_size", ratio_col], 2.44, 0.005)
    check("wiki cost ratio (x)", r.loc["wiki_enwiki_revision_size", cost_col], 0.17, 0.005)
    check("storage ratio min", r[storage_col].min(), 0.91, 0.005)
    check("storage ratio max", r[storage_col].max(), 1.03, 0.005)

    summary = pd.read_csv(RECORDED / "window_average/reference_average_points.csv")
    s = summary.set_index(["system", "months"])
    icp_1m = s.loc[("VIVACE ICP async", 1)]
    icp_12m = s.loc[("VIVACE ICP async", 12)]
    scd2_12m = s.loc[("VIVACE SCD2 async", 12)]
    cold_12m = s.loc[("VIVACE ICP cold", 12)]
    athena_scd2_12m = s.loc[("Athena SCD2", 12)]

    check("Vivace ICP 1m latency (s)", icp_1m["latency_s"], 2.10, 0.005)
    check("Vivace ICP 12m latency (s)", icp_12m["latency_s"], 2.98, 0.005)
    check("Vivace SCD2 12m latency (s)", scd2_12m["latency_s"], 4.85, 0.005)
    check("Vivace SCD2 12m cost (mUSD)", scd2_12m["cost_musd"], 2.02, 0.005)
    check("Vivace SCD2 vs ICP 12m latency (+%)", (scd2_12m["latency_s"] / icp_12m["latency_s"] - 1) * 100, 63.0, 0.5)
    check("Vivace SCD2 vs ICP 12m cost (x)", scd2_12m["cost_musd"] / icp_12m["cost_musd"], 1.8, 0.05)
    check("Vivace ICP cold 12m latency (s)", cold_12m["latency_s"], 7.77, 0.005)
    check("Vivace ICP cold 12m cost (mUSD)", cold_12m["cost_musd"], 2.63, 0.005)
    check("Athena SCD2 12m latency (s)", athena_scd2_12m["latency_s"], 18.15, 0.005)
    check("Athena SCD2 12m cost (mUSD)", athena_scd2_12m["cost_musd"], 4.92, 0.005)
    check("cold vs Athena SCD2 12m speedup (x)", athena_scd2_12m["latency_s"] / cold_12m["latency_s"], 2.34, 0.005)
    check("cold vs Athena SCD2 12m cost (%)", cold_12m["cost_musd"] / athena_scd2_12m["cost_musd"] * 100, 53.0, 0.5)

    cost_model = json.loads((RECORDED / "always_on/clickhouse_cost_model.json").read_text())
    monthly_usd = cost_model["hours_per_month"] * cost_model["ec2_hourly_usd"] + cost_model["ebs_monthly_usd"]
    check("ClickHouse monthly infra (USD)", monthly_usd, 201.0, 0.5)
    check("break-even 12m (queries/h)", monthly_usd / (icp_12m["cost_musd"] / 1000.0) / cost_model["hours_per_month"], 250.0, 5.0)
    check("break-even 1m (queries/h)", monthly_usd / (icp_1m["cost_musd"] / 1000.0) / cost_model["hours_per_month"], 1700.0, 60.0)

    always_on = pd.read_csv(RECORDED / "always_on/spotlake_always_on_10query_summary.csv")
    mob = always_on.set_index(["system", "months"])
    mob_12m = float(mob.loc[("MobilityDB value-native ICP", 12), "latency_s"])
    check("MobilityDB ICP 12m 10q avg (s)", mob_12m, 7.86, 0.005)
    check("MobilityDB vs Vivace ICP 12m (x)", mob_12m / icp_12m["latency_s"], 2.6, 0.05)

    bq = pd.read_csv(RECORDED / "bigquery/figure4_bigquery_gcs_external_summary.csv")
    bq12 = bq[bq["months"] == 12].set_index("system")
    check("BigQuery ICP 12m cost (mUSD/query)", bq12.loc["bigquery_icp_gcs", "cost_mean_per_query_musd"], 91.67, 0.005)
    check("BigQuery SCD2 12m cost (mUSD/query)", bq12.loc["bigquery_scd2_gcs", "cost_mean_per_query_musd"], 92.42, 0.005)

    # Motivation: coupled vs independent plans (12-month 10K cohort)
    coupled = pd.read_csv(RECORDED / "aq_winner/generic_time_range_k10k_stage_summary.csv").iloc[0]
    viv = pd.read_csv(RECORDED / "aq_winner/vivace_k10k_repeats.csv")
    tail = viv[
        (viv["status"] == "complete")
        & (viv["task_attempt_count"] == viv["stage_expected_task_total"])
        & (viv["poll_count"] == 1)
    ]
    check("motivation coupled latency (s)", float(coupled["client_stage_wall_s_median"]), 34.0, 0.05)
    check("motivation independent latency (s)", tail["remote_wall_time_s"].median(), 15.6, 0.05)
    check(
        "motivation exchange state reduction (x)",
        float(coupled["exchange_bytes_written_median"]) / tail["exchange_bytes"].median(),
        25.0, 1.0,
    )

    # RQ2: input preparation (recorded mapper sweep) and storage (shipped manifests)
    inp = pd.read_csv(RECORDED / "input_form_q1/remote_lambda_summary.csv")
    deepest = inp[inp["window_start"] == inp["window_start"].max()].set_index("form")["lambda_duration_s_median"]
    check("RQ2 SCD2 vs ICP mapper latency at deepest window (x)", deepest["scd2"] / deepest["interval"], 2.25, 0.005)

    manifests = ROOT / "datasets/benchmark/final_sorted_20260607/manifests"
    spot_icp = json.loads((manifests / "spotlake_aws/icp_storage_manifest.json").read_text())
    spot_scd2 = json.loads((manifests / "spotlake_aws/scd2_storage_manifest.json").read_text())
    check("RQ2 SCD2 source size (MiB)", spot_scd2["bytes"] / 2**20, 672.4, 0.05)
    check("RQ2 monthly ICP layout size (MiB)", spot_icp["bytes"] / 2**20, 674.8, 0.05)
    check("RQ2 ICP storage overhead (+%)", (spot_icp["bytes"] / spot_scd2["bytes"] - 1) * 100, 0.3, 0.1)
    shard_bytes = [s["bytes"] for s in spot_icp["shards"]]
    check("setup monthly ICP file avg (MiB)", sum(shard_bytes) / len(shard_bytes) / 2**20, 56.2, 0.05)
    check("setup monthly ICP file max (MiB)", max(shard_bytes) / 2**20, 61.6, 0.05)

    # RQ1: chunk-factor semantic equivalence (x1/4 .. x4 vs monthly x1)
    sweep = json.loads((RECORDED / "rq1_granularity/semantic_equivalence_summary.json").read_text())
    factors = ["/4", "/2", "x1", "x2", "x4"]
    check(
        "RQ1 sweep equivalent (10 queries x 5 factors)",
        float(sweep["all_equivalent"] and len(sweep["queries"]) == 10),
        1.0, 0.0,
    )
    q1f = sweep["queries"]["q1"]["factors"]
    check(
        "RQ1 q1 canonical intervals (all factors)",
        float(all(q1f[x]["canonical_rows"] == 144054 for x in factors)),
        1.0, 0.0,
    )
    check("RQ1 q1 raw rows min (M)", min(q1f[x]["raw_rows"] for x in factors) / 1e6, 12.12, 0.005)
    check("RQ1 q1 raw rows max (M)", max(q1f[x]["raw_rows"] for x in factors) / 1e6, 12.26, 0.005)
    q3if = sweep["queries"]["q3_i"]["factors"]
    q3df = sweep["queries"]["q3_d"]["factors"]
    check(
        "RQ1 q3_i canonical intervals (all factors)",
        float(all(q3if[x]["canonical_rows"] == 199485 for x in factors)),
        1.0, 0.0,
    )
    check(
        "RQ1 q3_d canonical intervals (all factors)",
        float(all(q3df[x]["canonical_rows"] == 67685 for x in factors)),
        1.0, 0.0,
    )

    # RQ3: mapper piece ceiling calibrated on SpotLake AWS (5 GB tier)
    bfit = pd.read_csv(RECORDED / "rq3_bfit_calibration/bfit_5gb_summary.csv")
    shard_counts = bfit["query_pk_shard_counts"].apply(ast.literal_eval)
    shard_free = bfit[shard_counts.apply(lambda d: all(not v for v in d.values()))]
    check(
        "RQ3 B_fit: largest shard-free clean target (MiB)",
        shard_free[shard_free["all_clean_5gb"]]["target_mib"].max(),
        64.0, 0.0,
    )
    row96 = bfit[bfit["target_mib"] == 96.0].iloc[0]
    shards96 = ast.literal_eval(row96["query_pk_shard_counts"])
    check(
        "RQ3 96MiB target: q3_u recovers with two shards",
        float(shards96["q3_u"] == [2] and bool(row96["all_clean_5gb"])),
        1.0, 0.0,
    )
    check("RQ3 OOM-rescue count across the sweep", float(bfit["sum_oom_rescue_count"].sum()), 0.0, 0.0)

    wiki_icp = json.loads((manifests / "wiki_enwiki_revision_size/icp_storage_manifest.json").read_text())
    check("RQ3 wiki window chunk size (MiB)", wiki_icp["bytes"] / 2**20, 989.0, 0.05)
    check("RQ3 wiki chunk over B_fit (x)", wiki_icp["bytes"] / 2**20 / 64.0, 15.0, 0.5)

    width = max(len(name) for name, *_ in CHECKS)
    failures = 0
    for name, computed, paper, tol in CHECKS:
        ok = abs(computed - paper) <= tol
        if not ok:
            failures += 1
        print(f"{'OK ' if ok else 'FAIL'} {name:<{width}} computed={computed:.4f} expected={paper}")
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} evaluation numbers verified")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
