#!/usr/bin/env bash
# Local correctness mode: no cloud access required.
#
# 1. Runs the unit/invariant test suite (operator semantics, carrier laws,
#    merge algebra, async DAG runtime invariants).
# 2. With the data package staged under data/local/, verifies the ten-query
#    suite end to end: the SCD2 source and the ICP layout must produce
#    canonically identical results through the single-process reference path
#    (the same oracle the paper's RQ1 exactness validation uses).
#
# Usage:
#   scripts/run_local_correctness.sh            # tests + SpotLake 1-month
#                                               # (+ CAISO when rebuilt, see
#                                               # scripts/rebuild_caiso_inputs.sh)
#   scripts/run_local_correctness.sh --full     # full campaign windows (slow,
#                                               # adds Wikipedia and 12-month runs)

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FULL=0
[[ "${1:-}" == "--full" ]] && FULL=1

echo "== unit and invariant tests =="
uv run pytest src/vivace_olap/tests -q

S3ROOT="data/local/s3/experiments/benchmark_campaign"
if [[ ! -d "$S3ROOT/final_sorted_20260607" ]]; then
  echo
  echo "data/local/ is not staged; skipping the ten-query SCD2-vs-ICP oracle."
  echo "Download the data package (docs/dataset_sources.md) to enable it."
  exit 0
fi

mkdir -p results/runs/local_exactness

echo
echo "== SpotLake AWS: ten-query SCD2 vs ICP local oracle (1 month) =="
uv run python -m vivace_olap.campaign.local_exactness \
  --dataset aws \
  --start 2025-03-01T00:00:00Z --end 2025-04-01T00:00:00Z \
  --scd2-root "$S3ROOT/final_sorted_20260607/spotlake_aws/scd2" \
  --interval-root "$S3ROOT/final_sorted_20260607/spotlake_aws/icp" \
  --query-options-file experiments/eval_figures/02_athena_vivace_async_window_average/config/query_options_aws_10query_eval.json \
  --output results/runs/local_exactness/spotlake_aws_1m.json

if [[ -d "$S3ROOT/final_sorted_20260607/caiso_dam_lmp" ]]; then
  echo
  echo "== CAISO LMP: ten-query SCD2 vs ICP local oracle =="
  uv run python -m vivace_olap.campaign.local_exactness \
    --dataset caiso_lmp_dam \
    --start 2025-04-01T00:00:00Z --end 2026-04-01T00:00:00Z \
    --scd2-root "$S3ROOT/final_sorted_20260607/caiso_dam_lmp/scd2" \
    --interval-root "$S3ROOT/final_sorted_20260607/caiso_dam_lmp/icp" \
    --query-options-file experiments/external_temporal_datasets/power_markets/caiso_oasis/caiso_lmp_query_options_10q_panel256.json \
    --output results/runs/local_exactness/caiso_dam_lmp.json
else
  echo
  echo "CAISO inputs not staged; rebuild them from the public OASIS API first:"
  echo "  scripts/rebuild_caiso_inputs.sh"
fi

if [[ "$FULL" == "1" ]]; then
  echo
  echo "== SpotLake AWS: full 12-month window =="
  uv run python -m vivace_olap.campaign.local_exactness \
    --dataset aws \
    --start 2025-03-01T00:00:00Z --end 2026-03-01T00:00:00Z \
    --scd2-root "$S3ROOT/final_sorted_20260607/spotlake_aws/scd2" \
    --interval-root "$S3ROOT/final_sorted_20260607/spotlake_aws/icp" \
    --query-options-file experiments/eval_figures/02_athena_vivace_async_window_average/config/query_options_aws_10query_eval.json \
    --output results/runs/local_exactness/spotlake_aws_12m.json

  echo
  echo "== Wikipedia: ten-query SCD2 vs ICP local oracle (3 months, large) =="
  uv run python -m vivace_olap.campaign.local_exactness \
    --dataset wikipedia_revision_size_campaign_202603_202605_month \
    --start 2026-03-01T00:00:00Z --end 2026-06-01T00:00:00Z \
    --scd2-root "$S3ROOT/final_sorted_20260608/wiki_enwiki_revision_size/scd2_plain" \
    --interval-root "$S3ROOT/final_sorted_20260607/wiki_enwiki_revision_size/icp" \
    --query-options-file experiments/external_temporal_datasets/mediawiki_history/revision_size_full/wiki_query_options_10query_eval.json \
    --output results/runs/local_exactness/wiki_enwiki_revision_size.json
fi

echo
echo "local correctness checks passed; reports in results/runs/local_exactness/"
