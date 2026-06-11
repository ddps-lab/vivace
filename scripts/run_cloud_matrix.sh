#!/usr/bin/env bash
# Cloud performance rerun: the paper's main serverless measurements.
#
# Prerequisites (see docs/artifact_evaluation_guide.md):
#   1. iac/: terraform apply (creates the Lambda runtime, SQS/DynamoDB barrier,
#      and the data bucket)
#   2. scripts/stage_s3_inputs.sh <bucket> (uploads the cold datasets)
#   3. scripts/configure_bucket.sh <bucket> (points the campaign configs at it)
#
# Usage:
#   scripts/run_cloud_matrix.sh smoke    # 1-month SpotLake, q1, 1 repeat
#   scripts/run_cloud_matrix.sh windows  # Vivace ICP window scaling (1/3/6/12m, 10 queries, 6 repeats)
#   scripts/run_cloud_matrix.sh campaign # full 3-dataset campaign: writes the plan + runnable scripts
#
# Environment overrides: AWS_PROFILE, VIVACE_FN (coordinator function name),
# VIVACE_TABLE (DynamoDB table), VIVACE_BUCKET (data bucket).
# With the default iac/ variables these are read from terraform outputs.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:?usage: run_cloud_matrix.sh smoke|windows|campaign}"

resolve_stack() {
  FN="${VIVACE_FN:-$(terraform -chdir=iac output -raw coordinator_function_name)}"
  BUCKET="${VIVACE_BUCKET:-$(terraform -chdir=iac output -raw data_bucket)}"
  TABLE="${VIVACE_TABLE:-$(terraform -chdir=iac output -json async_dag_resources | uv run python -c 'import json,sys; print(json.load(sys.stdin)["dynamodb_table"])')}"
  ICP_ROOT="s3://$BUCKET/experiments/benchmark_campaign/final_sorted_20260607/spotlake_aws/icp"
}

PROFILE_ARGS=()
[[ -n "${AWS_PROFILE:-}" ]] && PROFILE_ARGS=(--profile "$AWS_PROFILE")

QUERY_OPTIONS="experiments/eval_figures/02_athena_vivace_async_window_average/config/query_options_aws_10query_eval.json"
TEN_QUERIES="q1,q2,q3_i,q3_u,q3_d,q4,aq_compare,aq_count,aq_winner,aq_topk"

mkdir -p results/runs/cloud

run_matrix() {
  local case_spec="$1" queries="$2" repeats="$3" out="$4"
  PYTHONPATH=src uv run python -m vivace_olap.cli.run_async_dag_lambda_matrix \
    --function-name "$FN" \
    --bucket "$BUCKET" \
    --table-name "$TABLE" \
    "${PROFILE_ARGS[@]}" \
    --cold-tier-form interval \
    --queries "$queries" \
    --query-options-file "$QUERY_OPTIONS" \
    --repeats "$repeats" \
    --artifact-root "$out" \
    --case "$case_spec"
}

case "$MODE" in
  smoke)
    resolve_stack
    run_matrix "aws:2025-03-01:2025-04-01:monthly:12:5120::$ICP_ROOT" q1 1 results/runs/cloud/smoke
    ;;
  windows)
    resolve_stack
    for END in 2025-04-01 2025-06-01 2025-09-01 2026-03-01; do
      run_matrix "aws:2025-03-01:$END:monthly:12:5120::$ICP_ROOT" "$TEN_QUERIES" 6 results/runs/cloud/windows
    done
    echo "note: the paper drops the first (warm-up) repeat before taking medians"
    ;;
  campaign)
    # Offline: the emitted scripts read VIVACE_FN / VIVACE_BUCKET /
    # VIVACE_TABLE / ATHENA_OUTPUT_LOCATION at run time.
    PYTHONPATH=src uv run python -m vivace_olap.cli.run_benchmark_campaign \
      --config experiments/benchmark_campaign/final_3dataset_2system.yaml \
      --output-root results/runs/campaign \
      --emit-execution-plan
    echo
    echo "Plan and runnable scripts written (paths above). Execution steps —"
    echo "Athena DDL, environment exports, aggregation — are in"
    echo "docs/artifact_evaluation_guide.md (Mode 3)."
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    exit 1
    ;;
esac
