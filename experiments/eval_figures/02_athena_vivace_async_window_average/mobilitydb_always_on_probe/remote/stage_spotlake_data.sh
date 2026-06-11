#!/usr/bin/env bash
# Stage the 2025-03..2026-02 SpotLake ICP and natural SCD2 parquet on the EC2
# instance. The instance profile from iac/ec2_mobilitydb grants read-only S3.
set -euo pipefail

OUT="${OUT:-/staging/mobdb}"
ICP_S3="${ICP_S3:-s3://vivace-spotlake-data/experiments/benchmark_campaign/final_sorted_20260607/spotlake_aws/icp}"
SCD2_S3="${SCD2_S3:-s3://vivace-spotlake-data/experiments/eval_figures/02_athena_vivace_async_window_average/clickhouse_natural_scd2_source_202503_202603}"
PROFILE="${AWS_PROFILE:-}"
MONTHS=(2025-03 2025-04 2025-05 2025-06 2025-07 2025-08 2025-09 2025-10 2025-11 2025-12 2026-01 2026-02)

AWS_ARGS=()
if [[ -n "$PROFILE" ]]; then
  AWS_ARGS=(--profile "$PROFILE")
fi

mkdir -p "$OUT/icp" "$OUT/scd2"
echo "[stage] out=$OUT"
echo "[stage] ICP  $ICP_S3"
echo "[stage] SCD2 $SCD2_S3"

for m in "${MONTHS[@]}"; do
  aws "${AWS_ARGS[@]}" s3 cp "${ICP_S3}/${m}_INTERVAL.parquet" "$OUT/icp/${m}_INTERVAL.parquet" --only-show-errors
  aws "${AWS_ARGS[@]}" s3 cp "${SCD2_S3}/${m}.parquet" "$OUT/scd2/${m}.parquet" --only-show-errors
  echo "[stage] $m"
done

du -sh "$OUT/icp" "$OUT/scd2" 2>/dev/null || true
echo "[stage] DONE"
