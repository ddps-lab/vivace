#!/usr/bin/env bash
# Stage the ICP parquet for the ClickHouse always-on baseline:
#
#   <out>/icp/<YYYY-MM>.parquet    interval-clipped partitioning (one file per month atom)
#
# The natural SCD2 source is then built FROM this staged ICP with
# build_natural_scd2.py (writing <out>/scd2/<YYYY-MM>.parquet), so SCD2 and ICP
# are provenance-locked to the same corpus and both are row-level exact vs the
# reference. (Do not stage a separately-built SCD2 artifact — provenance drift
# between caches breaks exactness.) load_clickhouse.sh then loads both dirs.
#
# Modes:
#   local : hard-link the repo's local ICP cache (local Docker validation). Hard
#           links (not symlinks) so files resolve inside the container bind mount.
#   s3    : aws s3 cp the existing aws/<m>_INTERVAL.parquet objects (EC2).
#
# Usage:
#   stage_data.sh --mode local --out ../staging_local
#   stage_data.sh --mode s3    --out /staging --icp-s3 s3://vivace-spotlake-data/experiments/benchmark_campaign/final_sorted_20260607/spotlake_aws/icp
#   stage_data.sh --mode s3    --out /tmp/staging --profile your-profile  # local/admin shell
#   # then: uv run python build_natural_scd2.py --icp-dir <out>/icp --out <out>/scd2
set -euo pipefail

MODE="local"
OUT=""
PROFILE="${AWS_PROFILE:-}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
ICP_LOCAL="${REPO_ROOT}/experiments/eval_figures/02_athena_vivace_async_window_average/storage/icp_basis_202503_202603"
ICP_S3="s3://vivace-spotlake-data/experiments/benchmark_campaign/final_sorted_20260607/spotlake_aws/icp"

# 12-month evaluation corpus ending 2026-03-01.
MONTHS=(2025-03 2025-04 2025-05 2025-06 2025-07 2025-08 2025-09 2025-10 2025-11 2025-12 2026-01 2026-02)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --icp-s3) ICP_S3="$2"; shift 2;;
    --icp-local) ICP_LOCAL="$2"; shift 2;;
    --profile) PROFILE="$2"; shift 2;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done
[[ -n "$OUT" ]] || { echo "--out is required" >&2; exit 2; }
AWS_PROFILE_ARGS=()
if [[ -n "$PROFILE" ]]; then
  AWS_PROFILE_ARGS=(--profile "$PROFILE")
fi

mkdir -p "$OUT/icp"
echo "[stage_data] mode=$MODE out=$OUT/icp months=${#MONTHS[@]}"

for m in "${MONTHS[@]}"; do
  if [[ "$MODE" == "local" ]]; then
    ln -f "${ICP_LOCAL}/${m}.parquet" "$OUT/icp/${m}.parquet"
  elif [[ "$MODE" == "s3" ]]; then
    aws "${AWS_PROFILE_ARGS[@]}" s3 cp "${ICP_S3}/${m}_INTERVAL.parquet" "$OUT/icp/${m}.parquet" --only-show-errors
  else
    echo "unknown mode: $MODE" >&2; exit 2
  fi
  echo "[stage_data] staged ICP ${m}"
done

echo "[stage_data] ICP staged:"
du -sh "$OUT/icp" 2>/dev/null || true
echo "[stage_data] next: build SCD2 from this ICP ->"
echo "  uv run python build_natural_scd2.py --icp-dir $OUT/icp --out $OUT/scd2"
