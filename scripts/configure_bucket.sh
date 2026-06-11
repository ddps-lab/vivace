#!/usr/bin/env bash
# Point the campaign configs at the reproducer's S3 bucket.
#
# Usage: scripts/configure_bucket.sh <bucket>
#
# The shipped configs reference the bucket placeholder `vivace-spotlake-data`
# (the original measurement bucket name). This rewrites every campaign config
# to s3://<bucket>/... in place. The rewritten files are tracked, so
# `git checkout -- <files>` restores the placeholders.

set -euo pipefail

BUCKET="${1:?usage: configure_bucket.sh <bucket>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

FILES=(
  "$ROOT/experiments/benchmark_campaign/final_3dataset_2system.yaml"
  "$ROOT/experiments/eval_figures/02_athena_vivace_async_window_average/clickhouse_always_on/remote/stage_data.sh"
  "$ROOT/experiments/eval_figures/02_athena_vivace_async_window_average/mobilitydb_always_on_probe/remote/stage_spotlake_data.sh"
)

for f in "${FILES[@]}"; do
  sed -i.bak "s|s3://vivace-spotlake-data|s3://$BUCKET|g" "$f"
  rm -f "$f.bak"
  echo "configured $f"
done
