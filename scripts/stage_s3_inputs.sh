#!/usr/bin/env bash
# Upload the staged cold datasets to the reproducer's S3 bucket.
#
# Usage: scripts/stage_s3_inputs.sh <bucket> [aws-profile]
#
# data/local/s3/ mirrors the bucket key layout 1:1, so this is a plain sync.
# Populate data/local/ first (download the data package from
# https://doi.org/10.5281/zenodo.20639800, or rebuild it
# from sources; see docs/dataset_sources.md), then verify checksums:
#   (cd data/local && sha256sum -c ../manifests/checksums.sha256)

set -euo pipefail

BUCKET="${1:?usage: stage_s3_inputs.sh <bucket> [aws-profile]}"
PROFILE_ARGS=()
if [[ $# -ge 2 ]]; then
  PROFILE_ARGS=(--profile "$2")
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/data/local/s3"

if [[ ! -d "$SRC" ]]; then
  echo "error: $SRC not found. Download or rebuild the data package first." >&2
  exit 1
fi

aws s3 sync "$SRC/" "s3://$BUCKET/" "${PROFILE_ARGS[@]}"
echo "staged $(find "$SRC" -type f | wc -l) files to s3://$BUCKET/"
