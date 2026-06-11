#!/usr/bin/env bash
# Package data/local/ into per-dataset archives for the Zenodo data release.
# Upload of the resulting archives is a manual step performed by the authors.
#
# Usage: scripts/package_data_release.sh [output-dir]

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/data/release}"
SRC="$ROOT/data/local"

mkdir -p "$OUT"

# CAISO and MobilityDB-TPCDS inputs are not redistributed; reviewers rebuild
# them from the public sources (scripts/rebuild_caiso_inputs.sh,
# scripts/fetch_mobilitydb_tpcds.sh).
declare -A ARCHIVES=(
  [vivace_data_spotlake_aws]="s3/experiments/benchmark_campaign/final_sorted_20260607/spotlake_aws"
  [vivace_data_wiki_icp]="s3/experiments/benchmark_campaign/final_sorted_20260607/wiki_enwiki_revision_size"
  [vivace_data_wiki_scd2]="s3/experiments/benchmark_campaign/final_sorted_20260608/wiki_enwiki_revision_size"
)

for name in "${!ARCHIVES[@]}"; do
  rel="${ARCHIVES[$name]}"
  if [[ ! -d "$SRC/$rel" ]]; then
    echo "skip $name: $rel not staged" >&2
    continue
  fi
  tar -C "$SRC" -czf "$OUT/$name.tar.gz" "$rel"
  echo "wrote $OUT/$name.tar.gz ($(du -h "$OUT/$name.tar.gz" | cut -f1))"
done

cp "$ROOT/data/manifests/checksums.sha256" "$OUT/"
echo "wrote $OUT/checksums.sha256"
echo "After download, reviewers extract all archives into data/local/ and run:"
echo "  (cd data/local && sha256sum -c ../manifests/checksums.sha256)"
