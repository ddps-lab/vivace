#!/usr/bin/env bash
# Rebuild the CAISO DAM LMP campaign inputs from the public OASIS API.
#
# CAISO market data is not redistributed in the data package (CAISO website
# terms of use); this script reproduces the measured input layouts from the
# source in three steps:
#   1. download the daily PRC_LMP DAM reports for the campaign window
#      (~370 SingleZip requests; a few hours at the default pacing)
#   2. materialize the SCD2 and ICP forms with the campaign parameters
#      (12 monthly atoms, LMP/MCC value columns)
#   3. stage the forms into the data/local/ package layout used by
#      run_local_correctness.sh and stage_s3_inputs.sh
#
# Compare the staged forms against the shipped storage manifests
# (datasets/benchmark/final_sorted_20260607/manifests/caiso_dam_lmp/) for
# row counts; tools/verify_icp_equivalence.py checks the SCD2->ICP clip.
#
# Usage: scripts/rebuild_caiso_inputs.sh [--concurrency N]

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONCURRENCY=2
if [[ "${1:-}" == "--concurrency" ]]; then
  CONCURRENCY="${2:?--concurrency needs a value}"
fi

CAISO_DIR="experiments/external_temporal_datasets/power_markets/caiso_oasis"
OUT_ROOT="datasets/EXTERNAL_TEMPORAL_DATASETS/POWER_MARKETS/caiso_oasis/derived/benchmark_campaign_202504_202604"
PKG="data/local/s3/experiments/benchmark_campaign/final_sorted_20260607/caiso_dam_lmp"

echo "== 1/3 download daily OASIS PRC_LMP DAM reports (campaign window + margin) =="
uv run python "$CAISO_DIR/prepare_caiso_prc_lmp_dam.py" \
  --end-query-date 2026-04-02 --days 370 --concurrency "$CONCURRENCY"

echo
echo "== 2/3 materialize the SCD2 + ICP campaign forms =="
uv run python datasets/benchmark/caiso/build.py --execute --overwrite

echo
echo "== 3/3 stage into the data package layout =="
rm -rf "$PKG"
mkdir -p "$PKG/icp"
cp -r "$OUT_ROOT/scd2" "$PKG/scd2"
cp "$OUT_ROOT"/interval/atom_*_INTERVAL.parquet "$PKG/icp/"
cp "$OUT_ROOT/interval/vivace_cold_layout.json" "$PKG/icp/"

echo "staged $(find "$PKG" -type f | wc -l) files under $PKG"
