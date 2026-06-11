#!/usr/bin/env bash
# Fetch the MobilityDB-TPCDS scd_item table (SF100) and stage it for RQ5.
#
# The TPC-DS-derived tables are distributed by the benchmark authors
# (https://github.com/MobilityDB/MobilityDB-TPCDS) and are not re-bundled in
# this artifact's data package. The SF100 archive is ~13.5 GB; only
# scd_item.csv (~57 MB) is extracted, and the single-atom interval form is
# derived from it locally.
#
# Usage: scripts/fetch_mobilitydb_tpcds.sh [download-dir]

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

URL="https://docs.mobilitydb.com/pub/tpcds_sf100.zip"
SHA256="8e6eae3980ccec275a951c6995680bd718ac02d2f969fa09f3bbd6d5a49a48de"
DL="${1:-data/local/downloads}"
DATA_ROOT="data/local/datasets/mobilitydb_tpcds"

mkdir -p "$DL" "$DATA_ROOT/sf100"
if [[ ! -f "$DL/tpcds_sf100.zip" ]]; then
  echo "downloading $URL (~13.5 GB)"
  curl -L --fail -o "$DL/tpcds_sf100.zip" "$URL"
fi

echo "verifying archive checksum"
echo "$SHA256  $DL/tpcds_sf100.zip" | sha256sum -c -

echo "extracting scd_item.csv"
unzip -p "$DL/tpcds_sf100.zip" scd_item.csv > "$DATA_ROOT/sf100/scd_item.csv"

echo "deriving the single-atom interval form"
uv run python experiments/external_temporal_datasets/mobilitydb_tpcds/materialize_vivace_forms.py \
  --data-root "$DATA_ROOT" \
  --out-root "$DATA_ROOT/vivace_forms" \
  --scale-factors sf100 \
  --overwrite

echo "staged $DATA_ROOT/sf100/scd_item.csv; next: scripts/run_mobilitydb_generality.sh"
