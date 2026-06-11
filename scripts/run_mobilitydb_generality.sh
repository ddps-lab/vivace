#!/usr/bin/env bash
# RQ5 operator generality: MobilityDB-TPCDS MQ1-MQ6 with Vivace primitives.
#
# Runs the six official temporal-algebra queries over the SCD Type 2
# `scd_item` table (SF100) using Vivace operator compositions and validates
# each result against an independent oracle built without Vivace primitives.
# The MQ5 audit additionally compares the three official SQL variants against
# the same oracle (paper: Vivace 94/94 items exact, Q5_MobDB 93/94,
# Q5_TDW and Q5_SCD 75/94).
#
# Requires scd_item.csv (SF100) staged under data/local/ — fetch it from the
# benchmark authors' public release with scripts/fetch_mobilitydb_tpcds.sh.
# The native MobilityDB engine comparison (Docker/EC2) is optional; see
# experiments/external_temporal_datasets/mobilitydb_tpcds/mobilitydb_engine/.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DATA_ROOT="$ROOT/data/local/datasets/mobilitydb_tpcds"
if [[ ! -f "$DATA_ROOT/sf100/scd_item.csv" ]]; then
  echo "error: $DATA_ROOT/sf100/scd_item.csv not staged; run scripts/fetch_mobilitydb_tpcds.sh" >&2
  exit 1
fi

mkdir -p results/runs/mobilitydb

echo "== MQ1-MQ6 with Vivace primitives vs independent oracle (SF100) =="
PYTHONPATH=src uv run python \
  experiments/external_temporal_datasets/mobilitydb_tpcds/run_talgebra.py \
  --scale-factors sf100 \
  --data-root "$DATA_ROOT" \
  --results-root "$ROOT/results/runs/mobilitydb/talgebra"

echo
echo "== MQ5 official-SQL variant audit vs the same oracle (SF100) =="
PYTHONPATH=src uv run python \
  experiments/external_temporal_datasets/mobilitydb_tpcds/audit_q5_semantics.py \
  --scale-factors sf100 \
  --data-root "$DATA_ROOT" \
  --results-root "$ROOT/results/runs/mobilitydb/q5_audit"
