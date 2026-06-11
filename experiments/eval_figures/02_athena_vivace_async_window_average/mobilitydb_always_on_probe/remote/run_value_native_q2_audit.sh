#!/usr/bin/env bash
# Run q2-only value-native MobilityDB audit on an already loaded/materialized EC2
# instance. This does not load raw data or rebuild aws_*_value_native tables.
set -euo pipefail

EXP="${EXP:-experiments/eval_figures/02_athena_vivace_async_window_average/mobilitydb_always_on_probe}"
PGHOST="${PGHOST:-127.0.0.1}"
PGPORT="${PGPORT:-5432}"
REPEATS="${REPEATS:-3}"
WARMUPS="${WARMUPS:-1}"

export PGPASSWORD="${PGPASSWORD:-postgres}"
export PATH="$HOME/.local/bin:$PATH"

WITH=(uv run --with psycopg2-binary python)

run_matrix() {
  local form="$1"
  local mode="$2"
  local out="mobdb_spotlake_matrix_value_native_${form}_q2_${mode}_ec2_1m3m6m12m.csv"
  echo "[q2-audit] form=${form} mode=${mode}"
  "${WITH[@]}" "$EXP/run_matrix.py" \
    --value-native --value-native-q2-mode "$mode" \
    --forms "$form" --windows 1m 3m 6m 12m --queries q2 \
    --repeats "$REPEATS" --warmups "$WARMUPS" \
    --no-correctness --host "$PGHOST" --port "$PGPORT" \
    --out-name "$out"
}

mkdir -p "$EXP/out"

for form in icp scd2; do
  run_matrix "$form" value_only
  run_matrix "$form" count_only
done

echo "[q2-audit] DONE"
