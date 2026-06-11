#!/usr/bin/env bash
# Run the SpotLake value-native MobilityDB load/materialize/matrix on a native
# EC2 install. Execute from the VIVACE repo root on the EC2 instance.
set -euo pipefail

EXP="${EXP:-experiments/eval_figures/02_athena_vivace_async_window_average/mobilitydb_always_on_probe}"
STAGING="${STAGING:-/staging/mobdb}"
PGHOST="${PGHOST:-127.0.0.1}"
PGPORT="${PGPORT:-5432}"
JOBS="${JOBS:-4}"
REPEATS="${REPEATS:-3}"
WARMUPS="${WARMUPS:-1}"
TOTAL_KEYS="${TOTAL_KEYS:-39355}"

export PGPASSWORD="${PGPASSWORD:-postgres}"
export PATH="$HOME/.local/bin:$PATH"

WITH=(uv run --with psycopg2-binary python)
PSQL=(psql -h "$PGHOST" -p "$PGPORT" -U postgres -d postgres -v ON_ERROR_STOP=1)

run_py() {
  "${WITH[@]}" "$@"
}

finalize_value_table() {
  local table="$1"
  "${PSQL[@]}" -c "CREATE INDEX IF NOT EXISTS ${table}_region ON ${table} (\"Region\");"
  "${PSQL[@]}" -c "ANALYZE ${table};"
  "${PSQL[@]}" -c "SELECT count(*) AS rows, sum(q2n) AS source_intervals, pg_size_pretty(pg_total_relation_size('${table}')) AS size FROM ${table};"
}

materialize_parallel() {
  local form="$1"
  local table="aws_${form}_value_native"
  local chunk=$(( (TOTAL_KEYS + JOBS - 1) / JOBS ))
  echo "[remote-run] init ${table}"
  run_py "$EXP/materialize_value_native.py" --form "$form" --host "$PGHOST" --port "$PGPORT" --replace --init-only
  echo "[remote-run] materialize ${form}: jobs=${JOBS} total_keys=${TOTAL_KEYS} chunk=${chunk}"
  for ((i=0; i<JOBS; i++)); do
    local start=$(( i * chunk ))
    local stop="$chunk"
    if (( start >= TOTAL_KEYS )); then
      continue
    fi
    if (( start + stop > TOTAL_KEYS )); then
      stop=$(( TOTAL_KEYS - start ))
    fi
    run_py "$EXP/materialize_value_native.py" \
      --form "$form" --host "$PGHOST" --port "$PGPORT" \
      --start-at "$start" --stop-after "$stop" --progress-every 1000 --no-finalize \
      >"$EXP/out/ec2_${form}_value_native_range_${i}.log" 2>&1 &
  done
  wait
  finalize_value_table "$table"
}

mkdir -p "$EXP/out"

echo "[remote-run] load raw ICP/SCD2"
run_py "$EXP/load_spotlake.py" --form icp --icp-dir "$STAGING/icp" --host "$PGHOST" --port "$PGPORT"
run_py "$EXP/load_spotlake.py" --form scd2 --scd2-dir "$STAGING/scd2" --host "$PGHOST" --port "$PGPORT"

materialize_parallel icp
materialize_parallel scd2

# Latency only on EC2: correctness is instance-independent and already verified
# locally (72/72). Computing the golden here would (a) hit the raw-S3-ICP schema
# drift in the reference reader and (b) OOM at the 12m window (~51 GiB > 32 GiB).
echo "[remote-run] matrix ICP (latency only)"
run_py "$EXP/run_matrix.py" \
  --value-native --forms icp --windows 1m 3m 6m 12m --repeats "$REPEATS" --warmups "$WARMUPS" \
  --no-correctness --host "$PGHOST" --port "$PGPORT" \
  --out-name mobdb_spotlake_matrix_value_native_icp_ec2_1m3m6m12m.csv

echo "[remote-run] matrix SCD2 (latency only)"
run_py "$EXP/run_matrix.py" \
  --value-native --forms scd2 --windows 1m 3m 6m 12m --repeats "$REPEATS" --warmups "$WARMUPS" \
  --no-correctness --host "$PGHOST" --port "$PGPORT" \
  --out-name mobdb_spotlake_matrix_value_native_scd2_ec2_1m3m6m12m.csv

echo "[remote-run] DONE"
