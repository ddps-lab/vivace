#!/usr/bin/env bash
# Create the ClickHouse MergeTree tables and load the staged parquet.
#
# Reads parquet via the file() table function relative to user_files_path, which
# both the local Docker validation (config.d/sim.xml) and the EC2 install set to
# /staging. Expects the canonical layout produced by stage_data.sh:
#   /staging/icp/<YYYY-MM>.parquet
#   /staging/scd2/<YYYY-MM>.parquet
#
# Each month is loaded into its own source_month partition, mirroring the
# month-keyed partition pruning the Athena/BigQuery baselines use.
#
# Run inside the sim container:   docker exec -i vivace-ch-sim bash -s < load_clickhouse.sh
# Run on EC2:                     bash load_clickhouse.sh
set -euo pipefail

CLIENT="${CLICKHOUSE_CLIENT:-clickhouse-client}"
DB="${CH_DB:-spotlake}"
MONTHS=(2025-03 2025-04 2025-05 2025-06 2025-07 2025-08 2025-09 2025-10 2025-11 2025-12 2026-01 2026-02)

ch() { $CLIENT --multiquery --query "$1"; }

# Same column schema for both forms; ICP and the natural SCD2 source share the
# SpotLake payload columns. From/To/IF are ClickHouse-quoted reserved words.
#
# Payload columns are Nullable: the SpotLake corpus stores sentinel/no-data as
# NULL, and the query contract excludes them via "col IS NOT NULL AND col <> -1".
# Non-nullable columns would coerce parquet NULLs to 0, defeating the sentinel
# filter (e.g. a NULL-SPS row with SpotPrice 0.04 would wrongly pass Q1). Ceased
# is Nullable so COALESCE(Ceased, FALSE) matches the reference and Athena.
read -r -d '' SCHEMA <<'SQL' || true
  InstanceType  LowCardinality(String),
  Region        LowCardinality(String),
  AZ            LowCardinality(String),
  `From`        DateTime64(6, 'UTC'),
  SPS           Nullable(Int64),
  T3            Nullable(Int64),
  T2            Nullable(Int64),
  `IF`          Nullable(Float64),
  OndemandPrice Nullable(Float64),
  SpotPrice     Nullable(Float64),
  Savings       Nullable(Int64),
  Ceased        Nullable(Bool),
  `To`          DateTime64(6, 'UTC'),
  source_month  String
SQL

# Explicit column list so loads are order-independent (the ICP and SCD2 parquet
# files list the payload columns in a different order).
COLS='InstanceType, Region, AZ, `From`, SPS, T3, T2, `IF`, OndemandPrice, SpotPrice, Savings, Ceased, `To`'

echo "[load] database $DB"
ch "CREATE DATABASE IF NOT EXISTS $DB"

for tbl in aws_icp aws_scd2; do
  echo "[load] (re)create table $DB.$tbl"
  ch "DROP TABLE IF EXISTS $DB.$tbl"
  ch "CREATE TABLE $DB.$tbl ($SCHEMA)
      ENGINE = MergeTree
      ORDER BY (InstanceType, Region, AZ, \`From\`)
      PARTITION BY source_month"
done

for m in "${MONTHS[@]}"; do
  ch "INSERT INTO $DB.aws_icp ($COLS, source_month)
      SELECT $COLS, '$m' FROM file('icp/$m.parquet', 'Parquet')"
  ch "INSERT INTO $DB.aws_scd2 ($COLS, source_month)
      SELECT $COLS, '$m' FROM file('scd2/$m.parquet', 'Parquet')"
  echo "[load] loaded $m"
done

ch "OPTIMIZE TABLE $DB.aws_icp FINAL"
ch "OPTIMIZE TABLE $DB.aws_scd2 FINAL"

echo "[load] row counts:"
ch "SELECT 'aws_icp' AS t, formatReadableQuantity(count()) FROM $DB.aws_icp
    UNION ALL
    SELECT 'aws_scd2', formatReadableQuantity(count()) FROM $DB.aws_scd2
    FORMAT TSV"
echo "[load] on-disk size:"
ch "SELECT table, formatReadableSize(sum(bytes_on_disk)) FROM system.parts
    WHERE database='$DB' AND active GROUP BY table FORMAT TSV"
