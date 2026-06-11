# MobilityDB-TPCDS operator generality (RQ5)

Cross-domain generalization workload: the six official MobilityDB-TPCDS
temporal-algebra queries (MQ1-MQ6) over the public SCD Type 2 `scd_item`
table, executed with Vivace operator compositions and validated against an
independent oracle built without Vivace primitives.

Official sources:

- Repository: https://github.com/MobilityDB/MobilityDB-TPCDS
- SF100 archive: https://docs.mobilitydb.com/pub/tpcds_sf100.zip (~13.5 GB)

`scripts/fetch_mobilitydb_tpcds.sh` downloads the SF100 archive, extracts
`scd_item.csv` into `data/local/datasets/mobilitydb_tpcds/`, and derives the
interval form; `scripts/run_mobilitydb_generality.sh` then runs the full RQ5
flow (see `docs/artifact_evaluation_guide.md`, Mode 2).

## Contents

- `run_talgebra.py` — MQ1-MQ6 with Vivace primitives, validated per item
  against the independent oracle.
- `audit_q5_semantics.py` — MQ5 official-SQL variant audit against the same
  oracle (paper: Vivace 94/94 items exact, Q5_MobDB 93/94, Q5_TDW and Q5_SCD
  75/94).
- `materialize_vivace_forms.py` — rebuilds the Vivace cold forms from
  `scd_item.csv` (see `docs/dataset_sources.md`).
- `mobilitydb_engine/` — optional native MobilityDB comparison (Docker init,
  load SQL, query runner); `iac/ec2_mobilitydb/` provisions the EC2 variant.
