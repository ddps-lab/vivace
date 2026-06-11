# MobilityDB temporal-native engine baseline (RQ5)

Reproducible experiment that runs the official MobilityDB-TPCDS `_MobDB`
temporal-algebra queries (Q1–Q6) on a real **MobilityDB** engine and (a) verifies
**canonical equivalence** with the VIVACE operator reference and (b) measures the
warm `MobDB` latency cell of `tab:eval-mobilitydb` (RQ5: generality).

MobilityDB is an always-on temporal-native DB. It is NOT on the cost-latency
plane (that is RQ3, Athena/BigQuery/VIVACE/ClickHouse); its role is to show
VIVACE' operator family reproduces a public temporal-warehouse benchmark's
results on a different schema.

Two parts, each on its proper substrate:

- **Correctness** is instance-independent and the temporal-algebra input is tiny
  (`scd_item`, a few MB), so the local resource-capped Docker validation run is the
  core correctness experiment.
- **Latency** must be measured on a natively-installed engine, comparable to the
  other RQ3 engines, so it comes from the native r7i.xlarge run
  (`iac/ec2_mobilitydb/`): PostgreSQL 16 + PostGIS + MobilityDB 1.3 from source,
  no container layer.

## Latency metric

`run_mobdb_queries.py` reports, per query, warm over `1 + 5` runs (median):

- `wall_ms` — client wall of running the **full canonical-result query** (the
  `unnest(spans())` + projection + sort that yields `[key, From, To]`)
  co-located over localhost, with the result sunk server-side via
  `COPY (...) TO '/dev/null' (FORMAT binary)` so the engine produces the complete
  result but no rows cross to the client. This is the PostgreSQL analog of the
  ClickHouse runner's `FORMAT Null` localhost wall and is the number used in the
  cross-engine table.
- `engine_ms` — server-internal `Execution Time` from `EXPLAIN (ANALYZE)` of the
  same query, **diagnostic only** (it excludes planning, serialization and the
  round-trip, and `EXPLAIN` instrumentation inflates it on wide results).

A persistent psycopg2 connection is used so per-call process spawn does not enter
the wall, mirroring ClickHouse's cheap localhost HTTP.

## What it does

1. (Native) installs PostgreSQL 16 + PostGIS + MobilityDB 1.3 from source via
   `remote/install_mobilitydb_native.sh`. (Local correctness rehearsal: the same
   stack via the pinned `mobilitydb/mobilitydb:16-3.5-1.3` image.)
2. Loads `scd_item.csv` and builds the official `mobdb_item_brand/price/category`
   tables (`spanUnion(span(...))` datespanset columns) — scoped to the
   temporal-algebra item tables, skipping `date_dim` and the 249M-row
   `store_sales` fact table that the out-of-scope TOLAP layer needs.
3. Creates the official `talgebra_views.sql` Q1_MobDB…Q6_MobDB views.
4. Times each query warm (wall + engine_ms as above) and exports each result as
   canonical `[key, From, To]` (`unnest(spans(vt))`).
5. Checks row-level canonical equivalence vs the VIVACE reference computed from
   the same `scd_item.csv` with VIVACE interval primitives.

## Result

Canonical equivalence (instance-independent):

| SF | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 |
|----|----|----|----|----|----|----|
| sf1 result rows   | 225  | 8995   | 10 | 639  | 13 | 10 — **all exact** |
| sf100 result rows | 2152 | 101997 | 88 | 6512 | 99 | 10 — **Q1–Q4,Q6 exact** |

**Q1, Q2, Q3, Q4, Q6: exact canonical equivalence at both SF1 and SF100** — the
MobilityDB temporal-native engine and the VIVACE operator chain produce the same
canonical `[key, From, To]` result, row for row (Q5: see below).

Warm latency on **native r7i.xlarge** (PG16 + PostGIS 3.6.3 + MobilityDB 1.3,
SF100, n=5 median; `out/sf100_ec2/mdb_timings_sf100.csv`):

| metric | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 |
|--------|----|----|----|----|----|----|
| `wall_ms` (cross-engine) | 8.5 | 225.5 | 18.2 | 36.1 | 17.5 | 220.2 |
| `engine_ms` (diagnostic) | 8.7 | 260.5 | 17.6 | 39.2 | 18.0 | 227.4 |

The pinned image is `16-3.5-1.3`; PGDG noble ships PostGIS 3.6.3 for the native
build (a minor-version drift that does not change the datespanset query semantics
or the result rows, which match the rehearsal exactly).

### Q5 finding (manuscript-relevant) — verified 2026-06-01, reproduced native 2026-06-02

The official benchmark ships **three** Q5 formulations and they disagree with each
other on the real MobilityDB engine: `Q5_MobDB` (datespanset/spanUnion), `Q5_TDW`
(SQL temporal difference, Ahmed et al.), and `Q5_SCD` (Kimball SCD). Q5 means
"brand B and **not** price>80" = `coalesce(brandB) − ⋃ᵢ Pᵢ` (gated to items that
have a price>80 record, matching the official inner join).

Judged by an **independent** interval-difference oracle built directly from
`scd_item.csv` (`audit_q5_variants.py`, no VIVACE primitives — non-circular),
at SF100 across the 94 qualifying items:

| Implementation | Correct | Divergence |
|---|---|---|
| **VIVACE** | **94/94** | — |
| `Q5_MobDB` | 93/94 | 1 item with ≥2 *consecutive distinct* prices>80: per-price `spanUnion(brand − Pᵢ)` = `brand − ⋂ᵢ Pᵢ` instead of `brand − ⋃ᵢ Pᵢ`, so one high-price sub-window is not subtracted |
| `Q5_TDW` | 75/94 | case-split difference is not clipped to the brand-B boundaries in *either* direction: 9 lower/left leaks (Case 2: price window ends before brand-B starts) + 10 upper/right leaks (Case 1: price window starts after brand-B ends) = 19 items |
| `Q5_SCD` | 75/94 | identical to `Q5_TDW` |

Among the four audited implementations under the benchmark's gated Q5 semantics,
VIVACE is the only one correct on every item. This verdict reproduces identically
on the native r7i.xlarge run (`out/sf100_ec2/`), confirming it is a property of
the SQL/formulations, independent of engine setup. `check_equivalence.py`
compares VIVACE vs `Q5_MobDB` (the run harness's view) and flags the single
divergence; `audit_q5_variants.py` is the reproducible four-way verdict.

- SF1: no qualifying item has ≥2 consecutive distinct high prices, so VIVACE and
  `Q5_MobDB` agree (13/13); `Q5_TDW`/`Q5_SCD` were not re-audited at SF1.
- Manuscript stance (chosen): conservative. Q1–Q4,Q6 headline as exact two-engine
  agreement; Q5 in a footnote — the official formulations are internally
  inconsistent, and VIVACE is validated against the independent oracle.

The gating that the official Q5 inner-join implies (restrict the difference to
items that have a price>80 record) is encoded in both the oracle and the checker;
without it the pure difference is a broader query (221 vs 13 rows at SF1).

## Files

| File | Role |
|---|---|
| `remote/install_mobilitydb_native.sh` | Native PG16 + PostGIS + MobilityDB 1.3 (from source) install, driven over SSH (mirrors `iac/ec2_clickhouse`) |
| `docker/docker-compose.yml`, `docker/initdb/10_mobilitydb.sh` | PG16+MobilityDB capped at 4 vCPU/32 GiB for the **local correctness rehearsal**; the init override fixes the stock image's double-postgis boot crash |
| `gen_load_items_sql.py` → `sql/mobdb_load_items.sql` | Scoped item-only loader generated from the official `tdw_load.sql` (no date_dim/store_sales) |
| `run_mobdb_queries.py` | Run Q1–Q6 `_MobDB` warm, measure end-to-end `wall_ms` (+ diagnostic `engine_ms`) over a persistent localhost psycopg2 connection, export canonical `[key,From,To]` |
| `check_equivalence.py` | Row-level canonical equivalence (Q1–Q6) vs the VIVACE interval-primitive reference; flags the single Q5_MobDB divergence |
| `audit_q5_variants.py` | Independent interval-difference oracle (from `scd_item.csv`) judging VIVACE + all three official Q5 views (MobDB/TDW/SCD); writes `q5_variant_audit_<sf>.csv` |
| `out/sf1/`, `out/sf100/`, `out/sf100_ec2/` | Per-query result CSVs + `mdb_timings_<sf>.csv`; `sf100_ec2/` holds the native-engine latency + the Q5 four-way audit inputs |

## Local correctness rehearsal (no AWS spend)

Verifies equivalence only — latency from this capped container is not used (the
cross-engine latency comes from the native EC2 run). Needs `psycopg2`.

```bash
EXP=experiments/external_temporal_datasets/mobilitydb_tpcds/mobilitydb_engine

uv run python $EXP/gen_load_items_sql.py
docker compose -f $EXP/docker/docker-compose.yml up -d
# load + views (sf1; use 10/50/100 for other scale factors)
docker exec -u postgres vivace-mdb-sim psql -v ON_ERROR_STOP=1 -f /sql/mobdb_load_items.sql
docker exec -u postgres vivace-mdb-sim psql -v ON_ERROR_STOP=1 -tA -c "SELECT tdw_load_items(1);"
docker exec -u postgres vivace-mdb-sim psql -q -f /repo/talgebra_views.sql

# compose maps 127.0.0.1:55432 -> container 5432; POSTGRES_PASSWORD=postgres
PGPASSWORD=postgres uv run python $EXP/run_mobdb_queries.py --out $EXP/out/sf1 --sf sf1 --port 55432
uv run python $EXP/check_equivalence.py --mobdb-dir $EXP/out/sf1 --sf sf1

docker compose -f $EXP/docker/docker-compose.yml down -v
```

## Cloud run (native EC2 r7i.xlarge) — latency source

See `iac/ec2_mobilitydb/` for the full SSH-driven flow (install native →
load SF100 → measure wall → pull back → verify). This is where the
`tab:eval-mobilitydb` MobDB latency cell comes from.
