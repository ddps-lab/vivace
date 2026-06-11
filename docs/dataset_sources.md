# Dataset sources and preparation

The evaluation uses four datasets. SpotLake and Wikipedia ship in the **data
package** (https://doi.org/10.5281/zenodo.20639800; per-dataset archives —
extract into `data/local/` and verify with `data/manifests/checksums.sha256`)
— these are the exact input layouts the paper measured. CAISO and MobilityDB-TPCDS are staged from their public
sources by the bundled scripts instead of being redistributed. How the
ten-query suite instantiates on each dataset — including why these are the
analyses one would run over each history — is described in
`docs/query_suite.md`.

## SpotLake AWS (primary corpus)

- **Source**: SpotLake public spot-market dataset (price, savings ratio,
  interruption frequency, Spot Placement Score per region × AZ × instance
  type). https://github.com/ddps-lab/spotlake
- **Window**: 2025-03-01 .. 2026-03-01 (12 monthly chunks, 41,356 composite
  keys, 113.75M interval rows).
- **Packaged forms**: `spotlake_aws/scd2` (valid-from/to source relation,
  hive-partitioned by source month) and `spotlake_aws/icp` (monthly
  interval-clipped layout), both physically sorted by
  (InstanceType, Region, AZ, From, To).
- **Rebuild**: the SCD2 relation derives from the SpotLake change stream with
  a per-key `LEAD(Time)` window; the ICP layout derives from SCD2 by monthly
  clipping (`tools/make_icp_from_scd2.py`). Equivalence of the clip path to
  the measured layout is checked by `tools/verify_icp_equivalence.py`
  (11/12 months row-identical; the live final month is canonically identical
  after adjacent same-payload coalescing).

## CAISO DAM LMP

- **Source**: California ISO OASIS API (`PRC_LMP`, day-ahead market),
  http://oasis.caiso.com/ — hourly locational marginal prices per pricing
  node, downloaded day by day through the public SingleZip endpoint.
- **Window**: 2025-04-01 .. 2026-04-01 (12 atoms), 67,892 keys.
- **Staging**: not redistributed — the CAISO website terms of use reserve
  republication rights, so `scripts/rebuild_caiso_inputs.sh` reproduces the
  inputs from the API: download (~370 daily reports), materialize the
  `scd2` (wide pivot of the native interval rows) and `icp` (atom-clipped)
  forms with the campaign parameters, and stage them into the package layout.
- **Verification**: compare row counts against the shipped storage manifests
  (`datasets/benchmark/final_sorted_20260607/manifests/caiso_dam_lmp/`); the
  SCD2→ICP clip equivalence check passes row-identically for all 12 atoms.

## Wikipedia revision history

- **Source**: Wikimedia Analytics MediaWiki History dumps,
  https://dumps.wikimedia.org/other/mediawiki_history/ (enwiki). Revision
  size per page; each revision is a change point and `LEAD(timestamp)` builds
  the validity interval.
- **Window**: 2026-03-01 .. 2026-06-01 (3 months), 41.5M page keys.
- **Packaged forms**: `wiki_enwiki_revision_size/icp` (single window chunk
  with a pk-bucket column for query-time logical sharding) and the plain SCD2
  source used by the Athena baseline
  (`final_sorted_20260608/wiki_enwiki_revision_size/scd2_plain`).
- The window chunk is ~1 GiB; mappers read bucket ranges (query-time logical
  sharding), so no physical re-chunking is required.

## MobilityDB-TPCDS (operator generality, RQ5)

- **Source**: official MobilityDB-TPCDS release,
  https://github.com/MobilityDB/MobilityDB-TPCDS — pre-built SCD Type 2
  `scd_item` tables (SF100 used in the paper). Distributed by the benchmark
  authors, so no TPC dsdgen step is required for SF ≤ 100.
- **Staging**: not re-bundled — the tables are TPC-DS-derived and stay with
  the benchmark authors' distribution. `scripts/fetch_mobilitydb_tpcds.sh`
  downloads the SF100 archive (~13.5 GB), extracts `scd_item.csv` (~57 MB)
  into `data/local/datasets/mobilitydb_tpcds/sf100/`, and derives the
  single-atom interval form under
  `data/local/datasets/mobilitydb_tpcds/vivace_forms/sf100/`
  (`experiments/external_temporal_datasets/mobilitydb_tpcds/materialize_vivace_forms.py`).

## Licensing notes

- SpotLake is published by the authors' group; the packaged 12-month slice is
  redistributed with the dataset owners' consent.
- The Wikimedia MediaWiki History analytics dataset is released under the
  Creative Commons CC0 public domain dedication
  (https://dumps.wikimedia.org/other/mediawiki_history/readme.html).
- CAISO OASIS data is publicly accessible market data; the CAISO website
  terms of use condition reuse on attribution and reserve republication
  rights, so this artifact rebuilds the inputs from the API rather than
  redistributing them.
- MobilityDB-TPCDS data derives from the TPC-DS generator and is distributed
  by the benchmark authors; this artifact fetches it from their release
  rather than re-bundling it.
