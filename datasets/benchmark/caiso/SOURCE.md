# CAISO DAM LMP Source

Dataset id: `caiso_dam_lmp`

Source: California ISO OASIS day-ahead market locational marginal price
(`PRC_LMP`, `MARKET_RUN_ID=DAM`, `grp_type=ALL`) by pricing node.

Public inputs:

- CAISO OASIS public API/download service.
- Local raw ZIP cache:
  `datasets/EXTERNAL_TEMPORAL_DATASETS/POWER_MARKETS/caiso_oasis/downloads/prc_lmp_dam_all/`
- Local prepared wide Parquet root expected by the current materializer:
  `datasets/EXTERNAL_TEMPORAL_DATASETS/POWER_MARKETS/caiso_oasis/derived/prc_lmp_dam_all/`

License and redistribution:

- CAISO OASIS data is public market data.
- Raw ZIPs and generated Parquet forms are large regenerable artifacts and are
  kept out of git.

Target campaign window:

- `2025-04-01T00:00:00Z` to `2026-04-01T00:00:00Z`

Build notes:

- `experiments/external_temporal_datasets/power_markets/caiso_oasis/prepare_caiso_prc_lmp_dam.py`
  prepares the raw daily OASIS downloads.
- `experiments/external_temporal_datasets/power_markets/caiso_oasis/materialize_caiso_lmp_forms.py`
  materializes SCD2 and ICP forms. CAISO data is not redistributed in the
  data package; `scripts/rebuild_caiso_inputs.sh` runs the download,
  materialize, and staging steps end to end.
