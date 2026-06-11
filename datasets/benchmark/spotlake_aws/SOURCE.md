# SpotLake AWS Source

Dataset id: `spotlake_aws`

Source: SpotLake public AWS spot market history collected from AWS spot price,
on-demand price, savings, interruption-frequency, and availability-score
snapshots.

Public inputs:

- S3 cold root used by the existing VIVACE registry:
  `s3://vivace-spotlake-data/aws`
- Local registry source in this repo:
  `src/vivace_olap/core/config.py`, dataset id `aws`
- Evaluation reference config:
  `experiments/eval_figures/02_athena_vivace_async_window_average/`

License and redistribution:

- Public research dataset used by SpotLake/VIVACE.
- Raw and derived Parquet files are large regenerable artifacts and are kept out
  of git. This bundle tracks source, build entrypoint, query options, and
  manifest metadata only.

Target campaign window:

- `2025-03-01T00:00:00Z` to `2026-03-01T00:00:00Z`

Build notes:

- The existing SpotLake registry already exposes the ICP cold root used by
  VIVACE remote runs.
- The SCD2 source used by Athena and SCD2-form VIVACE measurements is generated
  by the eval-figure preparation scripts under
  `experiments/eval_figures/02_athena_vivace_async_window_average/`.
