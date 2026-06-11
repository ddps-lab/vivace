# Figure reproduction verification

`scripts/reproduce_figures.sh` rebuilds every paper figure from the recorded
measurements under `results/recorded/` and verifies the evaluation numbers.
Verification status (2026-06-11, against the submitted manuscript figures):

| Paper figure | Reproduced file | Check |
| --- | --- | --- |
| Motivation: serverless break-even | `motivation_serverless.pdf` | identical render (byte size equal to manuscript PDF) |
| Motivation: aq_winner latency/exchange | `motivation_aq_winner_latency_exchange.pdf` | identical render |
| RQ2: SCD2 vs ICP input preparation | `eval_q1_input_form_latency.pdf` | identical render |
| RQ4: 3-dataset latency/cost bars + legend | `eval_final_v2_{latency,cost}_group.pdf`, `eval_final_legend.pdf` | identical render |
| RQ4: window scaling | `eval_athena_vivace_async_window_average.pdf` | identical render; per-query/summary aggregation matches the recorded reference exactly |

`figures/verify_figures.py` recomputes 55 inline evaluation numbers from the
recorded tables and the shipped storage manifests (motivation
coupled-vs-independent totals, RQ1 chunk-factor equivalence counts, RQ2
input-preparation ratio and storage sizes, RQ3 mapper-ceiling calibration and
the Wikipedia window chunk, 3-dataset aggregates and ratios, window-scaling
endpoints, forced-cold comparison, ClickHouse break-even rates, MobilityDB
ten-query average, BigQuery exclusion costs): 55/55 verified.

Two recorded tables back the non-figure claims:

- `results/recorded/rq1_granularity/semantic_equivalence_summary.json` —
  per-factor raw and canonical row counts for the ten queries over the five
  chunk-factor layouts (×1/4 .. ×4), all canonically equal to the monthly
  ×1 baseline.
- `results/recorded/rq3_bfit_calibration/bfit_5gb_summary.csv` — the
  SpotLake AWS byte-target sweep behind the 64 MiB mapper piece ceiling:
  32/48/64 MiB run shard-free, 96 MiB recovers via a two-way key shard, and
  no target produces an OOM rescue.
