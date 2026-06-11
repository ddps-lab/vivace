# Query suite

The evaluation runs ten queries, one per core operator. This document gives
the identifier mapping, the analysis question each query answers, and how the
suite instantiates on each dataset.

## Identifier mapping

The paper labels the suite Q1–Q10 and the operators SO1–SO4 / AO1–AO3. The
code and the recorded measurement tables use the internal query ids:

| Paper | Operator | Code / artifact id | Operator semantics |
| --- | --- | --- | --- |
| Q1 | SO1 | `q1` | Predicate window |
| Q2 | SO2 | `q2` | Duration-weighted aggregate |
| Q3 | SO3-I | `q3_i` | Boolean intersection |
| Q4 | SO3-U | `q3_u` | Boolean union |
| Q5 | SO3-D | `q3_d` | Boolean difference |
| Q6 | SO4 | `q4` | Count timeline with threshold |
| Q7 | AO1 | `aq_compare` | Aligned pair comparison |
| Q8 | AO2 | `aq_count` | Aligned count |
| Q9 | AO3 (k=1) | `aq_winner` | Aligned winner timeline |
| Q10 | AO3 (k=3) | `aq_topk` | Aligned top-k timeline |

## Why these queries

On SpotLake, the suite consists of the analyses practitioners and published
studies actually run over spot-market history: finding cheap-capacity
windows, combining price with placement-score stability, sizing regional
market depth, computing duration-weighted price exposure, and comparing or
ranking availability zones over time. Because every SpotLake row carries the
full market state for one (instance type, region, AZ) key, each operator
result is itself the answer an analyst wants; no dimension joins follow.
Such histories are read sporadically — during incident investigations or
research experiments rather than continuously — which is the access pattern
the serverless execution model targets.

The same ten operators re-instantiate on the other corpora with
domain-appropriate predicates and group keys (tables below), which is what
the layout-portability and generality questions in the paper exercise.

## SpotLake AWS instantiation

| Id | Analysis question | Predicate / composition | Result semantics |
| --- | --- | --- | --- |
| `q1` | When is spot capacity cheap? | `SpotPrice < 0.05` | Cheap-capacity intervals per entity |
| `q2` | What is each region's price exposure over the window? | duration-weighted `SpotPrice` by `Region` | Region-level time-weighted average price |
| `q3_i` | When is capacity both cheap and stable? | `SpotPrice < 0.05` ∧ `SPS ≥ 3` | Cheap-and-stable intervals |
| `q3_u` | When is capacity cheap or stable? | `SpotPrice < 0.05` ∨ `SPS ≥ 3` | Intervals satisfying at least one condition |
| `q3_d` | When is capacity cheap but below the stability threshold? | `SpotPrice < 0.05` ∖ `SPS ≥ 3` | Cheap intervals that still carry stability risk |
| `q4` | When does a region have enough cheap capacity? | count of `SpotPrice < 0.05` keys by `Region` > 100 | Regional market-depth intervals |
| `aq_compare` | When is one AZ cheaper than another? | `a1.2xlarge`: `aps1-az3` vs `aps1-az2`, lower `SpotPrice` | Intervals where the left AZ is cheaper |
| `aq_count` | How many candidates beat a reference AZ? | `a1.2xlarge` candidates vs `apne1-az2` | Time-varying cheaper-candidate count |
| `aq_winner` | Which candidate is cheapest at each time? | `a1.2xlarge` cohort, min `SpotPrice`, k=1 | Cheapest-candidate timeline |
| `aq_topk` | Which candidates are the top-3 cheapest over time? | same cohort, k=3 | Ranked cheapest-candidate timeline |

The same-base predicates (`q1`–`q4`) are the dataset defaults in
`src/vivace_olap/core/config.py`; the aligned-cohort parameters live in
`experiments/eval_figures/02_athena_vivace_async_window_average/config/query_options_aws_10query_eval.json`.

## CAISO LMP instantiation

Predicates move to locational marginal prices: high-price stress windows,
congestion-coincident pricing (the `MCC` congestion component), market-wide
stress breadth, per-node price exposure, and hub-versus-node price
comparison — the standard questions asked of day-ahead market history.
Parameters: `experiments/external_temporal_datasets/power_markets/caiso_oasis/caiso_lmp_query_options_10q_panel256.json`.

| Id | Analysis question | Predicate / composition |
| --- | --- | --- |
| `q1` | When is a node's price high? | `LMP ≥ 57.21` |
| `q2` | What is each node's price exposure? | duration-weighted `LMP` by `NODE` |
| `q3_i` / `q3_u` / `q3_d` | How do high prices relate to congestion? | `LMP ≥ 57.21` ∧/∨/∖ `MCC ≥ 3.23` |
| `q4` | When is price stress market-wide? | count of `LMP ≥ 57.21` nodes by `MARKET` > 2000 |
| `aq_compare` | When is one node cheaper than a reference hub? | `ARVIN_6_N001` vs `NP15SLAK_5_N001`, lower `LMP` |
| `aq_count` / `aq_winner` / `aq_topk` | Which nodes undercut the hub, and which is cheapest? | node cohort vs `NP15SLAK_5_N001`, min `LMP`, k=1/3 |

## Wikipedia revision history instantiation

Predicates move to article size dynamics: when articles are large, how
anonymous versus registered authorship relates to article size, how many
large articles exist over time, and how specific articles' sizes compare —
typical questions over revision histories. Parameters:
`experiments/external_temporal_datasets/mediawiki_history/revision_size_full/wiki_query_options_10query_eval.json`.

| Id | Analysis question | Predicate / composition |
| --- | --- | --- |
| `q1` | When is a page large? | `size ≥ 50,000` |
| `q2` | How does article size split by authorship? | duration-weighted `size` by `is_anon` |
| `q3_i` | When is a page large while anonymously edited? | `size ≥ 80,000` ∧ `is_anon` |
| `q3_u` / `q3_d` | Large-page band composition | `size ≥ 50,000` ∨/∖ `size ≥ 100,000` |
| `q4` | How many large pages exist over time? | count of `size ≥ 50,000` pages > 3 |
| `aq_compare` … `aq_topk` | Which of these articles is largest over time? | page cohort, max `size`, k=1/3 |

## MobilityDB-TPCDS (paper MQ1–MQ6)

The operator-generality study runs the six official temporal-algebra queries
of MobilityDB-TPCDS over the SCD Type 2 `scd_item` table (brand membership
windows, price-band windows, their compositions, and category count
timelines). The `MQ` prefix in the paper only avoids clashing with the
paper's own suite; the runner
`experiments/external_temporal_datasets/mobilitydb_tpcds/run_talgebra.py`
names them `q1`–`q6` after the official benchmark.

## System name note

Vivace is the paper name for the system. The implementation package is
`vivace_olap`; recorded measurement tables label the serverless runtime
`VIVACE ICP async`, `VIVACE SCD2 async`, and `VIVACE ICP cold` (rendered in
figures as Vivace ICP / Vivace SCD2 / Vivace ICP cold).
