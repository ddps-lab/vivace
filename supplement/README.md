# Technical supplement

[**Vivace: Operator Semantics, State Laws, and Plan Selection**](vivace.pdf)

The supplement gives the operator definitions, proves Theorem 4.1 and derives the row bounds used by the planner. Equations (1) and (2) use the numbering in the paper.

| Paper | Supplement | Implementation |
|---|---|---|
| §3.2, Table 2 | §1. Interval histories, snapshot equivalence and completion requirements | [Operator definitions](../system/src/vivace/observation_exec/algebra.py) |
| §4.1, Equations (1)–(2) | §2. Aggregation states and time exchange | [State laws](../system/checks/laws.py) |
| §4.1, Table 2 | §3. Changes, ranking and temporal joins | [Operator kernels](../system/src/vivace/observation_exec/kernels.py) |
| §§4.2–4.3, Algorithm 1 | §4. Proof of Theorem 4.1 | [Plan generation](../system/src/vivace/observation_exec/planner.py) |
| §§5.1–5.2 | §5. Memory admission and plan selection | [Metadata-Based Selector](../system/src/vivace/planner_fast/entry.py) |
| §6.4.2, Table 5 | §6. Candidate sampling and oracle comparison | [Selection and comparison](../evaluation/selection.py) |
| §4.1 | Appendix A. Conditions for smaller partial states | [Expression analysis](../system/src/vivace/observation_exec/symbolic.py) |

## From the proof to Query Q

In the running example, two leaves process four orders and send partial sums to the workers responsible for February and March. These workers return a maximum for each month. The root takes the larger value, USD 40. Run `./run.sh engine` from the repository root to follow this example.

The proof uses one result from each child. The [executor](../system/src/vivace/observation_exec/async_backend.py) commits at most one result per task through conditional writes. A [time exchange test](../system/tests/exchange_fixture.py) delivers every task twice and compares the answer with the reference evaluation.

## Memory admission

For each worker, the planner adds the working memory for reading, receiving, building and sending rows to the worker's base memory footprint. The [memory profile](../system/src/vivace/planner_fast/profiles/default/memory_constants.json) gives this footprint in bytes for each worker size in MiB. The planner admits a candidate when each estimate fits within 90% of the corresponding allocation.

To see the effect of interval distribution histograms, run `./run.sh memory Azure/S6`. This fixes the Vivace L allocation, compares the two estimates and counts the candidates admitted using only Parquet footers.

## Experimental controls

Figure 10 compares the selected plan with plans that omit time exchange, partial state transfer or early reduction. The [replanning experiment](../system/checks/removal_check.py) allows worker counts and memory allocations to change. The [fixed-memory experiment](../system/checks/controlled_plans.py) assigns 10 GiB to every worker for h16/R3b.

Table 6 compares two physical layouts. The [period implementation](../system/variants/period/build_exchange.py) binds the input files for each time period. The [query guide](../queries/README.md#other-engines-and-file-layouts) shows how to generate the yearly copies and compare answers.

## Build the PDF

The repository includes the PDF. To typeset it locally, install pdfLaTeX and the packages in [vivace.tex](vivace.tex), then run `./supplement/build.sh` from the repository root.
