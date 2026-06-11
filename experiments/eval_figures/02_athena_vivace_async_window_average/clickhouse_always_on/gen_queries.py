"""Render the full ClickHouse query matrix to a JSON file.

Runs on a local checkout (needs the repo) and emits one self-contained JSON of
rendered ClickHouse SQL for every (form, window, query) cell. The timing harness
(run_matrix_remote.py) is stdlib-only and just executes these strings, so the
EC2 instance never needs the repo or its Python dependencies.

  uv run python gen_queries.py --out staging_local/clickhouse_queries.json

Forms: interval (ICP, table aws_icp) and scd2_source (natural SCD2, table
aws_scd2), matching the always-on full-history baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from serverless_sql_baselines.common.sql import render_query_sql

FIG_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = FIG_DIR / "config" / "eval_contract_aws_202603.json"
DEFAULT_QUERY_OPTIONS = FIG_DIR / "config" / "query_options_aws_10query_eval.json"

# (form label used in artifacts, render cold_tier_form, render table kwarg).
# scd2_source = natural full-lifetime SCD2 (exactly equivalent to ICP). The
# rendered table name is overridden here to the loaded ClickHouse table aws_scd2.
FORMS = [
    ("interval", "interval", {"interval_table": "aws_icp"}),
    ("scd2_source", "scd2_source", {"scd2_table": "aws_scd2"}),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    ap.add_argument("--query-options-file", type=Path, default=DEFAULT_QUERY_OPTIONS)
    ap.add_argument("--database", default="spotlake")
    args = ap.parse_args()

    contract = json.loads(args.contract.read_text())
    qopts = json.loads(args.query_options_file.read_text())
    dataset = contract["dataset"]

    cells = []
    for form_label, cold_tier_form, table_kwargs in FORMS:
        for window in contract["windows"]:
            for query in contract["queries"]:
                sql = render_query_sql(
                    dialect="clickhouse",
                    query=query,
                    dataset=dataset,
                    start=window["start"],
                    end=window["end"],
                    cold_tier_form=cold_tier_form,
                    cohort_options=qopts.get(query),
                    clickhouse_database=args.database,
                    **table_kwargs,
                )
                cells.append(
                    {
                        "form": form_label,
                        "window": window["label"],
                        "start": window["start"],
                        "end": window["end"],
                        "query": query,
                        "sql": sql,
                    }
                )

    payload = {
        "dataset": dataset,
        "database": args.database,
        "repeats": int(contract["repeats"]),
        "queries": contract["queries"],
        "windows": [w["label"] for w in contract["windows"]],
        "forms": [f[0] for f in FORMS],
        "cells": cells,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"[gen_queries] wrote {len(cells)} cells to {args.out}")


if __name__ == "__main__":
    main()
