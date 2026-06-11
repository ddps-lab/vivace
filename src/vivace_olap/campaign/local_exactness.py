"""Local SCD2-vs-ICP exactness verifier for benchmark campaign bundles."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vivace_olap.lambda_exec.engine import compute_query_results
from vivace_olap.lambda_exec.protocol import ExecutionRequest
from vivace_olap.paths import REPO_ROOT
from vivace_olap.serverless_lab.contracts import compare_result_sets


DEFAULT_QUERIES = (
    "q1",
    "q2",
    "q3_i",
    "q3_u",
    "q3_d",
    "q4",
    "aq_compare",
    "aq_count",
    "aq_winner",
    "aq_topk",
)


def _resolve_path(path: str | Path) -> Path:
    raw = Path(path)
    return raw if raw.is_absolute() else REPO_ROOT / raw


def _load_query_options(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    loaded = json.loads(_resolve_path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("query options file must contain a JSON object")
    return loaded


def _run_reference(
    *,
    dataset: str,
    start: str,
    end: str,
    queries: tuple[str, ...],
    query_options: dict[str, Any],
    form: str,
    root: Path,
) -> dict[str, Any]:
    request = ExecutionRequest(
        query_id=f"{dataset}-{form}-local-exactness",
        dataset=dataset,
        start=start,
        end=end,
        mode="single",
        return_mode="handle",
        queries=queries,
        query_options=query_options,
        cold_root_override=str(root),
        cold_tier_form=form,  # type: ignore[arg-type]
    )
    t0 = time.perf_counter()
    dataset_spec, query_spec, intervals, build_stats, results, query_metrics = compute_query_results(
        request,
        partial_mode=False,
    )
    return {
        "dataset_spec": dataset_spec,
        "query_spec": query_spec,
        "interval_rows": intervals.height,
        "elapsed_s": time.perf_counter() - t0,
        "build_stats": build_stats,
        "query_metrics": query_metrics,
        "results": results,
    }


def verify_scd2_vs_icp(
    *,
    dataset: str,
    start: str,
    end: str,
    queries: tuple[str, ...],
    query_options: dict[str, Any],
    scd2_root: Path,
    interval_root: Path,
) -> dict[str, Any]:
    scd2 = _run_reference(
        dataset=dataset,
        start=start,
        end=end,
        queries=queries,
        query_options=query_options,
        form="scd2",
        root=scd2_root,
    )
    icp = _run_reference(
        dataset=dataset,
        start=start,
        end=end,
        queries=queries,
        query_options=query_options,
        form="interval",
        root=interval_root,
    )
    base_query_spec = scd2["query_spec"]
    comparison: dict[str, Any] = {}
    for query in queries:
        query_spec = base_query_spec
        if query == "q2":
            q2_options = query_options.get("q2") if isinstance(query_options.get("q2"), dict) else {}
            q2_groups = q2_options.get("group_columns") if isinstance(q2_options.get("group_columns"), list) else []
            q2_value = q2_options.get("value_column")
            if q2_groups or q2_value:
                query_spec = replace(
                    query_spec,
                    group_column=str(q2_groups[0]) if q2_groups else query_spec.group_column,
                    aggregation_value_column=str(q2_value) if q2_value else query_spec.aggregation_value_column,
                )
        elif query == "q4":
            q4_options = query_options.get("q4") if isinstance(query_options.get("q4"), dict) else {}
            q4_group = q4_options.get("group_column")
            if q4_group:
                query_spec = replace(query_spec, group_column=str(q4_group))
        comparison.update(
            compare_result_sets(
                icp["results"],
                scd2["results"],
                dataset_spec=scd2["dataset_spec"],
                query_spec=query_spec,
                queries=(query,),
            )
        )
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "start": start,
        "end": end,
        "queries": list(queries),
        "scd2_root": str(scd2_root.relative_to(REPO_ROOT)) if scd2_root.is_relative_to(REPO_ROOT) else str(scd2_root),
        "interval_root": (
            str(interval_root.relative_to(REPO_ROOT))
            if interval_root.is_relative_to(REPO_ROOT)
            else str(interval_root)
        ),
        "all_equivalent": all(item.get("equivalent") for item in comparison.values()),
        "comparison": comparison,
        "scd2": {
            "interval_rows": scd2["interval_rows"],
            "elapsed_s": scd2["elapsed_s"],
            "build_stats": scd2["build_stats"],
            "query_metrics": scd2["query_metrics"],
        },
        "icp": {
            "interval_rows": icp["interval_rows"],
            "elapsed_s": icp["elapsed_s"],
            "build_stats": icp["build_stats"],
            "query_metrics": icp["query_metrics"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--scd2-root", required=True)
    parser.add_argument("--interval-root", required=True)
    parser.add_argument("--query-options-file")
    parser.add_argument("--queries", default=",".join(DEFAULT_QUERIES))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    queries = tuple(part.strip() for part in args.queries.split(",") if part.strip())
    payload = verify_scd2_vs_icp(
        dataset=args.dataset,
        start=args.start,
        end=args.end,
        queries=queries,
        query_options=_load_query_options(args.query_options_file),
        scd2_root=_resolve_path(args.scd2_root),
        interval_root=_resolve_path(args.interval_root),
    )
    output = _resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "all_equivalent": payload["all_equivalent"],
                "scd2_rows": payload["scd2"]["interval_rows"],
                "icp_rows": payload["icp"]["interval_rows"],
                "artifact": str(output),
            },
            indent=2,
        )
    )
    return 0 if payload["all_equivalent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
