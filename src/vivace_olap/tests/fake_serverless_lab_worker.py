from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from vivace_olap.core.comparison import canonicalize_q4_threshold_intervals
from vivace_olap.core.q2_partials import finalize_interval_q2_partials, interval_q2_partials
from vivace_olap.lambda_exec.io import dataframe_to_transport
from vivace_olap.lambda_exec.protocol import ExecutionRequest, ExecutionResponse


def _parse_dt(raw: str) -> datetime:
    return datetime.strptime(raw, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def _build_interval_rows(request: ExecutionRequest) -> dict[str, pl.DataFrame]:
    start_dt = _parse_dt(request.execution_start)
    end_dt = _parse_dt(request.execution_end)
    pk = {"InstanceType": ["m5"], "Region": ["us-west-2"], "AZ": ["us-west-2a"]}
    interval = pl.DataFrame(
        {
            **pk,
            "From": [start_dt],
            "To": [end_dt],
        }
    )
    q2_source = pl.DataFrame(
        {
            **pk,
            "From": [start_dt],
            "To": [end_dt],
            "SpotPrice": [0.02],
        }
    )
    q2_partial = interval_q2_partials(q2_source, "SpotPrice", ["Region"])
    q2 = finalize_interval_q2_partials(q2_partial, "SpotPrice", ["Region"]) if request.mode == "single" else q2_partial
    q4 = canonicalize_q4_threshold_intervals(
        pl.DataFrame(
            {
                "Region": ["us-west-2"],
                "From": [start_dt],
                "To": [end_dt],
                "count": [1],
            }
        ),
        "Region",
    )
    q3_u = pl.DataFrame(
        {
            "InstanceType": [f"m5.{idx}" for idx in range(32)],
            "Region": ["us-west-2"] * 32,
            "AZ": ["us-west-2a"] * 32,
            "From": [start_dt] * 32,
            "To": [end_dt] * 32,
        }
    )
    return {
        "q1": interval,
        "q2": q2,
        "q3_i": interval,
        "q3_u": q3_u,
        "q3_d": interval,
        "q4": q4,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request-file", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    request = ExecutionRequest.from_dict(json.loads(Path(args.request_file).read_text()))
    results = {}
    for query_name, frame in _build_interval_rows(request).items():
        if query_name in request.queries:
            results[query_name] = dataframe_to_transport(frame, request, query_name=query_name)

    response = ExecutionResponse(
        protocol_version=request.protocol_version,
        status="ok",
        query_id=request.query_id,
        mode=request.mode,
        execution_backend=request.execution_backend,
        dataset=request.dataset,
        query_spec=request.query_spec,
        window_start=request.execution_start,
        window_end=request.execution_end,
        chunk_id=request.chunk_id if request.mode == "worker" else None,
        metrics={
            "carry_in": {"rows": 1},
            "in_range": {"rows": 1},
            "build_intervals": {"rows": 1},
            "queries": {query_name: {"rows": results[query_name]["rows"], "time_s": 0.001} for query_name in results},
            "end_to_end_s": 0.001,
        },
        results=results,
    )
    payload = response.to_dict()
    payload["trial_maxrss_kb"] = 12345
    Path(args.output).write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
