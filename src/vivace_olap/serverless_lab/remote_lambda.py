"""Direct-invoke helpers for serverless OLAP Lambda workers."""

from __future__ import annotations

import base64
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter
from typing import Any

import boto3
from botocore.config import Config as BotoConfig

from vivace_olap.lambda_exec.protocol import ExecutionRequest, ExecutionResponse


_DURATION_RE = re.compile(r"Duration:\s+([0-9.]+)\s+ms")
_BILLED_RE = re.compile(r"Billed Duration:\s+([0-9]+)\s+ms")
_MEMORY_SIZE_RE = re.compile(r"Memory Size:\s+([0-9]+)\s+MB")
_MAX_MEMORY_RE = re.compile(r"Max Memory Used:\s+([0-9]+)\s+MB")
_INIT_RE = re.compile(r"Init Duration:\s+([0-9.]+)\s+ms")
_REQUEST_ID_RE = re.compile(r"REPORT RequestId:\s+([A-Za-z0-9-]+)")


@dataclass(frozen=True)
class RemoteInvokeResult:
    request: ExecutionRequest
    function_name: str
    response: ExecutionResponse
    status_code: int
    function_error: str | None
    executed_version: str | None
    log_tail: str
    report: dict[str, Any]
    wall_time_s: float
    invoke_started_at_utc: str
    invoke_finished_at_utc: str
    response_metadata: dict[str, Any]
    raw_payload: dict[str, Any]


def _lambda_client(*, read_timeout: int = 900):
    return boto3.client(
        "lambda",
        config=BotoConfig(read_timeout=read_timeout, connect_timeout=30, retries={"max_attempts": 0}),
    )


def decode_log_tail(encoded_tail: str | None) -> str:
    if not encoded_tail:
        return ""
    return base64.b64decode(encoded_tail.encode("ascii")).decode("utf-8", errors="replace")


def parse_lambda_report(log_tail: str) -> dict[str, Any]:
    if not log_tail:
        return {}
    report_line = next(
        (line for line in reversed(log_tail.splitlines()) if line.startswith("REPORT RequestId:")),
        "",
    )
    if not report_line:
        return {}
    metrics: dict[str, Any] = {}
    if match := _REQUEST_ID_RE.search(report_line):
        metrics["request_id"] = match.group(1)
    if match := _DURATION_RE.search(report_line):
        metrics["duration_ms"] = float(match.group(1))
    if match := _BILLED_RE.search(report_line):
        metrics["billed_duration_ms"] = int(match.group(1))
    if match := _MEMORY_SIZE_RE.search(report_line):
        metrics["memory_size_mb"] = int(match.group(1))
    if match := _MAX_MEMORY_RE.search(report_line):
        metrics["max_memory_used_mb"] = int(match.group(1))
    if match := _INIT_RE.search(report_line):
        metrics["init_duration_ms"] = float(match.group(1))
    return metrics


def _payload_to_response(
    request: ExecutionRequest,
    payload: Any,
    *,
    function_error: str | None,
) -> ExecutionResponse:
    if isinstance(payload, dict) and "status" in payload and "protocol_version" in payload:
        return ExecutionResponse.from_dict(payload)
    return ExecutionResponse(
        protocol_version=request.protocol_version,
        status="error",
        query_id=request.query_id,
        mode=request.mode,
        execution_backend=request.execution_backend,
        dataset=request.dataset,
        query_spec=request.query_spec,
        window_start=request.execution_start,
        window_end=request.execution_end,
        chunk_id=request.chunk_id if request.mode == "worker" else None,
        metrics={},
        results={},
        error={
            "type": "UnexpectedLambdaPayload",
            "message": "Lambda returned a payload outside the ExecutionResponse contract.",
            "function_error": function_error,
            "payload": payload,
        },
    )


def invoke_lambda_request(
    function_name: str,
    request: ExecutionRequest,
    *,
    qualifier: str | None = None,
    read_timeout: int = 900,
) -> RemoteInvokeResult:
    client = _lambda_client(read_timeout=read_timeout)
    invoke_kwargs: dict[str, Any] = {
        "FunctionName": function_name,
        "InvocationType": "RequestResponse",
        "LogType": "Tail",
        "Payload": json.dumps(request.to_dict()).encode("utf-8"),
    }
    if qualifier:
        invoke_kwargs["Qualifier"] = qualifier

    invoke_started_at_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    t0 = perf_counter()
    raw = client.invoke(**invoke_kwargs)
    wall_time_s = perf_counter() - t0
    invoke_finished_at_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    payload_bytes = raw["Payload"].read()
    parsed_payload = json.loads(payload_bytes.decode("utf-8")) if payload_bytes else {}
    function_error = raw.get("FunctionError")
    response = _payload_to_response(
        request,
        parsed_payload,
        function_error=function_error,
    )
    log_tail = decode_log_tail(raw.get("LogResult"))
    report = parse_lambda_report(log_tail)

    return RemoteInvokeResult(
        request=request,
        function_name=function_name,
        response=response,
        status_code=int(raw.get("StatusCode", 0)),
        function_error=function_error,
        executed_version=raw.get("ExecutedVersion"),
        log_tail=log_tail,
        report=report,
        wall_time_s=wall_time_s,
        invoke_started_at_utc=invoke_started_at_utc,
        invoke_finished_at_utc=invoke_finished_at_utc,
        response_metadata=dict(raw.get("ResponseMetadata", {})),
        raw_payload=parsed_payload if isinstance(parsed_payload, dict) else {"payload": parsed_payload},
    )


def invoke_lambda_requests(
    function_name: str,
    requests: list[ExecutionRequest],
    *,
    max_concurrency: int,
    qualifier: str | None = None,
) -> list[RemoteInvokeResult]:
    if max_concurrency <= 1:
        return [
            invoke_lambda_request(function_name, request, qualifier=qualifier)
            for request in requests
        ]
    with ThreadPoolExecutor(max_workers=max_concurrency) as executor:
        return list(
            executor.map(
                lambda request: invoke_lambda_request(function_name, request, qualifier=qualifier),
                requests,
            )
        )
