from __future__ import annotations

import base64
import io
import json
import unittest
from unittest.mock import patch

from vivace_olap.lambda_exec.protocol import ExecutionRequest
from vivace_olap.serverless_lab.remote_lambda import (
    decode_log_tail,
    invoke_lambda_request,
    parse_lambda_report,
)


class _FakeLambdaClient:
    def __init__(self, payload: dict[str, object], *, log_tail: str) -> None:
        self.payload = payload
        self.log_tail = log_tail
        self.calls: list[dict[str, object]] = []

    def invoke(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "StatusCode": 200,
            "ExecutedVersion": "$LATEST",
            "Payload": io.BytesIO(json.dumps(self.payload).encode("utf-8")),
            "LogResult": base64.b64encode(self.log_tail.encode("utf-8")).decode("ascii"),
            "ResponseMetadata": {"RequestId": "invoke-request"},
        }


class RemoteLambdaTests(unittest.TestCase):
    def test_parse_lambda_report_extracts_core_metrics(self) -> None:
        log_tail = (
            "START RequestId: abc Version: $LATEST\n"
            "REPORT RequestId: abc\tDuration: 123.45 ms\tBilled Duration: 200 ms\t"
            "Memory Size: 3072 MB\tMax Memory Used: 1024 MB\tInit Duration: 55.10 ms\n"
        )

        report = parse_lambda_report(log_tail)

        self.assertEqual(report["request_id"], "abc")
        self.assertEqual(report["duration_ms"], 123.45)
        self.assertEqual(report["billed_duration_ms"], 200)
        self.assertEqual(report["memory_size_mb"], 3072)
        self.assertEqual(report["max_memory_used_mb"], 1024)
        self.assertEqual(report["init_duration_ms"], 55.10)

    def test_decode_log_tail_handles_empty(self) -> None:
        self.assertEqual(decode_log_tail(None), "")

    def test_parse_lambda_report_prefers_final_report_over_init_report(self) -> None:
        log_tail = (
            "INIT_REPORT Init Duration: 855.32 ms\tPhase: init\tStatus: timeout\n"
            "REPORT RequestId: req-1\tDuration: 702.95 ms\tBilled Duration: 703 ms\t"
            "Memory Size: 3072 MB\tMax Memory Used: 117 MB\n"
        )

        report = parse_lambda_report(log_tail)

        self.assertEqual(report["duration_ms"], 702.95)
        self.assertEqual(report["billed_duration_ms"], 703)
        self.assertEqual(report["max_memory_used_mb"], 117)

    def test_invoke_lambda_request_decodes_execution_response(self) -> None:
        fake_client = _FakeLambdaClient(
            {
                "protocol_version": 1,
                "status": "ok",
                "query_id": "lab-remote",
                "mode": "single",
                "dataset": "aws",
                "query_spec": "default",
                "window_start": "2024-06-01",
                "window_end": "2024-07-01",
                "metrics": {"end_to_end_s": 1.25},
                "results": {},
            },
            log_tail=(
                "REPORT RequestId: req-1\tDuration: 50.0 ms\tBilled Duration: 51 ms\t"
                "Memory Size: 3072 MB\tMax Memory Used: 512 MB\n"
            ),
        )
        request = ExecutionRequest.from_dict(
            {
                "mode": "single",
                "dataset": "aws",
                "start": "2024-06-01",
                "end": "2024-07-01",
            }
        )

        with patch("vivace_olap.serverless_lab.remote_lambda._lambda_client", return_value=fake_client):
            result = invoke_lambda_request("vivace-dev-lab-lambda-3072", request)

        self.assertEqual(result.function_name, "vivace-dev-lab-lambda-3072")
        self.assertEqual(result.response.status, "ok")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.report["memory_size_mb"], 3072)
        self.assertTrue(result.invoke_started_at_utc.endswith("Z"))
        self.assertTrue(result.invoke_finished_at_utc.endswith("Z"))
        self.assertEqual(len(fake_client.calls), 1)
        self.assertEqual(fake_client.calls[0]["FunctionName"], "vivace-dev-lab-lambda-3072")


if __name__ == "__main__":
    unittest.main()
