"""Dry-run cost floor estimates for the benchmark campaign."""

from __future__ import annotations

from typing import Any

from vivace_olap.campaign.spec import CampaignSpec, EngineSpec
from vivace_olap.serverless_lab.service_costs import (
    dynamodb_request_cost_usd,
    lambda_request_cost_usd,
    s3_request_cost_usd,
    sqs_request_cost_usd,
)


def _athena_minimum_scan_cost_usd(spec: CampaignSpec) -> float:
    min_scan_tib = spec.cost_model.athena_min_scan_mib / (1024.0 * 1024.0)
    return min_scan_tib * spec.cost_model.athena_scan_usd_per_tib


def estimate_cell_cost_floor(spec: CampaignSpec, engine: EngineSpec) -> dict[str, Any]:
    """Return a conservative request/scan floor for dry-run planning.

    This deliberately avoids presenting a performance number. Runtime compute,
    scan bytes above the Athena minimum, and measured billable units are filled
    by later run artifacts.
    """

    if engine.id == "athena":
        scan_usd = _athena_minimum_scan_cost_usd(spec)
        return {
            "estimate_only": True,
            "estimate_kind": "athena_minimum_scan_floor",
            "estimated_execution_service_usd_floor": scan_usd,
            "athena_scan_cost_usd_floor": scan_usd,
            "athena_min_scan_mib": spec.cost_model.athena_min_scan_mib,
            "lambda_request_cost_usd_floor": 0.0,
            "s3_request_cost_usd_floor": 0.0,
            "dynamodb_request_cost_usd_floor": 0.0,
            "sqs_request_cost_usd_floor": 0.0,
            "excluded_from_floor": [
                "actual scanned bytes above Athena 10 MiB minimum",
                "result materialization storage",
            ],
        }

    lambda_requests = 3
    s3_gets = 1
    s3_puts = 4
    ddb_rru = 3
    ddb_wru = 5
    sqs_requests = 3
    lambda_usd = lambda_request_cost_usd(lambda_requests)
    s3_usd = s3_request_cost_usd(get_count=s3_gets, put_count=s3_puts)
    ddb_usd = dynamodb_request_cost_usd(read_request_units=ddb_rru, write_request_units=ddb_wru)
    sqs_usd = sqs_request_cost_usd(sqs_requests)
    total = lambda_usd + s3_usd + ddb_usd + sqs_usd
    return {
        "estimate_only": True,
        "estimate_kind": "async_dag_request_floor_without_compute",
        "estimated_execution_service_usd_floor": total,
        "lambda_compute_cost_usd_floor": 0.0,
        "lambda_request_cost_usd_floor": lambda_usd,
        "lambda_request_count_floor": lambda_requests,
        "s3_request_cost_usd_floor": s3_usd,
        "s3_get_count_floor": s3_gets,
        "s3_put_count_floor": s3_puts,
        "dynamodb_request_cost_usd_floor": ddb_usd,
        "dynamodb_read_request_units_floor": ddb_rru,
        "dynamodb_write_request_units_floor": ddb_wru,
        "sqs_request_cost_usd_floor": sqs_usd,
        "sqs_request_count_floor": sqs_requests,
        "excluded_from_floor": [
            "Lambda GB-s from coordinator, worker, and reducer runtime metrics",
            "S3 requests above one minimal task/result path",
            "DynamoDB item-size effects beyond floor",
            "idle SQS event-source long-poll requests",
            "CloudWatch Logs",
            "intermediate S3 object storage",
        ],
    }
