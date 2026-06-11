"""Service-cost helpers for OLAP serverless experiment accounting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


LAMBDA_ARM_GB_SECOND_USD = 0.0000133334
LAMBDA_REQUEST_USD = 0.20 / 1_000_000
S3_GET_USD = 0.0004 / 1_000
S3_PUT_USD = 0.005 / 1_000
S3_LIST_USD = 0.005 / 1_000
SQS_STANDARD_REQUEST_USD = 0.40 / 1_000_000
DYNAMODB_STANDARD_RRU_USD = 0.125 / 1_000_000
DYNAMODB_STANDARD_WRU_USD = 0.625 / 1_000_000


@dataclass(frozen=True)
class ServiceCostLedger:
    lambda_compute_cost_usd: float = 0.0
    lambda_request_cost_usd: float = 0.0
    s3_request_cost_usd: float = 0.0
    dynamodb_request_cost_usd: float = 0.0
    sqs_request_cost_usd: float = 0.0
    s3_bytes_cost_usd: float = 0.0
    optional_observability_cost_usd: float = 0.0
    excluded_costs: tuple[str, ...] = ()
    cost_component_sources: dict[str, str] | None = None

    @property
    def estimated_execution_service_usd(self) -> float:
        return (
            self.lambda_compute_cost_usd
            + self.lambda_request_cost_usd
            + self.s3_request_cost_usd
            + self.dynamodb_request_cost_usd
            + self.sqs_request_cost_usd
            + self.s3_bytes_cost_usd
            + self.optional_observability_cost_usd
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimated_execution_service_usd": self.estimated_execution_service_usd,
            "lambda_compute_cost_usd": self.lambda_compute_cost_usd,
            "lambda_request_cost_usd": self.lambda_request_cost_usd,
            "s3_request_cost_usd": self.s3_request_cost_usd,
            "dynamodb_request_cost_usd": self.dynamodb_request_cost_usd,
            "sqs_request_cost_usd": self.sqs_request_cost_usd,
            "s3_bytes_cost_usd": self.s3_bytes_cost_usd,
            "optional_observability_cost_usd": self.optional_observability_cost_usd,
            "excluded_costs": list(self.excluded_costs),
            "cost_component_sources": dict(self.cost_component_sources or {}),
        }


def lambda_compute_cost_usd(gb_s: float, *, gb_second_usd: float = LAMBDA_ARM_GB_SECOND_USD) -> float:
    return float(gb_s) * gb_second_usd


def lambda_request_cost_usd(count: int, *, request_usd: float = LAMBDA_REQUEST_USD) -> float:
    return int(count) * request_usd


def s3_request_cost_usd(
    *,
    get_count: int = 0,
    put_count: int = 0,
    list_count: int = 0,
    get_usd: float = S3_GET_USD,
    put_usd: float = S3_PUT_USD,
    list_usd: float = S3_LIST_USD,
) -> float:
    return int(get_count) * get_usd + int(put_count) * put_usd + int(list_count) * list_usd


def dynamodb_request_cost_usd(
    *,
    read_request_units: float = 0.0,
    write_request_units: float = 0.0,
    rru_usd: float = DYNAMODB_STANDARD_RRU_USD,
    wru_usd: float = DYNAMODB_STANDARD_WRU_USD,
) -> float:
    return float(read_request_units) * rru_usd + float(write_request_units) * wru_usd


def sqs_request_cost_usd(count: int, *, request_usd: float = SQS_STANDARD_REQUEST_USD) -> float:
    return int(count) * request_usd

