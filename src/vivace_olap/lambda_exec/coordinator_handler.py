"""AWS Lambda entrypoint for the OLAP coordinator."""

from __future__ import annotations

from typing import Any

from vivace_olap.lambda_exec.coordinator import lambda_handler as _lambda_handler


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    return _lambda_handler(event, context)
