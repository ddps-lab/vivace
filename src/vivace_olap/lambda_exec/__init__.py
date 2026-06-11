"""Serverless OLAP execution helpers for VIVACE."""

from __future__ import annotations


_LAZY_EXPORTS = {
    "ChunkSpec": ("vivace_olap.lambda_exec.protocol", "ChunkSpec"),
    "ExecutionRequest": ("vivace_olap.lambda_exec.protocol", "ExecutionRequest"),
    "ExecutionResponse": ("vivace_olap.lambda_exec.protocol", "ExecutionResponse"),
    "QUERY_NAMES": ("vivace_olap.lambda_exec.protocol", "QUERY_NAMES"),
    "lambda_handler": ("vivace_olap.lambda_exec.worker_handler", "lambda_handler"),
    "run_execution_request": ("vivace_olap.lambda_exec.worker_handler", "run_execution_request"),
    "run_local_fanout_request": ("vivace_olap.lambda_exec.coordinator", "run_local_fanout_request"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module 'vivace_olap.lambda_exec' has no attribute {name!r}")
    module_name, attribute_name = _LAZY_EXPORTS[name]
    from importlib import import_module

    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value

__all__ = [
    "ChunkSpec",
    "ExecutionRequest",
    "ExecutionResponse",
    "QUERY_NAMES",
    "lambda_handler",
    "run_execution_request",
    "run_local_fanout_request",
]
