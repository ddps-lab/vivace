"""Subprocess helpers for isolated local worker execution."""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vivace_olap.lambda_exec.protocol import ExecutionRequest, ExecutionResponse


@dataclass(frozen=True)
class SubprocessExecutionResult:
    response: ExecutionResponse
    response_payload: dict[str, Any]
    trial_maxrss_kb: int | None
    wall_time_s: float
    command: list[str]
    output_path: Path


def _child_command(request_json: Path, output_json: Path) -> list[str]:
    return [
        "uv",
        "run",
        "python",
        "-m",
        "vivace_olap.cli.run_serverless_lab",
        "execute-request",
        "--request-json",
        str(request_json),
        "--output-json",
        str(output_json),
    ]


def run_execution_subprocess(
    request: ExecutionRequest,
    *,
    scratch_dir: Path,
    env_overrides: dict[str, str] | None = None,
) -> SubprocessExecutionResult:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    request_path = scratch_dir / f"request_{token}.json"
    output_path = scratch_dir / f"response_{token}.json"
    request_path.write_text(json.dumps(request.to_dict(), indent=2), encoding="utf-8")

    env = os.environ.copy()
    env.setdefault("PYTHONPATH", "src")
    if env_overrides:
        env.update(env_overrides)

    command = _child_command(request_path, output_path)
    t0 = time.perf_counter()
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    wall_time_s = time.perf_counter() - t0

    if not output_path.exists():
        raise RuntimeError(
            "Subprocess execution did not emit an output payload. "
            f"returncode={completed.returncode}, stdout={completed.stdout!r}, stderr={completed.stderr!r}"
        )

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    response_payload = payload["response"]
    response = ExecutionResponse.from_dict(response_payload)
    if completed.returncode != 0 and response.status != "error":
        raise RuntimeError(
            "Subprocess execution failed without an error response. "
            f"returncode={completed.returncode}, stdout={completed.stdout!r}, stderr={completed.stderr!r}"
        )

    request_path.unlink(missing_ok=True)
    output_path.unlink(missing_ok=True)
    return SubprocessExecutionResult(
        response=response,
        response_payload=response_payload,
        trial_maxrss_kb=payload.get("trial_maxrss_kb"),
        wall_time_s=wall_time_s,
        command=command,
        output_path=output_path,
    )
