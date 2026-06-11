"""Async worker-stage DAG runtime for coordinatorless OLAP execution.

This module is the bridge between the local durable-DAG prototype and
AWS-backed worker completion. It deliberately stops at the worker-stage barrier:
reducer/finalizer stages are introduced later, but single-worker/no-merge jobs
can already reach a durable complete state.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep
from typing import Any
from urllib.parse import urlparse

import boto3
from boto3.dynamodb.types import TypeSerializer
from botocore.exceptions import ClientError

from vivace_olap.ir import LogicalPlan, logical_plan_from_dict, logical_plan_to_dict
from vivace_olap.lambda_exec.merge_policy import (
    direct_merge_enabled_for_ref_bytes,
    direct_merge_target_bytes,
    merge_batch_target_bytes,
    merge_batches_for_refs,
    model_selected_merge_policy_from_plan,
)
from vivace_olap.lambda_exec.planner import build_runtime_plan
from vivace_olap.lambda_exec.protocol import ExchangeRef, FinalResultRef, OlapQueryRequest, RuntimePlan, TaskSpec
from vivace_olap.lambda_exec.key_domain_gate import (
    is_key_domain_gate_output_name,
    key_domain_gate_output_name,
    key_domain_gate_requested,
)
from vivace_olap.planner.stage_dag import FusedStageDagPlan, plan_fused_stage_dag


WORKER_STAGE_ID = "stage-000-worker"
REDUCER_STAGE_PREFIX = "stage-100-reducer"
FINALIZER_STAGE_ID = "stage-900-finalizer"
_DDB_SERIALIZER = TypeSerializer()
_DDB_COMMIT_MAX_ATTEMPTS = 5


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _async_dag_ttl_days() -> int:
    configured = os.environ.get("VIVACE_OLAP_ASYNC_DAG_TTL_DAYS")
    if configured is None:
        return 14
    try:
        return max(1, int(configured))
    except ValueError:
        return 14


def _ttl_epoch_seconds() -> int:
    return int(datetime.now(timezone.utc).timestamp()) + _async_dag_ttl_days() * 24 * 60 * 60


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))


def _json_loads(payload: str | bytes) -> Any:
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")
    return json.loads(payload)


def _safe_part(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)


def _ddb_item(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: _DDB_SERIALIZER.serialize(value) for key, value in payload.items() if value is not None}


def _transaction_cancel_is_duplicate_commit(exc: ClientError) -> bool:
    """Return true only for the idempotent task Put conditional failure."""

    reasons = exc.response.get("CancellationReasons") or []
    if not reasons:
        return False
    first = reasons[0] if isinstance(reasons[0], dict) else {}
    return first.get("Code") == "ConditionalCheckFailed"


def _parse_utc_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _seconds_since(value: Any, *, now: datetime | None = None) -> float | None:
    timestamp = _parse_utc_timestamp(value)
    if timestamp is None:
        return None
    current = now or datetime.now(timezone.utc)
    return max(0.0, (current - timestamp).total_seconds())


def _is_escalatable_error(error: dict[str, Any] | None) -> bool:
    if not error:
        return False
    error_type = str(error.get("type", ""))
    message = str(error.get("message", ""))
    return (
        "OutOfMemory" in error_type
        or "ReadTimeout" in error_type
        or "timed out" in message
        or "signal: killed" in message
    )


def _rescue_kind(reason: dict[str, Any]) -> str:
    if str(reason.get("type") or "") == "stale_task_attempt":
        return "oom_rescue"
    error = reason.get("error")
    if isinstance(error, dict):
        error_type = str(error.get("type", ""))
        message = str(error.get("message", ""))
        if "OutOfMemory" in error_type or "signal: killed" in message:
            return "oom_rescue"
    return "memory_tier_rescue"


@dataclass(frozen=True)
class AsyncTaskMessage:
    job_id: str
    stage_id: str
    task_id: str
    task_manifest_uri: str
    attempt: int = 0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AsyncTaskMessage":
        return cls(
            job_id=str(payload["job_id"]),
            stage_id=str(payload["stage_id"]),
            task_id=str(payload["task_id"]),
            task_manifest_uri=str(payload["task_manifest_uri"]),
            attempt=int(payload.get("attempt", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "stage_id": self.stage_id,
            "task_id": self.task_id,
            "task_manifest_uri": self.task_manifest_uri,
            "attempt": self.attempt,
        }


@dataclass(frozen=True)
class AsyncTaskAttemptRegistration:
    job_id: str
    stage_id: str
    task_id: str
    attempt: int
    task_manifest_uri: str
    task_kind: str
    memory_mb: int | None
    enqueued_at: str | None = None

    def to_kwargs(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "stage_id": self.stage_id,
            "task_id": self.task_id,
            "attempt": self.attempt,
            "task_manifest_uri": self.task_manifest_uri,
            "task_kind": self.task_kind,
            "memory_mb": self.memory_mb,
            "enqueued_at": self.enqueued_at,
        }


@dataclass(frozen=True)
class AsyncTaskCommit:
    job_id: str
    stage_id: str
    task_id: str
    attempt: int
    status: str
    outputs: dict[str, ExchangeRef]
    metrics_ref: str
    metrics: dict[str, Any]
    committed_at: str
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "job_id": self.job_id,
            "stage_id": self.stage_id,
            "task_id": self.task_id,
            "attempt": self.attempt,
            "status": self.status,
            "outputs": {name: ref.to_dict() for name, ref in self.outputs.items()},
            "metrics_ref": self.metrics_ref,
            "metrics": self.metrics,
            "committed_at": self.committed_at,
        }
        if self.error is not None:
            payload["error"] = self.error
        return payload


class JsonManifestStore:
    def write_json(self, key: str, payload: dict[str, Any]) -> str:
        raise NotImplementedError

    def read_json(self, uri: str) -> dict[str, Any]:
        raise NotImplementedError


class LocalJsonManifestStore(JsonManifestStore):
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def write_json(self, key: str, payload: dict[str, Any]) -> str:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_json_dumps(payload) + "\n")
        return str(path)

    def read_json(self, uri: str) -> dict[str, Any]:
        return _json_loads(Path(uri).read_text())


class S3JsonManifestStore(JsonManifestStore):
    def __init__(self, bucket: str, *, client: Any | None = None) -> None:
        self.bucket = bucket
        self.client = client or boto3.client("s3")

    def write_json(self, key: str, payload: dict[str, Any]) -> str:
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=(_json_dumps(payload) + "\n").encode("utf-8"),
            ContentType="application/json",
        )
        return f"s3://{self.bucket}/{key}"

    def read_json(self, uri: str) -> dict[str, Any]:
        parsed = urlparse(uri)
        if parsed.scheme != "s3":
            raise ValueError(f"S3JsonManifestStore cannot read non-S3 URI: {uri}")
        obj = self.client.get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))
        return _json_loads(obj["Body"].read())


class AsyncTaskQueue:
    def enqueue(self, message: AsyncTaskMessage, *, memory_mb: int | None = None) -> None:
        raise NotImplementedError

    def enqueue_many(self, messages: list[tuple[AsyncTaskMessage, int | None]]) -> None:
        """Enqueue submit-time task messages, batching where the backend supports it."""
        for message, memory_mb in messages:
            self.enqueue(message, memory_mb=memory_mb)


class LocalAsyncTaskQueue(AsyncTaskQueue):
    def __init__(self) -> None:
        self._messages: list[AsyncTaskMessage] = []

    def enqueue(self, message: AsyncTaskMessage, *, memory_mb: int | None = None) -> None:
        self._messages.append(message)

    def drain(self) -> list[AsyncTaskMessage]:
        messages = list(self._messages)
        self._messages.clear()
        return messages

    def __len__(self) -> int:
        return len(self._messages)


def _sqs_message_attributes(message: AsyncTaskMessage) -> dict[str, Any]:
    return {
        "job_id": {"DataType": "String", "StringValue": message.job_id},
        "stage_id": {"DataType": "String", "StringValue": message.stage_id},
        "task_id": {"DataType": "String", "StringValue": message.task_id},
    }


def _sqs_send_message_batch(client: Any, queue_url: str, batch: list[AsyncTaskMessage]) -> None:
    entries = [
        {
            "Id": str(index),
            "MessageBody": _json_dumps(message.to_dict()),
            "MessageAttributes": _sqs_message_attributes(message),
        }
        for index, message in enumerate(batch)
    ]
    for attempt in range(_DDB_COMMIT_MAX_ATTEMPTS):
        response = client.send_message_batch(QueueUrl=queue_url, Entries=entries)
        failed = response.get("Failed") or []
        if not failed:
            return
        failed_ids = {str(item.get("Id")) for item in failed}
        entries = [entry for entry in entries if entry["Id"] in failed_ids]
        if attempt + 1 < _DDB_COMMIT_MAX_ATTEMPTS:
            sleep(0.025 * (2**attempt))
    raise RuntimeError(f"SQS send_message_batch retry loop exhausted for {len(entries)} entries")


class SqsAsyncTaskQueue(AsyncTaskQueue):
    def __init__(self, queue_url: str, *, client: Any | None = None) -> None:
        self.queue_url = queue_url
        self.client = client or boto3.client("sqs")

    def enqueue(self, message: AsyncTaskMessage, *, memory_mb: int | None = None) -> None:
        self.client.send_message(
            QueueUrl=self.queue_url,
            MessageBody=_json_dumps(message.to_dict()),
            MessageAttributes=_sqs_message_attributes(message),
        )

    def enqueue_many(self, messages: list[tuple[AsyncTaskMessage, int | None]]) -> None:
        batch = [message for message, _ in messages]
        for offset in range(0, len(batch), 10):
            _sqs_send_message_batch(self.client, self.queue_url, batch[offset : offset + 10])


class TierRoutedSqsAsyncTaskQueue(AsyncTaskQueue):
    def __init__(
        self,
        queue_urls_by_memory_mb: dict[int, str],
        *,
        default_queue_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        if not queue_urls_by_memory_mb and not default_queue_url:
            raise ValueError("TierRoutedSqsAsyncTaskQueue requires at least one queue URL")
        self.queue_urls_by_memory_mb = dict(queue_urls_by_memory_mb)
        self.default_queue_url = default_queue_url
        self.client = client or boto3.client("sqs")

    def _resolve_queue_url(self, memory_mb: int | None) -> str:
        queue_url = None
        if memory_mb is not None:
            queue_url = self.queue_urls_by_memory_mb.get(int(memory_mb))
        if queue_url is None:
            queue_url = self.default_queue_url
        if queue_url is None:
            available = sorted(self.queue_urls_by_memory_mb)
            raise ValueError(f"No async DAG worker queue for memory_mb={memory_mb}; available={available}")
        return queue_url

    def enqueue(self, message: AsyncTaskMessage, *, memory_mb: int | None = None) -> None:
        queue_url = self._resolve_queue_url(memory_mb)
        SqsAsyncTaskQueue(queue_url, client=self.client).enqueue(message, memory_mb=memory_mb)

    def enqueue_many(self, messages: list[tuple[AsyncTaskMessage, int | None]]) -> None:
        by_queue_url: dict[str, list[AsyncTaskMessage]] = {}
        for message, memory_mb in messages:
            by_queue_url.setdefault(self._resolve_queue_url(memory_mb), []).append(message)
        for queue_url, batch in by_queue_url.items():
            for offset in range(0, len(batch), 10):
                _sqs_send_message_batch(self.client, queue_url, batch[offset : offset + 10])


class AsyncJobStore:
    def create_job(
        self,
        *,
        job_id: str,
        request_manifest_uri: str,
        plan_manifest_uri: str,
        expected_worker_count: int,
        has_merge_tasks: bool,
    ) -> None:
        raise NotImplementedError

    def create_stage(self, *, job_id: str, stage_id: str, expected_task_count: int) -> None:
        raise NotImplementedError

    def create_stage_once(self, *, job_id: str, stage_id: str, expected_task_count: int) -> bool:
        try:
            self.create_stage(job_id=job_id, stage_id=stage_id, expected_task_count=expected_task_count)
            return True
        except ValueError:
            return False

    def commit_task_once(self, commit: AsyncTaskCommit) -> bool:
        raise NotImplementedError

    def register_task_attempt(
        self,
        *,
        job_id: str,
        stage_id: str,
        task_id: str,
        attempt: int,
        task_manifest_uri: str,
        task_kind: str,
        memory_mb: int | None,
        enqueued_at: str | None = None,
    ) -> bool:
        raise NotImplementedError

    def register_initial_task_attempts(self, attempts: list[AsyncTaskAttemptRegistration]) -> None:
        for attempt in attempts:
            self.register_task_attempt(**attempt.to_kwargs())

    def mark_task_attempt_started(
        self,
        *,
        job_id: str,
        stage_id: str,
        task_id: str,
        attempt: int,
        task_manifest_uri: str,
        task_kind: str,
        memory_mb: int | None,
        invocation_id: str | None,
        started_at: str | None = None,
    ) -> None:
        raise NotImplementedError

    def mark_task_attempt_rescued(
        self,
        *,
        job_id: str,
        stage_id: str,
        task_id: str,
        attempt: int,
        rescued_to_memory_mb: int,
        rescue_task_manifest_uri: str,
        reason: dict[str, Any],
        updated_at: str | None = None,
    ) -> None:
        raise NotImplementedError

    def list_task_attempts(self, *, job_id: str, stage_id: str) -> list[dict[str, Any]]:
        raise NotImplementedError

    def get_stage(self, *, job_id: str, stage_id: str) -> dict[str, Any]:
        raise NotImplementedError

    def mark_next_stage_scheduled_once(self, *, job_id: str, stage_id: str) -> bool:
        raise NotImplementedError

    def list_task_commits(self, *, job_id: str, stage_id: str) -> list[dict[str, Any]]:
        raise NotImplementedError

    def has_task_commit(self, *, job_id: str, stage_id: str, task_id: str) -> bool:
        """Point lookup for a single task commit (duplicate-delivery check).

        Default falls back to the stage-wide listing; stores with point reads
        override this to avoid an O(stage) query per delivered message.
        """
        return any(
            str(commit.get("task_id")) == task_id
            for commit in self.list_task_commits(job_id=job_id, stage_id=stage_id)
        )

    def list_stages(self, *, job_id: str) -> list[dict[str, Any]]:
        raise NotImplementedError

    def mark_job_complete(self, *, job_id: str, result_manifest_uri: str, final_results: dict[str, Any]) -> None:
        raise NotImplementedError

    def get_job(self, *, job_id: str) -> dict[str, Any]:
        raise NotImplementedError


class LocalAsyncJobStore(AsyncJobStore):
    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}
        self.stages: dict[tuple[str, str], dict[str, Any]] = {}
        self.commits: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.task_attempts: dict[tuple[str, str, str, int], dict[str, Any]] = {}
        self.duplicate_commit_count = 0

    def create_job(
        self,
        *,
        job_id: str,
        request_manifest_uri: str,
        plan_manifest_uri: str,
        expected_worker_count: int,
        has_merge_tasks: bool,
    ) -> None:
        if job_id in self.jobs:
            raise ValueError(f"Job already exists: {job_id}")
        now = _utc_now()
        self.jobs[job_id] = {
            "job_id": job_id,
            "status": "submitted",
            "request_manifest_uri": request_manifest_uri,
            "plan_manifest_uri": plan_manifest_uri,
            "expected_worker_count": expected_worker_count,
            "has_merge_tasks": has_merge_tasks,
            "created_at": now,
            "updated_at": now,
        }

    def create_stage(self, *, job_id: str, stage_id: str, expected_task_count: int) -> None:
        key = (job_id, stage_id)
        if key in self.stages:
            raise ValueError(f"Stage already exists: {job_id}/{stage_id}")
        self.stages[key] = {
            "job_id": job_id,
            "stage_id": stage_id,
            "expected_task_count": expected_task_count,
            "completed_task_count": 0,
            "scheduled_next_stage": False,
            "status": "pending",
        }

    def create_stage_once(self, *, job_id: str, stage_id: str, expected_task_count: int) -> bool:
        key = (job_id, stage_id)
        if key in self.stages:
            return False
        self.create_stage(job_id=job_id, stage_id=stage_id, expected_task_count=expected_task_count)
        return True

    def commit_task_once(self, commit: AsyncTaskCommit) -> bool:
        key = (commit.job_id, commit.stage_id, commit.task_id)
        if key in self.commits:
            self.duplicate_commit_count += 1
            return False
        stage = self.stages[(commit.job_id, commit.stage_id)]
        if stage.get("status") == "failed":
            return False
        self.commits[key] = commit.to_dict()
        if commit.status == "ok":
            stage["completed_task_count"] = int(stage["completed_task_count"]) + 1
            stage["status"] = (
                "ready"
                if int(stage["completed_task_count"]) == int(stage["expected_task_count"])
                else "running"
            )
            self.jobs[commit.job_id]["status"] = (
                "worker_stage_running" if commit.stage_id == WORKER_STAGE_ID else "dag_stage_running"
            )
        else:
            stage["status"] = "failed"
            stage["failure_task_id"] = commit.task_id
            stage["failure_status"] = commit.status
            if commit.error is not None:
                stage["failure_error"] = commit.error
            self.jobs[commit.job_id]["status"] = "failed"
            self.jobs[commit.job_id]["failure_stage_id"] = commit.stage_id
            self.jobs[commit.job_id]["failure_task_id"] = commit.task_id
            if commit.error is not None:
                self.jobs[commit.job_id]["failure_error"] = commit.error
        self.jobs[commit.job_id]["updated_at"] = commit.committed_at
        return True

    def register_task_attempt(
        self,
        *,
        job_id: str,
        stage_id: str,
        task_id: str,
        attempt: int,
        task_manifest_uri: str,
        task_kind: str,
        memory_mb: int | None,
        enqueued_at: str | None = None,
    ) -> bool:
        key = (job_id, stage_id, task_id, int(attempt))
        if key in self.task_attempts:
            return False
        now = enqueued_at or _utc_now()
        self.task_attempts[key] = {
            "job_id": job_id,
            "stage_id": stage_id,
            "task_id": task_id,
            "attempt": int(attempt),
            "task_manifest_uri": task_manifest_uri,
            "task_kind": task_kind,
            "memory_mb": None if memory_mb is None else int(memory_mb),
            "status": "enqueued",
            "enqueued_at": now,
            "updated_at": now,
        }
        return True

    def mark_task_attempt_started(
        self,
        *,
        job_id: str,
        stage_id: str,
        task_id: str,
        attempt: int,
        task_manifest_uri: str,
        task_kind: str,
        memory_mb: int | None,
        invocation_id: str | None,
        started_at: str | None = None,
    ) -> None:
        key = (job_id, stage_id, task_id, int(attempt))
        if key not in self.task_attempts:
            self.register_task_attempt(
                job_id=job_id,
                stage_id=stage_id,
                task_id=task_id,
                attempt=attempt,
                task_manifest_uri=task_manifest_uri,
                task_kind=task_kind,
                memory_mb=memory_mb,
                enqueued_at=started_at,
            )
        now = started_at or _utc_now()
        record = self.task_attempts[key]
        record.update(
            {
                "status": "running",
                "task_manifest_uri": task_manifest_uri,
                "task_kind": task_kind,
                "memory_mb": None if memory_mb is None else int(memory_mb),
                "invocation_id": invocation_id,
                "started_at": now,
                "updated_at": now,
            }
        )

    def mark_task_attempt_rescued(
        self,
        *,
        job_id: str,
        stage_id: str,
        task_id: str,
        attempt: int,
        rescued_to_memory_mb: int,
        rescue_task_manifest_uri: str,
        reason: dict[str, Any],
        updated_at: str | None = None,
    ) -> None:
        key = (job_id, stage_id, task_id, int(attempt))
        if key not in self.task_attempts:
            return
        now = updated_at or _utc_now()
        self.task_attempts[key].update(
            {
                "status": "rescued",
                "rescued_to_memory_mb": int(rescued_to_memory_mb),
                "rescue_task_manifest_uri": rescue_task_manifest_uri,
                "rescue_reason": reason,
                "updated_at": now,
            }
        )

    def list_task_attempts(self, *, job_id: str, stage_id: str) -> list[dict[str, Any]]:
        records = [
            dict(record)
            for (record_job_id, record_stage_id, _, _), record in self.task_attempts.items()
            if record_job_id == job_id and record_stage_id == stage_id
        ]
        return sorted(records, key=lambda item: (str(item["task_id"]), int(item["attempt"])))

    def get_stage(self, *, job_id: str, stage_id: str) -> dict[str, Any]:
        return dict(self.stages[(job_id, stage_id)])

    def mark_next_stage_scheduled_once(self, *, job_id: str, stage_id: str) -> bool:
        stage = self.stages[(job_id, stage_id)]
        if stage["scheduled_next_stage"]:
            return False
        if int(stage["completed_task_count"]) != int(stage["expected_task_count"]):
            raise ValueError(f"Stage is not complete: {job_id}/{stage_id}")
        stage["scheduled_next_stage"] = True
        stage["status"] = "complete"
        return True

    def list_task_commits(self, *, job_id: str, stage_id: str) -> list[dict[str, Any]]:
        return [
            dict(commit)
            for (commit_job_id, commit_stage_id, _), commit in sorted(self.commits.items())
            if commit_job_id == job_id and commit_stage_id == stage_id
        ]

    def has_task_commit(self, *, job_id: str, stage_id: str, task_id: str) -> bool:
        return (job_id, stage_id, task_id) in self.commits

    def list_stages(self, *, job_id: str) -> list[dict[str, Any]]:
        return [
            dict(stage)
            for (stage_job_id, _), stage in sorted(self.stages.items())
            if stage_job_id == job_id
        ]

    def mark_job_complete(self, *, job_id: str, result_manifest_uri: str, final_results: dict[str, Any]) -> None:
        job = self.jobs[job_id]
        job["status"] = "complete"
        job["result_manifest_uri"] = result_manifest_uri
        job["final_results"] = final_results
        job["updated_at"] = _utc_now()

    def get_job(self, *, job_id: str) -> dict[str, Any]:
        job = dict(self.jobs[job_id])
        job["duplicate_commit_count"] = self.duplicate_commit_count
        return job


class DynamoDbAsyncJobStore(AsyncJobStore):
    def __init__(self, table_name: str, *, resource: Any | None = None, client: Any | None = None) -> None:
        self.table_name = table_name
        dynamodb_resource = resource or boto3.resource("dynamodb")
        self.table = dynamodb_resource.Table(table_name)
        if client is not None:
            self.client = client
        elif resource is None:
            region_name = getattr(getattr(self.table.meta.client, "meta", None), "region_name", None)
            self.client = boto3.client("dynamodb", region_name=region_name)
        else:
            self.client = self.table.meta.client

    @staticmethod
    def _pk(job_id: str) -> str:
        return f"JOB#{job_id}"

    def create_job(
        self,
        *,
        job_id: str,
        request_manifest_uri: str,
        plan_manifest_uri: str,
        expected_worker_count: int,
        has_merge_tasks: bool,
    ) -> None:
        now = _utc_now()
        self.table.put_item(
            Item={
                "pk": self._pk(job_id),
                "sk": "JOB",
                "job_id": job_id,
                "status": "submitted",
                "request_manifest_uri": request_manifest_uri,
                "plan_manifest_uri": plan_manifest_uri,
                "expected_worker_count": expected_worker_count,
                "has_merge_tasks": has_merge_tasks,
                "created_at": now,
                "updated_at": now,
                "expires_at": _ttl_epoch_seconds(),
            },
            ConditionExpression="attribute_not_exists(pk) AND attribute_not_exists(sk)",
        )

    def create_stage(self, *, job_id: str, stage_id: str, expected_task_count: int) -> None:
        self.table.put_item(
            Item={
                "pk": self._pk(job_id),
                "sk": f"STAGE#{stage_id}",
                "job_id": job_id,
                "stage_id": stage_id,
                "expected_task_count": expected_task_count,
                "completed_task_count": 0,
                "scheduled_next_stage": False,
                "status": "pending",
                "expires_at": _ttl_epoch_seconds(),
            },
            ConditionExpression="attribute_not_exists(pk) AND attribute_not_exists(sk)",
        )

    def create_stage_once(self, *, job_id: str, stage_id: str, expected_task_count: int) -> bool:
        try:
            self.create_stage(job_id=job_id, stage_id=stage_id, expected_task_count=expected_task_count)
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                return False
            raise

    @staticmethod
    def _task_attempt_item(attempt: AsyncTaskAttemptRegistration) -> dict[str, Any]:
        now = attempt.enqueued_at or _utc_now()
        return {
            "pk": DynamoDbAsyncJobStore._pk(attempt.job_id),
            "sk": f"ATTEMPT#{attempt.stage_id}#{attempt.task_id}#{int(attempt.attempt):04d}",
            "job_id": attempt.job_id,
            "stage_id": attempt.stage_id,
            "task_id": attempt.task_id,
            "attempt": int(attempt.attempt),
            "task_manifest_uri": attempt.task_manifest_uri,
            "task_kind": attempt.task_kind,
            "memory_mb": None if attempt.memory_mb is None else int(attempt.memory_mb),
            "status": "enqueued",
            "enqueued_at": now,
            "updated_at": now,
            "expires_at": _ttl_epoch_seconds(),
        }

    def commit_task_once(self, commit: AsyncTaskCommit) -> bool:
        commit_item = {
            "pk": self._pk(commit.job_id),
            "sk": f"TASK#{commit.stage_id}#{commit.task_id}",
            "job_id": commit.job_id,
            "stage_id": commit.stage_id,
            "task_id": commit.task_id,
            "attempt": commit.attempt,
            "status": commit.status,
            "outputs_json": _json_dumps({name: ref.to_dict() for name, ref in commit.outputs.items()}),
            "metrics_ref": commit.metrics_ref,
            "metrics_json": _json_dumps(commit.metrics),
            "error_json": None if commit.error is None else _json_dumps(commit.error),
            "committed_at": commit.committed_at,
            "expires_at": _ttl_epoch_seconds(),
        }
        stage_key = _ddb_item({"pk": self._pk(commit.job_id), "sk": f"STAGE#{commit.stage_id}"})
        job_key = _ddb_item({"pk": self._pk(commit.job_id), "sk": "JOB"})
        transact_items: list[dict[str, Any]] = [
            {
                "Put": {
                    "TableName": self.table_name,
                    "Item": _ddb_item(commit_item),
                    "ConditionExpression": "attribute_not_exists(pk) AND attribute_not_exists(sk)",
                }
            }
        ]
        if commit.status == "ok":
            transact_items.extend(
                [
                    {
                        "Update": {
                            "TableName": self.table_name,
                            "Key": stage_key,
                            "UpdateExpression": (
                                "SET #status = :running, "
                                "#completed_task_count = if_not_exists(#completed_task_count, :zero) + :one"
                            ),
                            "ConditionExpression": "attribute_exists(pk) AND attribute_exists(sk) AND #status <> :failed",
                            "ExpressionAttributeNames": {
                                "#status": "status",
                                "#completed_task_count": "completed_task_count",
                            },
                            "ExpressionAttributeValues": _ddb_item(
                                {":zero": 0, ":one": 1, ":running": "running", ":failed": "failed"}
                            ),
                        }
                    },
                    {
                        "Update": {
                            "TableName": self.table_name,
                            "Key": job_key,
                            "UpdateExpression": "SET #status = :status, updated_at = :updated_at",
                            "ExpressionAttributeNames": {"#status": "status"},
                            "ExpressionAttributeValues": _ddb_item(
                                {
                                    ":status": "worker_stage_running"
                                    if commit.stage_id == WORKER_STAGE_ID
                                    else "dag_stage_running",
                                    ":updated_at": commit.committed_at,
                                }
                            ),
                        }
                    },
                ]
            )
        else:
            stage_values = {
                ":failed": "failed",
                ":task_id": commit.task_id,
                ":failure_status": commit.status,
            }
            stage_update = "SET #status = :failed, failure_task_id = :task_id, failure_status = :failure_status"
            job_values = {
                ":failed": "failed",
                ":updated_at": commit.committed_at,
                ":stage_id": commit.stage_id,
                ":task_id": commit.task_id,
            }
            job_update = (
                "SET #status = :failed, updated_at = :updated_at, "
                "failure_stage_id = :stage_id, failure_task_id = :task_id"
            )
            if commit.error is not None:
                stage_update += ", failure_error_json = :error"
                job_update += ", failure_error_json = :error"
                stage_values[":error"] = _json_dumps(commit.error)
                job_values[":error"] = _json_dumps(commit.error)
            transact_items.extend(
                [
                    {
                        "Update": {
                            "TableName": self.table_name,
                            "Key": stage_key,
                            "UpdateExpression": stage_update,
                            "ExpressionAttributeNames": {"#status": "status"},
                            "ExpressionAttributeValues": _ddb_item(stage_values),
                        }
                    },
                    {
                        "Update": {
                            "TableName": self.table_name,
                            "Key": job_key,
                            "UpdateExpression": job_update,
                            "ExpressionAttributeNames": {"#status": "status"},
                            "ExpressionAttributeValues": _ddb_item(job_values),
                        }
                    },
                ]
            )
        for attempt in range(_DDB_COMMIT_MAX_ATTEMPTS):
            try:
                self.client.transact_write_items(TransactItems=transact_items)
                return True
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code")
                if code == "ConditionalCheckFailedException":
                    return False
                if code == "TransactionCanceledException":
                    if _transaction_cancel_is_duplicate_commit(exc):
                        return False
                    if attempt + 1 < _DDB_COMMIT_MAX_ATTEMPTS:
                        sleep(0.025 * (2**attempt))
                        continue
                raise
        raise RuntimeError("DynamoDB task commit retry loop exhausted")

    def register_task_attempt(
        self,
        *,
        job_id: str,
        stage_id: str,
        task_id: str,
        attempt: int,
        task_manifest_uri: str,
        task_kind: str,
        memory_mb: int | None,
        enqueued_at: str | None = None,
    ) -> bool:
        registration = AsyncTaskAttemptRegistration(
            job_id=job_id,
            stage_id=stage_id,
            task_id=task_id,
            attempt=attempt,
            task_manifest_uri=task_manifest_uri,
            task_kind=task_kind,
            memory_mb=memory_mb,
            enqueued_at=enqueued_at,
        )
        try:
            self.table.put_item(
                Item=self._task_attempt_item(registration),
                ConditionExpression="attribute_not_exists(pk) AND attribute_not_exists(sk)",
            )
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                return False
            raise

    def register_initial_task_attempts(self, attempts: list[AsyncTaskAttemptRegistration]) -> None:
        """Batch initial submit attempt rows after the job/stage conditional writes.

        BatchWriteItem has no per-item condition, so this method is only for the
        initial submit path after create_job/create_stage have established a
        unique job id. Retry/rescue paths keep register_task_attempt().
        """

        for offset in range(0, len(attempts), 25):
            chunk = attempts[offset : offset + 25]
            request_items = {
                self.table_name: [
                    {"PutRequest": {"Item": _ddb_item(self._task_attempt_item(attempt))}} for attempt in chunk
                ]
            }
            for retry in range(_DDB_COMMIT_MAX_ATTEMPTS):
                try:
                    response = self.client.batch_write_item(RequestItems=request_items)
                except ClientError as exc:
                    if exc.response.get("Error", {}).get("Code") == "AccessDeniedException":
                        for attempt in attempts:
                            self.register_task_attempt(**attempt.to_kwargs())
                        return
                    raise
                unprocessed = response.get("UnprocessedItems", {}).get(self.table_name, [])
                if not unprocessed:
                    break
                request_items = {self.table_name: unprocessed}
                if retry + 1 < _DDB_COMMIT_MAX_ATTEMPTS:
                    sleep(0.025 * (2**retry))
            else:
                raise RuntimeError("DynamoDB initial task attempt batch write retry loop exhausted")

    def mark_task_attempt_started(
        self,
        *,
        job_id: str,
        stage_id: str,
        task_id: str,
        attempt: int,
        task_manifest_uri: str,
        task_kind: str,
        memory_mb: int | None,
        invocation_id: str | None,
        started_at: str | None = None,
    ) -> None:
        now = started_at or _utc_now()
        self.table.update_item(
            Key={"pk": self._pk(job_id), "sk": f"ATTEMPT#{stage_id}#{task_id}#{int(attempt):04d}"},
            UpdateExpression=(
                "SET job_id = :job_id, stage_id = :stage_id, task_id = :task_id, attempt = :attempt, "
                "#status = :running, task_manifest_uri = :uri, task_kind = :kind, "
                "memory_mb = :memory_mb, invocation_id = :invocation_id, started_at = :started_at, updated_at = :updated_at"
            ),
            ExpressionAttributeNames={"#status": "status"},
            ExpressionAttributeValues={
                ":job_id": job_id,
                ":stage_id": stage_id,
                ":task_id": task_id,
                ":attempt": int(attempt),
                ":running": "running",
                ":uri": task_manifest_uri,
                ":kind": task_kind,
                ":memory_mb": None if memory_mb is None else int(memory_mb),
                ":invocation_id": invocation_id,
                ":started_at": now,
                ":updated_at": now,
            },
        )

    def mark_task_attempt_rescued(
        self,
        *,
        job_id: str,
        stage_id: str,
        task_id: str,
        attempt: int,
        rescued_to_memory_mb: int,
        rescue_task_manifest_uri: str,
        reason: dict[str, Any],
        updated_at: str | None = None,
    ) -> None:
        now = updated_at or _utc_now()
        self.table.update_item(
            Key={"pk": self._pk(job_id), "sk": f"ATTEMPT#{stage_id}#{task_id}#{int(attempt):04d}"},
            UpdateExpression=(
                "SET #status = :rescued, rescued_to_memory_mb = :memory_mb, "
                "rescue_task_manifest_uri = :uri, rescue_reason_json = :reason, updated_at = :updated_at"
            ),
            ExpressionAttributeNames={"#status": "status"},
            ExpressionAttributeValues={
                ":rescued": "rescued",
                ":memory_mb": int(rescued_to_memory_mb),
                ":uri": rescue_task_manifest_uri,
                ":reason": _json_dumps(reason),
                ":updated_at": now,
            },
        )

    def list_task_attempts(self, *, job_id: str, stage_id: str) -> list[dict[str, Any]]:
        query_kwargs = {
            "KeyConditionExpression": "pk = :pk AND begins_with(sk, :attempt_prefix)",
            "ExpressionAttributeValues": {
                ":pk": self._pk(job_id),
                ":attempt_prefix": f"ATTEMPT#{stage_id}#",
            },
            "ConsistentRead": True,
        }
        records: list[dict[str, Any]] = []
        while True:
            response = self.table.query(**query_kwargs)
            for item in response.get("Items", []):
                record = dict(item)
                reason_json = record.pop("rescue_reason_json", None)
                if reason_json:
                    record["rescue_reason"] = _json_loads(reason_json)
                records.append(record)
            last_key = response.get("LastEvaluatedKey")
            if not last_key:
                break
            query_kwargs["ExclusiveStartKey"] = last_key
        return sorted(records, key=lambda item: (str(item["task_id"]), int(item["attempt"])))

    def get_stage(self, *, job_id: str, stage_id: str) -> dict[str, Any]:
        item = self.table.get_item(
            Key={"pk": self._pk(job_id), "sk": f"STAGE#{stage_id}"},
            ConsistentRead=True,
        ).get("Item")
        if item is None:
            raise KeyError(f"Stage not found: {job_id}/{stage_id}")
        return dict(item)

    def mark_next_stage_scheduled_once(self, *, job_id: str, stage_id: str) -> bool:
        try:
            self.table.update_item(
                Key={"pk": self._pk(job_id), "sk": f"STAGE#{stage_id}"},
                UpdateExpression="SET scheduled_next_stage = :true, #status = :complete",
                ConditionExpression=(
                    "scheduled_next_stage = :false AND completed_task_count = expected_task_count AND #status <> :failed"
                ),
                ExpressionAttributeNames={"#status": "status"},
                ExpressionAttributeValues={
                    ":true": True,
                    ":false": False,
                    ":complete": "complete",
                    ":failed": "failed",
                },
            )
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                return False
            raise

    def list_task_commits(self, *, job_id: str, stage_id: str) -> list[dict[str, Any]]:
        query_kwargs = {
            "KeyConditionExpression": "pk = :pk AND begins_with(sk, :task_prefix)",
            "ExpressionAttributeValues": {
                ":pk": self._pk(job_id),
                ":task_prefix": f"TASK#{stage_id}#",
            },
            "ConsistentRead": True,
        }
        commits: list[dict[str, Any]] = []
        while True:
            response = self.table.query(**query_kwargs)
            for item in response.get("Items", []):
                commit = dict(item)
                commit["outputs"] = _json_loads(commit.pop("outputs_json"))
                commit["metrics"] = _json_loads(commit.pop("metrics_json"))
                error_json = commit.pop("error_json", None)
                if error_json:
                    commit["error"] = _json_loads(error_json)
                commits.append(commit)
            last_key = response.get("LastEvaluatedKey")
            if not last_key:
                break
            query_kwargs["ExclusiveStartKey"] = last_key
        return sorted(commits, key=lambda item: item["task_id"])

    def has_task_commit(self, *, job_id: str, stage_id: str, task_id: str) -> bool:
        item = self.table.get_item(
            Key={"pk": self._pk(job_id), "sk": f"TASK#{stage_id}#{task_id}"},
            ConsistentRead=True,
            ProjectionExpression="pk",
        ).get("Item")
        return item is not None

    def list_stages(self, *, job_id: str) -> list[dict[str, Any]]:
        query_kwargs = {
            "KeyConditionExpression": "pk = :pk AND begins_with(sk, :stage_prefix)",
            "ExpressionAttributeValues": {
                ":pk": self._pk(job_id),
                ":stage_prefix": "STAGE#",
            },
            "ConsistentRead": True,
        }
        stages: list[dict[str, Any]] = []
        while True:
            response = self.table.query(**query_kwargs)
            stages.extend(dict(item) for item in response.get("Items", []))
            last_key = response.get("LastEvaluatedKey")
            if not last_key:
                break
            query_kwargs["ExclusiveStartKey"] = last_key
        return sorted(stages, key=lambda item: item["stage_id"])

    def mark_job_complete(self, *, job_id: str, result_manifest_uri: str, final_results: dict[str, Any]) -> None:
        self.table.update_item(
            Key={"pk": self._pk(job_id), "sk": "JOB"},
            UpdateExpression=(
                "SET #status = :complete, result_manifest_uri = :uri, "
                "final_results_json = :final_results, updated_at = :updated_at"
            ),
            ExpressionAttributeNames={"#status": "status"},
            ExpressionAttributeValues={
                ":complete": "complete",
                ":uri": result_manifest_uri,
                ":final_results": _json_dumps(final_results),
                ":updated_at": _utc_now(),
            },
        )

    def get_job(self, *, job_id: str) -> dict[str, Any]:
        item = self.table.get_item(Key={"pk": self._pk(job_id), "sk": "JOB"}, ConsistentRead=True).get("Item")
        if item is None:
            raise KeyError(f"Job not found: {job_id}")
        job = dict(item)
        final_results_json = job.pop("final_results_json", None)
        if final_results_json:
            job["final_results"] = _json_loads(final_results_json)
        failure_error_json = job.pop("failure_error_json", None)
        if failure_error_json:
            job["failure_error"] = _json_loads(failure_error_json)
        return job


def _manifest_key(request: OlapQueryRequest, *parts: str) -> str:
    safe_parts = [_safe_part(part) for part in parts]
    return "/".join([request.exchange_prefix.rstrip("/"), request.query_id, "dag", *safe_parts])


def _request_with_runtime_plan(request: OlapQueryRequest) -> tuple[OlapQueryRequest, RuntimePlan]:
    from vivace_olap.lambda_exec.coordinator import _materialize_cohort_manifest

    request = _materialize_cohort_manifest(request)
    request = _request_with_stage_dag_certificate_options(request)
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    request, runtime_plan = _maybe_rewrite_stage_dag_request(request, runtime_plan)
    request = replace(request, runtime_plan=runtime_plan)
    return request, runtime_plan


def _stage_dag_requested(request: OlapQueryRequest) -> bool:
    options = request.query_options or {}
    return bool(options.get("custom_logical_plan_stage_dag"))


def _request_with_stage_dag_certificate_options(request: OlapQueryRequest) -> OlapQueryRequest:
    if request.logical_plan is None or not _stage_dag_requested(request):
        return request
    options = dict(request.query_options or {})
    options.setdefault("custom_logical_plan_global_barriers_supported", True)
    return OlapQueryRequest.from_dict({**request.to_dict(), "query_options": options})


def _logical_plan_from_stage_spec(plan_id: str, stage: Any) -> LogicalPlan:
    return LogicalPlan(
        plan_id=f"{plan_id}.{stage.stage_id}",
        nodes=stage.nodes,
        outputs=stage.outputs,
    )


def _runtime_plan_with_query_names(runtime_plan: RuntimePlan, query_names: tuple[str, ...]) -> RuntimePlan:
    return RuntimePlan(
        query_id=runtime_plan.query_id,
        exchange_prefix=runtime_plan.exchange_prefix,
        worker_tasks=tuple(replace(task, query_names=query_names) for task in runtime_plan.worker_tasks),
        merge_tasks=tuple(replace(task, query_names=query_names) for task in runtime_plan.merge_tasks),
        planner_reason=runtime_plan.planner_reason + " custom_logical_plan_stage_dag=stage0_barrier_output.",
        planner_decision={
            **runtime_plan.planner_decision,
            "custom_logical_plan_stage_dag": True,
            "stage_dag_worker_outputs": list(query_names),
        },
        coordinator_memory_mb=runtime_plan.coordinator_memory_mb,
        worker_memory_tiers_mb=runtime_plan.worker_memory_tiers_mb,
        merge_memory_tiers_mb=runtime_plan.merge_memory_tiers_mb,
    )


def _maybe_rewrite_stage_dag_request(
    request: OlapQueryRequest,
    runtime_plan: RuntimePlan,
) -> tuple[OlapQueryRequest, RuntimePlan]:
    if request.logical_plan is None or not _stage_dag_requested(request):
        return request, runtime_plan
    original_plan = logical_plan_from_dict(request.logical_plan)
    stage_plan = plan_fused_stage_dag(original_plan)
    if not stage_plan.requires_barrier:
        return request, runtime_plan
    if len(stage_plan.stages) != 2 or len(stage_plan.barriers) != 1:
        raise ValueError("custom logical-plan stage DAG currently supports exactly one barrier")

    stage0_plan = _logical_plan_from_stage_spec(original_plan.plan_id, stage_plan.stages[0])
    stage1_plan = _logical_plan_from_stage_spec(original_plan.plan_id, stage_plan.stages[1])
    stage0_payload = logical_plan_to_dict(stage0_plan)
    stage1_payload = logical_plan_to_dict(stage1_plan)
    options = dict(request.query_options or {})
    options["custom_logical_plan_stage_dag"] = {
        "enabled": True,
        "original_logical_plan": request.logical_plan,
        "stage_plan": stage_plan.to_dict(),
        "stage0_logical_plan": stage0_payload,
        "stage1_logical_plan": stage1_payload,
        "barrier_output_ids": list(stage_plan.stages[0].outputs),
        "final_output_ids": list(stage_plan.final_outputs),
    }
    options["custom_logical_plan_global_barriers_supported"] = True
    rewritten = OlapQueryRequest.from_dict(
        {
            **request.to_dict(),
            "logical_plan": stage0_payload,
            "query_options": options,
        }
    )
    rewritten_plan = _runtime_plan_with_query_names(runtime_plan, stage_plan.stages[0].outputs)
    return rewritten, rewritten_plan


_TASK_BUNDLE_DECISION_DROP_KEYS = (
    "pressure_table",
    "legacy_shadow_candidates",
    "measured_oracle_surface",
    "rejected_candidate_summary",
)


def _compact_planner_decision_for_tasks(decision: dict[str, Any] | None) -> dict[str, Any]:
    """Shrink planner_decision for per-task transport.

    The full decision (pressure table, full candidate surface, oracle summary)
    stays in plan.json for artifact analysis. Workers and reducers only read
    the scalar selection keys plus the selected candidate's merge_policy
    (``model_selected_merge_policy_from_plan``), so the bundle keeps the
    selected/current/model-selected candidates and drops the heavy payloads.
    """
    if not decision:
        return {}
    compact = {key: value for key, value in decision.items() if key not in _TASK_BUNDLE_DECISION_DROP_KEYS}
    candidates = decision.get("candidates")
    if isinstance(candidates, list):
        kept = [
            candidate
            for candidate in candidates
            if isinstance(candidate, dict)
            and (
                candidate.get("selected")
                or candidate.get("model_selected")
                or candidate.get("current_heuristic")
            )
        ]
        compact["candidates"] = kept
        if len(kept) < len(candidates):
            compact["task_bundle_candidates_compacted_from"] = len(candidates)
    return compact


def _request_payload_for_task_bundle(request: OlapQueryRequest) -> dict[str, Any]:
    payload = request.to_dict()
    runtime_plan_payload = payload.get("runtime_plan")
    if isinstance(runtime_plan_payload, dict):
        runtime_plan_payload = dict(runtime_plan_payload)
        runtime_plan_payload["planner_decision"] = _compact_planner_decision_for_tasks(
            runtime_plan_payload.get("planner_decision")
        )
        payload["runtime_plan"] = runtime_plan_payload
    return payload


def submit_worker_stage_job(
    request: OlapQueryRequest,
    *,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
    task_queue: AsyncTaskQueue,
) -> dict[str, Any]:
    submit_timings: dict[str, float] = {}
    started = perf_counter()
    request, runtime_plan = _request_with_runtime_plan(request)
    submit_timings["plan_s"] = perf_counter() - started
    started = perf_counter()
    request_uri = manifest_store.write_json(
        _manifest_key(request, "request.json"),
        request.to_dict(),
    )
    plan_uri = manifest_store.write_json(
        _manifest_key(request, "plan.json"),
        runtime_plan.to_dict(),
    )
    submit_timings["request_plan_manifest_s"] = perf_counter() - started
    started = perf_counter()
    job_store.create_job(
        job_id=request.query_id,
        request_manifest_uri=request_uri,
        plan_manifest_uri=plan_uri,
        expected_worker_count=len(runtime_plan.worker_tasks),
        has_merge_tasks=bool(runtime_plan.merge_tasks),
    )
    job_store.create_stage(
        job_id=request.query_id,
        stage_id=WORKER_STAGE_ID,
        expected_task_count=len(runtime_plan.worker_tasks),
    )
    submit_timings["job_stage_state_s"] = perf_counter() - started

    task_manifest_uris: dict[str, str] = {}
    output_descriptors = _output_descriptors(request, runtime_plan)
    registrations: list[AsyncTaskAttemptRegistration] = []
    messages: list[tuple[AsyncTaskMessage, int | None]] = []
    started = perf_counter()
    task_entries = {
        task.task_id: {
            "task_id": task.task_id,
            "attempt": task.attempt,
            "task_kind": "worker",
            "task": task.to_dict(),
        }
        for task in runtime_plan.worker_tasks
    }
    task_bundle_uri = manifest_store.write_json(
        _manifest_key(request, "tasks", f"{WORKER_STAGE_ID}.json"),
        {
            "job_id": request.query_id,
            "stage_id": WORKER_STAGE_ID,
            "task_kind": "worker",
            "outputs": output_descriptors,
            "request": _request_payload_for_task_bundle(request),
            "tasks": task_entries,
        },
    )
    for task in runtime_plan.worker_tasks:
        task_manifest_uri = task_bundle_uri
        task_manifest_uris[task.task_id] = task_manifest_uri
        registrations.append(
            AsyncTaskAttemptRegistration(
                job_id=request.query_id,
                stage_id=WORKER_STAGE_ID,
                task_id=task.task_id,
                attempt=task.attempt,
                task_manifest_uri=task_manifest_uri,
                task_kind="worker",
                memory_mb=task.memory_mb,
            )
        )
        messages.append(
            (
                AsyncTaskMessage(
                    job_id=request.query_id,
                    stage_id=WORKER_STAGE_ID,
                    task_id=task.task_id,
                    attempt=task.attempt,
                    task_manifest_uri=task_manifest_uri,
                ),
                task.memory_mb,
            )
        )
    submit_timings["task_manifest_s"] = perf_counter() - started
    started = perf_counter()
    job_store.register_initial_task_attempts(registrations)
    submit_timings["task_attempt_state_s"] = perf_counter() - started
    started = perf_counter()
    task_queue.enqueue_many(messages)
    submit_timings["task_enqueue_s"] = perf_counter() - started

    submit_timings["total_submit_internal_s"] = sum(submit_timings.values())

    return {
        "status": "submitted",
        "job_id": request.query_id,
        "stage_id": WORKER_STAGE_ID,
        "request_manifest_uri": request_uri,
        "plan_manifest_uri": plan_uri,
        "task_manifest_uris": task_manifest_uris,
        "worker_task_count": len(runtime_plan.worker_tasks),
        "merge_task_count": len(runtime_plan.merge_tasks),
        "submit_timings": submit_timings,
    }

def _raw_final_results_from_commits(commits: list[dict[str, Any]]) -> dict[str, Any]:
    if len(commits) != 1:
        return {}
    outputs = commits[0].get("outputs") or {}
    return {
        query_name: {
            "s3_uri": ref["uri"],
            "rows": ref["rows"],
            "bytes": ref["bytes"],
            "schema_hash": ref["schema_hash"],
            "format": ref.get("format", "parquet"),
        }
        for query_name, ref in outputs.items()
    }


def _single_worker_final_results_from_commits(
    request: OlapQueryRequest,
    commits: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(commits) != 1:
        return {}
    if request.logical_plan is not None:
        return _raw_final_results_from_commits(commits)

    from vivace_olap.core.config import resolve_dataset_spec_with_override, resolve_query_spec
    from vivace_olap.lambda_exec.io import write_final_dataframe
    from vivace_olap.lambda_exec.merge import merge_worker_responses
    from vivace_olap.lambda_exec.protocol import ExecutionResponse

    outputs = commits[0].get("outputs") or {}
    promoted_queries = (
        {
            query_name
            for query_name in set(request.queries) & {"q1", "q3_i", "q3_u", "q3_d"}
            if not key_domain_gate_requested(request, query_name)
        }
        if request.return_mode == "handle"
        else set()
    )
    final_results = {
        query_name: _final_result_from_exchange_ref(ref).to_dict()
        for query_name, ref in outputs.items()
        if query_name in promoted_queries
    }
    merge_queries = tuple(query_name for query_name in request.queries if query_name not in promoted_queries)
    if not merge_queries:
        return final_results

    response_result_names = set(merge_queries)
    for query_name in merge_queries:
        if key_domain_gate_requested(request, query_name):
            response_result_names.add(key_domain_gate_output_name(query_name))
    response_results = {
        query_name: {**ref, "transport": "exchange"}
        for query_name, ref in outputs.items()
        if query_name in response_result_names
    }
    dataset_spec = resolve_dataset_spec_with_override(request.dataset, dedup_data_path=request.cold_root_override)
    query_spec = resolve_query_spec(dataset_spec, request.query_spec)
    merged_results, _ = merge_worker_responses(
        [
            ExecutionResponse(
                protocol_version=request.protocol_version,
                status="ok",
                query_id=request.query_id,
                mode="worker",
                execution_backend=request.execution_backend,
                dataset=request.dataset,
                query_spec=request.query_spec,
                window_start=request.start,
                window_end=request.end,
                chunk_id=str(commits[0].get("task_id") or ""),
                metrics=commits[0].get("metrics") or {},
                results=response_results,
            )
        ],
        dataset_spec=dataset_spec,
        query_spec=query_spec,
        queries=merge_queries,
        request=request,
    )
    final_results.update(
        {
            query_name: write_final_dataframe(frame, request, query_name=query_name).to_dict()
            for query_name, frame in merged_results.items()
        }
    )
    return final_results


def _final_result_from_exchange_ref(ref: ExchangeRef | dict[str, Any]) -> FinalResultRef:
    exchange_ref = ref if isinstance(ref, ExchangeRef) else ExchangeRef.from_dict(ref)
    if exchange_ref.uri.startswith("s3://"):
        return FinalResultRef(
            s3_uri=exchange_ref.uri,
            rows=exchange_ref.rows,
            bytes=exchange_ref.bytes,
            schema_hash=exchange_ref.schema_hash,
            format=exchange_ref.format,
        )
    return FinalResultRef(
        s3_uri=f"local://{exchange_ref.uri}",
        local_uri=exchange_ref.uri,
        rows=exchange_ref.rows,
        bytes=exchange_ref.bytes,
        schema_hash=exchange_ref.schema_hash,
        format=exchange_ref.format,
    )


def _final_results_from_refs(refs_by_query: dict[str, ExchangeRef | dict[str, Any]]) -> dict[str, Any]:
    return {
        query_name: _final_result_from_exchange_ref(ref).to_dict()
        for query_name, ref in sorted(refs_by_query.items())
    }


def _manifest_final_result_from_refs(
    request: OlapQueryRequest,
    *,
    query_name: str,
    refs: list[ExchangeRef],
    manifest_store: JsonManifestStore,
) -> dict[str, Any]:
    manifest_uri = manifest_store.write_json(
        _manifest_key(request, "final", f"{query_name}_shards.json"),
        {
            "job_id": request.query_id,
            "query_name": query_name,
            "format": "exchange-shard-manifest",
            "physicalization": "interval_shard_manifest",
            "shard_count": len(refs),
            "rows": sum(ref.rows for ref in refs),
            "bytes": sum(ref.bytes for ref in refs),
            "schema_hashes": sorted({ref.schema_hash for ref in refs}),
            "shards": [ref.to_dict() for ref in refs],
            "created_at": _utc_now(),
        },
    )
    schema_hashes = sorted({ref.schema_hash for ref in refs})
    total_rows = sum(ref.rows for ref in refs)
    total_bytes = sum(ref.bytes for ref in refs)
    result = {
        "s3_uri": manifest_uri if manifest_uri.startswith("s3://") else f"local://{manifest_uri}",
        "rows": total_rows,
        "bytes": total_bytes,
        "schema_hash": schema_hashes[0] if len(schema_hashes) == 1 else "empty" if not schema_hashes else "mixed",
        "format": "manifest",
        "manifest_uri": manifest_uri,
        "physicalization": "interval_shard_manifest",
        "shard_count": len(refs),
    }
    if not manifest_uri.startswith("s3://"):
        result["local_uri"] = manifest_uri
    return result


def _workload_query_names(request: OlapQueryRequest, runtime_plan: RuntimePlan) -> tuple[str, ...]:
    if request.logical_plan is not None and runtime_plan.merge_tasks:
        return runtime_plan.merge_tasks[0].query_names
    if request.logical_plan is not None and runtime_plan.worker_tasks:
        return runtime_plan.worker_tasks[0].query_names
    return tuple(request.queries)


def _logical_output_nodes_by_id(request: OlapQueryRequest) -> dict[str, Any]:
    if request.logical_plan is None:
        return {}
    plan = logical_plan_from_dict(request.logical_plan)
    return {node.node_id: node for node in plan.output_nodes}


def _carrier_kind_for_output(request: OlapQueryRequest, output_id: str) -> str:
    output_node = _logical_output_nodes_by_id(request).get(output_id)
    if output_node is not None:
        if output_node.operator == "duration_aggregate":
            return "duration_partial"
        if output_node.operator == "count_timeline":
            return "count_delta"
        if output_node.operator.startswith("aligned_"):
            return "aligned"
        if output_node.operator in {"predicate_window", "boolean_window", "bind_value", "threshold_window"}:
            return "window"
        return str(output_node.output_type)
    if output_id == "q2":
        return "duration_partial"
    if output_id in {"q4", "aq_count"}:
        return "count_delta"
    if output_id.startswith("aq_"):
        return "aligned"
    if output_id in {"q1", "q3_i", "q3_u", "q3_d", "q5"} or is_key_domain_gate_output_name(output_id):
        return "window"
    return "unknown"


def _is_manifest_finalized_output(request: OlapQueryRequest, output_id: str) -> bool:
    options = request.query_options or {}
    if options.get("async_interval_manifest_finalization") is False:
        return False
    if key_domain_gate_requested(request, output_id):
        return False
    output_node = _logical_output_nodes_by_id(request).get(output_id)
    if output_node is not None:
        return output_node.operator in {"predicate_window", "boolean_window", "bind_value"}
    return _carrier_kind_for_output(request, output_id) == "window"


def _manifest_finalized_query_names(request: OlapQueryRequest, runtime_plan: RuntimePlan) -> tuple[str, ...]:
    return tuple(
        query_name
        for query_name in _workload_query_names(request, runtime_plan)
        if _is_manifest_finalized_output(request, query_name)
    )


def _reducer_query_names(request: OlapQueryRequest, runtime_plan: RuntimePlan) -> tuple[str, ...]:
    manifest_queries = set(_manifest_finalized_query_names(request, runtime_plan))
    return tuple(
        query_name
        for query_name in _workload_query_names(request, runtime_plan)
        if query_name not in manifest_queries
    )


def _output_descriptors(request: OlapQueryRequest, runtime_plan: RuntimePlan) -> list[dict[str, Any]]:
    manifest_outputs = set(_manifest_finalized_query_names(request, runtime_plan))
    return [
        {
            "output_id": output_id,
            "carrier_kind": _carrier_kind_for_output(request, output_id),
            "physicalization": "interval_shard_manifest" if output_id in manifest_outputs else "tree_reduce",
        }
        for output_id in _workload_query_names(request, runtime_plan)
    ]


def _reducer_stage_id(query_name: str, level: int) -> str:
    return f"{REDUCER_STAGE_PREFIX}-{_safe_part(query_name)}-l{level:02d}"


def _query_name_from_reducer_stage_id(stage_id: str) -> str | None:
    prefix = f"{REDUCER_STAGE_PREFIX}-"
    if not stage_id.startswith(prefix):
        return None
    tail = stage_id[len(prefix):]
    if "-l" not in tail:
        return None
    return tail.rsplit("-l", 1)[0]


def _merge_fan_in_for_request(request: OlapQueryRequest) -> int:
    options = request.query_options or {}
    explicit = options.get("tree_merge_fan_in")
    if explicit is not None:
        return max(2, int(explicit))
    return 4


def _merge_memory_mb_for_request(request: OlapQueryRequest) -> int:
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    if runtime_plan.merge_tasks:
        return int(runtime_plan.merge_tasks[0].memory_mb)
    return int(runtime_plan.merge_memory_tiers_mb[0]) if runtime_plan.merge_memory_tiers_mb else 5120


def _merge_batch_target_bytes(query_name: str, memory_mb: int) -> int:
    return merge_batch_target_bytes(query_name, memory_mb)


def _direct_merge_target_bytes(memory_mb: int) -> int:
    return direct_merge_target_bytes(memory_mb)


def _model_selected_merge_policy(request: OlapQueryRequest) -> str | None:
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    return model_selected_merge_policy_from_plan(runtime_plan)


def _direct_merge_enabled_for_refs(request: OlapQueryRequest, *, refs: list[ExchangeRef], memory_mb: int) -> bool:
    options = request.query_options or {}
    return direct_merge_enabled_for_ref_bytes(
        query_options=options,
        model_policy=_model_selected_merge_policy(request),
        ref_bytes=[int(ref.bytes or 0) for ref in refs],
        memory_mb=memory_mb,
    )


def _merge_batches_for_refs(request: OlapQueryRequest, *, query_name: str, refs: list[ExchangeRef]) -> list[list[ExchangeRef]]:
    if key_domain_gate_requested(request, query_name):
        return [refs] if refs else []
    fan_in = _merge_fan_in_for_request(request)
    memory_mb = _merge_memory_mb_for_request(request)
    if len(refs) > 1 and _direct_merge_enabled_for_refs(request, refs=refs, memory_mb=memory_mb):
        return [refs]
    return merge_batches_for_refs(
        refs,
        query_name=query_name,
        fan_in=fan_in,
        memory_mb=memory_mb,
        ref_bytes=lambda ref: int(ref.bytes or 0),
    )


def _refs_by_query_from_commits(commits: list[dict[str, Any]], *, query_name: str | None = None) -> dict[str, list[ExchangeRef]]:
    refs_by_query: dict[str, list[ExchangeRef]] = {}
    for commit in commits:
        for output_name, output_ref in (commit.get("outputs") or {}).items():
            if query_name is not None and output_name != query_name:
                continue
            refs_by_query.setdefault(output_name, []).append(ExchangeRef.from_dict(output_ref))
    for refs in refs_by_query.values():
        refs.sort(key=lambda ref: ref.task_id or ref.uri)
    return refs_by_query


def _write_task_manifest(
    request: OlapQueryRequest,
    *,
    manifest_store: JsonManifestStore,
    stage_id: str,
    task_id: str,
    attempt: int,
    task_kind: str,
    payload: dict[str, Any],
) -> str:
    return manifest_store.write_json(
        _manifest_key(request, "tasks", f"{stage_id}-{task_id}.json"),
        {
            "job_id": request.query_id,
            "stage_id": stage_id,
            "task_id": task_id,
            "attempt": attempt,
            "task_kind": task_kind,
            **payload,
        },
    )


def _read_task_manifest(
    message: AsyncTaskMessage,
    *,
    manifest_store: JsonManifestStore,
) -> dict[str, Any]:
    manifest = manifest_store.read_json(message.task_manifest_uri)
    task_entries = manifest.get("tasks")
    if not isinstance(task_entries, dict):
        return manifest
    entry = task_entries.get(message.task_id)
    if not isinstance(entry, dict):
        raise KeyError(f"Task {message.task_id} not found in task manifest bundle")
    task = TaskSpec.from_dict(entry["task"])
    base_request = OlapQueryRequest.from_dict(manifest["request"])
    task_request = base_request.with_task(task, mode=str(entry.get("task_kind") or manifest.get("task_kind") or task.kind))
    return {
        "job_id": manifest["job_id"],
        "stage_id": manifest["stage_id"],
        "task_id": message.task_id,
        "attempt": int(entry.get("attempt", message.attempt)),
        "task_kind": str(entry.get("task_kind") or manifest.get("task_kind") or task.kind),
        "outputs": manifest.get("outputs", []),
        "request": task_request.to_dict(),
    }


def _enqueue_task_manifest(
    message_queue: AsyncTaskQueue,
    *,
    job_store: AsyncJobStore | None = None,
    job_id: str,
    stage_id: str,
    task_id: str,
    task_manifest_uri: str,
    attempt: int = 0,
    memory_mb: int | None = None,
    task_kind: str = "worker",
) -> None:
    if job_store is not None:
        job_store.register_task_attempt(
            job_id=job_id,
            stage_id=stage_id,
            task_id=task_id,
            attempt=attempt,
            task_manifest_uri=task_manifest_uri,
            task_kind=task_kind,
            memory_mb=memory_mb,
        )
    message_queue.enqueue(
        AsyncTaskMessage(
            job_id=job_id,
            stage_id=stage_id,
            task_id=task_id,
            attempt=attempt,
            task_manifest_uri=task_manifest_uri,
        ),
        memory_mb=memory_mb,
    )


def _task_kind_from_manifest(task_manifest: dict[str, Any], request: OlapQueryRequest) -> str:
    task_kind = str(task_manifest.get("task_kind") or "")
    if task_kind:
        return task_kind
    if request.task is not None and request.task.kind == "merge":
        return "reducer"
    return "worker"


def _task_memory_tiers(request: OlapQueryRequest, task_kind: str) -> tuple[int, ...]:
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    if task_kind == "reducer":
        return tuple(sorted(set(int(value) for value in runtime_plan.merge_memory_tiers_mb)))
    if task_kind == "worker":
        return tuple(sorted(set(int(value) for value in runtime_plan.worker_memory_tiers_mb)))
    return ()


def _next_memory_tier(request: OlapQueryRequest, *, task_kind: str, current_memory_mb: int) -> int | None:
    for tier in _task_memory_tiers(request, task_kind):
        if int(tier) > int(current_memory_mb):
            return int(tier)
    return None


def _task_memory_mb(request: OlapQueryRequest) -> int:
    if request.task is not None:
        return int(request.task.memory_mb)
    return int(request.memory_budget_mb or 3072)


def _rescue_task_mode(task_kind: str) -> str:
    return "merge" if task_kind == "reducer" else "worker"


def _rescue_task_attempt(
    message: AsyncTaskMessage,
    *,
    task_manifest: dict[str, Any],
    request: OlapQueryRequest,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
    task_queue: AsyncTaskQueue,
    reason: dict[str, Any],
) -> dict[str, Any] | None:
    if request.task is None:
        return None
    task_kind = _task_kind_from_manifest(task_manifest, request)
    current_memory = _task_memory_mb(request)
    next_memory = _next_memory_tier(request, task_kind=task_kind, current_memory_mb=current_memory)
    if next_memory is None:
        return None
    next_attempt = int(message.attempt) + 1
    rescue_kind = _rescue_kind(reason)
    rescue_reason = {**reason, "rescue_kind": rescue_kind}
    next_task = replace(request.task, memory_mb=next_memory, attempt=next_attempt)
    next_request = request.with_task(next_task, mode=_rescue_task_mode(task_kind))
    next_manifest = {
        **task_manifest,
        "attempt": next_attempt,
        "request": next_request.to_dict(),
        "rescue": {
            "kind": rescue_kind,
            "label": rescue_kind,
            "from_attempt": int(message.attempt),
            "from_memory_mb": current_memory,
            "to_memory_mb": next_memory,
            "reason": rescue_reason,
            "rescued_at": _utc_now(),
        },
    }
    task_manifest_uri = manifest_store.write_json(
        _manifest_key(next_request, "tasks", f"{message.stage_id}-{message.task_id}-a{next_attempt:02d}.json"),
        next_manifest,
    )
    job_store.mark_task_attempt_rescued(
        job_id=message.job_id,
        stage_id=message.stage_id,
        task_id=message.task_id,
        attempt=message.attempt,
        rescued_to_memory_mb=next_memory,
        rescue_task_manifest_uri=task_manifest_uri,
        reason=rescue_reason,
    )
    _enqueue_task_manifest(
        task_queue,
        job_store=job_store,
        job_id=message.job_id,
        stage_id=message.stage_id,
        task_id=message.task_id,
        attempt=next_attempt,
        task_manifest_uri=task_manifest_uri,
        memory_mb=next_memory,
        task_kind=task_kind,
    )
    return {
        "status": "rescued",
        "job_id": message.job_id,
        "stage_id": message.stage_id,
        "task_id": message.task_id,
        "from_attempt": int(message.attempt),
        "to_attempt": next_attempt,
        "from_memory_mb": current_memory,
        "to_memory_mb": next_memory,
        "rescue_kind": rescue_kind,
        "reason": rescue_reason,
        "task_manifest_uri": task_manifest_uri,
    }


def _commit_async_task_error(
    message: AsyncTaskMessage,
    *,
    request: OlapQueryRequest,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
    invocation_id: str | None,
    task_kind: str,
    error: dict[str, Any],
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metrics_name = message.task_id
    if invocation_id:
        metrics_name = f"{message.task_id}-{_safe_part(invocation_id)}"
    metrics_payload = dict(metrics or {})
    metrics_ref = manifest_store.write_json(
        _manifest_key(request, "metrics", message.stage_id, f"{metrics_name}.json"),
        {
            "job_id": message.job_id,
            "stage_id": message.stage_id,
            "task_id": message.task_id,
            "task_kind": task_kind,
            "invocation_id": invocation_id,
            "status": "error",
            "metrics": metrics_payload,
            "error": error,
        },
    )
    commit = AsyncTaskCommit(
        job_id=message.job_id,
        stage_id=message.stage_id,
        task_id=message.task_id,
        attempt=message.attempt,
        status="error",
        outputs={},
        metrics_ref=metrics_ref,
        metrics=metrics_payload,
        error=error,
        committed_at=_utc_now(),
    )
    committed = job_store.commit_task_once(commit)
    return {
        "status": "error",
        "job_id": message.job_id,
        "stage_id": message.stage_id,
        "task_id": message.task_id,
        "committed": committed,
        "error": error,
    }


def _schedule_reducer_stage(
    request: OlapQueryRequest,
    *,
    query_name: str,
    refs: list[ExchangeRef],
    level: int,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
    task_queue: AsyncTaskQueue,
) -> dict[str, Any]:
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    if not runtime_plan.merge_tasks:
        raise ValueError("Reducer stage scheduling requires a runtime plan with merge tasks")
    if not refs:
        return {"stage_id": None, "task_count": 0, "query_name": query_name, "level": level}

    stage_id = _reducer_stage_id(query_name, level)
    if len(refs) == 1:
        batches = [refs]
    else:
        batches = _merge_batches_for_refs(request, query_name=query_name, refs=refs)
    created = job_store.create_stage_once(
        job_id=request.query_id,
        stage_id=stage_id,
        expected_task_count=len(batches),
    )
    if not created:
        existing = job_store.get_stage(job_id=request.query_id, stage_id=stage_id)
        if bool(existing.get("scheduled_next_stage")):
            return {"stage_id": stage_id, "task_count": 0, "query_name": query_name, "level": level, "created": False}

    merge_template = runtime_plan.merge_tasks[0]
    memory_mb = _merge_memory_mb_for_request(request)
    for batch_number, batch in enumerate(batches):
        task_id = (
            f"m{level:02d}-{query_name}-{batch_number:04d}-final"
            if len(batches) == 1
            else f"m{level:02d}-{query_name}-{batch_number:04d}"
        )
        merge_task = replace(
            merge_template,
            task_id=task_id,
            query_names=(query_name,),
            inputs=tuple(batch),
            memory_mb=memory_mb,
        )
        merge_request = request.with_task(merge_task, mode="merge")
        task_manifest_uri = _write_task_manifest(
            request,
            manifest_store=manifest_store,
            stage_id=stage_id,
            task_id=task_id,
            attempt=merge_task.attempt,
            task_kind="reducer",
            payload={
                "query_name": query_name,
                "output_id": query_name,
                "carrier_kind": _carrier_kind_for_output(request, query_name),
                "physicalization": "tree_reduce",
                "level": level,
                "request": merge_request.to_dict(),
            },
        )
        _enqueue_task_manifest(
            task_queue,
            job_store=job_store,
            job_id=request.query_id,
            stage_id=stage_id,
            task_id=task_id,
            attempt=merge_task.attempt,
            task_manifest_uri=task_manifest_uri,
            memory_mb=merge_task.memory_mb,
            task_kind="reducer",
        )
    return {
        "stage_id": stage_id,
        "task_count": len(batches),
        "query_name": query_name,
        "level": level,
        "created": created,
    }


def _execute_reducer_stage_inline(
    request: OlapQueryRequest,
    *,
    query_name: str,
    refs: list[ExchangeRef],
    level: int,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
) -> dict[str, Any]:
    """Run a single direct-merge reducer batch in-process and commit it.

    This collapses the worker -> reducer SQS hop for direct-merge-eligible
    carriers: the worker that closes the worker stage merges all shards itself
    using the identical merge law (run_merge_task_request) and commits the
    result, so no separate reducer Lambda invocation/barrier is needed. The
    merge computation and output are byte-identical to the SQS reducer path; only
    the execution location differs.
    """
    from vivace_olap.lambda_exec.merge_handler import run_merge_task_request

    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    if not runtime_plan.merge_tasks:
        raise ValueError("Inline reducer execution requires a runtime plan with merge tasks")
    stage_id = _reducer_stage_id(query_name, level)
    created = job_store.create_stage_once(
        job_id=request.query_id,
        stage_id=stage_id,
        expected_task_count=1,
    )
    if not created:
        existing = job_store.get_stage(job_id=request.query_id, stage_id=stage_id)
        if bool(existing.get("scheduled_next_stage")) or int(existing.get("completed_task_count", 0)) >= 1:
            return {"stage_id": stage_id, "task_count": 0, "query_name": query_name, "level": level, "created": False, "inlined": True}

    merge_template = runtime_plan.merge_tasks[0]
    memory_mb = _merge_memory_mb_for_request(request)
    task_id = f"m{level:02d}-{query_name}-0000-final"
    merge_task = replace(
        merge_template,
        task_id=task_id,
        query_names=(query_name,),
        inputs=tuple(refs),
        memory_mb=memory_mb,
    )
    merge_request = request.with_task(merge_task, mode="merge")
    job_store.mark_task_attempt_started(
        job_id=request.query_id,
        stage_id=stage_id,
        task_id=task_id,
        attempt=merge_task.attempt,
        task_manifest_uri="",
        task_kind="reducer",
        memory_mb=memory_mb,
        invocation_id=None,
    )
    inline_t0 = perf_counter()
    result = run_merge_task_request(merge_request)
    result.metrics["async_task_wall_s"] = perf_counter() - inline_t0
    result.metrics["inline_direct_merge"] = True
    metrics_ref = manifest_store.write_json(
        _manifest_key(request, "metrics", stage_id, f"{task_id}.json"),
        {
            "job_id": request.query_id,
            "stage_id": stage_id,
            "task_id": task_id,
            "task_kind": "reducer",
            "physicalization": "inline_direct_merge",
            "status": result.status,
            "metrics": result.metrics,
            "error": result.error,
        },
    )
    commit = AsyncTaskCommit(
        job_id=request.query_id,
        stage_id=stage_id,
        task_id=task_id,
        attempt=merge_task.attempt,
        status=result.status,
        outputs=result.outputs,
        metrics_ref=metrics_ref,
        metrics=result.metrics,
        error=result.error,
        committed_at=_utc_now(),
    )
    job_store.commit_task_once(commit)
    job_store.mark_next_stage_scheduled_once(job_id=request.query_id, stage_id=stage_id)
    return {
        "stage_id": stage_id,
        "task_count": 1,
        "query_name": query_name,
        "level": level,
        "created": created,
        "inlined": True,
    }


def _reducer_query_is_inline_eligible(
    request: OlapQueryRequest,
    *,
    query_name: str,
    refs: list[ExchangeRef],
) -> bool:
    """A reducer query collapses to a single inline merge when its carrier shards
    form one direct-merge batch (len==1 trivially, or direct_single_merge budget)."""
    if not refs:
        return False
    if len(refs) == 1:
        return True
    return len(_merge_batches_for_refs(request, query_name=query_name, refs=refs)) == 1


def _inline_direct_merge_enabled(request: OlapQueryRequest) -> bool:
    """Whether a single direct-merge batch runs in-process at worker completion
    instead of via a dedicated reducer task.

    Default is off: the dedicated reducer (one SQS hop, its own process at the
    planned merge memory tier) collapses the merge tree to a single level via
    ``direct_single_merge`` already, and warm measurement showed inlining the
    merge onto the last worker is neutral for light carriers and slightly worse
    for heavy union/difference merges (the merge serializes after the worker's
    own compute). Opt in per request with ``query_options.inline_direct_merge``.
    """
    options = request.query_options or {}
    return bool(options.get("inline_direct_merge", False))


def _schedule_initial_reducer_stages(
    request: OlapQueryRequest,
    *,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
    task_queue: AsyncTaskQueue,
    inline_direct_merge: bool | None = None,
) -> list[dict[str, Any]]:
    if inline_direct_merge is None:
        inline_direct_merge = _inline_direct_merge_enabled(request)
    worker_commits = job_store.list_task_commits(job_id=request.query_id, stage_id=WORKER_STAGE_ID)
    refs_by_query = _refs_by_query_from_commits(worker_commits)
    scheduled = []
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    for query_name in _reducer_query_names(request, runtime_plan):
        refs = refs_by_query.get(query_name, [])
        if key_domain_gate_requested(request, query_name):
            refs = [*refs, *refs_by_query.get(key_domain_gate_output_name(query_name), [])]
        if inline_direct_merge and _reducer_query_is_inline_eligible(request, query_name=query_name, refs=refs):
            scheduled.append(
                _execute_reducer_stage_inline(
                    request,
                    query_name=query_name,
                    refs=refs,
                    level=0,
                    manifest_store=manifest_store,
                    job_store=job_store,
                )
            )
        else:
            scheduled.append(
                _schedule_reducer_stage(
                    request,
                    query_name=query_name,
                    refs=refs,
                    level=0,
                    manifest_store=manifest_store,
                    job_store=job_store,
                    task_queue=task_queue,
                )
            )
    return scheduled


def _manifest_final_results_from_worker_stage(
    request: OlapQueryRequest,
    *,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
) -> dict[str, Any]:
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    manifest_queries = _manifest_finalized_query_names(request, runtime_plan)
    if not manifest_queries:
        return {}
    worker_stage = job_store.get_stage(job_id=request.query_id, stage_id=WORKER_STAGE_ID)
    if int(worker_stage.get("completed_task_count", 0)) != int(worker_stage.get("expected_task_count", 0)):
        return {}
    worker_commits = job_store.list_task_commits(job_id=request.query_id, stage_id=WORKER_STAGE_ID)
    refs_by_query = _refs_by_query_from_commits(worker_commits)
    return {
        query_name: _manifest_final_result_from_refs(
            request,
            query_name=query_name,
            refs=refs_by_query.get(query_name, []),
            manifest_store=manifest_store,
        )
        for query_name in manifest_queries
    }


def _final_query_refs_from_reducer_stages(
    request: OlapQueryRequest,
    *,
    job_store: AsyncJobStore,
) -> dict[str, ExchangeRef]:
    final_refs: dict[str, ExchangeRef] = {}
    stages = job_store.list_stages(job_id=request.query_id)
    for stage in stages:
        stage_id = str(stage.get("stage_id") or "")
        query_name = _query_name_from_reducer_stage_id(stage_id)
        if query_name is None:
            continue
        if int(stage.get("completed_task_count", 0)) != int(stage.get("expected_task_count", 0)):
            continue
        commits = job_store.list_task_commits(job_id=request.query_id, stage_id=stage_id)
        if len(commits) != 1:
            continue
        commit = commits[0]
        if not str(commit.get("task_id", "")).endswith("-final"):
            continue
        outputs = commit.get("outputs") or {}
        if query_name in outputs:
            final_refs[query_name] = ExchangeRef.from_dict(outputs[query_name])
    return final_refs


def _stage_dag_metadata(request: OlapQueryRequest) -> dict[str, Any] | None:
    options = request.query_options or {}
    payload = options.get("custom_logical_plan_stage_dag")
    if not isinstance(payload, dict) or not payload.get("enabled"):
        return None
    return payload


def _stage_dag_final_results_from_reducer_refs(
    request: OlapQueryRequest,
    *,
    reducer_refs: dict[str, ExchangeRef],
) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = _stage_dag_metadata(request)
    if metadata is None:
        return {}, {}
    from vivace_olap.lambda_exec.io import read_exchange_dataframe, write_final_dataframe
    from vivace_olap.planner.execution import execute_same_base_stage

    stage1_plan = logical_plan_from_dict(metadata["stage1_logical_plan"])
    stage_plan = metadata.get("stage_plan") if isinstance(metadata.get("stage_plan"), dict) else {}
    barriers = stage_plan.get("barriers") if isinstance(stage_plan.get("barriers"), list) else []
    if len(barriers) != 1:
        raise ValueError("custom logical-plan stage DAG finalization requires exactly one barrier")
    barrier_output_id = str(barriers[0]["output_node_id"])
    ref = reducer_refs.get(barrier_output_id)
    if ref is None:
        return {}, {"missing_barrier_output": barrier_output_id}
    input_frame = read_exchange_dataframe(ref)
    group_columns = stage1_plan.nodes[0].group_columns
    pk_columns = [group_columns[0]] if group_columns else []
    started = perf_counter()
    execution = execute_same_base_stage(input_frame, stage1_plan, pk_columns=pk_columns)
    final_results = {
        output_id: write_final_dataframe(frame, request, query_name=output_id).to_dict()
        for output_id, frame in execution.outputs.items()
    }
    metrics = {
        "mode": "custom_logical_plan_stage_dag_inline_finalizer",
        "barrier_output_id": barrier_output_id,
        "input_rows": input_frame.height,
        "input_bytes": ref.bytes,
        "output_rows": {name: frame.height for name, frame in execution.outputs.items()},
        "output_bytes": {name: result.get("bytes", 0) for name, result in final_results.items()},
        "stage_elapsed_s": perf_counter() - started,
    }
    return final_results, metrics


def _maybe_schedule_finalizer(
    request: OlapQueryRequest,
    *,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
    task_queue: AsyncTaskQueue,
) -> dict[str, Any]:
    runtime_plan = request.runtime_plan or build_runtime_plan(request)
    stage_dag_metadata = _stage_dag_metadata(request)
    required_queries = (
        tuple(str(output_id) for output_id in stage_dag_metadata.get("final_output_ids", ()))
        if stage_dag_metadata is not None
        else _workload_query_names(request, runtime_plan)
    )
    reducer_refs = _final_query_refs_from_reducer_stages(request, job_store=job_store)
    stage_dag_metrics: dict[str, Any] = {}
    if stage_dag_metadata is not None:
        reducer_final_results, stage_dag_metrics = _stage_dag_final_results_from_reducer_refs(
            request,
            reducer_refs=reducer_refs,
        )
        manifest_final_results = {}
    else:
        reducer_final_results = _final_results_from_refs(reducer_refs)
        manifest_final_results = _manifest_final_results_from_worker_stage(
            request,
            manifest_store=manifest_store,
            job_store=job_store,
        )
    final_results = {**manifest_final_results, **reducer_final_results}
    missing = [query_name for query_name in required_queries if query_name not in final_results]
    if missing:
        return {"scheduled": False, "missing": missing}
    created = job_store.create_stage_once(
        job_id=request.query_id,
        stage_id=FINALIZER_STAGE_ID,
        expected_task_count=0,
    )
    if not created:
        job = job_store.get_job(job_id=request.query_id)
        if job.get("status") == "complete" and job.get("result_manifest_uri"):
            return {
                "scheduled": False,
                "missing": [],
                "already_scheduled": True,
                "result_manifest_uri": job.get("result_manifest_uri"),
                "final_results": job.get("final_results", {}),
            }
        job_store.get_stage(job_id=request.query_id, stage_id=FINALIZER_STAGE_ID)

    task_commits = [
        commit
        for stage in job_store.list_stages(job_id=request.query_id)
        for commit in job_store.list_task_commits(job_id=request.query_id, stage_id=str(stage["stage_id"]))
    ]
    result_manifest_uri = manifest_store.write_json(
        _manifest_key(request, "result_manifest.json"),
        {
            "job_id": request.query_id,
            "status": "complete",
            "stage_id": FINALIZER_STAGE_ID,
            "completion_mode": "scheduler_inline_finalization",
            "final_results": final_results,
            "stage_dag_metrics": stage_dag_metrics,
            "task_commits": task_commits,
            "completed_at": _utc_now(),
        },
    )
    job_store.mark_job_complete(
        job_id=request.query_id,
        result_manifest_uri=result_manifest_uri,
        final_results=final_results,
    )
    job_store.mark_next_stage_scheduled_once(job_id=request.query_id, stage_id=FINALIZER_STAGE_ID)
    return {
        "scheduled": False,
        "missing": [],
        "completed_inline": True,
        "repaired": not created,
        "result_manifest_uri": result_manifest_uri,
        "final_results": final_results,
        "stage_dag_metrics": stage_dag_metrics,
    }


def run_async_worker_message(
    message: AsyncTaskMessage,
    *,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
    task_queue: AsyncTaskQueue | None = None,
    invocation_id: str | None = None,
    task_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from vivace_olap.lambda_exec.worker_handler import run_task_request

    task_started = perf_counter()
    if task_manifest is None:
        task_manifest = _read_task_manifest(message, manifest_store=manifest_store)
    request = OlapQueryRequest.from_dict(task_manifest["request"])
    task_kind = _task_kind_from_manifest(task_manifest, request)
    job_store.mark_task_attempt_started(
        job_id=message.job_id,
        stage_id=message.stage_id,
        task_id=message.task_id,
        attempt=message.attempt,
        task_manifest_uri=message.task_manifest_uri,
        task_kind=task_kind,
        memory_mb=_task_memory_mb(request),
        invocation_id=invocation_id,
    )
    try:
        result = run_task_request(request)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        return _commit_async_task_error(
            message,
            request=request,
            manifest_store=manifest_store,
            job_store=job_store,
            invocation_id=invocation_id,
            task_kind=task_kind,
            error=error,
            metrics={"async_task_wall_s": perf_counter() - task_started},
        )
    result.metrics["async_task_wall_s"] = perf_counter() - task_started
    if result.status != "ok" and _is_escalatable_error(result.error) and task_queue is not None:
        rescued = _rescue_task_attempt(
            message,
            task_manifest=task_manifest,
            request=request,
            manifest_store=manifest_store,
            job_store=job_store,
            task_queue=task_queue,
            reason={"type": "soft_task_failure", "error": result.error},
        )
        if rescued is not None:
            return rescued
    metrics_name = message.task_id
    if invocation_id:
        metrics_name = f"{message.task_id}-{_safe_part(invocation_id)}"
    metrics_ref = manifest_store.write_json(
        _manifest_key(request, "metrics", message.stage_id, f"{metrics_name}.json"),
        {
            "job_id": message.job_id,
            "stage_id": message.stage_id,
            "task_id": message.task_id,
            "invocation_id": invocation_id,
            "status": result.status,
            "metrics": result.metrics,
            "error": result.error,
        },
    )
    commit = AsyncTaskCommit(
        job_id=message.job_id,
        stage_id=message.stage_id,
        task_id=message.task_id,
        attempt=message.attempt,
        status=result.status,
        outputs=result.outputs,
        metrics_ref=metrics_ref,
        metrics=result.metrics,
        error=result.error,
        committed_at=_utc_now(),
    )
    committed = job_store.commit_task_once(commit)
    stage = job_store.get_stage(job_id=message.job_id, stage_id=message.stage_id)
    scheduled_next_stage = False
    scheduled_reducer_stages: list[dict[str, Any]] = []
    scheduled_finalizer: dict[str, Any] | None = None
    result_manifest_uri = None
    final_results: dict[str, Any] = {}
    stage_complete = int(stage["completed_task_count"]) == int(stage["expected_task_count"])
    if stage_complete and not bool(stage.get("scheduled_next_stage")):
        runtime_plan = request.runtime_plan or build_runtime_plan(request)
        if runtime_plan.merge_tasks:
            if task_queue is None:
                raise ValueError("async DAG worker completion requires task_queue to schedule reducer stages")
            scheduled_reducer_stages = _schedule_initial_reducer_stages(
                request,
                manifest_store=manifest_store,
                job_store=job_store,
                task_queue=task_queue,
            )
            pending_sqs_reducers = any(
                not stage_info.get("inlined") and int(stage_info.get("task_count", 0) or 0) > 0
                for stage_info in scheduled_reducer_stages
            )
            if not pending_sqs_reducers:
                scheduled_finalizer = _maybe_schedule_finalizer(
                    request,
                    manifest_store=manifest_store,
                    job_store=job_store,
                    task_queue=task_queue,
                )
            scheduled_next_stage = job_store.mark_next_stage_scheduled_once(
                job_id=message.job_id,
                stage_id=message.stage_id,
            )
        else:
            commits = job_store.list_task_commits(job_id=message.job_id, stage_id=message.stage_id)
            final_results = _single_worker_final_results_from_commits(request, commits)
            result_manifest_uri = manifest_store.write_json(
                _manifest_key(request, "result_manifest.json"),
                {
                    "job_id": message.job_id,
                    "status": "complete",
                    "stage_id": message.stage_id,
                    "final_results": final_results,
                    "task_commits": commits,
                    "completed_at": _utc_now(),
                },
            )
            job_store.mark_job_complete(
                job_id=message.job_id,
                result_manifest_uri=result_manifest_uri,
                final_results=final_results,
            )
            scheduled_next_stage = job_store.mark_next_stage_scheduled_once(
                job_id=message.job_id,
                stage_id=message.stage_id,
            )
    return {
        "status": "ok",
        "job_id": message.job_id,
        "stage_id": message.stage_id,
        "task_id": message.task_id,
        "committed": committed,
        "stage": job_store.get_stage(job_id=message.job_id, stage_id=message.stage_id),
        "scheduled_next_stage": scheduled_next_stage,
        "scheduled_reducer_stages": scheduled_reducer_stages,
        "scheduled_finalizer": scheduled_finalizer,
        "result_manifest_uri": result_manifest_uri,
        "final_results": final_results,
    }


def run_async_reducer_message(
    message: AsyncTaskMessage,
    *,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
    task_queue: AsyncTaskQueue | None = None,
    invocation_id: str | None = None,
    task_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from vivace_olap.lambda_exec.merge_handler import run_merge_task_request

    task_started = perf_counter()
    if task_manifest is None:
        task_manifest = _read_task_manifest(message, manifest_store=manifest_store)
    request = OlapQueryRequest.from_dict(task_manifest["request"])
    task_kind = _task_kind_from_manifest(task_manifest, request)
    query_name = str(task_manifest["query_name"])
    level = int(task_manifest.get("level", 0))
    job_store.mark_task_attempt_started(
        job_id=message.job_id,
        stage_id=message.stage_id,
        task_id=message.task_id,
        attempt=message.attempt,
        task_manifest_uri=message.task_manifest_uri,
        task_kind=task_kind,
        memory_mb=_task_memory_mb(request),
        invocation_id=invocation_id,
    )
    try:
        result = run_merge_task_request(request)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        return _commit_async_task_error(
            message,
            request=request,
            manifest_store=manifest_store,
            job_store=job_store,
            invocation_id=invocation_id,
            task_kind=task_kind,
            error=error,
            metrics={"async_task_wall_s": perf_counter() - task_started},
        )
    result.metrics["async_task_wall_s"] = perf_counter() - task_started
    if result.status != "ok" and _is_escalatable_error(result.error) and task_queue is not None:
        rescued = _rescue_task_attempt(
            message,
            task_manifest=task_manifest,
            request=request,
            manifest_store=manifest_store,
            job_store=job_store,
            task_queue=task_queue,
            reason={"type": "soft_task_failure", "error": result.error},
        )
        if rescued is not None:
            return rescued
    metrics_name = message.task_id
    if invocation_id:
        metrics_name = f"{message.task_id}-{_safe_part(invocation_id)}"
    metrics_ref = manifest_store.write_json(
        _manifest_key(request, "metrics", message.stage_id, f"{metrics_name}.json"),
        {
            "job_id": message.job_id,
            "stage_id": message.stage_id,
            "task_id": message.task_id,
            "task_kind": "reducer",
            "invocation_id": invocation_id,
            "status": result.status,
            "metrics": result.metrics,
            "error": result.error,
        },
    )
    commit = AsyncTaskCommit(
        job_id=message.job_id,
        stage_id=message.stage_id,
        task_id=message.task_id,
        attempt=message.attempt,
        status=result.status,
        outputs=result.outputs,
        metrics_ref=metrics_ref,
        metrics=result.metrics,
        error=result.error,
        committed_at=_utc_now(),
    )
    committed = job_store.commit_task_once(commit)
    stage = job_store.get_stage(job_id=message.job_id, stage_id=message.stage_id)
    scheduled_next_stage = False
    scheduled_reducer_stage: dict[str, Any] | None = None
    scheduled_finalizer: dict[str, Any] | None = None
    stage_complete = int(stage["completed_task_count"]) == int(stage["expected_task_count"])
    if stage_complete and not bool(stage.get("scheduled_next_stage")):
        commits = job_store.list_task_commits(job_id=message.job_id, stage_id=message.stage_id)
        refs = _refs_by_query_from_commits(commits, query_name=query_name).get(query_name, [])
        if len(refs) > 1:
            if task_queue is None:
                raise ValueError("async DAG reducer completion requires task_queue to schedule the next reducer stage")
            scheduled_reducer_stage = _schedule_reducer_stage(
                request,
                query_name=query_name,
                refs=refs,
                level=level + 1,
                manifest_store=manifest_store,
                job_store=job_store,
                task_queue=task_queue,
            )
        elif len(refs) == 1:
            if task_queue is None:
                raise ValueError("async DAG reducer completion requires task_queue to schedule finalizer")
            scheduled_finalizer = _maybe_schedule_finalizer(
                request,
                manifest_store=manifest_store,
                job_store=job_store,
                task_queue=task_queue,
            )
        scheduled_next_stage = job_store.mark_next_stage_scheduled_once(
            job_id=message.job_id,
            stage_id=message.stage_id,
        )
    return {
        "status": "ok",
        "job_id": message.job_id,
        "stage_id": message.stage_id,
        "task_id": message.task_id,
        "committed": committed,
        "stage": job_store.get_stage(job_id=message.job_id, stage_id=message.stage_id),
        "scheduled_next_stage": scheduled_next_stage,
        "scheduled_reducer_stage": scheduled_reducer_stage,
        "scheduled_finalizer": scheduled_finalizer,
    }


def run_async_finalizer_message(
    message: AsyncTaskMessage,
    *,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
    invocation_id: str | None = None,
    task_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    task_started = perf_counter()
    if task_manifest is None:
        task_manifest = _read_task_manifest(message, manifest_store=manifest_store)
    request = OlapQueryRequest.from_dict(task_manifest["request"])
    final_results = dict(task_manifest["final_results"])
    metrics_name = message.task_id
    if invocation_id:
        metrics_name = f"{message.task_id}-{_safe_part(invocation_id)}"
    metrics = {
        "final_result_count": len(final_results),
        "final_bytes": sum(int(ref.get("bytes", 0) or 0) for ref in final_results.values()),
        "final_rows": {name: int(ref.get("rows", 0) or 0) for name, ref in final_results.items()},
        "async_task_wall_s": perf_counter() - task_started,
    }
    metrics_ref = manifest_store.write_json(
        _manifest_key(request, "metrics", message.stage_id, f"{metrics_name}.json"),
        {
            "job_id": message.job_id,
            "stage_id": message.stage_id,
            "task_id": message.task_id,
            "task_kind": "finalizer",
            "invocation_id": invocation_id,
            "status": "ok",
            "metrics": metrics,
            "error": None,
        },
    )
    commit = AsyncTaskCommit(
        job_id=message.job_id,
        stage_id=message.stage_id,
        task_id=message.task_id,
        attempt=message.attempt,
        status="ok",
        outputs={},
        metrics_ref=metrics_ref,
        metrics=metrics,
        committed_at=_utc_now(),
    )
    committed = job_store.commit_task_once(commit)
    result_manifest_uri = None
    if committed:
        stage = job_store.get_stage(job_id=message.job_id, stage_id=message.stage_id)
        if int(stage["completed_task_count"]) == int(stage["expected_task_count"]):
            result_manifest_uri = manifest_store.write_json(
                _manifest_key(request, "result_manifest.json"),
                {
                    "job_id": message.job_id,
                    "status": "complete",
                    "stage_id": message.stage_id,
                    "final_results": final_results,
                    "task_commits": job_store.list_task_commits(job_id=message.job_id, stage_id=message.stage_id),
                    "completed_at": _utc_now(),
                },
            )
            job_store.mark_job_complete(
                job_id=message.job_id,
                result_manifest_uri=result_manifest_uri,
                final_results=final_results,
            )
            job_store.mark_next_stage_scheduled_once(job_id=message.job_id, stage_id=message.stage_id)
    else:
        job = job_store.get_job(job_id=message.job_id)
        if job.get("status") != "complete":
            stage = job_store.get_stage(job_id=message.job_id, stage_id=message.stage_id)
            if int(stage["completed_task_count"]) == int(stage["expected_task_count"]):
                result_manifest_uri = manifest_store.write_json(
                    _manifest_key(request, "result_manifest.json"),
                    {
                        "job_id": message.job_id,
                        "status": "complete",
                        "stage_id": message.stage_id,
                        "completion_mode": "finalizer_repair",
                        "final_results": final_results,
                        "task_commits": job_store.list_task_commits(job_id=message.job_id, stage_id=message.stage_id),
                        "completed_at": _utc_now(),
                    },
                )
                job_store.mark_job_complete(
                    job_id=message.job_id,
                    result_manifest_uri=result_manifest_uri,
                    final_results=final_results,
                )
                job_store.mark_next_stage_scheduled_once(job_id=message.job_id, stage_id=message.stage_id)
    return {
        "status": "ok",
        "job_id": message.job_id,
        "stage_id": message.stage_id,
        "task_id": message.task_id,
        "committed": committed,
        "stage": job_store.get_stage(job_id=message.job_id, stage_id=message.stage_id),
        "result_manifest_uri": result_manifest_uri,
        "final_results": final_results if committed else {},
    }


def run_async_task_message(
    message: AsyncTaskMessage,
    *,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
    task_queue: AsyncTaskQueue | None = None,
    invocation_id: str | None = None,
) -> dict[str, Any]:
    job = job_store.get_job(job_id=message.job_id)
    if job.get("status") in {"complete", "failed"}:
        return {
            "status": "skipped",
            "reason": "job_terminal",
            "job_id": message.job_id,
            "stage_id": message.stage_id,
            "task_id": message.task_id,
            "job_status": job.get("status"),
        }
    if job_store.has_task_commit(job_id=message.job_id, stage_id=message.stage_id, task_id=message.task_id):
        return {
            "status": "skipped",
            "reason": "task_already_committed",
            "job_id": message.job_id,
            "stage_id": message.stage_id,
            "task_id": message.task_id,
        }
    task_manifest = _read_task_manifest(message, manifest_store=manifest_store)
    task_kind = str(task_manifest.get("task_kind") or "")
    if not task_kind and isinstance(task_manifest.get("request"), dict):
        request_task = task_manifest["request"].get("task") or {}
        task_kind = str(request_task.get("kind") or "worker")
    if task_kind == "worker":
        return run_async_worker_message(
            message,
            manifest_store=manifest_store,
            job_store=job_store,
            task_queue=task_queue,
            invocation_id=invocation_id,
            task_manifest=task_manifest,
        )
    if task_kind == "reducer":
        return run_async_reducer_message(
            message,
            manifest_store=manifest_store,
            job_store=job_store,
            task_queue=task_queue,
            invocation_id=invocation_id,
            task_manifest=task_manifest,
        )
    if task_kind == "finalizer":
        return run_async_finalizer_message(
            message,
            manifest_store=manifest_store,
            job_store=job_store,
            invocation_id=invocation_id,
            task_manifest=task_manifest,
        )
    raise ValueError(f"Unsupported async DAG task kind: {task_kind}")


def _async_stale_task_seconds(request: OlapQueryRequest, override: float | None = None) -> float:
    if override is not None:
        return float(override)
    options = request.query_options or {}
    configured = options.get("async_task_stale_after_s") or os.environ.get("VIVACE_OLAP_ASYNC_DAG_STALE_TASK_S")
    if configured is None:
        return 120.0
    return max(1.0, float(configured))


def _latest_uncommitted_attempts(
    *,
    job_store: AsyncJobStore,
    job_id: str,
    stage_id: str,
) -> list[dict[str, Any]]:
    committed_task_ids = {
        str(commit["task_id"])
        for commit in job_store.list_task_commits(job_id=job_id, stage_id=stage_id)
    }
    latest: dict[str, dict[str, Any]] = {}
    for record in job_store.list_task_attempts(job_id=job_id, stage_id=stage_id):
        task_id = str(record["task_id"])
        if task_id in committed_task_ids:
            continue
        if task_id not in latest or int(record["attempt"]) > int(latest[task_id]["attempt"]):
            latest[task_id] = record
    return sorted(latest.values(), key=lambda item: str(item["task_id"]))


def _rescue_stalled_tasks(
    job_id: str,
    *,
    manifest_store: JsonManifestStore,
    job_store: AsyncJobStore,
    task_queue: AsyncTaskQueue,
    stale_after_s: float | None = None,
) -> list[dict[str, Any]]:
    job = job_store.get_job(job_id=job_id)
    if job.get("status") in {"complete", "failed"}:
        return []
    request = OlapQueryRequest.from_dict(manifest_store.read_json(str(job["request_manifest_uri"])))
    threshold_s = _async_stale_task_seconds(request, stale_after_s)
    actions: list[dict[str, Any]] = []
    for stage in job_store.list_stages(job_id=job_id):
        if stage.get("status") in {"complete", "failed"}:
            continue
        stage_id = str(stage["stage_id"])
        for record in _latest_uncommitted_attempts(job_store=job_store, job_id=job_id, stage_id=stage_id):
            record_status = str(record.get("status") or "")
            if record_status == "rescued":
                continue
            age_s = _seconds_since(record.get("started_at") or record.get("updated_at")) or 0.0
            if age_s < threshold_s:
                continue
            task_manifest = _read_task_manifest(
                AsyncTaskMessage(
                    job_id=job_id,
                    stage_id=stage_id,
                    task_id=str(record["task_id"]),
                    attempt=int(record["attempt"]),
                    task_manifest_uri=str(record["task_manifest_uri"]),
                ),
                manifest_store=manifest_store,
            )
            task_request = OlapQueryRequest.from_dict(task_manifest["request"])
            message = AsyncTaskMessage(
                job_id=job_id,
                stage_id=stage_id,
                task_id=str(record["task_id"]),
                attempt=int(record["attempt"]),
                task_manifest_uri=str(record["task_manifest_uri"]),
            )
            reason = {
                "type": "stale_task_attempt",
                "age_s": age_s,
                "threshold_s": threshold_s,
                "attempt_status": record_status,
            }
            rescued = _rescue_task_attempt(
                message,
                task_manifest=task_manifest,
                request=task_request,
                manifest_store=manifest_store,
                job_store=job_store,
                task_queue=task_queue,
                reason=reason,
            )
            if rescued is not None:
                actions.append(rescued)
                continue
            error = {
                "type": "AsyncTaskStalled",
                "message": (
                    f"Async DAG task {stage_id}/{record['task_id']} attempt {record['attempt']} "
                    f"stalled for {age_s:.3f}s with no higher memory tier available"
                ),
                "reason": reason,
            }
            metrics_ref = manifest_store.write_json(
                _manifest_key(task_request, "metrics", stage_id, f"{record['task_id']}-watchdog.json"),
                {
                    "job_id": job_id,
                    "stage_id": stage_id,
                    "task_id": record["task_id"],
                    "status": "error",
                    "metrics": {"async_watchdog_stale_s": age_s},
                    "error": error,
                },
            )
            committed = job_store.commit_task_once(
                AsyncTaskCommit(
                    job_id=job_id,
                    stage_id=stage_id,
                    task_id=str(record["task_id"]),
                    attempt=int(record["attempt"]),
                    status="error",
                    outputs={},
                    metrics_ref=metrics_ref,
                    metrics={"async_watchdog_stale_s": age_s},
                    error=error,
                    committed_at=_utc_now(),
                )
            )
            actions.append(
                {
                    "status": "failed",
                    "job_id": job_id,
                    "stage_id": stage_id,
                    "task_id": str(record["task_id"]),
                    "attempt": int(record["attempt"]),
                    "committed": committed,
                    "reason": reason,
                }
            )
    return actions


def status_response(
    job_id: str,
    *,
    job_store: AsyncJobStore,
    manifest_store: JsonManifestStore | None = None,
    task_queue: AsyncTaskQueue | None = None,
    stale_after_s: float | None = None,
) -> dict[str, Any]:
    watchdog_actions: list[dict[str, Any]] = []
    if manifest_store is not None and task_queue is not None:
        watchdog_actions = _rescue_stalled_tasks(
            job_id,
            manifest_store=manifest_store,
            job_store=job_store,
            task_queue=task_queue,
            stale_after_s=stale_after_s,
        )
    return {"status": "ok", "job": job_store.get_job(job_id=job_id), "watchdog_actions": watchdog_actions}


def status_wait_response(
    job_id: str,
    *,
    job_store: AsyncJobStore,
    manifest_store: JsonManifestStore | None = None,
    task_queue: AsyncTaskQueue | None = None,
    max_wait_s: float = 25.0,
    poll_interval_s: float = 0.05,
    rescue_interval_s: float = 4.0,
    stale_after_s: float | None = None,
) -> dict[str, Any]:
    """Block server-side until the job is terminal (or ``max_wait_s`` elapses).

    This is the coordinatorless long-poll: the client issues a single status
    call and the control-plane Lambda polls a cheap ``get_job`` GetItem until the
    job reaches ``complete``/``failed``, then returns immediately. It removes the
    client-side sleep quantization entirely and folds the stalled-task watchdog
    into a periodic check (``rescue_interval_s``) instead of running it on every
    client poll, so the common steady-state iteration is a single GetItem.

    ``timed_out`` is set when ``max_wait_s`` elapses before the job is terminal;
    the client then re-issues the call (rare for sub-``max_wait_s`` jobs).
    """
    started = perf_counter()
    watchdog_actions: list[dict[str, Any]] = []
    last_rescue_at: float | None = None
    poll_count = 0
    while True:
        job = job_store.get_job(job_id=job_id)
        poll_count += 1
        if job.get("status") in {"complete", "failed"}:
            return {
                "status": "ok",
                "job": job,
                "watchdog_actions": watchdog_actions,
                "waited_s": perf_counter() - started,
                "internal_poll_count": poll_count,
                "timed_out": False,
            }
        elapsed = perf_counter() - started
        if (
            manifest_store is not None
            and task_queue is not None
            and (last_rescue_at is None or elapsed - last_rescue_at >= rescue_interval_s)
        ):
            watchdog_actions.extend(
                _rescue_stalled_tasks(
                    job_id,
                    manifest_store=manifest_store,
                    job_store=job_store,
                    task_queue=task_queue,
                    stale_after_s=stale_after_s,
                )
            )
            last_rescue_at = elapsed
        if elapsed >= max_wait_s:
            return {
                "status": "ok",
                "job": job_store.get_job(job_id=job_id),
                "watchdog_actions": watchdog_actions,
                "waited_s": elapsed,
                "internal_poll_count": poll_count,
                "timed_out": True,
            }
        sleep(poll_interval_s)


def _aws_manifest_store_for_request(request: OlapQueryRequest) -> S3JsonManifestStore:
    bucket = request.exchange_bucket or os.environ.get("VIVACE_OLAP_ASYNC_DAG_BUCKET")
    if not bucket:
        raise ValueError("async DAG submit requires request.exchange_bucket or VIVACE_OLAP_ASYNC_DAG_BUCKET")
    return S3JsonManifestStore(bucket)


def _aws_job_store() -> DynamoDbAsyncJobStore:
    table_name = os.environ.get("VIVACE_OLAP_ASYNC_DAG_TABLE")
    if not table_name:
        raise ValueError("VIVACE_OLAP_ASYNC_DAG_TABLE is required")
    return DynamoDbAsyncJobStore(table_name)


def _aws_task_queue() -> AsyncTaskQueue:
    queue_url = os.environ.get("VIVACE_OLAP_ASYNC_DAG_WORKER_QUEUE_URL")
    raw_queue_urls = os.environ.get("VIVACE_OLAP_ASYNC_DAG_WORKER_QUEUE_URLS")
    if raw_queue_urls:
        parsed = _json_loads(raw_queue_urls)
        if not isinstance(parsed, dict):
            raise ValueError("VIVACE_OLAP_ASYNC_DAG_WORKER_QUEUE_URLS must decode to an object")
        return TierRoutedSqsAsyncTaskQueue(
            {int(memory): str(url) for memory, url in parsed.items() if url},
            default_queue_url=queue_url or None,
        )
    if not queue_url:
        raise ValueError("VIVACE_OLAP_ASYNC_DAG_WORKER_QUEUE_URL is required")
    return SqsAsyncTaskQueue(queue_url)


def submit_aws_worker_stage_job(request: OlapQueryRequest) -> dict[str, Any]:
    return submit_worker_stage_job(
        request,
        manifest_store=_aws_manifest_store_for_request(request),
        job_store=_aws_job_store(),
        task_queue=_aws_task_queue(),
    )


def run_aws_async_worker_event(event: dict[str, Any], context: Any | None = None) -> dict[str, Any]:
    job_store = _aws_job_store()
    task_queue = _aws_task_queue()
    results = []
    records = event.get("Records")
    context_request_id = getattr(context, "aws_request_id", None)
    if isinstance(records, list):
        for record in records:
            body = record.get("body") if isinstance(record, dict) else None
            if body is None:
                raise ValueError("SQS async worker record is missing body")
            message = AsyncTaskMessage.from_dict(_json_loads(body))
            manifest_store = S3JsonManifestStore(urlparse(message.task_manifest_uri).netloc)
            invocation_id = context_request_id or str(record.get("messageId") or "")
            results.append(
                run_async_task_message(
                    message,
                    manifest_store=manifest_store,
                    job_store=job_store,
                    task_queue=task_queue,
                    invocation_id=invocation_id or None,
                )
            )
        return {"status": "ok", "records": len(results), "results": results}
    message_payload = event.get("message") if isinstance(event.get("message"), dict) else event
    message = AsyncTaskMessage.from_dict(message_payload)
    manifest_store = S3JsonManifestStore(urlparse(message.task_manifest_uri).netloc)
    invocation_id = str(event.get("invocation_id") or context_request_id or "")
    return run_async_task_message(
        message,
        manifest_store=manifest_store,
        job_store=job_store,
        task_queue=task_queue,
        invocation_id=invocation_id or None,
    )


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    action = event.get("dag_action") or event.get("action")
    if action == "submit":
        request_payload = event.get("request") if isinstance(event.get("request"), dict) else event
        request = OlapQueryRequest.from_dict(request_payload)
        return submit_aws_worker_stage_job(request)
    if action in {"status", "status_wait"}:
        job_store = _aws_job_store()
        job = job_store.get_job(job_id=str(event["job_id"]))
        request_uri = str(job.get("request_manifest_uri") or "")
        request_bucket = urlparse(request_uri).netloc
        manifest_store = S3JsonManifestStore(request_bucket) if request_bucket else None
        task_queue = _aws_task_queue() if manifest_store is not None else None
        if action == "status_wait":
            return status_wait_response(
                str(event["job_id"]),
                job_store=job_store,
                manifest_store=manifest_store,
                task_queue=task_queue,
                max_wait_s=float(event.get("max_wait_s", 25.0)),
                poll_interval_s=float(event.get("poll_interval_s", 0.05)),
            )
        return status_response(
            str(event["job_id"]),
            job_store=job_store,
            manifest_store=manifest_store,
            task_queue=task_queue,
        )
    if action == "worker" or "Records" in event:
        return run_aws_async_worker_event(event, context)
    raise ValueError("async DAG event requires dag_action/action submit, status, or worker")
