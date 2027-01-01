"""Asynchronous task queues, durable completion records and stage coordination."""

from __future__ import annotations

import hashlib
import threading
import json
import os
import random
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter, sleep
from typing import Any

import boto3
from boto3.dynamodb.types import TypeDeserializer, TypeSerializer
from botocore.exceptions import ClientError

from vivace.lambda_exec.protocol import ExchangeRef

WORKER_STAGE_ID = "stage-000-worker"
_DDB_SERIALIZER = TypeSerializer()
_DDB_DESERIALIZER = TypeDeserializer()
_DDB_COMMITS_PER_READ = 40  # commits of one stage in one BatchGetItem of its closer (get_task_outputs)
_DDB_COMMIT_MAX_ATTEMPTS = 5
_DDB_TASK_COMMIT_MAX_ATTEMPTS = 10
_DDB_TASK_COMMIT_BASE_BACKOFF_S = 0.1
_DDB_TASK_COMMIT_MAX_BACKOFF_S = 1.0
_DDB_STAGE_COUNTER_STRIPES = 64
_DEFAULT_STAGE_SCHEDULE_LEASE_S = 930


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _async_dag_ttl_days() -> int:
    configured = os.environ.get("VIVACE_ASYNC_DAG_TTL_DAYS")
    if configured is None:
        return 14
    try:
        return max(1, int(configured))
    except ValueError:
        return 14


def _ttl_epoch_seconds() -> int:
    return int(datetime.now(timezone.utc).timestamp()) + _async_dag_ttl_days() * 24 * 60 * 60


def _epoch_seconds() -> int:
    return int(datetime.now(timezone.utc).timestamp())


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))


def _json_loads(payload: str | bytes) -> Any:
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")
    return json.loads(payload)


# Commit records store outputs and metrics as compressed JSON to keep the item small.
_RECORD_ZLIB_LEVEL = 6


def _packed_json(payload: Any) -> bytes:
    return zlib.compress(_json_dumps(payload).encode("utf-8"), _RECORD_ZLIB_LEVEL)


def _record_field(item: dict[str, Any], name: str, default: Any = None) -> Any:
    """Read a compressed or JSON field from a task commit."""
    packed = item.pop(f"{name}_z", None)
    text = item.pop(f"{name}_json", None)
    if packed is not None:
        return _json_loads(zlib.decompress(bytes(getattr(packed, "value", packed))))
    return default if text is None else _json_loads(text)


def _ddb_item(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: _DDB_SERIALIZER.serialize(value) for key, value in payload.items() if value is not None}


def _ddb_decode_item(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: _DDB_DESERIALIZER.deserialize(value) for key, value in payload.items()}


def _stage_counter_stripe(task_id: str, stripes: int = _DDB_STAGE_COUNTER_STRIPES) -> int:
    digest = hashlib.sha256(task_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % max(1, int(stripes))


def _transaction_cancel_is_duplicate_commit(exc: ClientError) -> bool:
    """Return true only for the idempotent task Put conditional failure."""

    reasons = exc.response.get("CancellationReasons") or []
    if not reasons:
        return False
    first = reasons[0] if isinstance(reasons[0], dict) else {}
    return first.get("Code") == "ConditionalCheckFailed"


def _transaction_cancel_is_retryable_conflict(exc: ClientError) -> bool:
    """Return true when every material cancellation reason is a transaction conflict."""

    reasons = exc.response.get("CancellationReasons") or []
    codes = [reason.get("Code") for reason in reasons if isinstance(reason, dict)]
    material_codes = [code for code in codes if code not in (None, "None")]
    return bool(material_codes) and all(code == "TransactionConflict" for code in material_codes)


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
    # Completion counters of a stage are striped across this many partition
    # keys; a small stage uses one so its completion is one small read.
    counter_stripes: int = _DDB_STAGE_COUNTER_STRIPES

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


class AsyncTaskQueue:
    def enqueue(self, message: AsyncTaskMessage, *, memory_mb: int | None = None) -> None:
        raise NotImplementedError

    def enqueue_many(self, messages: list[tuple[AsyncTaskMessage, int | None]]) -> None:
        """Enqueue submit-time task messages, batching where the backend supports it."""
        for message, memory_mb in messages:
            self.enqueue(message, memory_mb=memory_mb)


class LocalAsyncTaskQueue(AsyncTaskQueue):
    # In-memory messages keep the optional task extras of the observation
    # runtime (frame, carried inputs), as the direct-invoke transport does.
    carries_task_extras = True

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
            raise ValueError(
                f"No async DAG worker queue for memory_mb={memory_mb}; available={available}"
            )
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

    def create_stage(
        self,
        *,
        job_id: str,
        stage_id: str,
        expected_task_count: int,
        completion_leader_task_id: str | None = None,
        counter_stripes: int | None = None,
    ) -> None:
        raise NotImplementedError

    def completed_task_count(
        self, *, job_id: str, stage_id: str, counter_stripes: int | None = None
    ) -> int:
        """Completed-task count of a stage; the default reads the stage row."""
        return int(self.get_stage(job_id=job_id, stage_id=stage_id)["completed_task_count"])

    def close_stripe(
        self,
        *,
        job_id: str,
        stage_id: str,
        task_id: str,
        counter_stripes: int,
        stripe_expected: dict[int, int],
    ) -> bool:
        """Check a task's stripe against the expected count for that stripe. The worker that closes
        the last stripe may advance the stage."""
        done = self.completed_task_count(
            job_id=job_id, stage_id=stage_id, counter_stripes=counter_stripes
        )
        return done >= sum(stripe_expected.values())

    def arrive(self, *, job_id: str, stage_id: str, position: int) -> int:
        """Put a task (its position in the stage) on the stage's list of arrivals; how many are on it now.

        The list only tells a task that it is the last one; the durable commits are what a stage is closed by,
        and a task on the list may still be writing its commit. A task that arrives twice is on it once."""
        raise NotImplementedError

    def commit_task_record(self, commit: AsyncTaskCommit) -> bool:
        """The durable commit of a successful task of a stage with a list of arrivals: its record, and no counter."""
        return self.commit_task_once(commit)

    def commit_task_ledger(self, commit: AsyncTaskCommit) -> tuple[bool, int, dict[str, dict[str, Any]]]:
        """Durable commit of a task in a small stage whose commits and completion
        counter live on one item (the stage ledger). Returns (committed, the
        stage's completed-task count after this commit, and the ledger entries
        task_id -> {task_id, status, attempt, outputs}); a duplicate delivery
        returns committed=False with the current ledger."""
        raise NotImplementedError

    def get_stage_ledger(self, *, job_id: str, stage_id: str) -> dict[str, dict[str, Any]]:
        raise NotImplementedError

    def commit_root_predecessor(
        self, commit: AsyncTaskCommit
    ) -> tuple[bool, int, dict[str, dict[str, Any]]]:
        """Atomically commit, increment and retain the last contributor identity."""
        raise NotImplementedError

    def root_predecessor_commit(self, *, job_id: str, stage_id: str) -> dict[str, Any]:
        raise NotImplementedError

    def create_stage_once(
        self,
        *,
        job_id: str,
        stage_id: str,
        expected_task_count: int,
        completion_leader_task_id: str | None = None,
    ) -> bool:
        try:
            self.create_stage(
                job_id=job_id,
                stage_id=stage_id,
                expected_task_count=expected_task_count,
                completion_leader_task_id=completion_leader_task_id,
            )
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

    def get_stage_after_task_commit(self, *, job_id: str, stage_id: str, task_id: str) -> dict[str, Any]:
        return self.get_stage(job_id=job_id, stage_id=stage_id)

    def claim_next_stage_schedule(
        self,
        *,
        job_id: str,
        stage_id: str,
        owner: str,
        now_epoch_s: int,
        lease_until_epoch_s: int,
        completed_task_count: int | None = None,
    ) -> int | None:
        raise NotImplementedError

    def complete_next_stage_schedule(
        self,
        *,
        job_id: str,
        stage_id: str,
        owner: str,
        epoch: int,
    ) -> bool:
        raise NotImplementedError

    def mark_next_stage_scheduled_once(self, *, job_id: str, stage_id: str) -> bool:
        raise NotImplementedError

    def list_task_commits(self, *, job_id: str, stage_id: str) -> list[dict[str, Any]]:
        raise NotImplementedError

    def get_task_commits(
        self, *, job_id: str, stage_id: str, task_ids: list[str]
    ) -> list[dict[str, Any]]:
        """Read a known contributor set; legacy stores retain their listing path."""
        wanted = set(task_ids)
        return [
            c
            for c in self.list_task_commits(job_id=job_id, stage_id=stage_id)
            if str(c["task_id"]) in wanted
        ]

    def get_task_outputs(
        self, *, job_id: str, stage_id: str, task_ids: list[str]
    ) -> list[dict[str, Any]]:
        """The commits of `task_ids` without their metrics: what the task that starts the next stage needs of them."""
        return self.get_task_commits(job_id=job_id, stage_id=stage_id, task_ids=task_ids)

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

    def mark_job_complete(
        self, *, job_id: str, result_manifest_uri: str, final_results: dict[str, Any]
    ) -> None:
        raise NotImplementedError

    def get_job(self, *, job_id: str) -> dict[str, Any]:
        raise NotImplementedError

    def create_dispatch_pacer(
        self,
        *,
        job_id: str,
        stage_id: str,
        memory_mb: int,
        total: int,
        wave: int,
        dispatched_at_epoch_ms: int,
    ) -> bool:
        """Create one paced stage tier's pending cursor once; an existing cursor is kept."""
        raise NotImplementedError

    def claim_paced_task(
        self, *, job_id: str, stage_id: str, memory_mb: int, finisher: str, pending: int
    ) -> dict[str, Any] | None:
        """Append `finisher` to the cursor's claim list while fewer than `pending` claims exist.

        Returns {claims, resumed, dispatched_at_epoch_ms}. `resumed` is true when
        the finisher had already claimed; claim position p hands out pending
        task p. Returns None when nothing remains for it or no cursor exists.
        """
        raise NotImplementedError

    def get_dispatch_pacer(self, *, job_id: str, stage_id: str, memory_mb: int) -> dict[str, Any] | None:
        raise NotImplementedError


class LocalAsyncJobStore(AsyncJobStore):
    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}
        self.stages: dict[tuple[str, str], dict[str, Any]] = {}
        self.commits: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.task_attempts: dict[tuple[str, str, str, int], dict[str, Any]] = {}
        self.pacers: dict[tuple[str, str, int], dict[str, Any]] = {}
        self.duplicate_commit_count = 0
        self._schedule_lock = Lock()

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

    def create_stage(
        self,
        *,
        job_id: str,
        stage_id: str,
        expected_task_count: int,
        completion_leader_task_id: str | None = None,
        counter_stripes: int | None = None,
    ) -> None:
        key = (job_id, stage_id)
        if key in self.stages:
            raise ValueError(f"Stage already exists: {job_id}/{stage_id}")
        self.stages[key] = {
            "job_id": job_id,
            "stage_id": stage_id,
            "expected_task_count": expected_task_count,
            "completed_task_count": 0,
            "scheduled_next_stage": False,
            "schedule_state": "ready",
            "schedule_epoch": 0,
            "status": "pending",
            "completion_leader_task_id": completion_leader_task_id,
        }

    def create_stage_once(
        self,
        *,
        job_id: str,
        stage_id: str,
        expected_task_count: int,
        completion_leader_task_id: str | None = None,
    ) -> bool:
        key = (job_id, stage_id)
        if key in self.stages:
            return False
        self.create_stage(
            job_id=job_id,
            stage_id=stage_id,
            expected_task_count=expected_task_count,
            completion_leader_task_id=completion_leader_task_id,
        )
        return True

    def completed_task_count(
        self, *, job_id: str, stage_id: str, counter_stripes: int | None = None
    ) -> int:
        return int(self.stages[(job_id, stage_id)]["completed_task_count"])

    def arrive(self, *, job_id: str, stage_id: str, position: int) -> int:
        with self._schedule_lock:
            arrived = self.__dict__.setdefault("arrivals", {}).setdefault((job_id, stage_id), set())
            arrived.add(int(position))
            return len(arrived)

    def close_stripe(
        self,
        *,
        job_id: str,
        stage_id: str,
        task_id: str,
        counter_stripes: int,
        stripe_expected: dict[int, int],
        committed: bool = False,
    ) -> bool:
        stripes = int(counter_stripes)
        stripe = _stage_counter_stripe(task_id, stripes)
        with self._schedule_lock:
            count = sum(
                1
                for (job, stage, task), commit in self.commits.items()
                if job == job_id
                and stage == stage_id
                and commit.get("status") == "ok"
                and _stage_counter_stripe(task, stripes) == stripe
            )
            if count < int(stripe_expected[stripe]):
                return False
            closed = self.__dict__.setdefault("closed_stripes", {}).setdefault((job_id, stage_id), set())
            closed.add(stripe)
            return len(closed) >= len(stripe_expected)

    def get_stage_ledger(self, *, job_id: str, stage_id: str) -> dict[str, dict[str, Any]]:
        return {
            task: {
                "task_id": task,
                "status": c["status"],
                "attempt": c["attempt"],
                "outputs": dict(c["outputs"]),
            }
            for (j, st, task), c in self.commits.items()
            if j == job_id and st == stage_id
        }

    def commit_task_ledger(self, commit: AsyncTaskCommit) -> tuple[bool, int, dict[str, dict[str, Any]]]:
        committed = self.commit_task_once(commit)
        return (
            committed,
            int(self.stages[(commit.job_id, commit.stage_id)]["completed_task_count"]),
            self.get_stage_ledger(job_id=commit.job_id, stage_id=commit.stage_id),
        )

    def commit_root_predecessor(
        self, commit: AsyncTaskCommit
    ) -> tuple[bool, int, dict[str, dict[str, Any]]]:
        with self._schedule_lock:
            result = self.commit_task_ledger(commit)
            if result[0]:
                self.stages[(commit.job_id, commit.stage_id)]["root_predecessor_commit"] = {
                    "task_id": commit.task_id,
                    "invocation_id": commit.metrics.get("lambda_request_id"),
                    "completed_task_count": result[1],
                }
            return result

    def root_predecessor_commit(self, *, job_id: str, stage_id: str) -> dict[str, Any]:
        with self._schedule_lock:
            return dict(self.stages[(job_id, stage_id)].get("root_predecessor_commit", {}))

    def commit_task_once(self, commit: AsyncTaskCommit) -> bool:
        key = (commit.job_id, commit.stage_id, commit.task_id)
        if key in self.commits:
            self.duplicate_commit_count += 1
            return False
        stage = self.stages[(commit.job_id, commit.stage_id)]
        if stage.get("status") == "failed" or self.jobs[commit.job_id].get("status") in (
            "complete",
            "failed",
        ):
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

    def claim_next_stage_schedule(
        self,
        *,
        job_id: str,
        stage_id: str,
        owner: str,
        now_epoch_s: int,
        lease_until_epoch_s: int,
        completed_task_count: int | None = None,
    ) -> int | None:
        with self._schedule_lock:
            stage = self.stages[(job_id, stage_id)]
            if bool(stage.get("scheduled_next_stage")) or stage.get("schedule_state") == "scheduled":
                return None
            if stage.get("status") == "failed":
                return None
            if completed_task_count is not None:
                # The caller learned the count from the stage ledger.
                stage["completed_task_count"] = int(completed_task_count)
            if int(stage["completed_task_count"]) != int(stage["expected_task_count"]):
                return None
            if stage.get("schedule_state") == "leased" and int(
                stage.get("schedule_lease_until_epoch_s", 0)
            ) > int(now_epoch_s):
                return None
            epoch = int(stage.get("schedule_epoch", 0)) + 1
            stage.update(
                {
                    "schedule_state": "leased",
                    "schedule_owner": owner,
                    "schedule_epoch": epoch,
                    "schedule_lease_until_epoch_s": int(lease_until_epoch_s),
                }
            )
            return epoch

    def complete_next_stage_schedule(
        self,
        *,
        job_id: str,
        stage_id: str,
        owner: str,
        epoch: int,
    ) -> bool:
        with self._schedule_lock:
            stage = self.stages[(job_id, stage_id)]
            if (
                stage.get("schedule_state") != "leased"
                or stage.get("schedule_owner") != owner
                or int(stage.get("schedule_epoch", 0)) != int(epoch)
            ):
                return False
            stage["scheduled_next_stage"] = True
            stage["schedule_state"] = "scheduled"
            stage["status"] = "complete"
            stage.pop("schedule_owner", None)
            stage.pop("schedule_lease_until_epoch_s", None)
            return True

    def mark_next_stage_scheduled_once(self, *, job_id: str, stage_id: str) -> bool:
        with self._schedule_lock:
            stage = self.stages[(job_id, stage_id)]
            if stage["scheduled_next_stage"]:
                return False
            if int(stage["completed_task_count"]) != int(stage["expected_task_count"]):
                raise ValueError(f"Stage is not complete: {job_id}/{stage_id}")
            stage["scheduled_next_stage"] = True
            stage["schedule_state"] = "scheduled"
            stage["status"] = "complete"
            stage.pop("schedule_owner", None)
            stage.pop("schedule_lease_until_epoch_s", None)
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

    def mark_job_complete(
        self, *, job_id: str, result_manifest_uri: str, final_results: dict[str, Any]
    ) -> None:
        job = self.jobs[job_id]
        if job.get("status") == "failed":
            return
        job["status"] = "complete"
        job["result_manifest_uri"] = result_manifest_uri
        job["final_results"] = final_results
        job["updated_at"] = _utc_now()

    def get_job(self, *, job_id: str) -> dict[str, Any]:
        job = dict(self.jobs[job_id])
        job["duplicate_commit_count"] = self.duplicate_commit_count
        return job

    def create_dispatch_pacer(
        self,
        *,
        job_id: str,
        stage_id: str,
        memory_mb: int,
        total: int,
        wave: int,
        dispatched_at_epoch_ms: int,
    ) -> bool:
        key = (job_id, stage_id, int(memory_mb))
        with self._schedule_lock:
            if key in self.pacers:
                return False
            self.pacers[key] = {
                "job_id": job_id,
                "stage_id": stage_id,
                "memory_mb": int(memory_mb),
                "total": int(total),
                "wave": int(wave),
                "claims": [],
                "dispatched_at_epoch_ms": int(dispatched_at_epoch_ms),
            }
            return True

    def claim_paced_task(
        self, *, job_id: str, stage_id: str, memory_mb: int, finisher: str, pending: int
    ) -> dict[str, Any] | None:
        with self._schedule_lock:
            pacer = self.pacers.get((job_id, stage_id, int(memory_mb)))
            if pacer is None:
                return None
            resumed = finisher in pacer["claims"]
            if not resumed:
                if len(pacer["claims"]) >= int(pending):
                    return None
                pacer["claims"].append(finisher)
            return {
                "claims": list(pacer["claims"]),
                "resumed": resumed,
                "dispatched_at_epoch_ms": pacer["dispatched_at_epoch_ms"],
            }

    def get_dispatch_pacer(self, *, job_id: str, stage_id: str, memory_mb: int) -> dict[str, Any] | None:
        with self._schedule_lock:
            pacer = self.pacers.get((job_id, stage_id, int(memory_mb)))
            return None if pacer is None else {**pacer, "claims": list(pacer["claims"])}


class DynamoDbAsyncJobStore(AsyncJobStore):
    def __init__(
        self, table_name: str, *, resource: Any | None = None, client: Any | None = None
    ) -> None:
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

    @staticmethod
    def _task_pk(job_id: str, task_id: str) -> str:
        stripe = _stage_counter_stripe(task_id)
        return f"JOB#{job_id}#TASK#{stripe:02d}"

    @staticmethod
    def _counter_pk(job_id: str, stripe: int) -> str:
        return f"JOB#{job_id}#COUNT#{int(stripe):02d}"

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

    def create_stage(
        self,
        *,
        job_id: str,
        stage_id: str,
        expected_task_count: int,
        completion_leader_task_id: str | None = None,
        counter_stripes: int | None = None,
    ) -> None:
        self.table.put_item(
            Item={
                "pk": self._pk(job_id),
                "sk": f"STAGE#{stage_id}",
                "job_id": job_id,
                "stage_id": stage_id,
                "expected_task_count": expected_task_count,
                "completed_task_count": 0,
                "completion_counter_mode": "partition_striped_v2",
                "completion_counter_stripes": int(counter_stripes or _DDB_STAGE_COUNTER_STRIPES),
                "scheduled_next_stage": False,
                "schedule_state": "ready",
                "schedule_epoch": 0,
                "status": "pending",
                "completion_leader_task_id": completion_leader_task_id,
                "expires_at": _ttl_epoch_seconds(),
            },
            ConditionExpression="attribute_not_exists(pk) AND attribute_not_exists(sk)",
        )

    def create_stage_once(
        self,
        *,
        job_id: str,
        stage_id: str,
        expected_task_count: int,
        completion_leader_task_id: str | None = None,
    ) -> bool:
        try:
            self.create_stage(
                job_id=job_id,
                stage_id=stage_id,
                expected_task_count=expected_task_count,
                completion_leader_task_id=completion_leader_task_id,
            )
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                return False
            raise

    @staticmethod
    def _task_attempt_item(attempt: AsyncTaskAttemptRegistration) -> dict[str, Any]:
        now = attempt.enqueued_at or _utc_now()
        return {
            "pk": DynamoDbAsyncJobStore._task_pk(attempt.job_id, attempt.task_id),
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
            "pk": self._task_pk(commit.job_id, commit.task_id),
            "sk": f"TASK#{commit.stage_id}#{commit.task_id}",
            "job_id": commit.job_id,
            "stage_id": commit.stage_id,
            "task_id": commit.task_id,
            "attempt": commit.attempt,
            "status": commit.status,
            "outputs_z": _packed_json({name: ref.to_dict() for name, ref in commit.outputs.items()}),
            "metrics_ref": commit.metrics_ref,
            "error_json": None if commit.error is None else _json_dumps(commit.error),
            "committed_at": commit.committed_at,
            "expires_at": _ttl_epoch_seconds(),
        }
        stage_key = _ddb_item({"pk": self._pk(commit.job_id), "sk": f"STAGE#{commit.stage_id}"})
        job_key = _ddb_item({"pk": self._pk(commit.job_id), "sk": "JOB"})
        transaction_tail: list[dict[str, Any]] = []
        if commit.status == "ok":
            stripe = _stage_counter_stripe(commit.task_id, commit.counter_stripes)
            counter_key = _ddb_item(
                {"pk": self._counter_pk(commit.job_id, stripe), "sk": f"COUNT#{commit.stage_id}"}
            )
            transaction_tail.append(
                {
                    "Update": {
                        "TableName": self.table_name,
                        "Key": counter_key,
                        "UpdateExpression": (
                            "SET job_id = :job_id, stage_id = :stage_id, stripe = :stripe, "
                            "completed_task_count = if_not_exists(completed_task_count, :zero) + :one, "
                            "expires_at = :expires_at"
                        ),
                        "ExpressionAttributeValues": _ddb_item(
                            {
                                ":job_id": commit.job_id,
                                ":stage_id": commit.stage_id,
                                ":stripe": stripe,
                                ":zero": 0,
                                ":one": 1,
                                ":expires_at": _ttl_epoch_seconds(),
                            }
                        ),
                    }
                }
            )
        else:
            stage_values = {
                ":failed": "failed",
                ":task_id": commit.task_id,
                ":failure_status": commit.status,
            }
            stage_update = (
                "SET #status = :failed, failure_task_id = :task_id, failure_status = :failure_status"
            )
            job_values = {
                ":failed": "failed",
                ":complete": "complete",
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
            transaction_tail.extend(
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
                            "ConditionExpression": "attribute_exists(pk) AND #status <> :complete AND #status <> :failed",
                            "ExpressionAttributeNames": {"#status": "status"},
                            "ExpressionAttributeValues": _ddb_item(job_values),
                        }
                    },
                ]
            )
        base_task_wall_s = max(0.0, float(commit.metrics.get("async_task_wall_s", 0.0) or 0.0))
        commit_retry_started = perf_counter()
        transaction_conflict_count = 0
        for attempt in range(_DDB_TASK_COMMIT_MAX_ATTEMPTS):
            retry_elapsed_s = max(0.0, perf_counter() - commit_retry_started)
            attempt_metrics = {
                **commit.metrics,
                "async_ddb_commit_attempt_count": attempt + 1,
                "async_ddb_transaction_conflict_count": transaction_conflict_count,
                "async_ddb_commit_retry_elapsed_s": retry_elapsed_s,
                "async_task_wall_s": base_task_wall_s + retry_elapsed_s,
            }
            attempt_commit_item = {
                **commit_item,
                "metrics_z": _packed_json(attempt_metrics),
            }
            transact_items = [
                {
                    "Put": {
                        "TableName": self.table_name,
                        "Item": _ddb_item(attempt_commit_item),
                        "ConditionExpression": "attribute_not_exists(pk) AND attribute_not_exists(sk)",
                    }
                },
                *transaction_tail,
            ]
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
                    if commit.status != "ok" and any(
                        reason.get("Code") == "ConditionalCheckFailed"
                        for reason in (exc.response.get("CancellationReasons") or [])[1:]
                        if isinstance(reason, dict)
                    ):
                        return False  # Another completion/failure already made the job terminal.
                    retryable_conflict = _transaction_cancel_is_retryable_conflict(exc)
                    if retryable_conflict:
                        transaction_conflict_count += 1
                    if retryable_conflict and attempt + 1 < _DDB_TASK_COMMIT_MAX_ATTEMPTS:
                        backoff_ceiling_s = min(
                            _DDB_TASK_COMMIT_MAX_BACKOFF_S,
                            _DDB_TASK_COMMIT_BASE_BACKOFF_S * (2**attempt),
                        )
                        sleep(random.uniform(0.0, backoff_ceiling_s))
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
                    {"PutRequest": {"Item": _ddb_item(self._task_attempt_item(attempt))}}
                    for attempt in chunk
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
            Key={
                "pk": self._task_pk(job_id, task_id),
                "sk": f"ATTEMPT#{stage_id}#{task_id}#{int(attempt):04d}",
            },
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
            Key={
                "pk": self._task_pk(job_id, task_id),
                "sk": f"ATTEMPT#{stage_id}#{task_id}#{int(attempt):04d}",
            },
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
        records: list[dict[str, Any]] = []
        partition_keys = [self._pk(job_id)] + [
            f"JOB#{job_id}#TASK#{stripe:02d}" for stripe in range(_DDB_STAGE_COUNTER_STRIPES)
        ]
        for partition_key in partition_keys:
            query_kwargs = {
                "KeyConditionExpression": "pk = :pk AND begins_with(sk, :attempt_prefix)",
                "ExpressionAttributeValues": {
                    ":pk": partition_key,
                    ":attempt_prefix": f"ATTEMPT#{stage_id}#",
                },
                "ConsistentRead": True,
            }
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
        return self._with_striped_completion_count(dict(item))

    def get_stage_after_task_commit(self, *, job_id: str, stage_id: str, task_id: str) -> dict[str, Any]:
        item = self.table.get_item(
            Key={"pk": self._pk(job_id), "sk": f"STAGE#{stage_id}"},
            ConsistentRead=True,
        ).get("Item")
        if item is None:
            raise KeyError(f"Stage not found: {job_id}/{stage_id}")
        stage = dict(item)
        if stage.get("completion_counter_mode") != "partition_striped_v2":
            return self._with_striped_completion_count(stage)
        if str(stage.get("completion_leader_task_id") or "") != task_id:
            return stage
        deadline = perf_counter() + 840.0
        while True:
            stage = self._with_striped_completion_count(stage)
            if (
                int(stage.get("completed_task_count", 0)) >= int(stage["expected_task_count"])
                or stage.get("status") == "failed"
                or bool(stage.get("scheduled_next_stage"))
            ):
                return stage
            if perf_counter() >= deadline:
                return stage
            sleep(0.5)
            item = self.table.get_item(
                Key={"pk": self._pk(job_id), "sk": f"STAGE#{stage_id}"},
                ConsistentRead=True,
            ).get("Item")
            if item is None:
                raise KeyError(f"Stage not found: {job_id}/{stage_id}")
            stage = dict(item)

    def _with_striped_completion_count(self, stage: dict[str, Any]) -> dict[str, Any]:
        counter_mode = stage.get("completion_counter_mode")
        if counter_mode not in {"striped_v1", "partition_striped_v2"}:
            return stage
        if 0 < int(stage.get("expected_task_count") or 0) <= int(stage.get("completed_task_count") or 0):
            return stage  # the row has the whole count (its closer wrote it with the lease)
        completed = 0
        if counter_mode == "striped_v1":
            query_kwargs = {
                "KeyConditionExpression": "pk = :pk AND begins_with(sk, :counter_prefix)",
                "ExpressionAttributeValues": {
                    ":pk": self._pk(str(stage["job_id"])),
                    ":counter_prefix": f"COUNT#{stage['stage_id']}#",
                },
                "ConsistentRead": True,
            }
            while True:
                response = self.table.query(**query_kwargs)
                completed += sum(
                    int(item.get("completed_task_count", 0)) for item in response.get("Items", [])
                )
                last_key = response.get("LastEvaluatedKey")
                if not last_key:
                    break
                query_kwargs["ExclusiveStartKey"] = last_key
        else:
            completed += self._striped_count(
                str(stage["job_id"]),
                str(stage["stage_id"]),
                int(stage.get("completion_counter_stripes") or _DDB_STAGE_COUNTER_STRIPES),
            )
        return self._finish_striped(stage, completed)

    def _striped_count(self, job_id: str, stage_id: str, stripes: int) -> int:
        """Sum the completion counters of a stage across its stripes."""
        if stripes <= 1:
            item = self.table.get_item(
                Key={"pk": self._counter_pk(job_id, 0), "sk": f"COUNT#{stage_id}"},
                ConsistentRead=True,
                ProjectionExpression="completed_task_count",
            ).get("Item")
            return int((item or {}).get("completed_task_count", 0))
        completed = 0
        if stripes > 1:
            keys = [
                _ddb_item(
                    {
                        "pk": self._counter_pk(job_id, stripe),
                        "sk": f"COUNT#{stage_id}",
                    }
                )
                for stripe in range(stripes)
            ]
            request_items = {
                self.table_name: {
                    "Keys": keys,
                    "ConsistentRead": True,
                    "ProjectionExpression": "completed_task_count",
                }
            }
            for retry in range(_DDB_COMMIT_MAX_ATTEMPTS):
                response = self.client.batch_get_item(RequestItems=request_items)
                completed += sum(
                    int(_ddb_decode_item(item).get("completed_task_count", 0))
                    for item in response.get("Responses", {}).get(self.table_name, [])
                )
                unprocessed = response.get("UnprocessedKeys", {}).get(self.table_name)
                if not unprocessed or not unprocessed.get("Keys"):
                    break
                request_items = {self.table_name: unprocessed}
                if retry + 1 < _DDB_COMMIT_MAX_ATTEMPTS:
                    sleep(0.025 * (2**retry))
            else:
                raise RuntimeError("DynamoDB stage-counter BatchGet retry loop exhausted")
        return completed

    def completed_task_count(
        self, *, job_id: str, stage_id: str, counter_stripes: int | None = None
    ) -> int:
        """Completion count from the stage's counters alone (no stage row read);
        for the barrier decision of a task that is not the last one."""
        return self._striped_count(job_id, stage_id, int(counter_stripes or _DDB_STAGE_COUNTER_STRIPES))

    def commit_task_record(self, commit: AsyncTaskCommit) -> bool:
        # One conditional put. The transaction that also adds to the counter of the task's stripe (commit_task_once) took
        # 15 ms where this takes 6, and two tasks of one stripe that ended together made one of them wait 0.1 s or more.
        if commit.status != "ok":
            return self.commit_task_once(commit)
        item = {
            "pk": self._task_pk(commit.job_id, commit.task_id),
            "sk": f"TASK#{commit.stage_id}#{commit.task_id}",
            "job_id": commit.job_id,
            "stage_id": commit.stage_id,
            "task_id": commit.task_id,
            "attempt": commit.attempt,
            "status": commit.status,
            "outputs_z": _packed_json({name: ref.to_dict() for name, ref in commit.outputs.items()}),
            "metrics_ref": commit.metrics_ref,
            "metrics_z": _packed_json(
                {
                    **commit.metrics,
                    "async_ddb_commit_attempt_count": 1,
                    "async_ddb_transaction_conflict_count": 0,
                }
            ),
            "committed_at": commit.committed_at,
            "expires_at": _ttl_epoch_seconds(),
        }
        try:
            self.client.put_item(
                TableName=self.table_name,
                Item=_ddb_item(item),
                ConditionExpression="attribute_not_exists(pk) AND attribute_not_exists(sk)",
            )
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
                raise
            return False

    def arrive(self, *, job_id: str, stage_id: str, position: int) -> int:
        response = self.table.update_item(
            Key={"pk": self._pk(job_id), "sk": f"ARRIVED#{stage_id}"},
            UpdateExpression="ADD arrived :position SET expires_at = :expires_at",
            ExpressionAttributeValues={
                ":position": {int(position)},
                ":expires_at": _ttl_epoch_seconds(),
            },
            ReturnValues="ALL_NEW",  # (the whole item: a position that is on it already updates no attribute)
        )
        return len((response.get("Attributes") or {}).get("arrived") or ())

    def close_stripe(
        self,
        *,
        job_id: str,
        stage_id: str,
        task_id: str,
        counter_stripes: int,
        stripe_expected: dict[int, int],
        committed: bool = False,
    ) -> bool:
        """Read the task's stripe consistently. A completed stripe contributes once to the stage
        barrier."""
        stripes = int(counter_stripes)
        stripe = _stage_counter_stripe(task_id, stripes)
        if not (committed and int(stripe_expected[stripe]) == 1):
            item = self.table.get_item(
                Key={"pk": self._counter_pk(job_id, stripe), "sk": f"COUNT#{stage_id}"},
                ConsistentRead=True,
                ProjectionExpression="completed_task_count",
            ).get("Item")
            if int((item or {}).get("completed_task_count", 0)) < int(stripe_expected[stripe]):
                return False
        response = self.table.update_item(
            Key={"pk": self._pk(job_id), "sk": f"STRIPES#{stage_id}"},
            UpdateExpression="ADD closed_stripes :stripe SET expires_at = :expires_at",
            ExpressionAttributeValues={":stripe": {stripe}, ":expires_at": _ttl_epoch_seconds()},
            # The whole (small) item: an update that adds a stripe already in
            # the set may report no updated attributes.
            ReturnValues="ALL_NEW",
        )
        closed = (response.get("Attributes") or {}).get("closed_stripes") or set()
        return len(closed) >= len(stripe_expected)

    @staticmethod
    def _ledger_entries(item: dict[str, Any]) -> dict[str, dict[str, Any]]:
        entries = {}
        for key, value in item.items():
            if isinstance(key, str) and key.startswith("c_") and isinstance(value, dict):
                task = key[2:]
                entries[task] = {
                    "task_id": task,
                    "status": str(value.get("status")),
                    "attempt": int(value.get("attempt", 0)),
                    "outputs": _record_field(dict(value), "outputs", {}),
                }
        return entries

    def get_stage_ledger(self, *, job_id: str, stage_id: str) -> dict[str, dict[str, Any]]:
        item = (
            self.table.get_item(
                Key={"pk": self._counter_pk(job_id, 0), "sk": f"COUNT#{stage_id}"}, ConsistentRead=True
            ).get("Item")
            or {}
        )
        return self._ledger_entries(item)

    def commit_root_predecessor(
        self, commit: AsyncTaskCommit
    ) -> tuple[bool, int, dict[str, dict[str, Any]]]:
        return self._commit_task_ledger(commit, root_continuation=True)

    def root_predecessor_commit(self, *, job_id: str, stage_id: str) -> dict[str, Any]:
        item = (
            self.table.get_item(
                Key={"pk": self._counter_pk(job_id, 0), "sk": f"COUNT#{stage_id}"}, ConsistentRead=True
            ).get("Item")
            or {}
        )
        identity = item.get("root_predecessor_commit", {})
        return {**identity, "completed_task_count": int(item.get("completed_task_count", 0))}

    def commit_task_ledger(self, commit: AsyncTaskCommit) -> tuple[bool, int, dict[str, dict[str, Any]]]:
        return self._commit_task_ledger(commit)

    def _commit_task_ledger(
        self, commit: AsyncTaskCommit, *, root_continuation=False
    ) -> tuple[bool, int, dict[str, dict[str, Any]]]:
        """One conditional update on the stage ledger is the durable commit; it
        returns the count and every committed task's outputs, so a task learns
        whether it closed the barrier without another read. The full commit
        record (with metrics) is written alongside, off the critical path, by
        the same idempotent put the striped path uses; a retried delivery
        re-issues both and both refuse duplicates."""
        if commit.status != "ok":
            return self.commit_task_once(commit), -1, {}
        commit_item = {
            "pk": self._task_pk(commit.job_id, commit.task_id),
            "sk": f"TASK#{commit.stage_id}#{commit.task_id}",
            "job_id": commit.job_id,
            "stage_id": commit.stage_id,
            "task_id": commit.task_id,
            "attempt": commit.attempt,
            "status": commit.status,
            "outputs_z": _packed_json({name: ref.to_dict() for name, ref in commit.outputs.items()}),
            "metrics_ref": commit.metrics_ref,
            "metrics_z": _packed_json(
                {
                    **commit.metrics,
                    "async_ddb_commit_attempt_count": 1,
                    "async_ddb_transaction_conflict_count": 0,
                    "async_ddb_commit_retry_elapsed_s": 0.0,
                }
            ),
            "error_json": None,
            "committed_at": commit.committed_at,
            "expires_at": _ttl_epoch_seconds(),
        }
        failure: list[BaseException] = []

        def put_record():
            try:
                self.client.put_item(
                    TableName=self.table_name,
                    Item=_ddb_item(commit_item),
                    ConditionExpression="attribute_not_exists(pk) AND attribute_not_exists(sk)",
                )
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
                    failure.append(exc)
            except BaseException as exc:  # pragma: no cover - surfaced below
                failure.append(exc)

        record = threading.Thread(target=put_record)
        record.start()
        key = {"pk": self._counter_pk(commit.job_id, 0), "sk": f"COUNT#{commit.stage_id}"}
        entry = {
            "status": "ok",
            "attempt": int(commit.attempt),
            "outputs_z": commit_item["outputs_z"],
            "committed_at": commit.committed_at,
        }
        try:
            try:
                response = self.table.update_item(
                    Key=key,
                    UpdateExpression=(
                        "SET job_id = :job_id, stage_id = :stage_id, stripe = :zero, expires_at = :expires_at, "
                        "completed_task_count = if_not_exists(completed_task_count, :zero) + :one, #c = :entry"
                    )
                    + (", root_predecessor_commit = :root_predecessor" if root_continuation else ""),
                    ConditionExpression="attribute_not_exists(#c)",
                    ExpressionAttributeNames={"#c": f"c_{commit.task_id}"},
                    ExpressionAttributeValues={
                        ":job_id": commit.job_id,
                        ":stage_id": commit.stage_id,
                        ":zero": 0,
                        ":one": 1,
                        ":expires_at": _ttl_epoch_seconds(),
                        ":entry": entry,
                        **(
                            {
                                ":root_predecessor": {
                                    "task_id": commit.task_id,
                                    "invocation_id": commit.metrics.get("lambda_request_id"),
                                }
                            }
                            if root_continuation
                            else {}
                        ),
                    },
                    ReturnValues="ALL_NEW",
                )
                committed, item = True, response["Attributes"]
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
                    raise
                committed = False
                item = self.table.get_item(Key=key, ConsistentRead=True).get("Item") or {}
        finally:
            record.join()
        if failure:
            raise failure[0]
        return committed, int(item.get("completed_task_count", 0)), self._ledger_entries(item)

    def _finish_striped(self, stage: dict[str, Any], completed: int) -> dict[str, Any]:
        expected = int(stage["expected_task_count"])
        stage["completed_task_count"] = completed
        if completed == expected and stage.get("status") != "failed":
            try:
                self.table.update_item(
                    Key={"pk": self._pk(str(stage["job_id"])), "sk": f"STAGE#{stage['stage_id']}"},
                    UpdateExpression="SET completed_task_count = :expected, #status = :running",
                    ConditionExpression="completed_task_count < :expected AND #status <> :failed",
                    ExpressionAttributeNames={"#status": "status"},
                    ExpressionAttributeValues={
                        ":expected": expected,
                        ":running": "running",
                        ":failed": "failed",
                    },
                )
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
                    raise
        return stage

    def claim_next_stage_schedule(
        self,
        *,
        job_id: str,
        stage_id: str,
        owner: str,
        now_epoch_s: int,
        lease_until_epoch_s: int,
        completed_task_count: int | None = None,
    ) -> int | None:
        # A caller that learned the completed count from the stage ledger
        # records it on the stage row in the same update; the row's own
        # counter was never incremented for a ledger stage.
        set_count = "" if completed_task_count is None else ", completed_task_count = :completed"
        count_condition = (
            "completed_task_count = expected_task_count AND "
            if completed_task_count is None
            else ":completed = expected_task_count AND "
        )
        extra_values = {} if completed_task_count is None else {":completed": int(completed_task_count)}
        try:
            response = self.table.update_item(
                Key={"pk": self._pk(job_id), "sk": f"STAGE#{stage_id}"},
                UpdateExpression=(
                    "SET #schedule_state = :leased, #schedule_owner = :owner, "
                    "#schedule_lease_until = :lease_until, "
                    "#schedule_epoch = if_not_exists(#schedule_epoch, :zero) + :one" + set_count
                ),
                ConditionExpression=(
                    "scheduled_next_stage = :false AND " + count_condition + "#status <> :failed AND "
                    "(attribute_not_exists(#schedule_state) OR #schedule_state = :ready OR "
                    "(#schedule_state = :leased AND #schedule_lease_until <= :now))"
                ),
                ExpressionAttributeNames={
                    "#status": "status",
                    "#schedule_state": "schedule_state",
                    "#schedule_owner": "schedule_owner",
                    "#schedule_lease_until": "schedule_lease_until_epoch_s",
                    "#schedule_epoch": "schedule_epoch",
                },
                ExpressionAttributeValues={
                    ":false": False,
                    ":failed": "failed",
                    ":ready": "ready",
                    ":leased": "leased",
                    ":owner": owner,
                    ":now": int(now_epoch_s),
                    ":lease_until": int(lease_until_epoch_s),
                    ":zero": 0,
                    ":one": 1,
                    **extra_values,
                },
                ReturnValues="UPDATED_NEW",
            )
            return int(response["Attributes"]["schedule_epoch"])
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                return None
            raise

    def complete_next_stage_schedule(
        self,
        *,
        job_id: str,
        stage_id: str,
        owner: str,
        epoch: int,
    ) -> bool:
        try:
            self.table.update_item(
                Key={"pk": self._pk(job_id), "sk": f"STAGE#{stage_id}"},
                UpdateExpression=(
                    "SET scheduled_next_stage = :true, #schedule_state = :scheduled, #status = :complete "
                    "REMOVE #schedule_owner, #schedule_lease_until"
                ),
                ConditionExpression=(
                    "scheduled_next_stage = :false AND #schedule_state = :leased AND "
                    "#schedule_owner = :owner AND #schedule_epoch = :epoch"
                ),
                ExpressionAttributeNames={
                    "#status": "status",
                    "#schedule_state": "schedule_state",
                    "#schedule_owner": "schedule_owner",
                    "#schedule_lease_until": "schedule_lease_until_epoch_s",
                    "#schedule_epoch": "schedule_epoch",
                },
                ExpressionAttributeValues={
                    ":true": True,
                    ":false": False,
                    ":scheduled": "scheduled",
                    ":leased": "leased",
                    ":complete": "complete",
                    ":owner": owner,
                    ":epoch": int(epoch),
                },
            )
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                return False
            raise

    def mark_next_stage_scheduled_once(self, *, job_id: str, stage_id: str) -> bool:
        try:
            self.table.update_item(
                Key={"pk": self._pk(job_id), "sk": f"STAGE#{stage_id}"},
                UpdateExpression=(
                    "SET scheduled_next_stage = :true, #schedule_state = :scheduled, #status = :complete "
                    "REMOVE #schedule_owner, #schedule_lease_until"
                ),
                ConditionExpression=(
                    "scheduled_next_stage = :false AND completed_task_count = expected_task_count AND #status <> :failed"
                ),
                ExpressionAttributeNames={
                    "#status": "status",
                    "#schedule_state": "schedule_state",
                    "#schedule_owner": "schedule_owner",
                    "#schedule_lease_until": "schedule_lease_until_epoch_s",
                },
                ExpressionAttributeValues={
                    ":true": True,
                    ":false": False,
                    ":scheduled": "scheduled",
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
        commits: list[dict[str, Any]] = []
        partition_keys = [self._pk(job_id)] + [
            f"JOB#{job_id}#TASK#{stripe:02d}" for stripe in range(_DDB_STAGE_COUNTER_STRIPES)
        ]
        for partition_key in partition_keys:
            query_kwargs = {
                "KeyConditionExpression": "pk = :pk AND begins_with(sk, :task_prefix)",
                "ExpressionAttributeValues": {
                    ":pk": partition_key,
                    ":task_prefix": f"TASK#{stage_id}#",
                },
                "ConsistentRead": True,
            }
            while True:
                response = self.table.query(**query_kwargs)
                for item in response.get("Items", []):
                    commit = dict(item)
                    commit["outputs"] = _record_field(commit, "outputs", {})
                    commit["metrics"] = _record_field(commit, "metrics", {})
                    error_json = commit.pop("error_json", None)
                    if error_json:
                        commit["error"] = _json_loads(error_json)
                    commits.append(commit)
                last_key = response.get("LastEvaluatedKey")
                if not last_key:
                    break
                query_kwargs["ExclusiveStartKey"] = last_key
        return sorted(commits, key=lambda item: item["task_id"])

    def get_task_commits(
        self, *, job_id: str, stage_id: str, task_ids: list[str]
    ) -> list[dict[str, Any]]:
        """Strongly read only declared contributors, with bounded retry and legacy fallback."""
        return self._read_task_commits(job_id, stage_id, task_ids)

    def get_task_outputs(
        self, *, job_id: str, stage_id: str, task_ids: list[str]
    ) -> list[dict[str, Any]]:
        # a commit holds about three times as many bytes of metrics as of outputs, and the closer of a stage
        # decoded those of every task while the next stage waited; a wide stage's commits are asked for side by side.
        return self._read_task_commits(job_id, stage_id, task_ids, outputs_only=True)

    def _read_task_commits(
        self, job_id: str, stage_id: str, task_ids: list[str], outputs_only: bool = False
    ) -> list[dict[str, Any]]:
        wanted = sorted(set(task_ids))
        wanted_set = set(wanted)
        found: dict[str, dict[str, Any]] = {}
        projection = (
            {
                "ProjectionExpression": "pk, sk, job_id, stage_id, task_id, #status, attempt, outputs_z, outputs_json, error_json",
                "ExpressionAttributeNames": {"#status": "status"},
            }
            if outputs_only
            else {}
        )

        def read(keys: list[dict[str, Any]]) -> None:
            size = _DDB_COMMITS_PER_READ if outputs_only else 100
            batches = [keys[offset : offset + size] for offset in range(0, len(keys), size)]
            if len(batches) < 2 or not outputs_only:
                for batch in batches:
                    read_batch(batch)
                return
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(4, len(batches))) as pool:
                list(pool.map(read_batch, batches))

        def read_batch(batch: list[dict[str, Any]]) -> None:
            allowed = {(k["pk"], k["sk"]) for k in batch}
            pending = {
                self.table_name: {
                    "Keys": [_ddb_item(k) for k in batch],
                    "ConsistentRead": True,
                    **projection,
                }
            }
            for retry in range(_DDB_COMMIT_MAX_ATTEMPTS):
                response = self.client.batch_get_item(RequestItems=pending)
                for item in response.get("Responses", {}).get(self.table_name, []):
                    commit = _ddb_decode_item(item)
                    task = str(commit.get("task_id"))
                    if (
                        (commit.get("pk"), commit.get("sk")) not in allowed
                        or task not in wanted_set
                        or commit.get("job_id") != job_id
                        or commit.get("stage_id") != stage_id
                        or commit.get("sk") != f"TASK#{stage_id}#{task}"
                    ):
                        raise RuntimeError(
                            "DynamoDB returned a task outside the requested contributor set"
                        )
                    commit["outputs"] = _record_field(commit, "outputs", {})
                    commit["metrics"] = _record_field(commit, "metrics", {})
                    error = commit.pop("error_json", None)
                    if error:
                        commit["error"] = _json_loads(error)
                    found[task] = commit
                unprocessed = response.get("UnprocessedKeys", {}).get(self.table_name)
                if not unprocessed or not unprocessed.get("Keys"):
                    break
                pending = {self.table_name: unprocessed}
                if retry + 1 < _DDB_COMMIT_MAX_ATTEMPTS:
                    sleep(0.025 * (2**retry))
            else:
                raise RuntimeError("DynamoDB task-commit BatchGet retry loop exhausted")

        read([{"pk": self._task_pk(job_id, task), "sk": f"TASK#{stage_id}#{task}"} for task in wanted])
        read(
            [
                {"pk": self._pk(job_id), "sk": f"TASK#{stage_id}#{task}"}
                for task in wanted
                if task not in found
            ]
        )
        return [found[task] for task in wanted if task in found]

    def has_task_commit(self, *, job_id: str, stage_id: str, task_id: str) -> bool:
        item = self.table.get_item(
            Key={"pk": self._task_pk(job_id, task_id), "sk": f"TASK#{stage_id}#{task_id}"},
            ConsistentRead=True,
            ProjectionExpression="pk",
        ).get("Item")
        if item is not None:
            return True
        legacy_item = self.table.get_item(
            Key={"pk": self._pk(job_id), "sk": f"TASK#{stage_id}#{task_id}"},
            ConsistentRead=True,
            ProjectionExpression="pk",
        ).get("Item")
        return legacy_item is not None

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
        return sorted(
            (self._with_striped_completion_count(stage) for stage in stages),
            key=lambda item: item["stage_id"],
        )

    def mark_job_complete(
        self, *, job_id: str, result_manifest_uri: str, final_results: dict[str, Any]
    ) -> None:
        try:
            self.table.update_item(
                Key={"pk": self._pk(job_id), "sk": "JOB"},
                UpdateExpression=(
                    "SET #status = :complete, result_manifest_uri = :uri, "
                    "final_results_json = :final_results, updated_at = :updated_at"
                ),
                ConditionExpression="attribute_exists(pk) AND #status <> :failed",
                ExpressionAttributeNames={"#status": "status"},
                ExpressionAttributeValues={
                    ":complete": "complete",
                    ":failed": "failed",
                    ":uri": result_manifest_uri,
                    ":final_results": _json_dumps(final_results),
                    ":updated_at": _utc_now(),
                },
            )
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
                raise

    def get_job(self, *, job_id: str) -> dict[str, Any]:
        item = self.table.get_item(Key={"pk": self._pk(job_id), "sk": "JOB"}, ConsistentRead=True).get(
            "Item"
        )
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

    def _pacer_key(self, job_id: str, stage_id: str, memory_mb: int) -> dict[str, str]:
        return {"pk": self._pk(job_id), "sk": f"PACE#{stage_id}#{int(memory_mb)}"}

    @staticmethod
    def _pacer_view(item: dict[str, Any], resumed: bool) -> dict[str, Any]:
        dispatched = item.get("dispatched_at_epoch_ms")
        return {
            "claims": [str(c) for c in item.get("claims", [])],
            "resumed": resumed,
            "dispatched_at_epoch_ms": None if dispatched is None else int(dispatched),
        }

    def create_dispatch_pacer(
        self,
        *,
        job_id: str,
        stage_id: str,
        memory_mb: int,
        total: int,
        wave: int,
        dispatched_at_epoch_ms: int,
    ) -> bool:
        try:
            self.table.put_item(
                Item={
                    **self._pacer_key(job_id, stage_id, memory_mb),
                    "job_id": job_id,
                    "stage_id": stage_id,
                    "memory_mb": int(memory_mb),
                    "total": int(total),
                    "wave": int(wave),
                    "claims": [],
                    "dispatched_at_epoch_ms": int(dispatched_at_epoch_ms),
                    "expires_at": _ttl_epoch_seconds(),
                },
                ConditionExpression="attribute_not_exists(pk) AND attribute_not_exists(sk)",
            )
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                return False
            raise

    def claim_paced_task(
        self, *, job_id: str, stage_id: str, memory_mb: int, finisher: str, pending: int
    ) -> dict[str, Any] | None:
        # One conditional list append: each claim position (pending task) is
        # handed out once, and a finisher that already claimed keeps its claim.
        key = self._pacer_key(job_id, stage_id, memory_mb)
        try:
            response = self.table.update_item(
                Key=key,
                UpdateExpression="SET #claims = list_append(#claims, :claim)",
                ConditionExpression=(
                    "attribute_exists(pk) AND size(#claims) < :pending AND NOT contains(#claims, :finisher)"
                ),
                ExpressionAttributeNames={"#claims": "claims"},
                ExpressionAttributeValues={
                    ":claim": [finisher],
                    ":pending": int(pending),
                    ":finisher": finisher,
                },
                ReturnValues="ALL_NEW",
            )
            return self._pacer_view(response["Attributes"], False)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
                raise
        item = self.table.get_item(Key=key, ConsistentRead=True).get("Item")
        if item is None or finisher not in [str(c) for c in item.get("claims", [])]:
            return None
        return self._pacer_view(item, True)

    def get_dispatch_pacer(self, *, job_id: str, stage_id: str, memory_mb: int) -> dict[str, Any] | None:
        item = self.table.get_item(
            Key=self._pacer_key(job_id, stage_id, memory_mb), ConsistentRead=True
        ).get("Item")
        if item is None:
            return None
        return {**self._pacer_view(item, False), "total": int(item["total"]), "wave": int(item["wave"])}
