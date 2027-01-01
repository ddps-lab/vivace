"""Task commits, stage barriers and queues for local execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vivace.lambda_exec.protocol import ExchangeRef


@dataclass(frozen=True)
class TaskCommit:
    job_id: str
    stage_id: str
    task_id: str
    attempt: int
    status: str
    outputs: dict[str, ExchangeRef]
    metrics: dict[str, Any]
    error: dict[str, Any] | None = None


@dataclass
class StageBarrier:
    job_id: str
    stage_id: str
    expected_task_count: int
    commits: dict[str, TaskCommit] = field(default_factory=dict)
    scheduled_next_stage: bool = False

    @property
    def completed_task_count(self) -> int:
        return len(self.commits)

    @property
    def complete(self) -> bool:
        return self.completed_task_count == self.expected_task_count


class LocalBarrierStore:
    """In-memory barrier store with commit-once task semantics."""

    def __init__(self) -> None:
        self._barriers: dict[tuple[str, str], StageBarrier] = {}
        self.duplicate_commit_count = 0

    def create_stage(self, *, job_id: str, stage_id: str, expected_task_count: int) -> StageBarrier:
        key = (job_id, stage_id)
        if key in self._barriers:
            raise ValueError(f"Stage barrier already exists: {job_id}/{stage_id}")
        barrier = StageBarrier(
            job_id=job_id,
            stage_id=stage_id,
            expected_task_count=expected_task_count,
        )
        self._barriers[key] = barrier
        return barrier

    def get_stage(self, *, job_id: str, stage_id: str) -> StageBarrier:
        return self._barriers[(job_id, stage_id)]

    def commit_task_once(self, commit: TaskCommit) -> bool:
        barrier = self.get_stage(job_id=commit.job_id, stage_id=commit.stage_id)
        if commit.task_id in barrier.commits:
            self.duplicate_commit_count += 1
            return False
        barrier.commits[commit.task_id] = commit
        return True

    def mark_next_stage_scheduled_once(self, *, job_id: str, stage_id: str) -> bool:
        barrier = self.get_stage(job_id=job_id, stage_id=stage_id)
        if barrier.scheduled_next_stage:
            return False
        if not barrier.complete:
            raise ValueError(f"Stage is not complete: {job_id}/{stage_id}")
        barrier.scheduled_next_stage = True
        return True

    def to_metrics(self) -> dict[str, Any]:
        stages = {}
        for (job_id, stage_id), barrier in self._barriers.items():
            stages[f"{job_id}/{stage_id}"] = {
                "expected_task_count": barrier.expected_task_count,
                "completed_task_count": barrier.completed_task_count,
                "complete": barrier.complete,
                "scheduled_next_stage": barrier.scheduled_next_stage,
            }
        return {
            "stage_count": len(self._barriers),
            "duplicate_commit_count": self.duplicate_commit_count,
            "stages": stages,
        }


class LocalTaskQueue:
    """Simple FIFO queue used by the local DAG runner tests."""

    def __init__(self) -> None:
        self._items: list[Any] = []

    def enqueue(self, item: Any) -> None:
        self._items.append(item)

    def drain(self) -> list[Any]:
        items = list(self._items)
        self._items.clear()
        return items

    def __len__(self) -> int:
        return len(self._items)
