from __future__ import annotations

import json
import unittest

from vivace_olap.lambda_exec.dag_async import AsyncTaskMessage, TierRoutedSqsAsyncTaskQueue


class FakeSqsClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def send_message(self, **kwargs: object) -> None:
        self.calls.append(kwargs)


class AsyncDagQueueRoutingTests(unittest.TestCase):
    def test_tier_routed_queue_uses_task_memory(self) -> None:
        client = FakeSqsClient()
        queue = TierRoutedSqsAsyncTaskQueue(
            {1024: "https://sqs.example/worker-1024", 3072: "https://sqs.example/worker-3072"},
            client=client,
        )

        queue.enqueue(
            AsyncTaskMessage(
                job_id="job",
                stage_id="stage",
                task_id="task",
                attempt=0,
                task_manifest_uri="s3://bucket/task.json",
            ),
            memory_mb=3072,
        )

        self.assertEqual(client.calls[0]["QueueUrl"], "https://sqs.example/worker-3072")
        body = json.loads(str(client.calls[0]["MessageBody"]))
        self.assertEqual(body["task_id"], "task")

    def test_tier_routed_queue_falls_back_to_default(self) -> None:
        client = FakeSqsClient()
        queue = TierRoutedSqsAsyncTaskQueue(
            {1024: "https://sqs.example/worker-1024"},
            default_queue_url="https://sqs.example/worker-default",
            client=client,
        )

        queue.enqueue(
            AsyncTaskMessage(
                job_id="job",
                stage_id="stage",
                task_id="task",
                attempt=0,
                task_manifest_uri="s3://bucket/task.json",
            ),
            memory_mb=5308,
        )

        self.assertEqual(client.calls[0]["QueueUrl"], "https://sqs.example/worker-default")


if __name__ == "__main__":
    unittest.main()

