"""Receipt reconciliation with a local DynamoDB emulator and synthetic Lambda text logs."""

import json

import boto3
import moto
import pytest
from cloud import price
from reproduction.common import EvidenceError
from vivace.lambda_exec.dag_async import AsyncTaskCommit, DynamoDbAsyncJobStore
from vivace.observation_exec.aws_meter import AwsMeter


@pytest.fixture()
def sample():
    client = AwsMeter()
    client.calls.update({"s3.GetObject": 1, "s3.HeadBucket": 2})
    client.read_units = 1.5
    usage = {
        "client": client.report(),
        "part_bytes": 17,
        "stages": {"s0": ["reader"], "s1": ["root"]},
        "prewarms": 1,
        "tiers": [1024, 512],
        "started_ms": 10000,
        "finished_ms": 11000,
    }
    row = dict(
        job_id="obs-sample",
        case="fixture",
        goal="L",
        trial=1,
        plan="sample",
        usage=usage,
        execution_s=0.9,
        graph_s=0.1,
        resent=0,
    )
    # The root used the same invocation that finished the leaf.
    tasks = {
        key: dict(lambda_request_id="work", memory_mb=1024, process_invocations_before=0)
        for key in ("reader", "root")
    }
    tasks["reader"]["s3_requests"] = {"put": {"bytes": 70}}
    tasks["root"]["s3_requests"] = {"get": {"n": 1, "bytes": 30}}
    task = AwsMeter()
    task.calls.update({"s3.GetObject": 3, "s3.PutObject": 1})
    task.write_units = 2

    def event():
        return json.dumps(
            dict(job_id="obs-sample", lambda_request_id="work", observation_aws=task.final_report())
        )

    initial = event()
    task.calls.update({"s3.HeadBucket": 1})
    late = event()
    lines = [
        "REPORT RequestId: other\tDuration: 2 ms\tBilled Duration: 2 ms\tMemory Size: 3008 MB",
        late,
        initial,
        late,
        json.dumps(dict(job_id="obs-sample", observation_prewarm=dict(lambda_request_id="prepare"))),
        "REPORT RequestId: work\tDuration: 895 ms\tBilled Duration: 900 ms\tMemory Size: 1024 MB\tInit Duration: 5 ms",
        "REPORT RequestId: prepare\tDuration: 100 ms\tBilled Duration: 100 ms\tMemory Size: 512 MB",
    ]
    return row, tasks, lines


def test_price_per_invocation(sample):
    result = price.reprice(*sample)
    assert result["tasks"] == 2 and result["calls"] == 2 and result["prewarms"] == 1
    assert result["first_tasks"] == result["first_with_init"] == 1 and result["min_prior_calls"] == 0
    assert result["gets"] == 4 and result["express_gets"] == 2 and result["heads"] == 3
    assert result["billed_mib_ms"] == 1024 * 900 + 512 * 100
    assert result["lambda_usd"] == pytest.approx(0.95 * 1.33334e-5 + 4e-7, abs=1e-14)
    assert result["storage_usd"] == pytest.approx(
        2 * 4e-7 + 1.13e-6 + 5 * 3e-8 + 70 * 3.2e-12 + 47 * 6e-13, abs=1e-14
    )
    assert result["dynamodb_usd"] == pytest.approx(1.5 * 1.25e-7 + 2 * 6.25e-7, abs=1e-14)


@pytest.mark.parametrize("remove", [2, 4, 5, 6])
def test_missing_receipt(sample, remove):
    row, tasks, lines = sample
    lines.pop(remove)
    with pytest.raises(EvidenceError):
        price.reprice(row, tasks, lines)


def test_read_both_commit_formats(sample):
    row, tasks, lines = sample
    with moto.mock_aws():
        region = "us-west-2"
        db = boto3.resource("dynamodb", region_name=region)
        db.create_table(
            TableName="jobs",
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[
                dict(AttributeName="pk", KeyType="HASH"),
                dict(AttributeName="sk", KeyType="RANGE"),
            ],
            AttributeDefinitions=[dict(AttributeName=k, AttributeType="S") for k in ("pk", "sk")],
        )
        jobs = DynamoDbAsyncJobStore(
            "jobs", resource=db, client=boto3.client("dynamodb", region_name=region)
        )
        jobs.create_job(
            job_id=row["job_id"],
            request_manifest_uri="",
            plan_manifest_uri="",
            expected_worker_count=1,
            has_merge_tasks=True,
        )
        for stage, (key,) in row["usage"]["stages"].items():
            stripes = 64 if stage == "s0" else 1
            jobs.create_stage(
                job_id=row["job_id"], stage_id=stage, expected_task_count=1, counter_stripes=stripes
            )
            commit = AsyncTaskCommit(
                row["job_id"],
                stage,
                key,
                0,
                "ok",
                {},
                "",
                tasks[key],
                "2001-01-01T00:00:00Z",
                counter_stripes=stripes,
            )
            if stripes == 1:
                jobs.commit_task_ledger(commit)
            else:
                jobs.commit_task_once(commit)
        loaded = price.committed(jobs, row)
        assert price.reprice(row, loaded, lines) == price.reprice(*sample)
