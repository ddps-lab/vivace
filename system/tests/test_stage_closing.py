"""Test striped stage counters, inline outputs and root execution by the final worker."""

import json
import threading
from datetime import datetime, timezone

import pytest

from vivace.lambda_exec.dag_async import (
    AsyncTaskCommit,
    DynamoDbAsyncJobStore,
    LocalAsyncJobStore,
    LocalAsyncTaskQueue,
    _stage_counter_stripe,
)
from vivace.lambda_exec.protocol import ExchangeRef
from vivace.observation_exec import async_backend as backend
from vivace.observation_exec.algebra import canonical
from vivace.observation_exec.async_backend import (
    handle_task,
    object_reference,
    stripe_expected,
    submit,
)
from vivace.observation_exec.codec import ObjectStore
from vivace.observation_exec.key_exchange_graph import stage_stripes
from vivace.observation_exec.oracle import evaluate

from .fixtures import case

F = __import__("fractions").Fraction


def test_only_a_small_stage_of_stored_outputs_keeps_the_ledger():
    stages = {"s0": [0] * 16, "s1": [0] * 8, "s2": [0]}
    assert stage_stripes(stages) == {"s0": 64, "s1": 64, "s2": 1}
    assert stage_stripes(stages, stored=("s0",)) == {"s0": 1, "s1": 64, "s2": 1}
    assert stage_stripes({"s0": [0] * 16}, union=True) == {"s0": 1}
    assert stage_stripes({"s0": [0] * 17}, union=True) == {"s0": 64}
    assert (
        stage_stripes(stages, stored=("s0",), references=600)["s0"] == 64
    )  # part names do not fit one item


def run(tmp_path, monkeypatch, *, name="run", jobs=None, **options):
    graph, query, rows = case(tmp_path, **options)
    jobs, queue, store = jobs or LocalAsyncJobStore(), LocalAsyncTaskQueue(), ObjectStore(tmp_path)
    submit(graph, store, jobs, queue)
    delivered = []
    while len(queue):
        for message in reversed(queue.drain()):
            delivered.append(message.task_id)
            monkeypatch.setenv("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", str(message.memory_mb))
            handle_task(message, store, jobs, queue, invocation_id="invoke-" + message.task_id)
    job = jobs.get_job(job_id=graph["job_id"])
    return graph, jobs, store, delivered, job, evaluate(query, rows, F(0), F(2))


def test_the_closer_asks_for_the_lease_and_the_commits_only(tmp_path, monkeypatch):
    calls = []

    class Counting(LocalAsyncJobStore):
        def __getattribute__(self, name):
            value = super().__getattribute__(name)
            if name in (
                "get_stage",
                "completed_task_count",
                "claim_next_stage_schedule",
                "get_task_commits",
                "close_stripe",
                "arrive",
            ):
                calls.append(name)
            return value

    graph, jobs, store, delivered, job, expected = run(
        tmp_path, monkeypatch, jobs=Counting(), root_continuation=True
    )
    assert job["status"] == "complete", job
    assert canonical(
        store.read_message(object_reference(store, job["final_results"]["message"])).records
    ) == canonical(expected)
    assert "get_stage" not in calls and "completed_task_count" not in calls
    wide = [s for s, n in graph["stages"].items() if len(n) > 1]
    assert (
        calls.count("arrive") == sum(len(graph["stages"][s]) for s in wide) and "close_stripe" not in calls
    )
    # one read by the closer of every wide stage; the tasks of the second stage get their inputs with their messages
    assert calls.count("get_task_commits") == len(wide)
    assert graph["root"] not in delivered


def test_the_root_reads_its_document_and_small_inputs_without_an_object(tmp_path, monkeypatch):
    graph, jobs, store, delivered, job, _ = run(tmp_path, monkeypatch, root_continuation=True)
    last = sorted(graph["stages"])[-2]
    outputs = [c["outputs"]["message"] for (j, s, t), c in jobs.commits.items() if s == last]
    assert outputs and all(
        o.get("inline") for o in outputs
    )  # nothing of the stage before the root is stored
    root = next(c for (j, s, t), c in jobs.commits.items() if t == graph["root"])
    assert root["metrics"]["execution_path_grade"] == "root_in_place"
    assert root["metrics"].get("graph_part_source") in (None, "core")
    assert job["status"] == "complete"


def test_one_of_many_simultaneous_closers_gets_the_lease():
    jobs, stage, job, n = LocalAsyncJobStore(), "s0", "obs-race", 32
    jobs.create_job(
        job_id=job,
        request_manifest_uri="",
        plan_manifest_uri="",
        expected_worker_count=n,
        has_merge_tasks=True,
    )
    jobs.create_stage(job_id=job, stage_id=stage, expected_task_count=n, counter_stripes=64)
    names = [f"t{i}" for i in range(n)]
    expected, won, gate = stripe_expected(set(names), 64), [], threading.Barrier(n)

    def finish(name):
        ref = ExchangeRef("local://x", 1, 1, "0" * 64, format="x", task_id=name)
        gate.wait()
        assert jobs.commit_task_once(
            AsyncTaskCommit(
                job,
                stage,
                name,
                0,
                "ok",
                {"message": ref},
                "",
                {},
                datetime.now(timezone.utc).isoformat(),
                counter_stripes=64,
            )
        )
        if jobs.close_stripe(
            job_id=job,
            stage_id=stage,
            task_id=name,
            counter_stripes=64,
            stripe_expected=expected,
            committed=True,
        ):
            epoch, commits = backend._claim_closed_stage(jobs, job, stage, set(names), name, 1000)
            if epoch is not None:
                won.append((name, len(commits)))

    threads = [threading.Thread(target=finish, args=(name,)) for name in names]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(won) == 1 and won[0][1] == n


def test_dynamodb_counts_a_stripe_of_one_task_without_reading_it():
    import boto3
    import moto

    with moto.mock_aws():
        resource = boto3.resource("dynamodb", region_name="us-west-2")
        resource.create_table(
            TableName="jobs",
            BillingMode="PAY_PER_REQUEST",
            KeySchema=[dict(AttributeName="pk", KeyType="HASH"), dict(AttributeName="sk", KeyType="RANGE")],
            AttributeDefinitions=[
                dict(AttributeName="pk", AttributeType="S"),
                dict(AttributeName="sk", AttributeType="S"),
            ],
        )
        jobs = DynamoDbAsyncJobStore(
            "jobs", resource=resource, client=boto3.client("dynamodb", region_name="us-west-2")
        )
        job, stage, names = "obs-dynamo", "s0", [f"t{i}" for i in range(9)]
        jobs.create_job(
            job_id=job,
            request_manifest_uri="",
            plan_manifest_uri="",
            expected_worker_count=9,
            has_merge_tasks=True,
        )
        jobs.create_stage(job_id=job, stage_id=stage, expected_task_count=9, counter_stripes=64)
        expected, reads, closed = stripe_expected(set(names), 64), [], []
        table_get = jobs.table.get_item
        jobs.table.get_item = lambda **k: (reads.append(k["Key"]["sk"]), table_get(**k))[1]
        for name in names:
            ref = ExchangeRef("s3://example.invalid/x", 1, 1, "0" * 64, format="x", task_id=name)
            assert jobs.commit_task_once(
                AsyncTaskCommit(
                    job,
                    stage,
                    name,
                    0,
                    "ok",
                    {"message": ref},
                    "",
                    {},
                    datetime.now(timezone.utc).isoformat(),
                    counter_stripes=64,
                )
            )
            closed.append(
                jobs.close_stripe(
                    job_id=job,
                    stage_id=stage,
                    task_id=name,
                    counter_stripes=64,
                    stripe_expected=expected,
                    committed=True,
                )
            )
        shared = [n for n in names if expected[_stage_counter_stripe(n, 64)] > 1]
        assert closed == [False] * 8 + [True] and len(reads) == len(shared)
        epoch, commits = backend._claim_closed_stage(jobs, job, stage, set(names), "me", 1000)
        assert (
            epoch == 1
            and {c["task_id"] for c in commits} == set(names)
            and all(c["status"] == "ok" for c in commits)
        )
        assert backend._claim_closed_stage(jobs, job, stage, set(names), "other", 1001) == (None, None)
        assert jobs.complete_next_stage_schedule(job_id=job, stage_id=stage, owner="me", epoch=epoch)


def test_a_failed_task_never_closes_its_stripe(tmp_path):
    jobs, stage, job = LocalAsyncJobStore(), "s0", "obs-failed"
    jobs.create_job(
        job_id=job,
        request_manifest_uri="",
        plan_manifest_uri="",
        expected_worker_count=1,
        has_merge_tasks=True,
    )
    jobs.create_stage(job_id=job, stage_id=stage, expected_task_count=1, counter_stripes=64)
    jobs.commit_task_once(
        AsyncTaskCommit(
            job,
            stage,
            "t0",
            0,
            "error",
            {},
            "",
            {},
            datetime.now(timezone.utc).isoformat(),
            dict(code="X", detail="x"),
            counter_stripes=64,
        )
    )
    assert not jobs.close_stripe(
        job_id=job,
        stage_id=stage,
        task_id="t0",
        counter_stripes=64,
        stripe_expected=stripe_expected({"t0"}, 64),
        committed=False,
    )


@pytest.mark.parametrize("wide", [False, True])
def test_a_message_and_a_result_part_write_the_objects_they_wrote_before(tmp_path, wide):
    import polars as pl

    from vivace.observation_exec.codec import MESSAGE_PARQUET

    n = 200_000 if wide else 10
    table = pl.DataFrame({"a": range(n), "b": [i % 7 for i in range(n)]})
    store = ObjectStore(tmp_path)
    ref = store.write_result_part("jobs/x/part", table, {"rows": n}, {"owner": "t0"})
    header = json.loads(store.get({k: ref[k] for k in ("key", "bytes", "sha256")}))
    assert (
        header["payload"]["key"] == "jobs/x/part.parquet"
        and header["owner"] == "t0"
        and header["records"] == {"rows": n}
    )
    body = store.get(header["payload"])  # checks its size and digest
    assert pl.read_parquet(__import__("io").BytesIO(body)).equals(table) and ref["payload_bytes"] == len(
        body
    )
    assert ref["message_bytes"] == ref["bytes"] + len(body) and store.puts == 2 and MESSAGE_PARQUET


def test_status_of_an_answer_in_every_form_the_endpoint_may_use():
    from vivace.observation_exec.wave_calls import status_of

    for block, status in (
        (b"\x88", 200),
        (b"\x48\x03202", 202),
        (b"\x48\x82\x10\x05", 202),
        (b"\x20\x08\x03429", 429),
        (b"\x8c", 400),
        (b"\x00\x01a", 0),
        (b"", 0),
        (b"\x48\x02", 0),
    ):
        assert status_of(block) == status


@pytest.mark.parametrize("answered", [{0: 202, 1: 202, 2: 202}, {0: 202, 2: 429}, {}])
def test_a_call_the_wave_did_not_place_goes_out_by_the_ordinary_client(monkeypatch, answered):
    from vivace.observation_exec import wave_calls
    from vivace.observation_exec.dispatch import InvokeTaskQueue

    sent, waves = [], []

    class Client:
        def invoke(self, **kwargs):
            sent.append(json.loads(kwargs["Payload"])["task"]["task_id"])
            return {"StatusCode": 202}

    class Process:
        ready = [object()]

        def send(self, calls, times=None):
            waves.append([(key, function, qualifier) for key, function, qualifier, _ in calls])
            return answered

    monkeypatch.setattr(wave_calls, "PROCESS", Process())
    queue = InvokeTaskQueue({512: "fn-512"}, client=Client(), versions_by_memory_mb={512: "7"})
    messages = [
        (
            backend.QueueMessage("obs-w", "s1", f"t{i}", dict(key="g", bytes=1, sha256="0"), memory_mb=512),
            512,
        )
        for i in range(3)
    ]
    queue.enqueue_many(messages, graph_document=b"graph")
    placed = {i for i, status in answered.items() if status == 202}
    assert waves == [[(i, "fn-512", "7") for i in range(3)]]
    assert sorted(sent) == [f"t{i}" for i in range(3) if i not in placed] and queue.invocations == 3
    record = queue.take_dispatch()
    assert record["tasks"] == 3 and record["sent_together"] == len(placed)
    assert (
        record["transport"] == ("one_connection" if placed else "botocore")
        and len(record["accepted_by_quarter_seconds"]) == 4
    )


def test_documents_read_ahead_are_those_read_at_the_barrier_and_a_failed_read_is_repeated(
    tmp_path, monkeypatch
):
    from vivace.observation_exec import graph_parts

    graph, _, _ = case(tmp_path, dispatch="invoke", control_validation="binding")
    store, reads = ObjectStore(tmp_path), []
    core, parts = graph_parts.split(graph)
    split = graph_parts.SplitGraph(core)
    split.parts = {task: backend.json_bytes(part) for task, part in parts.items()}
    name, body, blob_name, blob, _ = graph_parts.stored_documents(split)
    store.put(blob_name, blob)
    stored = json.loads(graph_parts.decompress(body))
    first, second = sorted(stored["stages"])[:2]
    original = graph_parts.stage_frames

    def counted(*args, **kwargs):
        reads.append(kwargs)
        if len(reads) == 1 and fail:
            raise OSError("the read failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(graph_parts, "stage_frames", counted)
    for fail in (False, True):
        reads.clear()
        before = store.gets
        ahead = backend.StageAhead(stored, first, store)
        assert store.gets == before + 1
        assert ahead.frames(stored, second, store) == original(store, stored, second, count=False)
        assert len(reads) == 1 + fail
        ahead.close()
    last = backend.StageAhead(stored, sorted(stored["stages"])[-2], store)  # a single root needs neither
    assert last.pool is None
    last.close()


def test_the_closer_reads_the_outputs_of_a_wide_stage_side_by_side_and_no_metrics():
    from vivace.lambda_exec import dag_async

    commits = {}
    store = DynamoDbAsyncJobStore.__new__(DynamoDbAsyncJobStore)
    store.table_name = "jobs"
    reads = []

    class Client:
        def batch_get_item(self, RequestItems):
            asked = RequestItems["jobs"]
            reads.append(asked)
            found = [
                commits[(k["pk"]["S"], k["sk"]["S"])]
                for k in asked["Keys"]
                if (k["pk"]["S"], k["sk"]["S"]) in commits
            ]
            if "ProjectionExpression" in asked:
                names = [n.strip() for n in asked["ProjectionExpression"].split(",")]
                names = [asked["ExpressionAttributeNames"].get(n, n) for n in names]
                found = [{k: v for k, v in item.items() if k in names} for item in found]
            return {"Responses": {"jobs": found}}

    store.client = Client()
    tasks = [f"t{i:03d}" for i in range(97)]
    for i, task in enumerate(tasks):
        pk, sk = store._task_pk("obs-j", task), f"TASK#s0#{task}"
        commits[(pk, sk)] = dag_async._ddb_item(
            dict(
                pk=pk,
                sk=sk,
                job_id="obs-j",
                stage_id="s0",
                task_id=task,
                status="ok",
                attempt=0,
                outputs_z=dag_async._packed_json({"message": {"key": f"k{i}"}}),
                metrics_z=dag_async._packed_json({"a": i}),
            )
        )
    outputs = store.get_task_outputs(job_id="obs-j", stage_id="s0", task_ids=tasks)
    assert sorted(len(r["Keys"]) for r in reads) == [17, 40, 40] and all(
        "metrics" not in r["ProjectionExpression"] for r in reads
    )
    whole = store.get_task_commits(job_id="obs-j", stage_id="s0", task_ids=tasks)
    assert [c["task_id"] for c in outputs] == [c["task_id"] for c in whole] == tasks and whole[3][
        "metrics"
    ] == {"a": 3}
    assert [{k: c[k] for k in ("status", "attempt", "outputs")} for c in outputs] == [
        {k: c[k] for k in ("status", "attempt", "outputs")} for c in whole
    ] and outputs[3]["metrics"] == {}
    assert LocalAsyncJobStore().get_task_outputs(job_id="obs-j", stage_id="s0", task_ids=[]) == []


def arriving(jobs, graph, stage, task, owner, status="ok", key="out"):
    commit = AsyncTaskCommit(
        graph["job_id"],
        stage,
        task,
        0,
        status,
        {"message": ExchangeRef("s3://example.invalid/" + key + task, 1, 1, "0" * 8)},
        "",
        {},
        datetime.now(timezone.utc).isoformat(),
        counter_stripes=64,
    )
    return backend.commit_arriving(graph, commit, jobs, backend.arrivals_of(graph, stage, jobs), owner)


def stage_of(n, **options):
    graph = dict(
        job_id="obs-arrive",
        counter_stripes={"s0": 64},
        stages={"s0": [{"$type": "Plan", "node": f"t{i}"} for i in range(n)]},
        **options,
    )
    jobs = LocalAsyncJobStore()
    jobs.create_job(
        job_id=graph["job_id"],
        request_manifest_uri="",
        plan_manifest_uri="",
        expected_worker_count=n,
        has_merge_tasks=True,
    )
    jobs.create_stage(job_id=graph["job_id"], stage_id="s0", expected_task_count=n, counter_stripes=64)
    return graph, jobs


def test_one_of_many_simultaneous_arrivals_closes_the_stage_with_every_commit(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    graph, jobs = stage_of(40)
    start, original = threading.Barrier(40), jobs.commit_task_record

    def slow(commit):  # the last commits land after the last arrival
        __import__("time").sleep(0.02 if int(commit.task_id[1:]) % 3 else 0.0)
        return original(commit)

    monkeypatch.setattr(jobs, "commit_task_record", slow)

    def one(i):
        start.wait()
        return arriving(jobs, graph, "s0", f"t{i}", f"owner{i}")

    with ThreadPoolExecutor(40) as pool:
        found = list(pool.map(one, range(40)))
    assert all(committed for committed, _ in found)
    ((epoch, commits),) = [closed for _, closed in found if closed]
    assert epoch == 1 and [c["task_id"] for c in commits] == sorted(f"t{i}" for i in range(40))
    assert {c["task_id"]: c["outputs"]["message"]["uri"] for c in commits} == {
        f"t{i}": f"s3://example.invalid/outt{i}" for i in range(40)
    }


def test_the_outputs_of_the_delivery_that_committed_count_and_a_failed_task_never_arrives():
    graph, jobs = stage_of(2)
    assert arriving(jobs, graph, "s0", "t0", "a") == (True, False)
    assert arriving(jobs, graph, "s0", "t0", "a2", key="again") == (False, False)  # on the list once
    committed, (epoch, commits) = arriving(jobs, graph, "s0", "t1", "b")
    assert committed and [c["outputs"]["message"]["uri"] for c in commits] == [
        "s3://example.invalid/outt0",
        "s3://example.invalid/outt1",
    ]
    # a second delivery of the last task finds the lease taken
    assert arriving(jobs, graph, "s0", "t1", "b2", key="again") == (False, False)


def test_a_stage_whose_closer_died_is_closed_by_its_commits(tmp_path, monkeypatch):
    graph, query, rows = case(tmp_path, root_continuation=False)
    jobs, queue, store = LocalAsyncJobStore(), LocalAsyncTaskQueue(), ObjectStore(tmp_path)
    submit(graph, store, jobs, queue)
    messages = queue.drain()
    original, died = backend.advance, []

    def dies(g, ref, stage, *args, **kwargs):
        if kwargs.get("arrival") and not died:
            died.append(kwargs["current_task_id"])
            jobs.stages[(graph["job_id"], stage)]["schedule_lease_until_epoch_s"] = (
                0  # (its lease has expired)
            )
            raise OSError("the environment went away")
        return original(g, ref, stage, *args, **kwargs)

    monkeypatch.setattr(backend, "advance", dies)
    for message in messages:
        monkeypatch.setenv("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", str(message.memory_mb))
        try:
            handle_task(message, store, jobs, queue, invocation_id="first-" + message.task_id)
        except OSError:
            pass
    assert died and not len(queue)
    last = next(m for m in messages if m.task_id == died[0])
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", str(last.memory_mb))
    handle_task(backend.replace(last, attempt=1), store, jobs, queue, invocation_id="second")
    while len(queue):
        for message in queue.drain():
            monkeypatch.setenv("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", str(message.memory_mb))
            handle_task(message, store, jobs, queue, invocation_id="invoke-" + message.task_id)
    job = jobs.get_job(job_id=graph["job_id"])
    assert job["status"] == "complete", job
    assert canonical(
        store.read_message(object_reference(store, job["final_results"]["message"])).records
    ) == canonical(evaluate(query, rows, F(0), F(2)))


def test_the_dynamodb_arrival_is_one_update_that_returns_the_list():
    store, calls = DynamoDbAsyncJobStore.__new__(DynamoDbAsyncJobStore), []

    class Table:
        arrived = set()

        def update_item(self, **kwargs):
            calls.append(kwargs)
            self.arrived |= kwargs["ExpressionAttributeValues"][":position"]
            return {"Attributes": {"arrived": set(self.arrived)}}

    store.table = Table()
    assert [store.arrive(job_id="obs-j", stage_id="s0", position=p) for p in (3, 0, 3)] == [1, 2, 2]
    assert all(c["ReturnValues"] == "ALL_NEW" and c["Key"]["sk"] == "ARRIVED#s0" for c in calls)


def test_reducers_of_an_ordinary_graph_get_their_inputs_with_the_message(tmp_path, monkeypatch):
    """The same answer, and no reducer reads a commit."""
    graph, query, rows = case(tmp_path, root_continuation=False)
    reads = []

    class Reading(LocalAsyncJobStore):
        def get_task_commits(self, **kwargs):
            reads.append(sorted(kwargs["task_ids"]))
            return super().get_task_commits(**kwargs)

    class Carrying(LocalAsyncTaskQueue):
        carries_task_extras = True

    jobs, queue, store = Reading(), Carrying(), ObjectStore(tmp_path)
    submit(graph, store, jobs, queue)
    carried = {}
    while len(queue):
        for message in queue.drain():
            carried[message.task_id] = message.carried_inputs
            monkeypatch.setenv("AWS_LAMBDA_FUNCTION_MEMORY_SIZE", str(message.memory_mb))
            handle_task(message, store, jobs, queue, invocation_id="invoke-" + message.task_id)
    job = jobs.get_job(job_id=graph["job_id"])
    assert job["status"] == "complete", job
    assert canonical(
        store.read_message(object_reference(store, job["final_results"]["message"])).records
    ) == canonical(evaluate(query, rows, F(0), F(2)))
    stages = sorted(graph["stages"])
    middle = [backend.encoded_node_id(n) for s in stages[1:-1] for n in graph["stages"][s]]
    assert middle and all(carried[t] for t in middle)
    assert len(reads) == len(stages) - 1  # the closer's own read of each stage


@pytest.mark.parametrize("graph", [None, b"graph bytes" * 30, b"x" * 230_000])
def test_a_message_is_written_as_its_payload_whatever_it_shares(graph):
    import base64

    from vivace.observation_exec.dispatch import (
        INVOKE_PAYLOAD_MAX_BYTES,
        InvokeTaskQueue,
    )
    from vivace.observation_exec.task_inputs import Carried

    queue = InvokeTaskQueue({512: "fn"}, client=None)
    inputs = {
        'p"0': {"message": {"uri": "k\u00e9\\", "rows": 3, "inline": None}},
        "p1": {"message": {"rows": 1.5}},
    }
    for carried in (None, inputs, Carried(inputs)):
        for document in (None, "ZG9j"):
            message = backend.QueueMessage(
                "obs-w",
                "s1",
                't"0',
                dict(key="g", bytes=1, sha256="0"),
                memory_mb=512,
                task_document=document,
                carried_inputs=carried,
            )
            wanted = json.dumps(queue.payload(message, graph), separators=(",", ":")).encode()
            if len(wanted) > INVOKE_PAYLOAD_MAX_BYTES:
                wanted = json.dumps(queue.payload(message), separators=(",", ":")).encode()
            assert queue.encoded(message, graph) == wanted
            if graph is not None:
                assert (
                    queue.encoded(message, None, encoded_graph=base64.b64encode(graph).decode()) == wanted
                )


def test_a_directory_bucket_is_opened_ahead_once_and_another_bucket_never():
    from types import SimpleNamespace

    from vivace.observation_exec import s3_store

    asked = []

    class Client:
        def head_bucket(self, Bucket):
            asked.append(Bucket)
            if Bucket.startswith("bad"):
                raise OSError("no session")

    s3_store._opened.clear()
    for bucket in (
        "plain",
        "x--usw2-az1--x-s3",
        "x--usw2-az1--x-s3",
        "bad--usw2-az1--x-s3",
        "bad--usw2-az1--x-s3",
    ):
        thread = s3_store.open_ahead(SimpleNamespace(bucket=bucket, client=Client()))
        if thread is not None:
            thread.join()
    assert asked == ["x--usw2-az1--x-s3", "bad--usw2-az1--x-s3", "bad--usw2-az1--x-s3"]
    s3_store._opened.clear()
    assert s3_store.open_ahead(ObjectStore.__new__(ObjectStore)) is None


@pytest.mark.parametrize("kind", ["Event", "RequestResponse"])
def test_a_wave_of_synchronous_calls_is_awaited_and_a_failed_one_goes_out_again(monkeypatch, kind):
    from vivace.observation_exec import wave_calls
    from vivace.observation_exec.dispatch import DispatchRouter, InvokeTaskQueue

    again, log = [], []

    class Client:
        def invoke(self, **kwargs):
            again.append((json.loads(kwargs["Payload"])["task"]["task_id"], kwargs["InvocationType"]))
            return {"StatusCode": 202}

    class Connection:
        closed = None

        def outcomes(self, streams, timeout):
            log.append(("outcomes", timeout > 0))
            return {key: {0: 202, 1: 500, 2: 429, 3: 0}[key] for key in streams.values()}

    connection = Connection()

    class Process:
        ready = [connection]

        def send(self, calls, times=None):
            log.append("send")
            return {key: 202 for key, *_ in calls}

        def call(self, calls):
            log.append("call")
            return [(connection, {2 * i + 1: key for i, (key, *_) in enumerate(calls)})]

    monkeypatch.setattr(wave_calls, "PROCESS", Process())
    queue = InvokeTaskQueue({512: "fn-512"}, client=Client(), versions_by_memory_mb={512: "7"})
    router = DispatchRouter(None, queue)
    graph = dict(dispatch="invoke", deployment_versions={"512": "7"}, reader=dict(wave_kind=kind))
    assert backend.task_queue_for(graph, router) is queue
    messages = [
        (
            backend.QueueMessage("obs-w", "s1", f"t{i}", dict(key="g", bytes=1, sha256="0"), memory_mb=512),
            512,
        )
        for i in range(4)
    ]
    queue.enqueue_many(messages, graph_document=b"graph")
    assert not again and queue.take_dispatch()["sent_together"] == 4
    awaited = router.await_calls(10.0)
    if kind == "Event":
        assert awaited is None and log == ["send"]
    else:  # refused and failed calls are repeated asynchronously; an unanswered one may still run
        assert (
            awaited["calls"] == 4
            and awaited["sent_again"] == ["t1", "t2"]
            and again == [("t1", "Event"), ("t2", "Event")]
        )
        assert router.await_calls(10.0) is None and log == ["call", ("outcomes", True)]


def test_a_function_error_is_told_from_a_report():
    from vivace.observation_exec.wave_calls import function_error

    assert function_error(b'{"errorMessage": "x", "errorType": "Runtime.OutOfMemory"}')
    assert not function_error(b'{"task_id": "t", "dispatch": "invoke"}')
    assert not function_error(b'{"task_id": "\\"errorType\\"", "dispatch": "invoke"}') and function_error(
        b'{"errorType":'
    )


def test_the_dynamodb_record_is_one_conditional_put_that_the_transaction_would_have_written():
    from botocore.exceptions import ClientError

    from vivace.lambda_exec import dag_async

    store, calls, items = DynamoDbAsyncJobStore.__new__(DynamoDbAsyncJobStore), [], {}
    store.table_name = "jobs"

    class Client:
        def put_item(self, TableName, Item, ConditionExpression):
            calls.append("put")
            key = Item["pk"]["S"], Item["sk"]["S"]
            if key in items:
                raise ClientError({"Error": {"Code": "ConditionalCheckFailedException"}}, "PutItem")
            items[key] = Item

        def transact_write_items(self, TransactItems):
            calls.append("transaction")
            put = TransactItems[0]["Put"]
            items[put["Item"]["pk"]["S"], put["Item"]["sk"]["S"]] = put["Item"]

    store.client = Client()
    commit = AsyncTaskCommit(
        "obs-j",
        "s0",
        "t1",
        0,
        "ok",
        {"message": ExchangeRef("s3://example.invalid/x", 1, 1, "0" * 8)},
        "",
        {"rows": 3},
        datetime.now(timezone.utc).isoformat(),
        counter_stripes=64,
    )
    assert (
        store.commit_task_record(commit) is True
        and store.commit_task_record(commit) is False
        and calls == ["put", "put"]
    )
    (mine,) = items.values()
    items.clear()
    assert store.commit_task_once(commit) is True
    (whole,) = items.values()
    decoded = [dag_async._ddb_decode_item(x) for x in (mine, whole)]
    for item in decoded:
        item["outputs"], item["metrics"] = (
            dag_async._record_field(item, "outputs"),
            dag_async._record_field(item, "metrics"),
        )
        for name in ("expires_at",):
            item.pop(name)
        for name in ("async_task_wall_s", "async_ddb_commit_retry_elapsed_s"):
            item["metrics"].pop(name, None)
    assert decoded[0] == decoded[1]
    failed = backend.replace(commit, task_id="t2", status="error", outputs={}, error={"code": "X"})
    store._pk, store._task_pk = DynamoDbAsyncJobStore._pk, DynamoDbAsyncJobStore._task_pk
    assert (
        store.commit_task_record(failed) is True and calls[-1] == "transaction"
    )  # it also marks the stage and the job


def test_a_stage_row_that_holds_the_whole_count_is_not_counted_again():
    store = DynamoDbAsyncJobStore.__new__(DynamoDbAsyncJobStore)
    row = dict(
        job_id="obs-j",
        stage_id="s0",
        completion_counter_mode="partition_striped_v2",
        completion_counter_stripes=64,
        expected_task_count=5,
        completed_task_count=5,
        schedule_state="leased",
    )
    assert store._with_striped_completion_count(dict(row)) == row
