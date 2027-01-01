"""Result polling and assembly for client-submitted jobs."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from vivace.result_receiver import Receiver, ResultFailed

from vivace.observation_exec.async_backend import object_reference
from vivace.observation_exec.failure_records import status_view
from vivace.observation_exec.ready_merge import ColumnarReady


class ResultConnections:
    """Keep the S3 connections of the result read open while the job runs.

    After the submit the client knows how many requests its result read sends
    at once: one per part of a union delivery, one otherwise. A background
    thread sends that many read-only requests at once, which opens as many
    connections in the client's pool, and repeats them every `interval`
    seconds until the job is ready: S3 closes a connection that stays idle
    for more than 4 s (still open after 4 s, closed after 8 s; client_path.py
    idle), so the connection opened before the clock is gone when a longer
    job ends. The work overlaps the job. Measured from this host
    (client_path.py union): a union's reader threads that each open their own
    connection take 1.06 s for 9 parts and 2.13 s for 33 parts; on open
    connections 0.54 s and 1.05 s. close() waits for a round in flight and
    returns the receipt.
    """

    def __init__(self, store, count, *, interval=3.0, lifetime=1800.0):
        import threading

        s3, bucket = getattr(store, "client", None), getattr(store, "bucket", None)
        self.count, self.requests, self.rounds, self.error, self.thread = 0, 0, 0, None, None
        if s3 is None or not bucket or count < 1:
            return
        pool = (
            getattr(getattr(getattr(s3, "meta", None), "config", None), "max_pool_connections", None) or 10
        )
        self.count, self.stop = min(count, pool, 32), threading.Event()
        deadline = perf_counter() + lifetime

        def loop():
            with ThreadPoolExecutor(self.count) as workers:
                while perf_counter() < deadline:
                    try:
                        list(workers.map(lambda _: s3.head_bucket(Bucket=bucket), range(self.count)))
                    except Exception as error:  # the result read reports a fault of its own
                        self.error = repr(error)[:200]
                        return
                    self.requests += self.count
                    self.rounds += 1
                    if self.stop.wait(interval):
                        return

        self.thread = threading.Thread(target=loop, name="result-connections", daemon=True)
        self.thread.start()

    def close(self):
        if self.thread is not None:
            self.stop.set()
            self.thread.join()
        return dict(connections=self.count, rounds=self.rounds, requests=self.requests, error=self.error)


def result_requests_at_once(graph):
    """Requests the result read sends at once: one per part of a union delivery, one otherwise."""
    if graph.get("terminal_union") is None:
        return 1
    return len(graph["stages"][max(graph["stages"])])


def read_final(store, final):
    """The final message's records and the instant its table was in client memory.

    The instant is taken inside read_message, at the end of its read_table
    step, because harnesses wrap read_message to reuse its result. A store
    without read_table (a test double) gives no instant.
    """
    read_table, table_at = getattr(store, "read_table", None), []
    if read_table is None:
        return store.read_message(final).records, None
    shadowed = getattr(store, "__dict__", {}).get("read_table")

    def timed_read_table(reference):
        out = read_table(reference)
        table_at.append(perf_counter())
        return out

    store.read_table = timed_read_table
    try:
        records = store.read_message(final).records
    finally:
        if shadowed is None:
            del store.read_table
        else:
            store.read_table = shadowed
    return records, (table_at[0] if table_at else None)


def table_read_result(store, reference, *, meter=None):
    """Merge the result parts and record when the table is ready in memory.

    The client checks the columnar result directly so large answers do not
    require a separate Python object for every row.
    """
    from time import perf_counter, process_time

    import vivace.observation_exec.terminal_delivery as delivery
    from vivace.observation_exec.ready_merge import ColumnarReady

    class TableAnswer(ColumnarReady):
        @property
        def records(self):  # run_once takes the answer's row count from the records
            return range(self.table.height)

    before, began, cpu = store.metrics(), perf_counter(), process_time()
    aws_before = meter.report() if meter is not None else None
    header = store.read_header(reference)
    assert header.get("encoding") == "ready_union", header.get("encoding")
    trace = dict(terminal_delivery="ready_union", manifest_sha256=reference["sha256"])
    table, materialized = delivery.read_union(store, header, trace=trace)
    trace.update(
        client_table_seconds=perf_counter() - began,
        answer_check="table",
        result_rows=table.height,
        canonical_sha256=None,
    )
    trace.update(
        client_result_seconds=perf_counter() - began,
        client_get_requests=store.metrics()["get_requests"] - before["get_requests"],
        client_read_bytes=store.metrics()["object_bytes_read"] - before["object_bytes_read"],
    )
    trace["client_cpu_seconds"] = process_time() - cpu
    if meter is not None:
        after = meter.report()
        trace["client_aws_delta"] = {
            key: {
                name: count - aws_before.get(key, {}).get(name, 0)
                for name, count in after.get(key, {}).items()
            }
            for key in ("api_attempts", "logical_api_calls", "hedge_duplicate_calls")
        }
    trace["audit"] = delivery.audit_receipt(trace)
    return TableAnswer(table, materialized["records"]), trace


def receive(graph, runtime, store, jobs, meter, began, timeout_s, sleep, *, usage=None):
    """Return the materialized answer and the elapsed seconds through table readiness."""
    opened = ResultConnections(store, result_requests_at_once(graph), lifetime=timeout_s)
    try:
        return collect(graph, runtime, store, jobs, meter, began, timeout_s, sleep, opened, usage)
    finally:
        opened.close()


def collect(graph, runtime, store, jobs, meter, began, timeout_s, sleep, opened, usage=None):
    receiver = Receiver(store, graph) if graph.get("terminal_union") is not None else None
    # A result of one task is there when that task has committed; the job row says so two requests later.
    last_stage, root_seen = max(graph["stages"]), False
    watch_root = (
        receiver is None
        and graph.get("terminal_union") is None
        and len(graph["stages"][last_stage]) == 1
        and graph.get("counter_stripes", {}).get(last_stage) == 1
    )
    first_stage = {
        n.get("node") if isinstance(n, dict) else n for n in graph["stages"][min(graph["stages"])]
    }

    def pause():
        """Seconds until the next poll: short while the answer can come at any moment, a poll costs a few read units.

        The parts of a union are asked for when their calls return, but the last task to end closes the job before its
        call returns. A result of one task follows the first stage directly in a plan of two stages; nothing tells the
        client how far the later stages of another plan are."""
        usual, answered = runtime.get("poll_seconds", 0.05), runtime.get("answered")
        if receiver is not None:
            return 0.006 if receiver.closing(perf_counter()) else 0.05
        if answered is None or not watch_root or len(first_stage - set(answered())) > 1:
            return usual
        return 0.006 if len(graph["stages"]) == 2 else min(usual, 0.012)

    while perf_counter() - began < timeout_s:
        if watch_root:
            from vivace.result_receiver import commits

            status, entries = commits(jobs, graph["job_id"], last_stage, [graph["root"]], True)
            root_seen = bool(entries)
        elif receiver is None:
            status = jobs.get_job(job_id=graph["job_id"])
        else:
            try:
                answered = runtime.get("answered")  # the tasks whose first-stage calls have returned
                status = receiver.poll(jobs, None if answered is None else answered())
            except ResultFailed:  # the job row reports the failure
                receiver = None
                continue
        if receiver is not None and receiver.committed or root_seen:
            break
        if status["status"] not in ("complete", "failed"):
            # one read of the job row a poll; the receiver also reads the commits it waits for, so it asks less often
            sleep(min(pause(), max(0.0, timeout_s - (perf_counter() - began))))
        if status["status"] in ("complete", "failed"):
            break
    else:
        status = {"status": "client_timeout", "job_id": graph["job_id"]}
    observed = perf_counter()
    if receiver is not None and receiver.committed:
        table, description, delivery = receiver.result()
        received_at = perf_counter()
        # The answer is complete here.  The task that closed the job still writes the list of parts and the job row,
        # which the receipts below refer to.
        while (
            status["status"] not in ("complete", "failed") or "final_results" not in status
        ) and perf_counter() - began < timeout_s:
            sleep(0.02)
            status = jobs.get_job(job_id=graph["job_id"])
    else:
        receiver = None
        # (a row read with the commits is not decoded; after the root's commit the closer still marks the job complete)
        while (
            root_seen
            and status["status"] not in ("complete", "failed")
            or status["status"] == "complete"
            and "final_results" not in status
        ) and perf_counter() - began < timeout_s:
            status = jobs.get_job(job_id=graph["job_id"])
            if status["status"] not in ("complete", "failed"):
                sleep(0.005)
    status = status_view(status)

    if status["status"] != "complete" or "final_results" not in status:
        raise RuntimeError((graph["job_id"], status["status"]))
    opened.close()
    if receiver is not None:
        if usage is not None:
            usage["part_bytes"] = delivery["part_bytes"]
        return ColumnarReady(table, description), received_at - began
    final = object_reference(store, status["final_results"]["message"])
    start = perf_counter()
    if graph.get("terminal_delivery") == "ready_union":
        result, delivery = table_read_result(store, final, meter=meter)
        if usage is not None:
            usage["part_bytes"] = delivery["part_bytes"]
        return result, observed - began + delivery["client_table_seconds"]
    records, table_at = read_final(store, final)
    return records, observed - began + (table_at or perf_counter()) - start
