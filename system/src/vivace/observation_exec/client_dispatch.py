"""Client submission and preparation of later waves of a certified invoke graph.

The client uses the same job, task and barrier protocol as the submit function.
It needs write access to that job's storage and permission to invoke the pinned
worker versions. No worker task or result is cached here.
"""
from contextlib import contextmanager
from threading import Lock
from time import perf_counter

from . import async_backend, prewarm
from .dispatch import InvokeTaskQueue
from .dispatch_pacing import held_slots


class ClientConnections:
    """Reuse a client's HTTP pools across jobs, with fresh stores and counters.

    Use a separate instance for each concurrent client. A response arriving
    late is bound to the query that issued the request.
    """

    def __init__(self, session):
        from botocore.config import Config
        from .aws_meter import AwsMeter

        self.session = session
        self._lock = Lock()
        self._meter = None
        self._closed = False
        self.s3 = session.client("s3", config=Config(max_pool_connections=32))
        self.resource = session.resource("dynamodb")
        self.dynamodb = session.client("dynamodb")
        self.invoke = session.client("lambda", config=Config(
            max_pool_connections=160, read_timeout=135, connect_timeout=6,
            retries={"total_max_attempts": 1}))
        for client in self._clients():
            AwsMeter.forward(client, owner=lambda: self._meter)

    def _clients(self):
        return self.s3, self.resource.meta.client, self.dynamodb, self.invoke

    @contextmanager
    def job(self, runtime):
        from vivace.lambda_exec.dag_async import DynamoDbAsyncJobStore
        from .aws_meter import AwsMeter
        from .s3_store import S3ObjectStore

        if not self._lock.acquire(blocking=False):
            raise RuntimeError("This connection pool already has an active job")
        try:
            if self._closed:
                raise RuntimeError("This connection pool is closed")
            self._meter = AwsMeter()
            yield dict(session=self.session, client=self.invoke, meter=self._meter,
                       store=S3ObjectStore(runtime["bucket"], runtime["prefix"], client=self.s3),
                       jobs=DynamoDbAsyncJobStore(runtime["table"], resource=self.resource, client=self.dynamodb))
        finally:
            self._meter = None
            self._lock.release()

    def close(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("This connection pool still has an active job")
        try:
            if not self._closed:
                for client in self._clients():
                    client.close()
                self._closed = True
        finally:
            self._lock.release()


def later_plan(graph, *, capacity=None, concurrency_limit=None):
    """Extra environments needed beyond the first wave, by memory tier.

    Stages are sequential. The largest later wave and its closing invocation
    determine peak concurrency, even when a tier first appears several stages
    after the read. Count one closing slot only on a tier that may dispatch
    that stage. A root that every possible closer can run needs no new slot.
    """
    stages = sorted(graph["stages"])
    if not stages:
        raise ValueError("The execution graph has no stages")
    waves = [prewarm.stage_waves(graph, s) for s in stages]
    inline = False
    if len(stages) > 1 and len(graph["stages"][stages[-1]]) == 1:
        root_tier = next(iter(waves[-1]))
        inline = bool(
            (graph.get("root_continuation") and min(waves[-2]) >= root_tier)
            or (graph.get("fused_root") and set(waves[-2]) == {root_tier})
        )
    if inline:
        stages.pop()
        waves.pop()
    tiers = set().union(*waves)
    caps = prewarm.capacities(graph, tiers, capacity)
    peak = {}
    held = []
    for index, (stage, wave) in enumerate(zip(stages, waves)):
        slots = {tier: held_slots(graph, stage, tier) if index else 0 for tier in wave}
        held.append(slots)
        for tier, tasks in wave.items():
            peak[tier] = max(peak.get(tier, 0), tasks + slots[tier])
    if concurrency_limit is not None and (type(concurrency_limit) is not int or concurrency_limit < 0):
        raise ValueError("The concurrency limit must be a nonnegative integer")
    remaining = None if concurrency_limit is None else max(0, concurrency_limit - sum(waves[0].values()))
    plan = {}
    for tier in sorted(peak):
        extra = max(0, min(caps[tier], peak[tier]) - waves[0].get(tier, 0))
        if remaining is not None:
            extra = min(extra, remaining)
            remaining -= extra
        if extra:
            plan[tier] = extra
    return plan, dict(first_stage=stages[0], second_stage=stages[1] if len(stages) > 1 else None,
                      waves=waves, held=held, capacities=caps, inline_root=inline,
                      concurrency_limit=concurrency_limit)


def submit(graph, runtime, store, jobs, client, meter=None):
    """Persist the graph and all barriers before the first worker can run."""
    versions = runtime.get("versions")
    if graph.get("dispatch") != "invoke" or not versions or graph.get("deployment_versions") != versions:
        raise ValueError("Direct submission requires an invoke graph matching the pinned worker versions")
    queue = InvokeTaskQueue(runtime["functions"], client=client, versions_by_memory_mb=versions,
                            signed_post=True, meter=meter)
    warm = runtime.get("prewarm") == "after_submit"
    if warm:
        plan, inputs = later_plan(graph, capacity=runtime.get("dispatch_pacing_capacity"),
                                  concurrency_limit=runtime.get("prewarm_concurrency_limit"))
    profile = {}
    ref = async_backend.submit(graph, store, jobs, queue,
                               graph_transport=runtime.get("graph_transport", "plain_json"), profile=profile)
    if warm:
        started = perf_counter()
        # The receipt protocol calls the post-dispatch phase 'control'.
        sent = prewarm.send(plan, {"job_id": graph["job_id"]}, client=client,
                            functions=queue.functions_by_memory_mb, versions=queue.versions_by_memory_mb,
                            origin="control", signed=queue.signed, workers=prewarm.CONTROL_SEND_WORKERS)
        profile["prewarm"] = dict(sent, rule="max_later_wave_and_closing_slot", inputs=inputs,
                                  sender="client", transport="signed_post",
                                  first_dispatch_started_epoch_s=profile["first_dispatch_started_epoch_s"],
                                  wall_seconds=perf_counter() - started)
    return dict(job_id=graph["job_id"], graph_ref=ref, submit_profile=profile)
