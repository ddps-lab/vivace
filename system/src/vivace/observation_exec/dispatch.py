"""Task dispatch transports for the coordinatorless stage barrier.

The durable barrier (DynamoDB commits, S3 immutable inputs) is the same for
every transport. `sqs` delivers stage tasks through the tier queues and the
Lambda event-source poller; `invoke` delivers the identical task message by
direct asynchronous Lambda invocation, so a stage's tasks start together
instead of waiting for poller scale-up. Both keep at-least-once delivery and
rely on idempotent task commits.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
import json
from threading import Lock
from time import perf_counter

from vivace.lambda_exec.dag_async import AsyncTaskQueue
from .dispatch_pacing import MAXIMUM_DISPATCH_WIDTH


# Keep a slot available for the invocation that dispatches the wave.
RUNTIME_DISPATCH_WIDTH = 128
# Asynchronous Invoke accepts at most 256 KB of payload; keep 1 KB for the
# request envelope.
INVOKE_PAYLOAD_MAX_BYTES = 256 * 1024 - 1024


class SignedInvoke:
    """Send asynchronous Lambda invocations as signed HTTP requests on a shared connection pool."""

    def __init__(self, client):
        self.client = client
        self.session = client._endpoint.http_session
        self.credentials = client._request_signer._credentials
        self.region = client.meta.region_name
        self.endpoint = client.meta.endpoint_url.rstrip('/')
        if self.credentials is None:
            raise ValueError('Signed Invoke needs the client credentials')

    def __call__(self, function, qualifier, payload):
        from urllib.parse import quote
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest
        url = f"{self.endpoint}/2015-03-31/functions/{quote(function, safe='')}/invocations"
        if qualifier:
            url += '?Qualifier=' + quote(str(qualifier), safe='')
        request = AWSRequest(method='POST', url=url, data=payload, headers={'X-Amz-Invocation-Type': 'Event'})
        SigV4Auth(self.credentials.get_frozen_credentials(), 'lambda', self.region).add_auth(request)
        return self.session.send(request.prepare()).status_code


class InvokeTaskQueue(AsyncTaskQueue):
    def __init__(self, functions_by_memory_mb, *, client, qualifier=None, max_workers=RUNTIME_DISPATCH_WIDTH,
                 versions_by_memory_mb=None, signed_post=False, meter=None):
        self.functions_by_memory_mb = {int(k): v for k, v in functions_by_memory_mb.items()}
        self.client = client
        self.qualifier = qualifier
        self.versions_by_memory_mb = None if versions_by_memory_mb is None else {int(k):str(v) for k,v in versions_by_memory_mb.items()}
        self.max_workers = max_workers
        self.invocations = 0
        self.payload_trims = 0
        self.last_dispatch = None
        self.signed_invocations = 0
        self.signed_fallbacks = 0
        self.signed_fallback_reasons = Counter()
        self._lock = Lock()
        self._signed_post = signed_post
        self._meter = meter
        self.wave_kind = 'Event'        # of the calls of one wave (async_backend.task_queue_for)
        self.started = []               # the synchronous calls of waves whose answers have not been awaited

    @cached_property
    def signed(self):
        # Constructing the signer also initializes the transport. Only a
        # worker that dispatches another task needs it.
        if self._signed_post:
            try:
                return SignedInvoke(self.client)
            except (AttributeError, ValueError, TypeError):
                return None
        return None

    @staticmethod
    def qualifier_from_arn(arn):
        parts = (arn or "").split(":")
        # arn:aws:lambda:region:account:function:name[:qualifier]
        return parts[7] if len(parts) >= 8 and parts[7] else None

    def _function(self, memory_mb):
        name = self.functions_by_memory_mb.get(int(memory_mb)) if memory_mb is not None else None
        if name is None:
            if memory_mb is None and len(self.functions_by_memory_mb) == 1:
                name = next(iter(self.functions_by_memory_mb.values()))
            else:
                raise ValueError(f"No worker function for memory_mb={memory_mb}")
        return name

    inline_graph = True
    supports_dispatch_workers = True
    carries_task_extras = True

    @staticmethod
    def payload(message, graph_document=None, *, encoded_graph=None):
        import base64

        body = {"task": message.to_dict()}
        if graph_document is not None or encoded_graph is not None:
            # The stored graph bytes ride with the task; the worker verifies
            # them against the reference digest before use.
            body["graph"] = encoded_graph if encoded_graph is not None else base64.b64encode(graph_document).decode()
        return body

    def encoded(self, message, graph_document=None, *, encoded_graph=None):
        """The invoke payload bytes within INVOKE_PAYLOAD_MAX_BYTES.

        Optional parts leave in this order until the payload fits: the inline
        graph core (a task then reads it from storage once per process), the
        carried inputs (read from the job store), the task document (read by a
        verified range). The task identity itself always fits.
        """
        import base64
        from dataclasses import replace
        from .task_inputs import Carried
        has_graph = graph_document is not None or encoded_graph is not None
        if has_graph and encoded_graph is None:
            encoded_graph = base64.b64encode(graph_document).decode()

        def text(message, graph):
            # json.dumps(payload(message)), with the parts that a wave shares written once
            head = message.to_dict()
            carried = head.pop('carried_inputs', None)
            head = json.dumps(head, separators=(",", ":"))
            if carried is not None:
                carried = carried.text if isinstance(carried, Carried) else json.dumps(carried, separators=(",", ":"))
                head = f'{head[:-1]},"carried_inputs":{carried}}}'
            return f'{{"task":{head},"graph":"{encoded_graph}"}}' if graph else f'{{"task":{head}}}'
        attempts = [(message, has_graph)]
        if has_graph:
            attempts.append((message, False))
        if getattr(message, 'carried_inputs', None) is not None:
            attempts.append((replace(message, carried_inputs=None), False))
        if getattr(message, 'task_document', None) is not None:
            attempts.append((replace(message, carried_inputs=None, task_document=None), False))
        for index, (candidate, graph) in enumerate(attempts):
            body = text(candidate, graph).encode()
            if len(body) <= INVOKE_PAYLOAD_MAX_BYTES:
                if index:
                    self.payload_trims += 1
                return body
        raise ValueError("Task message exceeds the asynchronous invoke payload limit")

    def _call(self, message, memory_mb, graph_document=None, encoded_graph=None):
        """(function, qualifier, payload) of one task's call."""
        requested = getattr(message, 'memory_mb', None)
        if requested is not None and requested != memory_mb:
            raise ValueError('Message and dispatch memory tiers differ')
        return (*self.target(memory_mb), self.encoded(message, graph_document, encoded_graph=encoded_graph))

    def target(self, memory_mb):
        """(function, version) of the tasks of one memory size."""
        qualifier=self.qualifier
        if self.versions_by_memory_mb is not None:
            if int(memory_mb) not in self.versions_by_memory_mb:raise ValueError('Missing pinned version for memory tier')
            qualifier=self.versions_by_memory_mb[int(memory_mb)]
        return self._function(memory_mb), qualifier

    def _together(self, messages, encoded_graph):
        """The positions of `messages` accepted in one wave over the connection this process has open.

        Empty where it has none (a process outside Lambda, or a wave nobody prepared for); a call that is not among them
        goes out as before, one at a time with the client's retries.
        """
        from . import wave_calls
        if not wave_calls.PROCESS.ready:
            return set()
        calls = [(i, *self._call(m, memory, encoded_graph=encoded_graph)) for i, (m, memory) in enumerate(messages)]
        self.wave_times = {}
        if self.wave_kind == 'RequestResponse':
            sent = wave_calls.PROCESS.call(calls)
            accepted = {i for _, streams in sent for i in streams.values()}
            self.started.append((sent, messages, encoded_graph))
        else:
            accepted = {i for i, status in wave_calls.PROCESS.send(calls, times=self.wave_times).items() if status == 202}
        from .aws_meter import AwsMeter
        meter = self._meter if self._meter is not None else AwsMeter.current
        if meter is not None:
            for _ in accepted:
                meter.count('lambda.Invoke')
        with self._lock:
            self.signed_invocations += len(accepted)
            self.invocations += len(accepted)
        return accepted

    def await_calls(self, seconds):
        """Wait for the answers of the synchronous calls this invocation sent; {'calls', 'seconds', 'sent_again'} or None.

        As in the client's first wave, a call that is refused, cut or answered with a function error is sent once more
        by the asynchronous path, whose failures end the job. The task that closed the stage waits here after its own
        work: one worker of the stage before, while the tasks it called run."""
        if not self.started:
            return None
        began, calls, again = perf_counter(), 0, []
        waves, self.started = self.started, []
        for sent, messages, encoded_graph in waves:
            for connection, streams in sent:
                calls += len(streams)
                left = max(0., seconds - (perf_counter() - began))
                for i, status in connection.outcomes(streams, left).items():
                    if status != 202 and (status or connection.closed):       # (an unanswered call may still run)
                        message, memory = messages[i]
                        self.enqueue(message, memory_mb=memory, encoded_graph=encoded_graph)
                        again.append(message.task_id)
        return dict(calls=calls, seconds=perf_counter() - began, sent_again=again)

    def enqueue(self, message, *, memory_mb=None, graph_document=None, encoded_graph=None):
        function, qualifier, payload = self._call(message, memory_mb, graph_document, encoded_graph)
        kwargs = {
            "FunctionName": function,
            "InvocationType": "Event",
            "Payload": payload,
        }
        if qualifier:
            kwargs["Qualifier"] = qualifier
        began = perf_counter()
        if self.signed is not None:
            reason = None
            try:
                status = self.signed(kwargs["FunctionName"], qualifier, kwargs["Payload"])
                if status != 202:
                    reason = f'http_{status}'
            except Exception as error:  # any transport or signing failure: botocore's own path below
                reason = type(error).__name__
            if reason is None:
                from .aws_meter import AwsMeter
                meter = self._meter if self._meter is not None else AwsMeter.current
                if meter is not None:
                    meter.count('lambda.Invoke')
                with self._lock:
                    self.signed_invocations += 1
                    self.invocations += 1
                return perf_counter() - began
            with self._lock:
                self.signed_fallbacks += 1
                self.signed_fallback_reasons[reason] += 1
        response = self.client.invoke(**kwargs)
        seconds = perf_counter() - began
        status = int(response.get("StatusCode", 0))
        if status != 202:
            raise RuntimeError(f"Asynchronous invoke was not accepted: {status}")
        with self._lock:
            self.invocations += 1
        return seconds

    def take_dispatch(self):
        """The timing record of this invocation's last dispatch, once (None when none happened since)."""
        record, self.last_dispatch = self.last_dispatch, None
        return record

    def enqueue_many(self, messages, graph_document=None, *, dispatch_workers=None):
        import base64
        from .aws_connections import endpoint_pool, pool_state
        began = perf_counter()
        messages = list(messages)
        # Encode the shared part of the graph once per dispatch.
        encoded_graph = base64.b64encode(graph_document).decode() if graph_document is not None else None
        width = self.max_workers if dispatch_workers is None else dispatch_workers
        # Connection reuse: the Invoke pool's opened and idle connections around this dispatch.
        pool = endpoint_pool(self.client) if messages else None
        opened_before, idle_before = pool_state(pool)
        reasons_before = Counter(self.signed_fallback_reasons)
        finished = []
        wave = messages
        together = self._together(messages, encoded_graph) if len(messages) > 1 else set()
        if together:
            finished = [perf_counter() - began] * len(together)
            messages = [pair for i, pair in enumerate(messages) if i not in together]

        def send(pair):
            seconds = self.enqueue(pair[0], memory_mb=pair[1], encoded_graph=encoded_graph)
            finished.append(perf_counter() - began)
            return seconds
        seconds = finished[:]
        if len(messages) <= 1:
            seconds += [send(pair) for pair in messages]
        else:
            with ThreadPoolExecutor(max_workers=min(width, len(messages))) as executor:
                seconds += list(executor.map(send, messages))
        opened_after, _ = pool_state(pool)
        # Per-dispatch timing for receipts: wall time, each Invoke call's latency
        # and when the quarters of the wave had been accepted.
        ordered = sorted(seconds)
        done = sorted(finished)
        quarter = lambda q: done[max(0, -(-len(done) * q // 4) - 1)] if done else None
        reasons = Counter(self.signed_fallback_reasons)
        reasons.subtract(reasons_before)
        self.last_dispatch = dict(tasks=len(wave), width=min(width, len(messages)) if messages else 0,
                                  transport=('one_connection' if together else
                                             'signed_post' if self.signed is not None else 'botocore'),
                                  sent_together=len(together), **(dict(wave_times=self.wave_times) if together else {}),
                                  signed_invocations=self.signed_invocations, signed_fallbacks=self.signed_fallbacks,
                                  signed_fallback_reasons={k: v for k, v in sorted(reasons.items()) if v},
                                  wall_seconds=perf_counter() - began,
                                  invoke_seconds_median=ordered[len(ordered) // 2] if ordered else None,
                                  invoke_seconds_max=ordered[-1] if ordered else None,
                                  invoke_seconds_sum=sum(ordered),
                                  accepted_by_quarter_seconds=[quarter(q) for q in (1, 2, 3, 4)],
                                  connections_opened=(opened_after - opened_before
                                                      if opened_before is not None and opened_after is not None else None),
                                  idle_connections_before=idle_before)


class DispatchWidthQueue:
    """Per-graph view; counters, client and the default queue remain shared."""
    supports_dispatch_workers = False
    def __init__(self, queue, width):
        if type(width) is not int or not 1 <= width <= MAXIMUM_DISPATCH_WIDTH:
            raise ValueError(f'Dispatch width must be an integer in [1, {MAXIMUM_DISPATCH_WIDTH}]')
        self.queue=queue
        self.max_workers=width

    def __getattr__(self, name):
        return getattr(self.queue,name)

    def enqueue_many(self, messages, graph_document=None):
        return self.queue.enqueue_many(messages,graph_document=graph_document,dispatch_workers=self.max_workers)


class DispatchRouter:
    """Expose one queue per transport; graphs select their transport by name."""

    def __init__(self, sqs, invoke):
        self.queues = {"sqs": sqs, "invoke": invoke}

    def for_dispatch(self, name):
        if name not in self.queues:
            raise ValueError(f"Unknown dispatch transport {name!r}")
        return self.queues[name]

    def await_calls(self, seconds):
        wait = getattr(self.queues["invoke"], 'await_calls', None)
        return None if wait is None else wait(seconds)

    def enqueue(self, message, *, memory_mb=None):
        self.queues["sqs"].enqueue(message, memory_mb=memory_mb)

    def enqueue_many(self, messages):
        self.queues["sqs"].enqueue_many(messages)


def direct_task_message(event, message_type):
    task = event.get("task") if isinstance(event, dict) else None
    if not isinstance(task, dict):
        return None
    return message_type(**task)
