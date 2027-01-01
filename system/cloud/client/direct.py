"""Client submission: the job's barrier rows, then the whole first stage over one HTTP/2 connection (first_wave.py).

The rows are durable before a worker can commit. The plan's documents go to the object store at the same time as the calls:
a first-stage task carries its own document and the graph's core, and later stages start after the first has committed. If a
payload had to leave one of them out, the documents are stored before the calls."""
import base64, json, threading, time
from concurrent.futures import ThreadPoolExecutor
from vivace.observation_exec import async_backend as ab, client_dispatch, prewarm
from vivace.observation_exec.dispatch import InvokeTaskQueue
import first_wave


class Wave(InvokeTaskQueue):
    """The first stage as answered calls; a call that fails is sent once more by the asynchronous path."""

    def __init__(self, calls, *a, **k): super().__init__(*a, **k); self.calls, self.bodies, self.resent = calls, {}, []; calls.resend = self.again

    def pack(self, messages, encoded):
        items = []
        for m, memory in messages:
            key = (int(memory), m.task_id); at = (self._function(memory), self.versions_by_memory_mb[int(memory)], self.encoded(m, None, encoded_graph=encoded)); self.bodies[key] = at; items.append((key, *at))
        return items

    def again(self, key):
        if key[0] == 'environment' or key in self.resent: return
        self.resent.append(key); function, version, body = self.bodies[key]; status = self.signed(function, version, body)
        if status != 202: raise RuntimeError(f'the task was refused twice: {status}')


def submit(calls):
    def run(graph, runtime, store, jobs, client, meter=None):
        versions = runtime['versions']
        if graph.get('dispatch') != 'invoke' or graph.get('deployment_versions') != versions: raise ValueError('Direct submission requires an invoke graph matching the pinned worker versions')
        if graph.get('graph_validation') == 'identity':                 # joins: the plan is certified before anything is stored
            from vivace.observation_exec.key_exchange_async import certify_graph
            from vivace.observation_exec.key_exchange_graph import certify_submission
            from vivace.observation_exec.runtime_options import collector_paused
            with collector_paused(): certify_submission(graph, certify_graph)
        began = time.perf_counter(); queue = Wave(calls, runtime['functions'], client=client, versions_by_memory_mb=versions, signed_post=True, meter=meter)
        later, inputs = client_dispatch.later_plan(graph, capacity=runtime.get('dispatch_pacing_capacity'), concurrency_limit=runtime.get('prewarm_concurrency_limit'))
        name, document, extra, encoding, wire, compress_s, graph = ab._stored_graph(graph, runtime.get('graph_transport', 'plain_json'), None); encoded_s = time.perf_counter() - began
        reference = store.reference(name, document); others = [store.reference(n, b) for n, b in extra]; first = min(graph['stages']); stages = graph['stages']; job = graph['job_id']; spent = {}

        def timed(label, f, *a, **k):
            t = time.perf_counter()
            try: return f(*a, **k)
            finally: spent[label] = round(time.perf_counter() - t, 4)
        pool = ThreadPoolExecutor(4 + len(extra) + len(stages))
        puts = [pool.submit(timed, 'graph_put', store.put, name, document)] + [pool.submit(timed, 'parts_put', store.put, n, b) for n, b in extra]
        rows = [pool.submit(timed, 'job', jobs.create_job, job_id=job, request_manifest_uri=ab.uri(store, reference['key']), plan_manifest_uri=ab.uri(store, reference['key']), expected_worker_count=len(stages[first]), has_merge_tasks=len(stages) > 1)]
        rows += [pool.submit(timed, 'stage ' + s, jobs.create_stage, job_id=job, stage_id=s, expected_task_count=len(n), counter_stripes=ab.counter_stripes_for(graph, s)) for s, n in stages.items()]
        pairs = [(ab.task_message(graph, first, ab.encoded_node_id(n), reference), ab.task_memory_mb(graph, ab.encoded_node_id(n))) for n in stages[first]]
        if getattr(graph, 'frames', None): pairs = list(zip(ab.with_documents([m for m, _ in pairs], graph.frames), (t for _, t in pairs)))
        if graph.get('dispatch_pacing'):                                 # a stage wider than its memory size may run at once: the first wave now, the rest as slots free up
            from vivace.observation_exec.dispatch_pacing import first_wave as wave_of, create as create_pacers
            pairs, pacers = wave_of(graph, first, pairs)
            if pacers: rows.append(pool.submit(timed, 'pacers', create_pacers, graph, pacers, jobs))
        # every call of the first stage has all of the graph that its task reads: the core and the task's document, or the undivided graph
        carried = len(document) <= ab.INLINE_GRAPH_MAX_BYTES and (getattr(graph, 'frames', None) or graph.get('task_documents') is None and not extra); items = queue.pack(pairs, base64.b64encode(document).decode() if len(document) <= ab.INLINE_GRAPH_MAX_BYTES else None); packed_s = time.perf_counter() - began
        for r in rows: r.result()
        durable_s = time.perf_counter() - began; whole = bool(carried) and not queue.payload_trims
        if not whole: [p.result() for p in puts]
        sent = time.time(); request = {'job_id': job}; extra_calls = []
        for tier, count in sorted(later.items()):                    # environments the later stages need beyond the first
            for i in range(int(count)): body, _ = prewarm.payload(request, tier=tier, index=i, origin='control', role='task'); extra_calls.append((('environment', tier, i), queue.functions_by_memory_mb[int(tier)], queue.versions_by_memory_mb[int(tier)], body))
        done = calls.send(items + extra_calls)
        if [p.result() for p in puts] != [reference] + others: raise ab.NotAdmitted('GRAPH_REFERENCE', 'Stored graph reference differs from its computed reference')
        pool.shutdown(wait=False); run.queue = queue
        if meter is not None: [meter.count('lambda.Invoke') for _ in items + extra_calls]
        profile = dict(transport='http2_answered', first_stage_tasks=len(items), encode_s=encoded_s, packed_s=packed_s, durable_s=durable_s, sent_s=done - sent, documents_first=not whole, total_s=time.perf_counter() - began, spent=spent, first_dispatch_started_epoch_s=sent, first_dispatch_finished_epoch_s=done,
                       prewarm=dict(rule='max_later_wave_and_closing_slot', inputs=inputs, plan={str(k): v for k, v in later.items()}, sent=len(extra_calls), accepted=len(extra_calls), tiers={}, invocations=[], sender='client', transport='http2_answered', first_dispatch_started_epoch_s=sent, wall_seconds=0.))
        return dict(job_id=job, graph_ref=reference, submit_profile=profile)
    return run
