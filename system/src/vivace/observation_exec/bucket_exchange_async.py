"""Dispatch a time-to-key exchange and validate each producer's contributions to the assigned key
buckets."""
from dataclasses import replace

from .algebra import NotAdmitted
from .serde import encode, decode

from .bucket_exchange import counter_stripes

PART_PREFIX = 'key/'
BOUND_ERROR = 'KEY_BUCKET_BOUND'


def check_guard(guard, root, routes):
    if not isinstance(guard, dict) or not isinstance(guard.get('reducers'), dict):
        raise NotAdmitted('KEY_EXCHANGE', 'Exchange needs its reducer memory guard')
    expected = {child.node: sorted(g.node for g in child.children) for child in root.children}
    stated = {name: sorted(entry.get('aliases', ())) for name, entry in guard['reducers'].items()}
    if stated != expected or any(alias not in routes for aliases in expected.values() for alias in aliases):
        raise NotAdmitted('KEY_EXCHANGE', 'Reducer guard differs from the certified plan')
    for name in ('base_bytes', 'bytes_per_row', 'fixed_bytes', 'safety'):
        value = guard.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise NotAdmitted('KEY_EXCHANGE', 'Reducer guard needs nonnegative memory terms')


def graph_for(compilation, plan, source_manifest, contract, **options):
    """Re-derive every producer/route before changing the physical graph."""
    from .async_backend import graph_for as ordinary_graph, SMALL_STAGE_TASKS, decode_stage
    from .bucket_exchange import derive
    objects = options.pop('time_exchange_objects', 'partition_objects')
    continuation = options.pop('root_continuation', False)
    if objects != 'partition_objects':
        raise NotAdmitted('KEY_EXCHANGE_OPTIONS', 'Bucket parts are message segments of one pack')
    if options.get('terminal_delivery', 'materialized') != 'materialized':
        raise NotAdmitted('KEY_EXCHANGE', 'A time-to-key exchange materializes its certified final merge')
    original = decode(contract['source_layout'])
    buckets = decode(contract['buckets'])
    sources = contract['sources']
    proved = derive(replace(compilation, layout=original), sources, buckets, plan)
    if len(proved) != 1:
        raise NotAdmitted('KEY_EXCHANGE', 'No unique certified producer/reducer derivation')
    comp, root, refined, producers, routes, parents, certificate = proved[0]
    if comp.layout != compilation.layout or refined != source_manifest['sources']:
        raise NotAdmitted('KEY_EXCHANGE', 'Exchange changed its refined logical sources')
    check_guard(contract.get('guard'), root, routes)
    assigned = options.get('node_memory_mb')
    if assigned is not None:
        actual = set(producers) | {n.node for n in walk(plan) if n.node not in routes}
        if set(assigned) != actual:
            raise NotAdmitted('MEMORY_TIERS', 'Exchange tiers must cover physical producers and consumers')
        virtual = {n.node: assigned[routes.get(n.node, n.node)] for n in walk(plan)}
        options = {**options, 'node_memory_mb': virtual}
    graph = ordinary_graph(comp, root, source_manifest, **options)
    decoded = {name: decode_stage(nodes, graph.get('summary_definitions')) for name, nodes in graph['stages'].items()}
    first = min(decoded)
    if {n.node for n in decoded[first]} != set(routes):
        raise NotAdmitted('KEY_EXCHANGE', 'All bucket aliases must occupy the first stage')
    decoded[first] = list(producers.values())
    graph['stages'] = {stage: [encode(n) for n in nodes] for stage, nodes in decoded.items()}
    graph['node_stage'] = {n.node: stage for stage, nodes in decoded.items() for n in nodes}
    graph['sources'] = sources
    graph['exchange_key'] = {k: v for k, v in contract.items() if k != 'sources'}
    graph['exchange_routes'] = routes
    graph['exchange_producers'] = sorted(producers)
    graph.pop('summary_definitions', None)
    graph.pop('node_encoding', None)
    if assigned is not None:
        graph['node_memory_mb'] = assigned
    graph['counter_stripes'] = counter_stripes(graph['stages'], routes, small_stage_tasks=SMALL_STAGE_TASKS)
    from .root_continuation import configure
    from .dispatch_pacing import configure as pacing
    return pacing(configure(graph, continuation), options.get('dispatch_pacing', 'on'), options.get('dispatch_capacity'))


def walk(node):
    yield node
    for child in node.children:
        yield from walk(child)


def producer_stage(graph):
    producers = graph.get('exchange_producers') or ()
    return graph['node_stage'][producers[0]] if producers else None


def received_rows(graph, commits):
    """{reducer: rows} from the committed part references of the producer stage."""
    routes = graph['exchange_routes']
    by_task = {c['task_id']: c for c in commits}
    result = {}
    for reducer, entry in graph['exchange_key']['guard']['reducers'].items():
        total = 0
        for alias in entry['aliases']:
            output = by_task[routes[alias]]['outputs'].get(PART_PREFIX + alias)
            if output is None:
                raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Producer commit omits a bucket part')
            total += int(output.get('rows', 0))
        result[reducer] = total
    return result


def barrier_violation(graph, commits):
    """The first reducer whose committed rows exceed its tier under the planner's inequality, else None."""
    from .bucket_exchange import reducer_need
    guard = graph['exchange_key']['guard']
    tiers = graph.get('node_memory_mb') or {}
    rows = received_rows(graph, commits)
    for reducer in sorted(rows):
        tier = int(tiers.get(reducer, graph.get('memory_mb', 0)))
        need = reducer_need(guard, rows[reducer])
        if need > tier * 1024 ** 2:
            upper = guard['reducers'][reducer]['rows_upper']
            return dict(reducer=reducer, received_rows=rows[reducer], rows_upper=upper,
                        required_bytes=need, tier_mb=tier,
                        detail=(f'{reducer} receives {rows[reducer]} rows (planned upper {upper}); '
                                f'{need:.0f} bytes exceed its {tier} MB tier'))
    return None


def barrier_record(graph, commits):
    """Received rows and the guard decision for the receipts of an admitted barrier."""
    from .bucket_exchange import reducer_need
    guard = graph['exchange_key']['guard']
    tiers = graph.get('node_memory_mb') or {}
    rows = received_rows(graph, commits)
    return {name: dict(received_rows=value, rows_upper=guard['reducers'][name]['rows_upper'],
                       within_upper=value <= guard['reducers'][name]['rows_upper'],
                       required_bytes=reducer_need(guard, value),
                       tier_mb=int(tiers.get(name, graph.get('memory_mb', 0))))
            for name, value in rows.items()}


def execute_local(compilation, plan, sources, contract, *, node_memory_mb, store_root=None, fail_fast=True):
    """Run the graph through the local durable job store and queue (no AWS)."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from .codec import ObjectStore
    from .async_backend import graph_for as physical_graph, submit, handle_task, object_reference
    from vivace.lambda_exec.dag_async import LocalAsyncJobStore, LocalAsyncTaskQueue

    def run(root):
        store = ObjectStore(root)
        jobs, queue = LocalAsyncJobStore(), LocalAsyncTaskQueue()
        graph = physical_graph(compilation, plan, {'layout': encode(compilation.layout), 'sources': sources},
                               node_memory_mb=node_memory_mb, memory_mb=max(node_memory_mb.values()),
                               exchange_key=contract, fused_root=False)
        graph['runtime_mode'] = 'local_dag'
        submit(graph, store, jobs, queue)
        while len(queue):
            for message in queue.drain():
                handle_task(message, ObjectStore(root), jobs, queue)
        state = jobs.get_job(job_id=graph['job_id'])
        if state['status'] != 'complete':
            if fail_fast:
                raise NotAdmitted('KEY_EXCHANGE', 'Local exchange did not complete: ' + str(state))
            return None, state, jobs
        result = store.read_message(object_reference(store, state['final_results']['message']))
        return result, state, jobs

    if store_root is not None:
        result, state, jobs = run(Path(store_root))
    else:
        with TemporaryDirectory(prefix='vivace-key-exchange-') as directory:
            result, state, jobs = run(Path(directory))
    return result, [row['metrics'] for row in jobs.commits.values()], state
