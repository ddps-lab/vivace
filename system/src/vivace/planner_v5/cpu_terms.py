"""Estimate the CPU work of a task using the metadata of its input and the selected aggregation
algorithm."""
from __future__ import annotations
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

POLICIES = ('current', 'event_join_v1')
SCHEMA = 'vivace_planner_v5_cpu_terms_v1'


def check_policy(policy):
    if policy not in POLICIES:
        raise ValueError('cpu_terms must be one of ' + ', '.join(POLICIES))
    return policy


def _source_rows(source):
    return max(0, float(source.get('rows_before_admission', source.get('rows', 0)) or 0))


def endpoint_estimate(source, profile, fallback):
    from vivace.observation_exec.metadata_bounds import statistics_key, epoch_us, endpoint_rows
    statistics = profile.get('carrier_statistics') or {}
    whole = statistics.get(statistics_key(source, unpartitioned=True))
    if whole is None or whole.get('endpoint_count_basis') != 'exact_distinct_start_or_finite_end_instants_per_bin':
        return float(fallback), dict(basis='existing_event_state_upper', key_fraction=None)
    assert whole['object_sha256'] == source['sha256']
    endpoints = endpoint_rows(whole, epoch_us(source['start']), epoch_us(source['end']))
    fraction = min(1., _source_rows(source)/max(1, whole['rows']))
    estimate = min(float(fallback), endpoints*fraction)
    return estimate, dict(basis='declared_distinct_instants_window_times_owned_row_fraction',
        object_sha256=source['sha256'], whole_window_endpoints=endpoints, key_fraction=fraction,
        source_rows=_source_rows(source), whole_rows=whole['rows'])


def event_units(endpoint_rows, batch_rows):
    """Two full-frame passes per prefix merge: group-by and ordering.

    The quadratic proxy models E/B productive batches, each contributing B
    new distinct endpoints: 2*sum(j*B, j=2..E/B). Fractional counts make the
    extension continuous; zero/one productive batch has no repeated merge.
    """
    e, b = max(0., float(endpoint_rows)), float(batch_rows)
    if b <= 0:
        return 0.
    return max(0., e*e/b + e - 2*b)


def _nodes(plan):
    result = {}
    stack = [plan]
    while stack:
        node = stack.pop()
        result[node.node] = node
        stack.extend(node.children)
    return result


def event_terms(candidate, work):
    if any(candidate.execution.get(k) for k in ('key_exchange', 'exchange_time', 'exchange_key')):
        return {}, []
    # The accumulator compacts linear count/sum deltas; ordered extrema keep
    # their separate representation and are outside this proposal.
    ops = candidate.compilation.query.ops
    allowed = {'count', 'count_all', 'sum', 'stats', 'average', 'avg'}
    nodes = _nodes(candidate.plan)
    terms, evidence = {}, []
    for outer in candidate.estimate['invocations']:
        owner = outer['node_id']
        if owner not in work['tasks']:
            continue
        internal = outer.get('internal_invocations') or [outer]
        for item in internal:
            contract = item.get('source_batch_contract') or {}
            position = contract.get('partial_position')
            if not contract.get('batch_enforced') or position is None or position >= len(ops):
                continue
            op = ops[position]
            if op.kind != 'at' or op.aggregate not in allowed:
                continue
            upper = item.get('source_event_state_rows_upper')
            if upper is None:
                continue
            inner_name = item.get('node_id', item.get('node'))
            bound_node = nodes.get(inner_name)
            names = list(bound_node.sources) if bound_node is not None else [inner_name] if inner_name in candidate.sources else []
            if not names:
                evidence.append(dict(owner=owner, inner=inner_name, status='missing_source_binding'))
                continue
            endpoints, details = 0., []
            for source_name in names:
                source = candidate.sources[source_name]
                e, basis = endpoint_estimate(source, candidate.profile, upper/len(names))
                endpoints += e
                details.append(dict(binding=source_name, **basis))
            batch_rows = contract['batch_rows']
            physical_rows = sum(_source_rows(candidate.sources[n]) for n in names)
            if physical_rows <= batch_rows:
                extra = 0.
            else:
                extra = event_units(endpoints, batch_rows)
            terms[owner] = terms.get(owner, 0.) + extra
            evidence.append(dict(owner=owner, inner=inner_name, status='priced', aggregate=op.aggregate,
                endpoint_estimate=endpoints, endpoint_upper=upper, batch_rows=batch_rows,
                physical_owned_rows=physical_rows, extra_row_work=extra, metadata=details))
    return terms, evidence


EVENT_AGGREGATES = frozenset({'count', 'count_all', 'sum', 'stats', 'average', 'avg'})


def event_rows(candidate, work):
    """Rows of the batched event read of each task: {task: rows} (the time form's event quantity).

    The reads are the ones event_terms prices: a batch-enforced source read whose first partial
    is a linear at-lift.  The quantity is the task's kernel input rows (after row bounds when
    the work carries them).  The producers of a time exchange run the same lift and are
    included; a key exchange and a time-to-key exchange have no such read.
    """
    execution = candidate.execution or {}
    if execution.get('key_exchange') or execution.get('exchange_key'):
        return {}
    from .model import kernel_input_rows
    ops = candidate.compilation.query.ops

    def batched_event_read(item):
        contract = item.get('source_batch_contract') or {}
        position = contract.get('partial_position')
        if not contract.get('batch_enforced') or position is None or position >= len(ops):
            return False
        op = ops[position]
        return op.kind == 'at' and op.aggregate in EVENT_AGGREGATES and item.get('source_event_state_rows_upper') is not None

    rows = {}
    for outer in candidate.estimate['invocations']:
        owner = outer.get('node_id', outer.get('node'))
        task = work['tasks'].get(owner)
        if task is None or not any(batched_event_read(item) for item in (outer.get('internal_invocations') or [outer])):
            continue
        narrowed = ((task.get('basis') or {}).get('row_bounds') or {}).get('narrowed') or {}
        value = narrowed.get('input')
        rows[owner] = float(kernel_input_rows(outer) if value is None else value)
    return rows


def read_share(task, kind):
    """Share of a source read that its reader keeps (the time form's read bytes and billed requests).

    The row bounds lower a source-reading task's input rows to the rows of the row groups its
    reader can keep (footer evidence of the key range, the time window and the cohort keys).
    The read bytes of the work record cover the whole key range of every bound object, so the
    time form takes the same share of them: narrowed input rows over current input rows.
    1 for a task without that narrowing, and for the tasks of a key exchange.
    """
    if kind != 'general' or not task.get('source_bytes'):
        return 1.
    bounds = (task.get('basis') or {}).get('row_bounds') or {}
    before, after = (bounds.get('current') or {}).get('input'), (bounds.get('narrowed') or {}).get('input')
    if not before or after is None or after >= before:
        return 1.
    return after / before


@lru_cache(maxsize=32)
def _source_stats(path, size, modified):
    # The caller records the immutable file SHA in the study input manifest.
    import json
    return json.loads(Path(path).read_text())


def join_terms(candidate, work, stats_directory):
    if any(candidate.execution.get(k) for k in ('key_exchange', 'exchange_time', 'exchange_key')):
        return {}, []
    if not any(op.kind == 'aligned_join' for op in candidate.compilation.query.ops):
        return {}, []
    from vivace.planner_v5.row_bounds import window_sketch
    from vivace.observation_exec.metadata_bounds import epoch_us
    nodes = _nodes(candidate.plan)
    terms, evidence = {}, []
    for name, task in work['tasks'].items():
        node = nodes.get(name)
        if node is None or node.children:
            continue
        total_pairs, total_right = 0., 0.
        details = []
        for source_name in node.sources:
            source = candidate.sources[source_name]
            if not source.get('join_inputs'):
                continue
            path = Path(stats_directory)/(source['sha256']+'.json')
            if not path.is_file():
                continue
            info = path.stat()
            stats = _source_stats(str(path), info.st_size, info.st_mtime_ns)
            assert stats['object']['object_sha256'] == source['sha256']
            fraction = min(1., _source_rows(source)/max(1, stats['object']['rows']))
            for right in source['join_inputs'].values():
                if right.get('format') not in ('native_icp', 'native_scd2'):
                    continue
                matches = []
                for column, sketches in stats.get('join_key_sketches', {}).items():
                    sketch = window_sketch(sketches, epoch_us(source['start']), epoch_us(source['end']), right['sha256'])
                    if sketch is not None:
                        matches.append((column, sketch))
                if len(matches) != 1:
                    continue  # Ambiguous join key statistics do not license a proxy.
                column, sketch = matches[0]
                pairs = sum(sketch['right']['join_upper'])*fraction
                right_rows = sum(sketch['right']['right_rows'])
                total_pairs += pairs
                total_right += right_rows
                details.append(dict(binding=source_name, column=column, statistics_file=str(path),
                    right_sha256=right['sha256'], window=sketch['window'], owned_row_fraction=fraction,
                    pair_upper_all_keys=sum(sketch['right']['join_upper']), pair_proxy=pairs, right_rows=right_rows))
        if not details:
            continue
        current_join = task.get('basis',{}).get('row_bounds',{}).get('narrowed',{}).get('join', 0.)
        if not current_join:
            invocation = next(n for n in candidate.estimate['invocations'] if n['node_id'] == name)
            current_join = (invocation.get('kernel_rows') or [0,0,0,0,0])[3]
        extra = total_right + max(0., total_pairs-current_join)
        terms[name] = extra
        evidence.append(dict(owner=name, status='priced', current_join_probe_rows=current_join,
            extra_row_work=extra, metadata=details))
    return terms, evidence


def augment(candidate, work, *, policy='current', stats_directory=None):
    """Add CPU row-equivalent work after row narrowing, leaving admission intact.

    Current returns the same object with no annotation. Opt-in uses a copy and
    never changes a candidate, memory bound, client cardinality or execution ID.
    Statistics are optional: missing or ambiguous join evidence adds no term.
    """
    if check_policy(policy) == 'current':
        return work
    if stats_directory is None:
        from .source_stats import DEFAULT_DIRECTORY
        stats_directory = DEFAULT_DIRECTORY
    out = deepcopy(work)
    event, event_evidence = event_terms(candidate, work)
    join, join_evidence = join_terms(candidate, work, stats_directory)
    lifted = event_rows(candidate, work)
    for name, task in out['tasks'].items():
        # Time form (planner_v5.time_form): row units without the repeated-merge proxy of the
        # event term, and the rows of the batched event read as its own quantity.
        task['row_units'] = task['rows'] + join.get(name, 0.)
        task['event_rows'] = lifted.get(name, 0.)
        task['read_share'] = read_share(task, (work.get('basis') or {}).get('kind'))
        task['rows'] += event.get(name, 0.) + join.get(name, 0.)
        task.setdefault('basis', {})['cpu_work_proxy'] = dict(
            original_rows=work['tasks'][name]['rows'], event_extra=event.get(name, 0.),
            join_extra=join.get(name, 0.), total_rows=task['rows'])
    out['cpu_terms'] = dict(policy=policy, schema=SCHEMA, event=event_evidence,
        join=join_evidence, fitted_constants_added=0, observations_used=False)
    return out
