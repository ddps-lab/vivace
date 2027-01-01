"""Metadata bounds for one-group temporal states after an inner temporal join.

An intersection endpoint belongs to an input. Row-local operators preserve
that set, and at(by=all) emits at most one state per adjacent endpoint pair.
Counts are absolute upper bounds; no selectivity or time-bin normalization is
used. Kernel/allocator byte coefficients are a separate empirical contract.
"""
from bisect import bisect_left, bisect_right
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from . import source_stats


def validate_state_prefix(query):
    at = [i for i, op in enumerate(query.ops) if op.kind == 'at']
    if len(at) != 1 or query.ops[at[0]].by != 'all':
        raise ValueError('One at(by=all) is required for the endpoint-state bound')
    allowed = {'aligned_join', 'select', 'project', 'map', 'extend'}
    prefix = query.ops[:at[0]]
    joins = [op for op in prefix if op.kind == 'aligned_join']
    if any(op.kind not in allowed for op in prefix) or len(joins) != 1 or joins[0].aggregate:
        raise ValueError('One nonaggregating, endpoint-preserving inner join is required')
    if len(query.inputs) != 1 or query.inputs[0].kind != 'timeline':
        raise ValueError('One immutable right timeline is required')
    if any(op.kind not in allowed - {'aligned_join'} for op in query.inputs[0].ops):
        raise ValueError('The right input may not introduce time endpoints')
    if any(op.kind not in {'fold', 'select', 'project', 'map', 'extend'} for op in query.ops[at[0]+1:]):
        raise ValueError('Unsupported temporal completion suffix')
    return dict(rule='source_endpoint_union_then_one_group_step_state', at_position=at[0],
                prefix_kinds=[op.kind for op in prefix],
                suffix_kinds=[op.kind for op in query.ops[at[0]+1:]],
                query_name_independent=True, state_cardinality_bounded=True,
                allocator_rss_bound_certified=False)


def projected_state_schema(candidate):
    from vivace.observation_exec.algebra import AGGREGATES
    query = candidate.compilation.query
    proof = validate_state_prefix(query)
    at = proof['at_position']
    stack, summary = [candidate.plan], None
    while stack:
        node = stack.pop()
        if node.interface.summary is not None and node.interface.summary.at == at:
            summary = node.interface.summary
            break
        stack.extend(reversed(node.children))
    if summary is None or summary.functional:
        raise ValueError('A fixed-width transmitted at-state interface is required')
    if summary.observation is not None:
        projection = summary.observation.projection
        numeric = len(projection.basis) + len(projection.atoms)
        boolean = len(projection.supports) + int(projection.presence)
        fields = list(projection.fields)
    else:
        fields = list(AGGREGATES[query.ops[at].aggregate].fields)
        numeric, boolean = len(fields), 0
    interval = 2 * 16.125 + numeric * 16.125 + boolean * .25
    changes = 8.125 + (numeric + boolean + 1) * 16.125
    return dict(numeric_state_columns=numeric, boolean_state_columns=boolean,
                fields=fields, interval_bytes_per_row=interval,
                change_bytes_per_row=changes, payload_bytes_per_row=max(interval, changes),
                width_scope='native Int128 interval/change representations; no value-dependent narrowing',
                prefix_proof=proof)


def validate_endpoint_histogram(histogram):
    edges = histogram['edges_us']
    if (len(edges) < 2 or any(type(x) is not int for x in edges)
            or any(a >= b for a, b in zip(edges, edges[1:]))):
        raise ValueError('Strictly increasing integer endpoint-grid edges required')
    for field, size in (('starts', len(edges)-1), ('active', len(edges)),
                        ('starts_at_edge', len(edges)), ('ends_at_edge', len(edges))):
        values = histogram[field]
        if len(values) != size or any(type(x) is not int or x < 0 for x in values):
            raise ValueError('Invalid endpoint histogram counts: ' + field)
    rows = histogram['object']['rows']
    if type(rows) is not int or rows < 0 or sum(histogram['starts']) != rows:
        raise ValueError('Endpoint histogram and source row count disagree')
    if type(histogram['open_rows']) is not int or not 0 <= histogram['open_rows'] <= rows:
        raise ValueError('Invalid open-interval count')
    prefix = [0]
    for value in histogram['starts']:
        prefix.append(prefix[-1] + value)
    ended = [n-active for n, active in zip(prefix, histogram['active'])]
    if any(n < 0 for n in ended) or any(a > b for a, b in zip(ended, ended[1:])):
        raise ValueError('Invalid finite-end cumulative counts')
    return prefix, ended


def endpoint_event_upper(histogram, start_us, end_us):
    """Starts plus finite ends strictly inside a window, rounded outward."""
    if type(start_us) is not int or type(end_us) is not int or start_us >= end_us:
        raise ValueError('A nonempty integer-microsecond window is required')
    prefix, ended = validate_endpoint_histogram(histogram)
    edges = histogram['edges_us']
    def lower(value):
        if value < edges[0]:
            return 0, 0
        if value > edges[-1]:
            return prefix[-1], histogram['object']['rows']-histogram['open_rows']
        i = bisect_right(edges, value)-1
        return prefix[i]+histogram['starts_at_edge'][i], ended[i]+histogram['ends_at_edge'][i]
    def upper(value):
        if value <= edges[0]:
            return 0, 0
        if value > edges[-1]:
            return prefix[-1], histogram['object']['rows']-histogram['open_rows']
        i = bisect_left(edges, value)
        return prefix[i], ended[i]
    a, b = lower(start_us), upper(end_us)
    return max(0, b[0]-a[0]) + max(0, b[1]-a[1])


@lru_cache(maxsize=16)
def _index(raw):
    return json.loads(raw)


@lru_cache(maxsize=32)
def _endpoint_file(raw, expected_sha):
    if sha256(raw).hexdigest() != expected_sha:
        raise ValueError('Endpoint histogram SHA mismatch')
    histogram = json.loads(raw)
    validate_endpoint_histogram(histogram)
    if histogram.get('kind') != 'vivace_source_endpoint_histogram_v1':
        raise ValueError('A source endpoint histogram is required')
    if histogram['time_columns'][2] not in ('epoch_us', 'us'):
        raise ValueError('Exact microsecond coordinates are required')
    return histogram


def load_endpoint_histogram(directory, source_sha, *, source_bytes=None, rows=None):
    directory = Path(directory)
    path = directory/'index.json'
    index = _index(path.read_bytes())
    records = [r for r in index.values() if r['object_sha256'] == source_sha and r.get('endpoint_histogram')]
    if len(records) != 1:
        raise ValueError('One verified endpoint histogram is required per source')
    record = records[0]
    entry = record['endpoint_histogram']
    histogram = _endpoint_file((directory/Path(entry['sidecar']).name).read_bytes(), entry['sha256'])
    obj = histogram['object']
    if (obj['object_sha256'] != source_sha or obj['bytes'] != record['source_bytes']
            or (source_bytes is not None and obj['bytes'] != source_bytes)
            or (rows is not None and obj['rows'] != rows)):
        raise ValueError('Endpoint histogram source binding differs from the candidate')
    return histogram, entry['sha256']


@lru_cache(maxsize=256)
def _source_grid(directory, source_sha, source_bytes, rows, cuts, index_sha256):
    histogram, digest = load_endpoint_histogram(directory, source_sha,
                                               source_bytes=source_bytes, rows=rows)
    return tuple(endpoint_event_upper(histogram, a, b) for a, b in zip(cuts, cuts[1:])), digest


def _footer_moment_us(value):
    if value is None:
        return None
    from datetime import datetime, timezone
    parsed = datetime.fromisoformat(value)
    parsed = parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return source_stats.epoch_us(parsed.isoformat())


def footer_endpoint_upper(groups, start_us, end_us):
    """Bound interval starts and ends in the time window from row-group time ranges."""
    starts = ends = 0
    for group in groups:
        rows = group['rows']
        if not rows:
            continue
        low, high, last = (_footer_moment_us(group.get(k)) for k in ('from_min', 'from_max', 'to_max'))
        if low is None or high is None:
            starts += rows
            ends += rows
            continue
        if low < end_us and high >= start_us:
            starts += rows
        if low < end_us and (last is None or last >= start_us):
            ends += rows
    return starts + ends


def _footer_groups(source):
    """Row groups (rows and time ranges) of a source's storage descriptor, else of its local footer.

    Both are footer evidence of the same immutable object: the descriptor
    records each row group's footer statistics; a local copy's footer is read
    directly (storage_descriptors.generate_descriptor reads no data page).
    """
    from vivace.observation_exec.storage_descriptors import generate_descriptor, load_descriptor
    expected = {k: source[k] for k in ('sha256', 'bytes', 'etag', 'footer_sha256') if k in source}
    ref = source.get('storage_descriptor')
    if isinstance(ref, dict) and ref.get('path') and Path(ref['path']).is_file():
        raw = Path(ref['path']).read_bytes()
        if ref.get('sha256') and sha256(raw).hexdigest() != ref['sha256']:
            raise ValueError('Storage descriptor differs from its recorded digest')
        return load_descriptor(ref['path'], expected_object=expected)['row_groups']
    path = Path(source.get('local_path') or '')
    if not path.is_file() or path.stat().st_size != source.get('bytes'):
        raise ValueError('Footer time ranges need the source storage descriptor or a local copy')
    adapter = bool(source.get('schema_adapter'))
    descriptor = generate_descriptor(path, key_columns=list(source['pk_columns'][:1]), etag=source.get('etag'),
        time_columns=('sys_start', 'sys_end') if adapter else ('From', 'To'),
        time_unit='epoch_us' if adapter else 'timestamp')
    recorded = descriptor['object']
    if any(k in recorded and recorded[k] != v for k, v in expected.items() if k != 'sha256'):
        raise ValueError('Local footer differs from the source identity')
    return descriptor['row_groups']


def state_row_bounds(raw, contributor_count, *, broadcast=False, stats_directory=None, endpoint_statistics=None):
    """Bound the rows of temporal join state in each output time range."""
    if type(contributor_count) is not int or contributor_count < 1:
        raise ValueError('A positive contributor count is required')
    policy = endpoint_statistics or 'footer'
    if policy not in ('footer', 'declared_histogram'):
        raise ValueError('Endpoint statistics must be footer or declared_histogram')
    parts = raw['time_parts']
    start = source_stats.epoch_us(raw['left_source']['start'])
    end = source_stats.epoch_us(raw['left_source']['end'])
    if type(parts) is not int or parts < 1 or end-start < parts:
        raise ValueError('Invalid time-piece grid')
    cuts = [start+(end-start)*i//parts for i in range(parts+1)]
    bounds, hashes = {}, {}
    if policy == 'declared_histogram':
        directory = Path(stats_directory or source_stats.DEFAULT_DIRECTORY)
        index_sha256 = sha256((directory/'index.json').read_bytes()).hexdigest()
    for side in ('left', 'right'):
        source, manifest = raw[side+'_source'], raw[side+'_manifest']
        if policy == 'declared_histogram':
            values, hashes[side] = _source_grid(str(directory.resolve()), source['sha256'],
                source['bytes'], manifest['rows'], tuple(cuts), index_sha256)
        else:
            groups = _footer_groups(source)
            values = tuple(footer_endpoint_upper(groups, a, b) for a, b in zip(cuts, cuts[1:]))
            hashes[side] = (source.get('storage_descriptor') or {}).get('sha256') or source.get('footer_sha256')
        bounds[side] = list(values)
    factor = contributor_count if broadcast else 1
    events = [a+factor*b for a, b in zip(bounds['left'], bounds['right'])]
    return dict(cuts_us=cuts, source_event_upper=events,
                state_row_upper=[n+2*contributor_count for n in events],
                left_events=bounds['left'], right_events=bounds['right'],
                right_replication_factor=factor, contributor_count=contributor_count,
                boundary_rows=2*contributor_count,
                **({'histogram_sha256': hashes} if policy == 'declared_histogram' else {'footer_evidence_sha256': hashes}),
                endpoint_statistics=policy,
                cardinality_basis=('absolute_source_endpoint_state_upper' if policy == 'declared_histogram'
                                   else 'footer_row_group_time_range_endpoint_upper'),
                source_row_overlap_used=False, empirical_populations_used=False)
