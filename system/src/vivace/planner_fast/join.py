"""Join plans: range exchange and broadcast on stage arrays, the co-located task by the engine.

A range exchange (`observation_exec.key_exchange_planning`) reads the left original in
L key ranges (producers), routes its rows to K key tasks that read the right original,
optionally reduces the per-key states in T time tasks, and merges in a root.  A
broadcast (`broadcast_planning`) prepares the filtered right original once and joins
it in L producers.  Every task of one role follows the same formula over its own
range, so a plan is four arrays (producers, key tasks, time tasks, root) computed
from the two key-range manifests, the join-key sketch of the left original and the
width contracts.  Nothing here compiles a graph: the engine derives the graph of the
selected plan only (`engine_candidate`).

What the arrays follow, by step:

  enumeration memory    key_exchange_planning._price_graph / broadcast_planning._price
                        (structural_memory.physical_envelope of the three quantities)
  tier variants         native_planning.tier_variants (producers and key tasks are leaves)
  memory admission      planner_v5.memory_admission: base memory footprints for queries without
                        `at`; key_exchange_features + evaluate_process_envelope for a
                        temporal join; root continuation in both
  v5 work               planner_v5.populations.quantities, row_bounds.narrow_exchange,
                        model.work_from_candidate (exchange roles)

File-level inputs (sketch arrays, endpoint histograms, row-group rows inside a window)
are kept in the file catalog's probe table, so a saved catalog serves later queries.

The co-located plan of a contract (one task owns every key and reads the left original
with the right one as its join input) is one task per plan; its candidates are evaluated
with the engine's own functions (`colocated`).
"""
from dataclasses import dataclass, replace
from math import ceil
from types import SimpleNamespace
import json
import time

import numpy as np

from .engine import engine
from . import candidates as cd
from . import model_enum as me
from . import reader_memory
from . import terms
from .stages import Level

MIB = 1024**2
KERNELS = ('read_decode', 'merge', 'timeline_cleanup', 'encode')


@dataclass
class JoinShape:
    kind: str            # 'key_exchange' | 'broadcast_exchange' | 'co_located_join'
    index: int = 0
    delivery: str = 'materialized'


class Setup:
    """Query-level constants of the join family."""

    def __init__(self, planner):
        e = engine()
        c = planner.condition
        self.planner, self.c, self.model = planner, c, c.model
        self.tiers = np.array(c.model.memory_tiers_mb, dtype=np.float64)
        self.timed = any(op.kind == 'at' for op in c.query.ops)
        self.kb = dict(e.structural_memory.KERNEL_BYTES)
        self.runtime = float(e.structural_memory.RUNTIME_BYTES)
        ma = e.memory_admission
        self.constants = dict(default=ma.load_memory_constants(ma.DEFAULT_DERIVED_CONSTANTS)[0],
                              round=ma.load_memory_constants(c.memory_constants_path)[0])
        self.process_floors = {k: cd.process_floors(v) for k, v in self.constants.items()}
        self.directory = str(c.stats_directory)
        self.cache = {}


def _fact(planner, key, build):
    """A file-level fact kept in the file catalog (saved with it)."""
    probes = planner.store.probes
    key = ('join',) + key
    if key not in probes:
        probes[key] = build()
    return probes[key]


# ------------------------------------------------------------------ file-level facts

def _sketches(S, request):
    """Join-key sketch arrays of the left original, per recorded window (source statistics sidecar)."""
    sha, field = request['left_source']['sha256'], request['affinity']['partition_field']

    def build():
        e = engine()
        stats = e.source_stats.load_source_stats(S.directory, sha)
        windows = {}
        for label, sketch in stats['join_key_sketches'][field].items():
            buckets = sketch['buckets']
            right = sketch.get('right') or {}
            low, high = e.row_bounds._parse_window(sketch.get('window', label))
            windows[label] = dict(
                window=sketch.get('window', label), rows=sketch.get('rows'), bounds=(low, high),
                lo=np.array([-np.inf if b['lo'] is None else b['lo'] for b in buckets], dtype=np.float64),
                hi=np.array([np.inf if b['hi'] is None else b['hi'] for b in buckets], dtype=np.float64),
                bucket_rows=np.array([b['rows'] for b in buckets], dtype=np.float64),
                right_sha256=right.get('object_sha256'), right_column=right.get('column'),
                right_rows=np.array(right.get('right_rows', ()), dtype=np.float64),
                join_upper=np.array(right.get('join_upper', ()), dtype=np.float64))
        return dict(object_rows=stats['object']['rows'], object_bytes=stats['object']['bytes'], windows=windows)
    return _fact(S.planner, ('sketch', sha, field), build)


def _window_sketch(S, request):
    """row_bounds.window_sketch: the sketch of the smallest recorded window that contains the query window."""
    e = engine()
    start = e.source_stats.epoch_us(request['left_source']['start'])
    end = e.source_stats.epoch_us(request['left_source']['end'])
    best = None
    for sketch in _sketches(S, request)['windows'].values():
        low, high = sketch['bounds']
        if low > start or high < end or sketch['right_sha256'] != request['right_source']['sha256']:
            continue
        if best is None or high - low < best[0]:
            best = (high - low, sketch)
    return None if best is None else best[1]


def _histogram(S, source, rows):
    """Endpoint histogram of one original as prefix arrays (state_bounds.validate_endpoint_histogram)."""
    def build():
        histogram, _ = engine().state_bounds.load_endpoint_histogram(S.directory, source['sha256'],
                                                                      source_bytes=source['bytes'], rows=rows)
        prefix = np.concatenate(([0], np.cumsum(histogram['starts']))).astype(np.int64)
        return dict(edges=np.array(histogram['edges_us'], dtype=np.int64), prefix=prefix,
                    ended=prefix - np.array(histogram['active'], dtype=np.int64),
                    starts_at_edge=np.array(histogram['starts_at_edge'], dtype=np.int64),
                    ends_at_edge=np.array(histogram['ends_at_edge'], dtype=np.int64),
                    finite=int(histogram['object']['rows'] - histogram['open_rows']))
    return _fact(S.planner, ('endpoint_histogram', source['sha256'], rows), build)


def _events(h, cuts):
    """state_bounds.endpoint_event_upper for every piece of `cuts`: starts plus finite ends inside it."""
    edges = h['edges']
    a, b = cuts[:-1], cuts[1:]
    last = len(edges) - 1
    i = np.clip(np.searchsorted(edges, a, side='right') - 1, 0, last)
    j = np.clip(np.searchsorted(edges, b, side='left'), 0, last)
    below, above = a < edges[0], a > edges[-1]
    low_starts = np.where(below, 0, np.where(above, h['prefix'][-1], h['prefix'][i] + h['starts_at_edge'][i]))
    low_ends = np.where(below, 0, np.where(above, h['finite'], h['ended'][i] + h['ends_at_edge'][i]))
    below, above = b <= edges[0], b > edges[-1]
    high_starts = np.where(below, 0, np.where(above, h['prefix'][-1], h['prefix'][j]))
    high_ends = np.where(below, 0, np.where(above, h['finite'], h['ended'][j]))
    return (np.maximum(0, high_starts - low_starts) + np.maximum(0, high_ends - low_ends)).astype(np.float64)


def _piece_events(S, request, parts):
    """Per time piece the endpoint events of both originals (state_bounds.state_row_bounds without boundary rows)."""
    key = ('events', parts)
    if key not in S.cache:
        e = engine()
        start = e.source_stats.epoch_us(request['left_source']['start'])
        end = e.source_stats.epoch_us(request['left_source']['end'])
        if end - start < parts:
            raise ValueError('Invalid time-piece grid')
        cuts = np.array([start + (end - start) * i // parts for i in range(parts + 1)], dtype=np.int64)
        total = np.zeros(parts)
        for side in ('left', 'right'):
            source = request[side + '_source']
            total = total + _events(_histogram(S, source, request[side + '_manifests'][0]['rows']), cuts)
        S.cache[key] = total
    return S.cache[key]


def _cuts_text(S, manifest):
    """The cuts of a manifest as text (the identity of its ranges), written once per manifest object."""
    key = ('cuts_text', id(manifest))
    if key not in S.cache:
        S.cache[key] = (manifest, json.dumps(manifest['cuts'], separators=(',', ':')))
    return S.cache[key][1]


def _window_rows(S, request, side, manifest):
    """row_bounds.manifest_window_rows: per range the rows of its row groups that meet the query window, or None."""
    source = request[side + '_source']
    cuts = _cuts_text(S, manifest)

    def build():
        found = engine().row_bounds.manifest_window_rows(source, manifest, S.directory)
        return None if found is None else np.array(found, dtype=np.float64)
    return _fact(S.planner, ('window_rows', source['sha256'], source['start'], source['end'], cuts), build)


def _range_upper(sketch, values, keys):
    """row_bounds.range_upper: per key range the sum over every bucket that can hold keys of the range."""
    lows = sketch['lo']
    size = len(keys) + 1
    first = np.searchsorted(keys, lows, side='right')
    first[0] = 0
    last = np.empty(len(lows), dtype=np.int64)
    last[:-1] = np.searchsorted(keys, lows[1:], side='left')
    last[-1] = size - 1
    step = np.zeros(size + 1)
    np.add.at(step, first, values)
    np.add.at(step, last + 1, -values)
    return np.cumsum(step)[:size]


# ------------------------------------------------------------------ per-contract arrays

def _side(request, side, manifest):
    footer, source = request[side + '_footer'], request[side + '_source']
    overhead = max(0, source['bytes'] - sum(g['compressed_bytes'] for g in footer['row_groups']))
    ranges = manifest['ranges']
    column = lambda read: np.array([read(r) for r in ranges], dtype=np.float64)
    cuts = [c[0] if isinstance(c, (list, tuple)) else c for c in manifest['cuts']]
    if any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in cuts):
        raise me.Unsupported('a key-range manifest with non-numeric cuts')
    return SimpleNamespace(
        count=len(ranges), manifest=manifest, rows=column(lambda r: r['rows']),
        upper=column(lambda r: r.get('rows_upper', r['rows'])), decoded=column(lambda r: r['decoded_row_upper']),
        read_bytes=column(lambda r: r['compressed_bytes_estimate']) + overhead,
        cuts=np.array(cuts, dtype=np.float64), total=float(manifest['rows']))


def _shape(S, request, left, right):
    """planner_v5.candidates.exact_shape and the bucket guards of memory_admission._range_shape."""
    sketch = _sketches(S, request)
    if sketch['object_rows'] != left.manifest['rows'] or sketch['object_bytes'] != request['left_source']['bytes']:
        raise ValueError('Exchange manifest and source sidecar disagree')
    whole = sketch['windows']['all']
    if (whole['right_sha256'] != request['right_source']['sha256'] or whole['right_rows'].sum() != right.manifest['rows']
            or len(right.manifest['key_columns']) != 1 or whole['right_column'] != right.manifest['key_columns'][0]):
        raise ValueError('Aligned right key or population differs from the exchange manifest')
    keys = right.cuts
    owner = np.searchsorted(keys, whole['lo'], side='right')
    received = np.bincount(owner, weights=whole['bucket_rows'], minlength=right.count)
    joined = np.bincount(owner, weights=whole['join_upper'], minlength=right.count)
    produced = left.rows
    if produced.sum() != received.sum():
        raise ValueError('Producer counts and sketch must describe the same population/window')
    approximate = not np.isin(keys, whole['lo']).all()
    received_guard, joined_guard = received, joined
    if approximate:
        # a cut through a bucket keeps the entire intersected bucket on both sides
        if not (whole['hi'][:-1] == whole['lo'][1:]).all():
            raise ValueError('A contiguous half-open key-bucket grid is required')
        first = np.searchsorted(whole['hi'], np.concatenate(([-np.inf], keys)), side='right')
        stop = np.searchsorted(whole['lo'], np.concatenate((keys, [np.inf])), side='left')
        sums = lambda v: np.concatenate(([0.], np.cumsum(v)))
        received_guard = sums(whole['bucket_rows'])[stop] - sums(whole['bucket_rows'])[first]
        joined_guard = sums(whole['join_upper'])[stop] - sums(whole['join_upper'])[first]
    return SimpleNamespace(produced=produced, received=received, joined=joined, state=np.maximum(1., received),
                           received_guard=received_guard, joined_guard=joined_guard, approximate=approximate,
                           total_join=float(whole['join_upper'].sum()))


def _widths(S, request, left, right):
    key = ('widths', request['left_source']['sha256'], request['right_source']['sha256'], left.total, right.total)
    if key not in S.cache:
        raw = dict(left_source=request['left_source'], left_manifest=left.manifest, left_footer=request['left_footer'],
                   right_source=request['right_source'], right_manifest=right.manifest,
                   right_footer=request['right_footer'])
        S.cache[key] = engine().key_exchange_planning._widths(raw, request['width_contracts'])
    return S.cache[key]


def _memory(S, rows, payloads):
    """structural_memory._retained_envelope of one task: runtime, kernel workspace by rows, certified payloads."""
    workspace = payload = 0.
    for k in KERNELS:
        workspace = workspace + rows.get(k, 0.) * S.kb[k]
    for k in KERNELS:
        payload = payload + payloads.get(k, 0.)
    return S.runtime + workspace + payload


def _required(S, memory):
    """cost.price_tier: the fixed runtime floor plus the safety factor on the rest."""
    model = S.model
    fixed = np.minimum(model.base_memory_bytes, memory) if model.memory_coefficients else 0.
    return fixed + (memory - fixed) * model.memory_safety_factor


def _allocate(total, parts):
    """populations._allocate: `total` rows over `parts` pieces as evenly as integers allow."""
    return np.array([total // parts + (i < total % parts) for i in range(parts)], dtype=np.float64)


def _level(role, names):
    one = np.ones(len(names), dtype=np.int64)
    return Level(role, names, parent=None, cells=one, key_cells=one, time_cells=one)


def _state_payload(S):
    """Bytes of one transmitted at-state row (state_bounds.projected_state_schema).

    The interface of the at-state depends on the query only; it is read from the
    engine's derivation of the smallest range contract of the condition.
    """
    if 'state_payload' not in S.cache:
        e = engine()
        ranged = [j.request for j in S.c.joins if 'range' in j.request.get('exchange_kinds', ('range',))]
        request = min(ranged, key=lambda r: (len(r['right_manifests'][0]['ranges']) * min(r.get('time_parts', (1,))),
                                             len(r['left_manifests'][0]['ranges'])))
        proof = range_proof(S.c.query, request['left_source'], request['left_footer'],
                            request['left_manifests'][0], request['right_source'], request['right_footer'],
                            request['right_manifests'][0], request['affinity'],
                            time_parts=min(request.get('time_parts', (1,))))
        probe = SimpleNamespace(compilation=SimpleNamespace(query=S.c.query), plan=proof['root'])
        S.cache['state_payload'] = e.state_bounds.projected_state_schema(probe)['payload_bytes_per_row']
    return S.cache['state_payload']


# ------------------------------------------------------------------ plans

def _range_plan(S, join, request, left, right, parts):
    """One range exchange (L producers, K key tasks, T time tasks, root) as stage arrays."""
    from .pipeline import PlanArrays
    planner, model, timed = S.planner, S.model, S.timed
    shape, w = _shape(S, request, left, right), _widths(S, request, left, right)
    l, k, t = left.count, right.count, parts
    if not timed and t != 1:
        raise ValueError('Key-to-global completion has no time subdivision')
    wide_left, joined_width, state_width, scalar = w['left'], w['joined'], w['state'], w['scalar']
    # enumeration memory (the metadata shape is supplied: guards equal the low-key bucket counts)
    guard = left.rows
    producers = _memory(S, dict(read_decode=left.decoded, timeline_cleanup=guard, encode=2 * guard),
                        dict(read_decode=left.decoded * w['decoded']['left'], merge=0., encode=2 * guard * wide_left,
                             timeline_cleanup=guard * wide_left))
    whole = shape.state if timed else np.ones(k)
    wire_sent = whole + 2 * (t - 1) if t > 1 else whole
    retained = 2 * whole + wire_sent if t > 1 else whole
    width = state_width if timed else scalar
    complete = np.maximum(shape.joined, whole)
    keys = _memory(S, dict(read_decode=right.decoded, merge=shape.received, timeline_cleanup=complete, encode=retained),
                   dict(read_decode=right.decoded * w['decoded']['right'], merge=shape.received * wide_left,
                        encode=retained * width, timeline_cleanup=complete * joined_width))
    state_total = float(whole.sum())
    memory = [producers, keys]
    names = [[f'read/t0k{i}' for i in range(l)], [f'key/t0k{i}' for i in range(k)]]
    roles = ['producer', 'key']
    if t > 1:
        upper = np.full(t, state_total + 2 * k)
        memory.append(_memory(S, dict(merge=upper, timeline_cleanup=upper, encode=1.),
                              dict(read_decode=0., merge=upper * state_width, encode=scalar,
                                   timeline_cleanup=upper * state_width)))
        names.append([f'time_first/{i}' for i in range(t)])
        roles.append('time')
    received = float(t) if t > 1 else state_total
    root_width = scalar if (t > 1 or not timed) else state_width
    completion = received if (timed and t == 1) else 1.
    memory.append(np.array([_memory(S, dict(merge=received, timeline_cleanup=completion, encode=1.),
                                    dict(read_decode=0., merge=received * root_width, encode=scalar,
                                         timeline_cleanup=completion * root_width))]))
    names.append(['time_first' if t > 1 else 'direct'])
    roles.append('root')
    plan = PlanArrays(-1, JoinShape('key_exchange'), None, [_level(r, n) for r, n in zip(roles, names)])
    label = f"{request.get('label', 'raw')}/key_ranges/{l}/exchange_range/{k}/time/{t}"
    plan.extra.update(join=join, request=request, ownership=label, kind='range', parts=t, roles=roles,
                      memory=memory, left=left, right=right, shape=shape, widths=w, leaf_levels=(0, 1),
                      source_bytes=dict(producer=left.read_bytes, key=right.read_bytes))
    # temporal join memory: metadata populations of every task (memory_admission.key_exchange_features)
    if timed:
        payload = _state_payload(S)
        owned = left.upper
        features = [dict(kind='other', rows=0.,
                         payload=_sum4(left.decoded * w['decoded']['left'], 0., owned * wide_left, 2 * owned * wide_left),
                         workspace=_workspace(S, left.decoded, 0., owned, 2 * owned))]
        state = np.minimum(2 * shape.joined_guard + 2, 2 * (shape.received_guard + right.upper) + 2)
        sent = state + 2 * (t - 1)
        kept = 2 * state + sent if t > 1 else state
        done = np.maximum(shape.joined_guard, state)
        features.append(dict(kind='other', rows=0.,
                             payload=_sum4(right.decoded * w['decoded']['right'], shape.received_guard * wide_left,
                                           done * joined_width, kept * payload),
                             workspace=_workspace(S, right.decoded, shape.received_guard, done, kept)))
        count = _piece_events(S, request, t) + 2 * k
        timeline = dict(kind='time', rows=count, payload=_sum4(0., count * payload, count * payload, 16.125),
                        workspace=_workspace(S, 0., count, count, 1.))
        features.append(timeline)
        if t > 1:
            features.append(dict(kind='other', rows=0., payload=np.array([_sum4(0., t * 16.125, 16.125, 16.125)]),
                                 workspace=np.array([_workspace(S, 0., float(t), 1., 1.)])))
        plan.extra['features'] = features
    # v5 work: metadata populations (populations.quantities) narrowed by declared windows (narrow_exchange)
    population = [dict(source=left.decoded, sent=shape.produced, rows=left.decoded + shape.produced)]
    key_sent = whole + 2 * (t - 1)
    population.append(dict(source=right.decoded, sent=key_sent, received=shape.received,
                           rows=right.decoded + shape.received + _priced_pairs(S) * shape.joined + key_sent))
    if t > 1:
        population.append(dict(rows=_allocate(int(state_total) + 2 * k * (t - 1), t) + 1))
    population.append(dict(rows=np.array([(t if t > 1 else state_total) + 1.])))
    rows = [p['rows'] for p in population]
    if planner.row_bounds == 'declared_v2':
        rows = _narrow(S, plan, population)
    work = _work(S, plan, population, rows)
    plan.extra.update(work=work, population=population)
    return plan


def _priced_pairs(S):
    """Determine whether the cost model includes an upper bound on matching pairs in the join
    worker's row count."""
    return 0. if getattr(S.c.constants, 'form', None) is not None else 1.


def _sum4(a, b, c, d):
    return ((a + b) + c) + d


def _workspace(S, read, merge, clean, encode):
    kb = S.kb
    return ((read * kb['read_decode'] + merge * kb['merge']) + clean * kb['timeline_cleanup']) + encode * kb['encode']


def _narrow(S, plan, population):
    """row_bounds.narrow_exchange: task rows under the declared window statistics (never above the population)."""
    x = plan.extra
    request, left, right, shape, t = x['request'], x['left'], x['right'], x['shape'], x['parts']
    k = right.count
    sketch = _window_sketch(S, request)
    decoded = population[0]['source']
    window = _window_rows(S, request, 'left', left.manifest)
    if window is not None:
        decoded = np.minimum(decoded, window)
    sent = np.minimum(population[0]['sent'], decoded)
    if sketch is not None:
        sent = np.minimum(sent, sketch['rows'])
    sent_total = sent.sum()
    rows = [np.minimum(population[0]['rows'], decoded + sent)]
    decoded = population[1]['source']
    window = _window_rows(S, request, 'right', right.manifest)
    if window is not None:
        decoded = np.minimum(decoded, window)
    received = np.minimum(shape.received, sent_total)
    joined = shape.joined
    if sketch is not None:
        # the three upper counts depend on the sketch and the key ranges only: once per right manifest
        key = ('range_upper', id(sketch), id(right.manifest))
        if key not in S.cache:
            S.cache[key] = (sketch, right.manifest, tuple(_range_upper(sketch, sketch[field], right.cuts)
                                                          for field in ('right_rows', 'bucket_rows', 'join_upper')))
        upper = S.cache[key][2]
        decoded = np.minimum(decoded, upper[0])
        received = np.minimum(received, upper[1])
        joined = np.minimum(joined, upper[2])
    whole = np.maximum(1., received) if S.timed else np.ones(k)
    key_sent = whole + 2 * (t - 1)
    rows.append(np.minimum(population[1]['rows'], decoded + received + _priced_pairs(S) * joined + key_sent))
    total = float(whole.sum())
    if t > 1:
        pieces = _allocate(int(total) + 2 * k * (t - 1), t)
        try:
            pieces = np.minimum(pieces, _piece_events(S, request, t) + 2 * k)
        except (ValueError, OSError, KeyError):
            # narrow_exchange falls back to the footer rule of state_row_bounds, which reads row-group time ranges
            raise me.Unsupported('time-piece state bound without a declared endpoint histogram')
        rows.append(np.minimum(population[2]['rows'], pieces + 1))
    rows.append(np.minimum(population[-1]['rows'], np.array([(t if t > 1 else total) + 1.])))
    return rows


def _probe_only(S, request):
    """Can a key worker decide existence without building an event stream?

    Use the runtime certificate's preconditions. Cache within one planning
    call. Different layouts of a pair of immutable inputs share this answer.
    No change to either the row bounds or the workspace estimate.
    """
    if (not S.c.extra.get("price_existence_probes", False) or S.timed
            or request.get("exchange_options")):
        return False
    from vivace.observation_exec.compact_join import derive
    left, right = request['left_source'], request['right_source']
    key = ("probe_only", id(left), id(right), id(request['affinity']))
    if key not in S.cache:
        certificate = derive(S.c.query, None, left, right, request['affinity'])
        S.cache[key] = bool(certificate and certificate.get('mode') == 'witness')
    return S.cache[key]


def _work(S, plan, population, rows):
    """planner_v5.model.work_from_candidate for the exchange roles, as per-level arrays."""
    e = engine()
    v5, accounting = e.v5, S.c.select_options['accounting']
    x = plan.extra
    left, right, t = x['left'], x['right'], x['parts']
    broadcast = x['kind'] == 'broadcast'
    work = []
    for level, role, p, task_rows in zip(plan.levels, x['roles'], population, rows):
        n = level.count
        zero = np.zeros(n)
        if role in ('prepare', 'producer', 'key'):
            source_bytes = x['source_bytes'][role] + zero
            gets, waves = terms.byte_rule_profile(source_bytes)
        else:
            source_bytes, gets, waves = zero, zero, zero
        output_bytes, refs = zero, 1.
        if role == 'prepare':
            exchange_gets = 0
        elif role == 'producer' and broadcast:
            exchange_gets, refs = 1, float(max(1, t if t > 1 else 0))
        elif role == 'producer':
            exchange_gets, refs = 0, float(right.count)
        elif role == 'key':
            exchange_gets, refs = left.count, float(max(1, t if t > 1 else 0))
        elif role == 'time':
            exchange_gets = right.count if not broadcast else left.count
        else:
            exchange_gets = t if t > 1 else (right.count if not broadcast else left.count)
        if role == 'prepare' or (role == 'producer' and not broadcast):
            output_bytes = p['sent'] * source_bytes / np.maximum(1., p['source'])
        if role in ('prepare', 'producer'):
            # model.request_units: a producer pack above the multipart threshold is uploaded in parts
            multipart = (output_bytes > v5.MULTIPART_THRESHOLD_BYTES) & (not accounting.single_put_packs)
            puts = np.where(multipart, 2 + np.ceil(output_bytes / v5.MULTIPART_PART_BYTES), 1.)
        else:
            puts = np.ones(n)
        # time form: two request rounds of a task's source read; a producer pack is exchange bytes it writes.
        # Event rows of a task of a range exchange: the endpoints of the interval rows it goes through, two per row
        # (a producer: the rows it reads and routes; a key task: the rows it receives and the rows it reads).  The
        # exception is a certified existence probe, which emits no endpoint
        # stream. The row, byte and remote-input terms still price its work.
        events = zero
        if not broadcast and role == 'producer':
            events = 2. * (p['source'] + zero)
        elif not broadcast and role == 'key' and not _probe_only(S, x['request']):
            events = 2. * (p['source'] + p['received'] + zero)
        work.append(dict(rows=task_rows + zero, event_rows=events, source_bytes=source_bytes, source_gets=gets,
                         exchange_gets=zero + exchange_gets,
                         request_waves=waves + (ceil(exchange_gets / v5.EXCHANGE_PARALLELISM) if exchange_gets else 0),
                         output_bytes=output_bytes, output_objects=1., output_refs=refs, put_objects=puts,
                         read_rounds=np.where(source_bytes > 0, 2., 0.),
                         written_bytes=(output_bytes if role in ('prepare', 'producer') else zero) + zero))
    return work


def _broadcast_plan(S, join, request, left, right, parts):
    """One filtered broadcast (prepare, L producers, T time tasks, root) as stage arrays."""
    from .pipeline import PlanArrays
    e = engine()
    model, timed = S.model, S.timed
    if timed:
        raise me.Unsupported('broadcast exchange of a temporal join (compact-index memory envelope)')
    bp, bj, kxp = e.broadcast_planning, e.broadcast_join, e.key_exchange_planning
    profile = bp._profile(request, S.c.query)
    w = _widths(S, request, left, right)
    l, t = left.count, parts
    filtered, joined, state = (np.array(v, dtype=np.float64) for v in bp._ratios(request, None, l))
    rhs = float(profile['rows'])
    payload = rhs * bj.PAYLOAD_ROW_BYTES
    wire = float(profile.get('object_bytes', payload))
    whole_rhs = float(request['right_footer']['rows'])
    working = min(float(bj.PREP_BATCH_ROWS), whole_rhs)
    live = min(working, rhs)
    prepare = np.array([_memory(S, dict(read_decode=working, merge=0., encode=live, timeline_cleanup=live),
                                dict(read_decode=working * w['decoded']['right'], merge=0., encode=2 * wire,
                                     timeline_cleanup=3 * payload))])
    owned = left.rows
    done = np.ceil(owned * joined)
    state_rows = np.ones(l)
    sent = state_rows + 2 * (t - 1) if t > 1 else state_rows
    kept = 2 * state_rows + sent if t > 1 else state_rows
    complete = np.maximum(done, state_rows)
    producers = _memory(S, dict(read_decode=left.decoded, merge=0., timeline_cleanup=complete, encode=kept),
                        dict(read_decode=left.decoded * w['decoded']['left'], merge=payload + wire,
                             encode=kept * w['scalar'], timeline_cleanup=complete * w['left']))
    producers = producers + rhs * model.broadcast_index_row_bytes
    total = float(state_rows.sum())
    memory, names, roles = [prepare, producers], [['prepare'], [f'join/t0k{i}' for i in range(l)]], ['prepare', 'producer']
    if t > 1:
        raise me.Unsupported('broadcast exchange with time tasks')
    received = total
    memory.append(np.array([_memory(S, dict(merge=received, timeline_cleanup=1., encode=1.),
                                    dict(read_decode=0., merge=received * w['scalar'], encode=w['scalar'],
                                         timeline_cleanup=w['scalar']))]))
    names.append(['direct'])
    roles.append('root')
    plan = PlanArrays(-1, JoinShape('broadcast_exchange'), None, [_level(r, n) for r, n in zip(roles, names)])
    label = f"{request.get('label', 'raw')}/key_ranges/{l}/broadcast/time/{t}"
    plan.extra.update(join=join, request=request, ownership=label, kind='broadcast', parts=t, roles=roles,
                      memory=memory, left=left, right=right, widths=w, leaf_levels=(0, 1),
                      source_bytes=dict(prepare=np.array([float(request['right_source']['bytes'])]),
                                        producer=left.read_bytes))
    # populations.quantities (broadcast): the whole right original is replicated; no window narrowing
    shape = _shape(S, request, left, right)
    right_rows = right.total
    pairs = np.minimum(owned * right_rows, shape.total_join)
    population = [dict(source=np.array([right_rows]), sent=np.array([right_rows]), rows=np.array([2 * right_rows])),
                  dict(source=left.decoded, sent=state_rows + 2 * (t - 1),
                       rows=left.decoded + right_rows + pairs + (state_rows + 2 * (t - 1))),
                  dict(rows=np.array([total + 1.]))]
    plan.extra['shape'] = shape
    plan.extra['work'] = _work(S, plan, population, [p['rows'] for p in population])
    plan.extra['population'] = population
    return plan


def _plans(S, join):
    """The plans of one contract: every (left manifest, right manifest, time parts) the engine prices."""
    request = join.request
    kinds = request.get('exchange_kinds', ('range',))
    def side(name, manifest):
        # the arrays of one side depend on its file record, footer and manifest: once per manifest object
        key = ('side', name, id(manifest), id(request[name + '_footer']), id(request[name + '_source']))
        if key not in S.cache:
            S.cache[key] = _side(request, name, manifest)
        return S.cache[key]
    lefts = {id(m): side('left', m) for m in request['left_manifests']}
    rights = {id(m): side('right', m) for m in request['right_manifests']}
    parts = request.get('time_parts', (1, 2, 4, 8, 16, 32, 64)) if S.timed else (1,)
    if 'range' in kinds and request.get('include_legacy', True):
        for left in lefts.values():
            for right in rights.values():
                for count in parts:
                    plan = _range_plan(S, join, request, left, right, count)
                    yield plan
                    if not request.get('search_all_time_parts') and not plan.extra['input_fit']:
                        break       # more time pieces cannot repair producer or key admission
    if 'broadcast' in kinds:
        right = rights[id(request['right_manifests'][0])]
        for left in lefts.values():
            for count in parts:
                plan = _broadcast_plan(S, join, request, left, right, count)
                yield plan
                if not plan.extra['input_fit']:
                    break
    if request.get('physical_options'):
        raise me.Unsupported('physical exchange options of a key-exchange contract')


# ------------------------------------------------------------------ tiers, admission, price

def _variants(S, needed, leaf_levels):
    """native_planning.tier_variants for an exchange plan: minimum fit, uniform tiers, one-step promotions."""
    tiers = S.tiers
    limits = tiers * MIB
    base = [tiers[np.minimum(np.searchsorted(limits, n, side='left'), len(tiers) - 1)] for n in needed]
    variants, labels = [base], ['minimum_fit']
    known = lambda candidate: any(all((a == b).all() for a, b in zip(candidate, v)) for v in variants)
    if len(tiers) > 1:
        for t in tiers:
            uniform = [np.full_like(b, t) for b in base]
            if not known(uniform):
                variants.append(uniform)
                labels.append('uniform_%d' % t)
        upper = np.append(tiers[1:], tiers[-1])
        step = lambda b: upper[np.searchsorted(tiers, b)]
        for promote_leaves in (True, False):
            promoted = [step(b) if (level in leaf_levels) == promote_leaves else b for level, b in enumerate(base)]
            if not known(promoted):
                variants.append(promoted)
                labels.append('promote_leaves' if promote_leaves else 'promote_reducers')
    return cd.Variants([np.stack([v[level] for v in variants]) for level in range(len(base))], None, labels)


def _legacy(S, tiers, memory, needed, *, continuation=False):
    """Admission of a join without `at`: the enumeration envelope under the rule of `candidates._finish` (process
    floor of the tier plus working bytes, within the tier less its headroom).

    With `continuation` a task of the stage before the root may also run the root
    (key_exchange_planning._runtime_root_memory): its envelope adds the root's without
    a second runtime floor, and its requirement grows by the same headroom ratio.
    """
    planner, model = S.planner, S.model
    values = [np.broadcast_to(m, t.shape).astype(np.float64) for m, t in zip(memory, tiers)]
    requireds = [np.broadcast_to(n, t.shape).astype(np.float64) for n, t in zip(needed, tiers)]
    if continuation:
        old, required = values[-2], requireds[-2]
        peak = np.maximum(old + memory[-1][0] - S.runtime, old)
        fixed = np.minimum(model.base_memory_bytes, old) if model.memory_coefficients else np.zeros_like(old)
        ratio = np.where(old > fixed, (required - fixed) / np.where(old > fixed, old - fixed, 1.), 1.)
        values[-2], requireds[-2] = peak, required + np.maximum(0., peak - old) * ratio
    fits = [(r <= t * MIB) & (v <= model.memory_limit_bytes) for v, r, t in zip(values, requireds, tiers)]
    flags = cd._finish(tiers, values, requireds, fits, floors=planner.floors, headroom=planner.headroom,
                       memory_limit_bytes=planner.memory_limit, runtime_bytes=S.runtime)
    return values, requireds, flags


def _temporal_own_bytes(features, constants, base):
    """Per-task bytes with the active runtime floor, as used in admission."""
    return [base + f['payload'] + (constants['time_workspace_bytes_per_state_row'] * f['rows']
                                   if f['kind'] == 'time' else constants['non_time_workspace_scale'] * f['workspace'])
            for f in features]


def _stage_floors(S, plan, variants, temporal):
    if S.c.extra.get('stage_floors', 'off') not in ('multi_source', 'all'):
        return variants
    if temporal:
        # Start at the tier that fits the same feature vector used for
        # temporal admission. The old enumeration and every guard remain.
        constants = S.constants['round']
        base = constants['active_runtime_floor_bytes']
        own = _temporal_own_bytes(plan.extra['features'], constants['constants'], base)
        lower = [cd._lowest_tier(S.tiers, size + np.zeros(tiers.shape[1]),
                                 S.process_floors['round'], base, S.planner.headroom)[0]
                 for tiers, size in zip(variants.tiers, own, strict=True)]
    else:
        lower = [t[0] for t in variants.tiers]
    return cd.add_stage_floors(variants, S.tiers, lower)


def _temporal(S, tiers, features, name, *, continuation=False):
    """memory_admission.evaluate_process_envelope for every tier variant of a temporal range exchange.

    A task's own bytes are the active runtime floor, its payload and its workspace (per
    state row for a time task, scaled kernel workspace otherwise).  Tasks of one tier
    share a process: the requirement of a tier is the largest own bytes on it or the
    closer-plus-root sum when the root may continue in a closer, with the tier's process
    floor in place of the runtime floor (the rule of `candidates._finish`).
    Returns per variant: `plain` (fits every used tier), `headroom` (also inside the
    tier headroom) and `peak`.
    """
    constants = S.constants[name]
    values = constants['constants']
    base = constants['active_runtime_floor_bytes']
    floors = S.process_floors[name]
    grid = S.tiers
    limits = grid * MIB
    V = tiers[0].shape[0]
    own = _temporal_own_bytes(features, values, base)
    peaks = np.full((V, len(grid)), -np.inf)
    used = np.zeros((V, len(grid)), dtype=bool)        # tiers of the tasks other than a continued root
    last = len(tiers) - 1
    for depth, (tier, mine) in enumerate(zip(tiers, own)):
        if depth == last and continuation:
            continue
        for i, t in enumerate(grid):
            mask = tier == t
            peaks[:, i] = np.maximum(peaks[:, i], np.where(mask, mine + np.zeros(tier.shape[1]), -np.inf).max(axis=1))
            used[:, i] |= mask.any(axis=1)
    root_tier = tiers[-1][:, 0]
    physical = root_tier[:, None] == grid[None, :]
    if continuation:
        before, closer_own = tiers[-2], own[-2] + np.zeros(tiers[-2].shape[1])
        root_own = float(np.asarray(own[-1]).reshape(-1)[0])
        eligible = np.stack([((before == t) & (t >= root_tier)[:, None]).any(axis=1) for t in grid], axis=1)
        physical = np.where(eligible.any(axis=1)[:, None], eligible, physical)
        peaks = np.where(physical, np.maximum(peaks, root_own), peaks)
        for i, t in enumerate(grid):
            closer = np.where(before == t, closer_own, -np.inf).max(axis=1)
            both = closer + root_own - base
            peaks[:, i] = np.where(physical[:, i] & np.isfinite(closer), np.maximum(peaks[:, i], both), peaks[:, i])
    present = used | physical
    floor = np.array([floors.get(int(t), base) for t in grid])
    peaks = np.where(present, peaks - base + floor[None, :], peaks)
    fits = (~present | (peaks <= limits[None, :])).all(axis=1)
    peak = np.where(present, peaks, -np.inf).max(axis=1)
    plain = fits & (peak <= S.model.memory_limit_bytes) & (peak <= S.planner.memory_limit)
    margin = (1 - S.planner.headroom) * limits
    inside = (~used | (peaks <= margin[None, :])).all(axis=1)
    root_required = np.where(physical, peaks, -np.inf).max(axis=1)
    root_margin = np.where(physical, margin[None, :], np.inf).min(axis=1)
    return dict(plain=plain, headroom=plain & inside & (root_required <= root_margin), peak=peak, peaks=peaks,
                physical=physical, own=own)


def _input_fit(S, plan, needed=None):
    """Whether the largest memory size holds every task that reads a source or a key range of the plan (what
    `_plans` reads before it makes the plan with more time pieces)."""
    x = plan.extra
    if needed is None:
        needed = [_required(S, m) for m in x['memory']]
    limits = S.tiers * MIB
    return all((n <= limits[-1]).all() for n, role in zip(needed, x['roles']) if role in ('prepare', 'producer', 'key'))


def _closer_runs_root(S, width):
    """Whether the task that closes a stage of `width` tasks may go on with the root.

    With wide_closer, a scheduling lease identifies the last worker even for
    large stages. Otherwise the stage must fit in one ledger item.
    """
    return bool(S.c.extra.get('wide_closer')) or width <= engine().v5.SMALL_LEDGER_TASKS


def floors(S, plan):
    """The floors of a join plan from the work records of its stages (pipeline.Planner.selection_floors).

    The root may run in the invocation that closed the stage before it when the selection asks for the root
    continuation of a range exchange and that stage is not wider than the runtime allows (`_rows`).
    """
    x = plan.extra
    fuse = (bool(S.c.select_options.get('root_continuation')) and x['kind'] == 'range'
            and _closer_runs_root(S, plan.levels[-2].count))
    parts = S.planner.floor_rule_of().of_work([level.count for level in plan.levels], x['work'])
    return S.planner.selection_floors(plan, parts, fuse=fuse)


def single_task_floor(S, plans):
    """A latency no co-located plan is below: one task that reads what the tasks of a range exchange read together.

    `plans` are the condition's range exchanges.  Their key ranges read the row groups at the cuts twice, a few per cent
    of the originals; half of the smallest sum is counted here.  0 without a range exchange to compare with.
    """
    volume = min((sum(float(np.sum(work['source_bytes'])) for work in plan.extra['work']) for plan in plans
                  if plan.extra['kind'] == 'range'), default=0.) / 2
    rule = S.planner.floor_rule_of()
    c = rule.constants
    task = max(0., volume - c.burst_bytes) / c.sustained_bytes_per_second + (c.w0 + c.k_byte * volume) * rule.g
    return rule.dispatched(1) + rule.factor * task


def _rows(S, plan):
    """Tier variants, memory admission (base and root continuation) and the v5 price of one exchange plan."""
    from .pipeline import Row
    e = engine()
    planner, c, v5 = S.planner, S.c, e.v5
    options = c.select_options
    x = plan.extra
    memory = x['memory']
    needed = [_required(S, m) for m in memory]
    temporal = S.timed and x['kind'] == 'range'
    variants = plan.variants = _stage_floors(S, plan, _variants(S, needed, x['leaf_levels']), temporal)
    x['input_fit'] = _input_fit(S, plan, needed)
    tiers = variants.tiers
    count = tiers[0].shape[0]
    # root continuation (model.root_continuation_eligible): a range exchange whose stage before the
    # root may close with it (`_closer_runs_root`), each task on a tier at least the root's
    wants = bool(options.get('root_continuation')) and x['kind'] == 'range'
    eligible = np.zeros(count, dtype=bool)
    reason = None
    if not wants:
        reason = 'broadcast_exchange' if x['kind'] != 'range' else 'not_requested'
    elif not _closer_runs_root(S, tiers[-2].shape[1]):
        reason = 'wide_predecessor'
    else:
        eligible = tiers[-2].min(axis=1) >= tiers[-1][:, 0]
    if temporal:
        default = _temporal(S, tiers, x['features'], 'default')
        base = _temporal(S, tiers, x['features'], 'round')
        retained = default['plain'] | base['plain']
        admitted = base['headroom']
        continued = np.zeros(count, dtype=bool)
        if eligible.any():
            # the prepared path builds the variant of every base admitted without headroom
            again = _temporal(S, tiers, x['features'], 'round', continuation=True)
            continued = base['plain'] & eligible & again['headroom']
            x['continuation'] = again
        x.update(admission=dict(default=default, round=base), default_admitted=default['plain'])
    else:
        values, requireds, flags = _legacy(S, tiers, memory, needed)
        retained = flags['default:plain'] | flags['round:plain']
        admitted = flags['round']
        continued = np.zeros(count, dtype=bool)
        if eligible.any():
            _, _, again = _legacy(S, tiers, memory, needed, continuation=True)
            continued = admitted & eligible & again['round']
            x['continuation'] = again
        x.update(values=values, requireds=requireds, flags=flags, default_admitted=flags['default:plain'])
    x.update(retained=retained, admitted=admitted, eligible=eligible, continued=continued,
             ready_reason='exchange_transport_requires_delivery_admission')
    census = planner.census
    census['candidates'] += count
    census['join_candidates'] += count
    census['retained'] += int(retained.sum())
    census['admitted'] += int(admitted.sum())
    if planner.either:
        census['ready_union:exchange_transport_requires_delivery_admission'] += count
    if reason is not None:
        census['root_continuation:' + reason] += int(admitted.sum())
    else:
        census['root_continuation:smaller_closer'] += int((admitted & ~eligible).sum())
        census['root_continuation:memory_admission'] += int((admitted & eligible & ~continued).sum())
    base_index, more_index = np.flatnonzero(admitted), np.flatnonzero(continued)
    if not len(base_index) and not len(more_index):
        return []
    index = np.concatenate((base_index, more_index))
    mask = np.concatenate((np.zeros(len(base_index), dtype=bool), np.ones(len(more_index), dtype=bool)))
    priced = cd.predict([t[index] for t in tiers], x['work'], c.constants, fused_root=False, continuation=mask,
                        client_submit=c.extra.get("client_submit", False),
                        slots=options['slots'], accounting=options['accounting'], prices=planner.prices,
                        control_mb=v5.CONTROL_MEMORY_MB, deployed=v5.DEPLOYED_TIERS,
                        preference=v5.STATUS_TIER_PREFERENCE, gap_seconds=v5.CONTINUATION_GAP_SECONDS,
                        request_wave_seconds=v5.REQUEST_WAVE_SECONDS)
    seconds, usd = priced['seconds'], priced['usd']
    if planner.either:
        # terminal_delivery.price_materialized: the client reads the root's one result row
        client, gets = terms.materialized_client(1., S.kb['encode'], constants=c.constants,
                                                 physical=e.model_physical.PHYSICAL)
        seconds = seconds + client
        usd = usd + gets * planner.prices['exchange_get']
    found, withheld = [], set()
    for j, v in enumerate(index):
        variant = bool(mask[j])
        if variant and not temporal and int(v) in withheld:
            continue        # the lazy path prices a continuation only after its base row passed the duration rule
        if priced['max_invocation'][j] > planner.timeout:
            census['root_continuation:task_duration' if variant else 'duration_withheld'] += 1
            if not variant:
                withheld.add(int(v))
            continue
        if variant:
            census['root_continuation:priced'] += 1
        found.append(Row(plan, int(v), variants.labels[v] + ('+root_continuation' if variant else ''),
                         float(seconds[j]), float(usd[j]), float(priced['max_invocation'][j]),
                         detail=dict(root_continuation=variant, tie=())))
    return found


# ------------------------------------------------------------------ the co-located single task

def _declared_profile(profile, declared, descriptors):
    """A candidate's profile with the declared descriptors and statistics of its layout.

    The descriptor map is the declared one followed by the candidate's own.  `descriptors` holds the maps
    already made for the layout, by the candidate's own map: candidates that share their own map get one map
    object.  The engine keys the derivation cache of a candidate pool by the identity of this map
    (structural_memory.admit_candidate), so with a map built anew for every candidate the derivation of a plan
    ran again for each of its tier assignments whenever the new map did not land on the address of the map
    before it (a join selection derived 24 plans in place of 4).  The content of the map is unchanged.
    """
    made = {k: v for k, v in (profile or {}).items() if not k.startswith('_') and k not in ('carrier_statistics', 'physical_statistics')}
    if 'storage_descriptors' in declared:
        own = made.get('storage_descriptors')
        found = descriptors.get(id(own))
        if found is None or found[0] is not own:
            found = descriptors[id(own)] = (own, {**declared['storage_descriptors'], **(own or {})})
        made['storage_descriptors'] = found[1]
    if 'carrier_statistics' in declared:
        made['carrier_statistics'] = declared['carrier_statistics']
    return made


def colocated(S):
    """Co-located join plans (one task each) through the engine's own enumeration, admission and price.

    The steps are the existing driver's: single_task_candidates, tier_variants, structural
    admission with the declared profile, base memory footprints, retention, and select_v5_1_1 for
    the priced rows.  A row keeps the retained candidate it was priced from.
    """
    from .pipeline import PlanArrays, Row
    e = engine()
    c, planner = S.c, S.planner
    npl, ma, v5 = e.native_planning, e.memory_admission, e.v5
    options = c.select_options
    limit = options.get('memory_limit_bytes')
    # where the temporal-join admission takes its endpoint counts from (a selection setting of the dataset)
    endpoints = options.get('endpoint_statistics', 'declared_histogram')
    plans, rows = [], []
    for layout in c.colocated:
        try:
            created = npl.single_task_candidates(c.query, [(layout.name, layout.spec, layout.sources)], layout.profile,
                                                 model=c.model, observer_mode='finite')
        except e.algebra.NotAdmitted as error:
            planner.census['co_located_join:not_admitted:' + error.code] += 1
            continue
        pool, seen = [], set()
        for candidate in npl.tier_variants(created):
            key = (candidate.plan.fingerprint, tuple(sorted(candidate.estimate['node_memory_mb'].items())))
            if key not in seen:
                seen.add(key)
                pool.append(candidate)
        cache, kept = {}, []
        declared = layout.declared or {}
        descriptors = {}        # the descriptor maps of this layout's candidates (_declared_profile)

        def either(value):
            if v5.admitted(value, memory_limit_bytes=limit):
                return True
            future = ma.apply_memory_admission(value, constants_path=c.memory_constants_path,
                                               stats_directory=S.directory, endpoint_statistics=endpoints,
                                               tier_headroom_fraction=0)
            return v5.admitted(future, memory_limit_bytes=limit)
        for candidate in pool:
            candidate = ma._before_report_floor(candidate)
            candidate = replace(candidate, profile=_declared_profile(candidate.profile, declared, descriptors))
            candidate = e.structural_memory.admit_candidate(candidate, memory_limit_bytes=candidate.model.memory_limit_bytes,
                                                            derivation_cache=cache)
            candidate = reader_memory.join_inputs(candidate)
            candidate = ma.apply_memory_admission(candidate, constants_path=ma.DEFAULT_DERIVED_CONSTANTS,
                                                  stats_directory=S.directory, endpoint_statistics=endpoints)
            planner.census['candidates'] += 1
            planner.census['co_located_join:candidates'] += 1
            if either(candidate):
                kept.append(candidate)
                continue
            ready, _ = e.v5_terminal_delivery.variant(candidate, memory_limit_bytes=limit, derivation_cache=cache)
            if ready is not None and either(ready):
                kept.append(ready)
        planner.census['retained'] += len(kept)
        planner.census['co_located_join:retained'] += len(kept)
        if not kept:
            continue
        with e.row_bounds.pricing('declared_v2' if planner.row_bounds == 'declared_v2' else 'current',
                                  cpu_terms='event_join_v1', stats_directory=S.directory):
            _, _, ranked = ma.select_v5_1_1(kept, c.constants, **options)
        by_plan = {}
        for r in ranked:
            candidate = kept[r['index']]
            plan = by_plan.get(candidate.plan.fingerprint)
            if plan is None:
                plan = by_plan[candidate.plan.fingerprint] = PlanArrays(
                    -1, JoinShape('co_located_join', delivery=r['terminal_delivery']), None,
                    [_level('leaf', list(candidate.estimate['node_memory_mb']))])
                plan.extra.update(ownership=str(candidate.ownership), colocated=dict(kept=kept), kind='co_located',
                                  fingerprint=candidate.plan.fingerprint)
                plans.append(plan)
            tiers = '/'.join(str(t) for t in candidate.estimate['node_memory_mb'].values())
            rows.append(Row(plan, int(r['index']), 'tiers_' + tiers, float(r['predicted_seconds']),
                            float(r['predicted_total_usd']), float(r['priced']['max_invocation_seconds']),
                            delivery=r['terminal_delivery'], detail=dict(tie=tuple(r['tie']), engine_row=r)))
        planner.census['admitted'] += len({r['index'] for r in ranked})
    return plans, rows


# ------------------------------------------------------------------ entry points

def register(planner):
    """Catalog registration of the join family: sketches, endpoint histograms and window row counts."""
    c = planner.condition
    if not c.joins:
        return
    S = Setup(planner)
    for join in c.joins:
        request = join.request
        _sketches(S, request)
        for side in ('left', 'right'):
            for manifest in request[side + '_manifests']:
                _window_rows(S, request, side, manifest)
            if S.timed:
                _histogram(S, request[side + '_source'], request[side + '_manifests'][0]['rows'])
    # The co-located plans go through the engine, which opens the storage descriptors and width
    # contracts of both originals.  Evaluate them once here and discard the result, so that every
    # metadata file they reference is located during registration (the caller saves the locations).
    if c.colocated:
        from collections import defaultdict
        probe = SimpleNamespace(condition=c, store=planner.store, census=defaultdict(int),
                                row_bounds=c.extra.get('row_bounds', 'declared_v2'))
        trial = Setup(probe)
        try:
            colocated(trial)
        except Exception:  # noqa: BLE001 - registration only locates files; planning reports its own errors
            pass


def _contract_plans(S, pick):
    """The join plans of the condition in the order they are evaluated; `pick(plan)` is called with each before the
    next is made (`_plans` reads the `input_fit` of a plan before it makes the one with more time pieces)."""
    planner, c = S.planner, S.c
    contracts = set()
    for join in c.joins:
        try:
            for plan in _plans(S, join):
                # the pool keys a join candidate by its label, both manifests and its tiers
                # (complete_pool.Identities): a contract listed twice adds nothing
                identity = (plan.extra['ownership'], _cuts_text(S, plan.extra['left'].manifest),
                            _cuts_text(S, plan.extra['right'].manifest))
                if identity in contracts:
                    planner.census['join_contracts_repeated'] += 1
                    plan.extra['input_fit'] = True
                    continue
                contracts.add(identity)
                pick(plan)
        except me.Unsupported as error:
            planner.skipped['unsupported:' + str(error)] += 1


def candidates(planner):
    """(setup, the join plans of the condition with their stage arrays, in the order `evaluate` prices them): the
    first step of `evaluate` for a caller that prices the plans in another order (pipeline.Planner._evaluate_bounded)."""
    c = planner.condition
    if not c.joins and not c.colocated:
        return None, []
    S = planner.join_setup = Setup(planner)
    plans = []

    def pick(plan):
        plan.extra['input_fit'] = _input_fit(S, plan)
        plans.append(plan)
    _contract_plans(S, pick)
    return S, plans


def priced(S, plan):
    """The rows of one join plan (`_rows`)."""
    return _rows(S, plan)


def co_located(S):
    """(plans, rows) of the co-located join plans of the condition; nothing without a setup."""
    if S is None:
        return [], []
    try:
        return colocated(S)
    except me.Unsupported as error:
        S.planner.skipped['unsupported:' + str(error)] += 1
        return [], []


def evaluate(planner, *, prune=True):
    """Every join plan of the condition.  Returns (plans, rows)."""
    c = planner.condition
    if not c.joins and not c.colocated:
        return [], []
    S = planner.join_setup = Setup(planner)
    plans, rows = [], []
    began = time.perf_counter()

    def pick(plan):
        found = _rows(S, plan)
        plans.append(plan)
        rows.extend(found)
        planner.census['plans'] += 1
        planner.census['join_plans'] += 1
    _contract_plans(S, pick)
    planner.timers.add('query:join_stage_arrays', began)
    began = time.perf_counter()
    found_plans, found = co_located(S)
    plans.extend(found_plans)
    rows.extend(found)
    planner.census['plans'] += len(found_plans)
    planner.census['co_located_join:plans'] += len(found_plans)
    planner.timers.add('query:join_co_located_engine', began)
    return plans, rows


def engine_ledger_candidate(planner, plan):
    """The engine's own candidate of one exchange plan, with its graph and price ledger.

    `key_exchange_planning.candidates` builds the submission graph of the contract and
    prices it; the comparison script uses it as the independent reference of a selection.
    """
    e = engine()
    c = planner.condition
    x = plan.extra
    request = dict(x['request'])
    request.update(left_manifests=[x['left'].manifest], right_manifests=[x['right'].manifest],
                   time_parts=[x['parts']], search_all_time_parts=True, exchange_kinds=[x['kind']])
    geometry = e.join_geometry
    stats = e.source_stats.load_source_stats(str(c.stats_directory), request['left_source']['sha256'])
    sketch = stats['join_key_sketches'][request['affinity']['partition_field']]['all']
    raw = dict(left_manifest=x['left'].manifest, right_manifest=x['right'].manifest)
    shapes = {geometry.shape_key(raw): geometry.exact_shape(raw['left_manifest'], raw['right_manifest'], sketch)}
    with geometry.supplied_shapes(shapes):
        found = e.key_exchange_planning.candidates(c.query, [request], c.model)
    match = [f for f in found if str(f.ownership) == x['ownership']]
    if len(match) != 1:
        raise ValueError('The engine derives no single candidate for ' + x['ownership'])
    return match[0]


def range_proof(query, left_source, left_footer, left_manifest, right_source, right_footer, right_manifest,
                affinity, *, time_parts=1):
    """The proof of one range-exchange contract, as far as an execution recipe holds it.

    Follows `observation_exec.key_exchange.derive` step by step with the same engine
    functions (manifest checks, the two key-range layouts, the contract digest, the key
    layout and its time refinement, the choice of the root plan) and returns the same
    `raw`, layout, root plan, task names and routes.  Two parts of `derive` are left out,
    because a recipe does not hold them and the submission derives them again from `raw`:

      the outputs of the key tasks   `derive` encodes the refined layout and every slice
                                     plan once per key task (K encodings of a K x T layout)
      the certificate

    and two parts are shortened:

      key tasks    `derive` compiles the single-task tree of every key range to prove that it
                   can produce the slice interface.  The trees differ only in the range they
                   own, so this compiles the first one; a key task is named after its range.
      root plan    with more than two time slices the root is not searched on the K x T layout
                   (`_sliced_root`): the search runs on the same key ranges with two slices and
                   its result is applied to the T slices.  Where that search does not name one
                   plan, the K x T layout is searched as in `derive`.

    The key layout itself is searched on its `direct` tree only: `derive` searches every tree
    of the layout and then keeps the plans of the `direct` tree (the root without time slices)
    or only the query analysis (with time slices).  If that tree admits no plan, every tree is
    searched, as in `derive`.
    """
    from hashlib import sha256
    from importlib import import_module
    e = engine()
    kx, planner, algebra = e.key_exchange, e.planner, e.algebra
    common = import_module('vivace.observation_exec.runtime_common')
    native_objects = import_module('vivace.observation_exec.native_objects')
    tiling = import_module('vivace.observation_exec.time_tiling')
    co_partition = import_module('vivace.observation_exec.co_partition')
    json_bytes, leaf_nodes, encode = common.json_bytes, common.leaf_nodes, e.serde.encode
    refuse = algebra.NotAdmitted

    prefix_query = kx.producer_query(query)
    if any(source.get('carry_sources') for source in (left_source, right_source)):
        raise refuse('KEY_EXCHANGE', 'Cross-object identity affinity needs its own complete-history proof')
    if algebra.input_schemas(query)[query.inputs[0].name].kind != 'timeline':
        raise refuse('KEY_EXCHANGE', 'The right original must be a timeline')
    for source, footer, manifest in ((left_source, left_footer, left_manifest),
                                     (right_source, right_footer, right_manifest)):
        kx.validate_manifest(source, footer, manifest)
    field = query.ops[0].columns[1]
    co_partition.validate_identity_affinity(affinity, left_source, left_footer, field)
    identity = e.key_ranges.key_source_identity
    left_layout, left_sources = native_objects.key_range_manifest(
        [left_source], {identity(left_source): left_footer}, left_manifest['cuts'])
    right_layout, right_sources = native_objects.key_range_manifest(
        [right_source], {identity(right_source): right_footer}, right_manifest['cuts'])
    if left_layout.cuts != right_layout.cuts or left_source['epoch'] != right_source['epoch']:
        raise refuse('KEY_EXCHANGE', 'Both originals require one exact query window and epoch')
    raw = dict(query=encode(query), left_source=left_source, left_footer=left_footer,
               left_manifest=left_manifest, right_source=right_source, right_footer=right_footer,
               right_manifest=right_manifest, affinity=affinity, time_parts=time_parts)
    digest = sha256(json_bytes(raw)).hexdigest()
    colocated = kx.RangeCoPartition(((algebra.HISTORY, field), (query.inputs[0].name, 'key')),
                                    right_layout.key_range_ownership)
    units = colocated.ownership.units
    spec = replace(planner.layout(units, left_layout.cuts, 'K', len(units)),
                   inputs=(query.inputs[0].name,), co_partition=colocated, snapshot=digest)
    spec.validate()
    if type(time_parts) is not int or time_parts < 1:
        raise refuse('KEY_EXCHANGE', 'A positive explicit time subdivision is required')
    analysis = import_module('vivace.observation_exec.analysis').analyze(query)
    try:
        key_comp = planner._compile_trees(query, spec, analysis, (next(iter(planner.trees(spec))),),
                                          planner.Interface(len(query.ops)), witness_rounds=False)
    except refuse:
        key_comp = planner.compile_query(query, spec, witness_rounds=False)
    at_positions = [i for i, op in enumerate(query.ops) if op.kind == 'at']
    if at_positions and (len(at_positions) != 1 or any(
            op.kind not in ('aligned_join', 'select', 'extend', 'project', 'map')
            for op in query.ops[:at_positions[0]])):
        raise refuse('KEY_EXCHANGE', 'Only an intersection and pointwise prefix can precede time exchange')
    if not at_positions and time_parts != 1:
        raise refuse('KEY_EXCHANGE', 'Key-to-global completion has no time subdivision')
    def sliced(parts):
        made = planner.layout(spec.keys, tiling.window_cuts(spec, parts, microseconds=True), 'TK', len(spec.keys))
        return replace(made, inputs=spec.inputs, co_partition=colocated,
                       snapshot=sha256(json_bytes(dict(parent=digest, cuts=encode(made.cuts)))).hexdigest())

    def time_first(layout):
        return planner._compile_trees(query, layout, key_comp.analysis,
                                      (next(t for t in planner.trees(layout) if t.name == 'time_first'),),
                                      planner.Interface(len(query.ops)), witness_rounds=False, earliest=True).plans

    def eligible(root):
        leaves = list(leaf_nodes(root))
        if not root.children or len({n.interface for n in leaves}) != 1:
            return False
        summary = leaves[0].interface.summary
        if summary is None or summary.representation != 'observation' or summary.functional:
            return False
        if at_positions:
            return summary.at == at_positions[0] and summary.end == summary.at + 1
        return summary.end == len(query.ops) and query.ops[summary.at].kind == 'reduce'

    def chosen(plans, node):
        plans = [p for p in plans if p.node == node and eligible(p)]
        if not plans:
            raise refuse('KEY_EXCHANGE', 'No certified key-complete observation interface')
        return max(plans, key=lambda p: (p.schedule_score, p.fingerprint)), plans

    layout = spec
    if time_parts > 1:
        layout = sliced(time_parts)
        root = _sliced_root(layout, sliced(2), time_first, chosen) if time_parts > 2 else None
        if root is None:
            root, _ = chosen(time_first(layout), 'time_first')
    else:
        root, _ = chosen(key_comp.plans, 'direct')
    routes, time_nodes = {}, {}
    if time_parts == 1:
        keys = {child.node: replace(child, node='key/' + child.node) for child in root.children}
        root = replace(root, children=tuple(keys[c.node] for c in root.children))
        key_nodes = {n.node: n for n in keys.values()}
    else:
        aliases = list(leaf_nodes(root))
        state = aliases[0].interface
        first = spec.tiles[0]
        producer = planner._compile_trees(query, spec, key_comp.analysis,
                                          (planner.Tree('key/' + first.name, first.cells, sources=(first.name,)),),
                                          state, witness_rounds=False)
        if not producer.plans:
            raise refuse('KEY_EXCHANGE', 'Whole-window key completion cannot produce the slice interface')
        by_unit = {}
        for alias in aliases:
            owned = {k for k, _ in alias.cells}
            if len(owned) == 1:
                by_unit.setdefault(next(iter(owned)), []).append(alias.node)
        key_nodes = {}
        for tile in spec.tiles:
            name = 'key/' + tile.name
            key_nodes[name] = None
            for alias in by_unit.get(next(iter(tile.cells))[0], ()):
                routes[alias] = name
        time_nodes = {n.node: n for n in root.children}
    prefix_comp = planner.compile_query(prefix_query, left_layout, witness_rounds=False)
    prefix = next(p for p in prefix_comp.plans if p.node == 'direct')
    producers = {f'read/{c.node}': None for c in prefix.children}
    # the graph of this plan is built in this process: `derive` takes from here what it would make again
    root.__dict__[kx.DERIVED] = kx.Derived(
        (left_source, left_footer, left_manifest, right_source, right_footer, right_manifest, affinity), query=query,
        time_parts=time_parts, left_layout=left_layout, left_sources=left_sources, right_layout=right_layout,
        right_sources=right_sources, raw=raw, digest=digest, spec=spec, key_comp=key_comp, layout=layout, root=root,
        prefix_comp=prefix_comp)
    return dict(raw=raw, layout=layout, root=root, producers=producers, key_nodes=key_nodes,
                left_sources=left_sources, routes=routes, time_nodes=time_nodes)


def _sliced_root(layout, two, time_first, chosen):
    """The root plan of a K x T layout (T > 2) from the plan search on the same keys with two slices.

    The `time_first` tree is the root over one node per time slice over one task per key
    range.  A plan search (`planner._compile_trees`) scores a plan by the sum over its nodes of
    depth x (steps after the first), and `derive` takes the eligible plan with the highest
    score, ordering equal scores by the plan fingerprint.  Every time slice has the same key
    ranges and every node of one depth owns the same kind of scope, so the highest score per
    slice is the same number in every slice, whatever their count: a best plan with T slices
    repeats a best plan with two.  The plans of the highest score in the two-slice search are
    therefore built on the T slices and ordered by their fingerprints, as `derive` orders them.

    That needs every best plan to give all nodes of a depth the same interface and steps,
    and two best plans never to share an interface where their steps differ (plans that
    share it could be mixed slice by slice, and the search keeps only some of the mixtures).
    Otherwise this returns None and the caller searches the K x T layout.
    """
    from . import materialize
    try:
        best, plans = chosen(time_first(two), 'time_first')
    except engine().algebra.NotAdmitted:
        return None
    shapes = []
    for plan in plans:
        if plan.schedule_score != best.schedule_score:
            continue
        slices = {(n.interface, n.actions) for n in plan.children}
        tasks = {(leaf.interface, leaf.actions) for child in plan.children for leaf in child.children}
        if len(slices) != 1 or len(tasks) != 1 or any(leaf.children for c in plan.children for leaf in c.children):
            return None
        shapes.append((next(iter(tasks)), next(iter(slices)), (plan.interface, plan.actions)))
    for depth in (0, 1):
        steps = {}
        for shape in shapes:
            if steps.setdefault(shape[depth][0], shape[depth]) != shape[depth]:
                return None
    level = lambda pair: SimpleNamespace(interface=pair[0], actions=pair[1])
    built = [materialize.stamp_fingerprints(materialize.build_plan(
        layout, SimpleNamespace(kind='time_first', levels=tuple(map(level, shape))))) for shape in shapes]
    return max(built, key=lambda p: p.fingerprint)


def engine_template(planner, plan):
    """Engine objects of one exchange plan: compilation, root plan, sources, roles, stages and routes.

    A range exchange takes them from the proof of the contract (`range_proof`, the part of
    the engine's `key_exchange.derive` a recipe holds); no submission graph and no price
    ledger are built.  A broadcast takes the engine's candidate.
    """
    x = plan.extra
    if 'engine_template' in x:
        return x['engine_template']
    e = engine()
    c = planner.condition
    request = x['request']
    names = [n for level in plan.levels for n in level.names]
    if x['kind'] != 'range':
        template = engine_ledger_candidate(planner, plan)
    else:
        proof = range_proof(c.query, request['left_source'], request['left_footer'], x['left'].manifest,
                            request['right_source'], request['right_footer'], x['right'].manifest,
                            request['affinity'], time_parts=x['parts'])
        root = proof['root']
        groups = [list(proof['producers']), list(proof['key_nodes'])]
        roles = {**{n: 'producer' for n in proof['producers']}, **{n: 'key' for n in proof['key_nodes']}}
        if proof['time_nodes']:
            groups.append(list(proof['time_nodes']))
            roles.update({n: 'time' for n in proof['time_nodes']})
        groups.append([root.node])
        roles[root.node] = 'root'
        dispatch = request.get('dispatch', c.model.task_dispatch if c.model.task_dispatch in ('sqs', 'invoke') else 'sqs')
        analysis = __import__('vivace.observation_exec.analysis', fromlist=['analyze']).analyze(c.query)
        comp = e.planner.Compilation(c.query, proof['layout'], [root], [], analysis)
        execution = dict(key_exchange=proof['raw'], key_exchange_groups=groups, key_exchange_roles=roles,
                         key_exchange_routes=proof['routes'], worker_chain=True)
        estimate = dict(ownership=x['ownership'], root=root.node, plan_id=root.fingerprint, task_dispatch=dispatch,
                        node_memory_mb={n: None for n in roles}, physical_stages=groups)
        template = e.native_planning.NativeCandidate(x['ownership'], comp, proof['left_sources'], root, estimate,
                                                     profile={'key_exchange': True},
                                                     model=replace(c.model, task_dispatch=dispatch), execution=execution)
    if set(template.estimate['node_memory_mb']) != set(names):
        raise ValueError('Task names of the engine plan differ from the stage arrays of ' + x['ownership'])
    x['engine_template'] = template
    return template


def engine_candidate(planner, row):
    """The selected join plan as engine objects (the input of recipe.create)."""
    e = engine()
    plan = row.plan
    x = plan.extra
    if x.get('colocated') is not None:
        c = planner.condition
        candidate = x['colocated']['kept'][row.variant]
        with e.row_bounds.pricing('declared_v2' if planner.row_bounds == 'declared_v2' else 'current',
                                  cpu_terms='event_join_v1', stats_directory=str(c.stats_directory)):
            chosen, report, _ = e.memory_admission.select_v5_1_1([candidate], c.constants, **c.select_options)
        if chosen is None or report['selected']['terminal_delivery'] != row.delivery:
            raise me.Unsupported('the selected co-located join row is not the one-candidate selection')
        return chosen
    template = engine_template(planner, plan)
    tiers = {}
    for level, tier in zip(plan.levels, plan.variants.tiers):
        tiers.update(zip(level.names, tier[row.variant].astype(int).tolist()))
    assignment = {name: tiers[name] for name in template.estimate['node_memory_mb']}
    if x['kind'] == 'range':
        candidate = replace(template, estimate={**template.estimate, 'node_memory_mb': assignment})
    else:
        candidate = (template if assignment == template.estimate['node_memory_mb']
                     else e.native_planning._tier_assignment(template, assignment, model=planner.condition.model))
    if (row.detail or {}).get('root_continuation'):
        previous = (candidate.execution or {}).get('runtime_options') or {}
        options = {**previous, 'time_exchange_objects': previous.get('time_exchange_objects', 'partition_objects'),
                   'producer_sort': bool(previous.get('producer_sort', False)), 'root_continuation': True}
        candidate = replace(candidate, execution={**candidate.execution, 'runtime_options': options},
                            estimate={**candidate.estimate, 'runtime_options': options})
    return candidate


def fingerprint(planner, row):
    """The plan fingerprint of a join row (engine derivation of that contract; used only to order equal prices)."""
    x = row.plan.extra
    if x.get('colocated') is not None:
        return x['fingerprint']
    return engine_template(planner, row.plan).plan.fingerprint
