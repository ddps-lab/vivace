"""Planner inputs of one condition, read through one function (`load_condition`).

The stage-level planner takes the same inputs as the existing planner: the query,
the layout list `(name, spec, sources)` with the unconditional profile of each
layout, the cost model, the v5 constants and the selection options.  A condition's
inputs are stored as a gzip pickle of plain engine objects.  Two producers write
that format: `capture_reference.py` (it wraps the existing driver and records the
arguments of every `native_planning.query_candidates` call) and the audit lane's
per-condition input files.  Every reader goes through `load_condition`, so a change
of the stored format is handled here only.
"""
from dataclasses import dataclass, field
import gzip
import pickle
from pathlib import Path


@dataclass
class LayoutInput:
    name: str
    spec: object
    sources: dict
    profile: dict                    # unconditional metadata profile (fresh_pool.clean_profile)
    options: dict = field(default_factory=dict)   # query_candidates keyword arguments of this layout
    declared: dict | None = None     # admission profile additions (carrier statistics, width registry)
    call: int = -1                   # position of the layout in the producer's call list
    origin: dict | None = None       # how a generated layout was made (layouts.py); None for a stored layout
    bounds: dict | None = None       # per tile the profile's cardinality caps (records, keys, endpoints), when the
                                     # layout is generated: the stored form keys them by a digest of the source record


@dataclass
class JoinInput:
    """One range-exchange or broadcast contract (an item of `key_exchange_inputs`).

    `request` holds both originals (source, footer index, key-range manifest), the
    affinity proof, the time-slice count and the width contracts.  `shapes` are the
    metadata range shapes the existing driver supplies with the call, when recorded.
    """
    request: dict
    shapes: dict | None = None
    call: int = -1


@dataclass
class Condition:
    pool_id: str
    arm: str
    query: object
    layouts: list
    model: object
    constants: object
    accounting: object
    slots: dict
    select_options: dict
    memory_constants_path: str       # floors used by the selection (round constants)
    stats_directory: str
    runtime_profile: dict
    extra: dict = field(default_factory=dict)
    joins: list = field(default_factory=list)        # JoinInput per key-exchange contract
    colocated: list = field(default_factory=list)    # LayoutInput per co-located single-task join layout


def load_condition(source, *, selection=None):
    """Read a condition's planner inputs (engine modules must be importable for unpickling).

    `source` is the path of a `capture_reference.py` input file, or the record the audit
    lane's `condition_inputs.load(name)` returns.  The audit record holds the generator
    inputs (query, layouts, profiles, model); `selection` then supplies the selection-side
    inputs the driver keeps in its state (see `from_audit`).
    """
    if isinstance(source, dict):
        return from_audit(source, selection)
    path = Path(source)
    with gzip.open(path, 'rb') as stream:
        raw = pickle.load(stream)
    return from_capture(raw)


def from_audit(record, selection):
    """The `Condition` of an audit-lane input record (`audit/condition_inputs.py`).

    `selection` is a dict with: arm, constants, accounting, slots, select_options,
    memory_constants_path, stats_directory, runtime_profile and `declared`, a callable
    (name, sources, profile) -> admission profile additions of one layout.
    """
    if selection is None:
        raise ValueError('An audit input record needs the selection-side inputs')
    if record.get('dataset') == 'D2':
        return _from_audit_d2(record, selection)
    if record.get('dataset') != 'D1':
        raise ValueError('Unknown dataset of a condition input record')
    layouts, seen = [], set()
    for position, item in enumerate(record['layouts']):
        if item.get('join') is not None or item.get('layout') is None:
            continue
        options = dict(item['options'])
        token = (item['name'], item['layout'].snapshot, tuple(options.get('read_bundle_sizes', ())))
        if token in seen:
            continue
        seen.add(token)
        layouts.append(LayoutInput(item['name'], item['layout'], item['sources'], item['profile'], options,
                                   selection['declared'](item['name'], item['sources'], item['profile']),
                                   item.get('step', position)))
    joins = []
    for position, item in enumerate(record['layouts']):
        if item.get('join') is None:
            continue
        for request in item['join']['inputs']:
            joins.append(JoinInput(request, item['join'].get('shapes'), item.get('step', position)))
    colocated = _colocated(record['query'], joins,
                           lambda name, sources, profile, call: selection['declared'](name, sources, profile))
    if not layouts and not joins:
        raise ValueError('The condition has neither a native layout nor a key-exchange contract')
    return Condition(pool_id=record['condition'], arm=selection['arm'], query=record['query'], layouts=layouts,
                     model=record['model'], constants=selection['constants'], accounting=selection['accounting'],
                     slots=selection['slots'], select_options=selection['select_options'],
                     memory_constants_path=selection['memory_constants_path'],
                     stats_directory=selection['stats_directory'], runtime_profile=selection['runtime_profile'],
                     extra=dict(source='audit_condition_inputs', source_commit=record.get('source_commit'),
                                archived_assignments_not_used=len(record.get('extra') or ()),
                                key_exchange_calls=len(joins)), joins=joins, colocated=colocated)


def _from_audit_d2(record, selection):
    """A D2 condition: the generator refines every listed layout in time itself (`expand_time_parts`).

    `native_planning.admitted_layout_candidates` prices a layout as given and its window-wide
    time refinements (`<name>/time/<parts>`); the exchange family and the single-task plan
    belong to the layout as given.  Each of them is one layout here.
    """
    from .engine import engine
    tt = __import__('vivace.observation_exec.time_tiling', fromlist=['window_cuts'])
    key = engine().native_planning.metadata_source_key
    layouts = []
    for position, item in enumerate(record['layouts']):
        options = dict(item['options'])
        parts = tuple(options.get('time_parts', (1,)))
        if not options.get('expand_time_parts', True) and 1 in parts:
            parts = (1,)
        if options.get('time_parts_mode', 'atom') != 'window' and parts != (1,):
            raise ValueError('Only window-wide time refinement of a D2 layout is read')
        common = {k: v for k, v in options.items() if k not in ('time_parts', 'expand_time_parts', 'time_parts_mode',
                                                              'bucket_exchange_parts')}
        if options.get('bucket_exchange_parts'):
            raise ValueError('Bucket exchange of a D2 layout is not read')
        name, spec, sources, profile = item['name'], item['layout'], item['sources'], item['profile']
        seen = set()
        for count in parts:
            if count == 1:
                seen.add(spec.cuts)
                layouts.append(LayoutInput(name, spec, sources, profile,
                                           dict(common, time_parts=(1,), expand_time_parts=False),
                                           selection['declared'](name, sources, profile), position))
                continue
            cuts = tt.window_cuts(spec, count)
            if cuts in seen:
                continue
            seen.add(cuts)
            tiled, tiled_sources, parents = tt.refine_native_time(spec, sources, cuts)
            bounds = dict(profile.get('source_metadata_bounds', {}))
            for child, parent in parents.items():
                original = bounds.get(key(sources[parent]))
                if original:
                    inherited = {k: v for k, v in original.items() if k in ('scan_records', 'records', 'keys', 'endpoints')}
                    if 'endpoints' in inherited:
                        inherited['endpoints'] += 2
                    bounds[key(tiled_sources[child])] = inherited
            refined = {**profile, 'source_metadata_bounds': bounds} if bounds else profile
            label = f'{name}/time/{count}'
            layouts.append(LayoutInput(label, tiled, tiled_sources, refined,
                                       dict(common, time_parts=(1,), expand_time_parts=False, exchange_time_parts=(),
                                            single_task=False),
                                       selection['declared'](label, tiled_sources, refined), position))
    return Condition(pool_id=record['condition'], arm=selection['arm'], query=record['query'], layouts=layouts,
                     model=record['model'], constants=selection['constants'], accounting=selection['accounting'],
                     slots=selection['slots'], select_options=selection['select_options'],
                     memory_constants_path=selection['memory_constants_path'],
                     stats_directory=selection['stats_directory'], runtime_profile=selection['runtime_profile'],
                     extra=dict(source='audit_condition_inputs', dataset='D2', source_commit=record.get('source_commit'),
                                key_exchange_calls=0))


def _colocated(query, joins, declared):
    """The co-located single-task layout of each distinct pair of originals and window.

    `native_planning.co_located_join_candidates` adds it to a range-exchange call: one
    tile owns every key and reads the left original with the right one as its join input.
    """
    from .engine import engine
    found, seen = [], set()
    for join in joins:
        request = join.request
        if 'range' not in request.get('exchange_kinds', ('range',)):
            continue
        identity = tuple((request[s + '_source'].get('sha256') or request[s + '_source'].get('local_path'),
                          request[s + '_source'].get('start'), request[s + '_source'].get('end'))
                         for s in ('left', 'right'))
        if identity in seen:
            continue
        seen.add(identity)
        name, spec, sources, profile = engine().native_planning.co_located_join_layout(query, request)
        found.append(LayoutInput(name, spec, sources, profile, dict(single_task=True),
                                 declared(name, sources, profile, join.call), join.call))
    return found


def from_capture(raw):
    """The `Condition` of a `capture_reference.py` input record."""
    if not raw['calls']:
        raise ValueError('The condition has neither a native layout nor a key-exchange contract')
    query = raw['calls'][0]['query']
    layouts, seen = [], set()
    declared = raw.get('declared_profiles', {})
    for index, call in enumerate(raw['calls']):
        if not call['layouts']:
            continue
        if call['query'] != query:
            raise ValueError('One condition plans one query')
        (name, spec, sources), = call['layouts']
        options = {k: v for k, v in call['kwargs'].items() if k != 'model'}
        # The existing driver regenerates the layouts of a repeated label a second time
        # (complete_pool); the same (label, snapshot, bundle sizes) is one layout.
        token = (name, spec.snapshot, tuple(options.get('read_bundle_sizes', ())))
        if token in seen:
            continue
        seen.add(token)
        layouts.append(LayoutInput(name, spec, sources, call['profile'], options,
                                   declared.get((name, index)), index))
    model = raw['calls'][0]['kwargs']['model']
    joins = [JoinInput(request, None, index) for index, call in enumerate(raw['calls']) if not call['layouts']
             for request in call['kwargs'].get('key_exchange_inputs') or ()]

    def recorded(name, sources, profile, call):
        # the driver's admission profile of the co-located candidates, recorded with the reference capture
        return next((v for (label, _), v in declared.items() if label == name), None)
    colocated = _colocated(query, joins, recorded)
    return Condition(pool_id=raw['pool_id'], arm=raw['arm'], query=query, layouts=layouts, model=model,
                     constants=raw['constants'], accounting=raw['accounting'], slots=raw['slots'],
                     select_options=raw['select_kwargs'], memory_constants_path=raw['memory_constants_path'],
                     stats_directory=raw['stats_directory'], runtime_profile=raw['runtime_profile'],
                     extra=dict(key_exchange_calls=len(joins)), joins=joins, colocated=colocated)
