"""Enumerate range exchanges using both equal-width and row-balanced key cuts. The selected geometry
specifies key ownership and the metadata available to each worker."""
from contextlib import contextmanager
from bisect import bisect_right
from dataclasses import replace
from hashlib import sha256
import json

MAXIMUM_DISPATCH_WIDTH = 128  # dispatch_pacing.MAXIMUM_DISPATCH_WIDTH


def one_wave(stages, assignment, slots=None):
    """Whether every stage tier of a tier assignment is invoked in one wave.

    The capacity is the one v5 builds the graph with (model.dispatch_capacity:
    the pin's slots, less the status_wait slot on its tier when the graph uses
    it); the dispatcher holds a slot of the control's tier for the first stage
    and of every tier of the previous stage later (dispatch_pacing.held_slots).
    No credit is taken for the closer's in-place successor.
    """
    from collections import Counter
    from vivace.planner_v5.model import CONTROL_MEMORY_MB, dispatch_capacity, slots_from_profile
    slots = slots_from_profile(None) if slots is None else slots
    used = {int(t) for t in assignment.values()}
    capacity = dispatch_capacity(used, slots)
    previous = {CONTROL_MEMORY_MB}
    for names in stages:
        counts = Counter(int(assignment[n]) for n in names)
        for tier, count in counts.items():
            held = int(tier in previous) if capacity[tier] > 1 else 0
            if count > min(capacity[tier] - held, MAXIMUM_DISPATCH_WIDTH):
                return False
        previous = set(counts)
    return True


def equi_row_cuts(footer, parts):
    """Cuts at row-group key minima so each range holds about rows/parts rows (footer only)."""
    from vivace.observation_exec.key_ranges import footer_equi_cuts
    return footer_equi_cuts(footer, parts)


def bucket_weights(sketch, weight):
    """Per-bucket weights of an aligned left sketch: inputs or inputs plus join pairs."""
    right = sketch['right']
    left = [b['rows'] for b in sketch['buckets']]
    if weight == 'inputs':
        return [a + b for a, b in zip(left, right['right_rows'])]
    if weight == 'work':
        return [a + b + c for a, b, c in zip(left, right['right_rows'], right['join_upper'])]
    raise ValueError('Weight is inputs or work')


def balanced_cuts(sketch, parts, *, weight='inputs'):
    """Join-key cuts at bucket boundaries with equal weight per range (quantiles)."""
    weights = bucket_weights(sketch, weight)
    total = sum(weights)
    cuts, cumulative, target = [], 0, 1
    buckets = sketch['buckets']
    for index, w in enumerate(weights[:-1]):
        before = cumulative
        cumulative += w
        while target < parts and cumulative * parts >= total * target:
            # Cut on the nearer side of the quantile.
            goal = total * target
            boundary = index + 1 if (cumulative * parts - goal) <= (goal - before * parts) else index
            if boundary > 0:
                key = buckets[boundary]['lo']
                if not cuts or key > cuts[-1][0]:
                    cuts.append([key])
            target += 1
    return cuts


def range_counts(sketch, cuts):
    """Exact left rows, right rows and join upper per range for bucket-boundary cuts."""
    lows = {b['lo'] for b in sketch['buckets']}
    keys = [c[0] for c in cuts]
    if any(k not in lows for k in keys):
        raise ValueError('Exact counts need cuts on sketch bucket boundaries')
    size = len(keys) + 1
    left, right, join = [0] * size, [0] * size, [0] * size
    for bucket, r, j in zip(sketch['buckets'], sketch['right']['right_rows'], sketch['right']['join_upper']):
        i = bisect_right(keys, bucket['lo'])
        left[i] += bucket['rows']
        right[i] += r
        join[i] += j
    return dict(left_rows=left, right_rows=right, join_upper=join)


def approximate_counts(sketch, cuts):
    """Counts for cuts off the bucket boundaries: whole buckets by their low key."""
    keys = [c[0] for c in cuts]
    size = len(keys) + 1
    left, right, join = [0] * size, [0] * size, [0] * size
    for bucket, r, j in zip(sketch['buckets'], sketch['right']['right_rows'], sketch['right']['join_upper']):
        i = bisect_right(keys, bucket['lo'])
        left[i] += bucket['rows']
        right[i] += r
        join[i] += j
    return dict(left_rows=left, right_rows=right, join_upper=join, approximate=True)


def exact_shape(left_manifest, right_manifest, sketch, *, producer_rows=None):
    """Ledger range shape from metadata counts (key_exchange_planning._range_shapes fields).

    No predicate/state reduction is assumed. The state population equals the
    input population (with one empty-state row); this is a pricing baseline,
    not a general post-join timeline bound. Off-bucket cuts remain estimates.
    """
    keys = [c[0] if isinstance(c, list) else c for c in right_manifest['cuts']]
    lows = {b['lo'] for b in sketch['buckets']}
    counts = (range_counts(sketch, right_manifest['cuts']) if all(k in lows for k in keys)
              else approximate_counts(sketch, right_manifest['cuts']))
    owned = producer_rows if producer_rows is not None else [r['rows'] for r in left_manifest['ranges']]
    produced = list(owned)
    total = sum(produced)
    received = list(counts['left_rows'])
    if total != sum(received):
        raise ValueError('Producer counts and sketch must describe the same population/window')
    joined = list(counts['join_upper'])
    state = [max(1, n) for n in received]
    right_rows = right_manifest['rows'] or 1
    return dict(total=total, produced=produced, received=received, received_guard=received,
                joined_guard=joined, state_guard=state,
                customer_shares=[r['rows'] / right_rows for r in right_manifest['ranges']],
                origin=dict(kind='planner_v5_metadata_shape', sketch_window=sketch['window'],
                            sketch_rows=sketch['rows'], population_policy='no_reduction',
                            approximate=bool(counts.get('approximate')),
                            interpretation='unconditional metadata counts; one state row per input is a pricing assumption'))


def manifest_digest(manifest):
    return sha256(json.dumps(dict(key_columns=manifest['key_columns'], cuts=manifest['cuts']),
                             separators=(',', ':')).encode()).hexdigest()


def build_manifest(footer, cuts):
    """The range manifest of one original for `cuts`, from its footer index only."""
    from vivace.observation_exec.key_ranges import footer_range_manifest
    return footer_range_manifest(footer, cuts)


def shape_key(raw):
    """Identity of a (producer cuts, key-range cuts) pair."""
    return sha256(json.dumps([raw['left_manifest']['cuts'], raw['right_manifest']['cuts']],
                             separators=(',', ':')).encode()).hexdigest()


@contextmanager
def supplied_shapes(shapes):
    """Price range exchanges with metadata shapes for the listed cut pairs."""
    from vivace.observation_exec import key_exchange_planning as planning
    original = planning._range_shapes

    def shaped(raw, empirical):
        exact = shapes.get(shape_key(raw))
        if exact is None:
            raise ValueError('Missing v5 metadata shape for this cut pair')
        return exact
    planning._range_shapes = shaped
    try:
        yield
    finally:
        planning._range_shapes = original


def extend_contract(contract, sketch, *, producer_widths, key_widths, time_parts, weights=('inputs',),
                    left_path=None, right_path=None):
    """Extend the range-exchange contract with the geometry of each candidate."""
    contract = json.loads(json.dumps(contract))
    contract.pop('read_metadata', None)  # per-count manifest references; v5 manifests are inline
    contract.pop('physical_options', None)
    contract.pop('empirical', None)
    left_footer, right_footer = contract['left_footer'], contract['right_footer']
    lefts = [m for m in contract['left_manifests'] if len(m['ranges']) in producer_widths]
    have = {len(m['ranges']) for m in lefts}
    for width in producer_widths:
        if width not in have:
            lefts.append(build_manifest(left_footer, equi_row_cuts(left_footer, width)))
            have.add(width)
    groups = []
    equi = [m for m in contract['right_manifests'] if len(m['ranges']) in key_widths]
    for width in key_widths:
        if width not in {len(m['ranges']) for m in equi}:
            cuts = equi_row_cuts(right_footer, width)
            if len(cuts) + 1 == width:
                equi.append(build_manifest(right_footer, cuts))
    groups.append(('equi_right_rows', equi))
    for weight in weights:
        rights = [build_manifest(right_footer, balanced_cuts(sketch, width, weight=weight)) for width in key_widths]
        groups.append(('balanced_' + weight, rights))
    out = []
    for rule, rights in groups:
        shapes = {}
        for left in lefts:
            for right in rights:
                raw = dict(left_manifest=left, right_manifest=right)
                shapes[shape_key(raw)] = exact_shape(left, right, sketch)
        item = dict(contract, left_manifests=lefts, right_manifests=rights,
                    time_parts=list(time_parts), search_all_time_parts=True, exchange_kinds=['range'],
                    label='raw' if rule == 'equi_right_rows' else 'raw_' + rule)
        out.append(dict(rule=rule, contract=item, shapes=shapes,
                        cuts={str(len(r['ranges'])): r['cuts'] for r in rights}))
    return out, dict(population_policy='no_reduction', sketch_window=sketch['window'],
                     producer_widths=sorted(have), key_widths=list(key_widths), time_parts=list(time_parts))


def tier_assignments(candidate, *, tiers=(5120, 1769), slots=None):
    """All-5120 plus producer and/or time stages on a cheaper tier; every stage tier in one wave (one_wave)."""
    roles = candidate.execution['key_exchange_roles']
    names = list(candidate.estimate['node_memory_mb'])
    stages = [list(g) for g in candidate.execution['key_exchange_groups']]
    options = [{n: 5120 for n in names}]
    counts = {role: sum(1 for r in roles.values() if r == role) for role in set(roles.values())}
    for tier in tiers:
        if tier == 5120:
            continue
        for moved in (('producer',), ('time',), ('producer', 'time')):
            if not all(counts.get(role, 0) for role in moved):
                continue
            options.append({n: (tier if roles[n] in moved else 5120) for n in names})
    return [a for a in options if one_wave(stages, a, slots)]


def generate(query, contract, model, sketch, *, producer_widths=(32, 48, 64, 96, 128), key_widths=(64, 96, 128),
             time_parts=(1, 4, 8, 16, 32, 64, 128), weights=('inputs', 'work'), tiers=(5120, 1769), slots=None,
             stats_directory=None, endpoint_statistics=None):
    """Range-exchange candidates of the v5 geometry space, each with tier variants.

    Returns (candidates, rule per candidate, description).
    """
    from vivace.observation_exec.key_exchange_planning import candidates, reprice
    from .memory_admission import apply_memory_admission
    groups, description = extend_contract(contract, sketch, producer_widths=producer_widths, key_widths=key_widths,
                                          time_parts=time_parts, weights=weights)
    out, rules = [], []
    for group in groups:
        with supplied_shapes(group['shapes']):
            base = candidates(query, [group['contract']], model)
        for candidate in base:
            if not candidate.execution.get('key_exchange_groups'):
                continue
            for assignment in tier_assignments(candidate, tiers=tiers, slots=slots):
                try:
                    priced = reprice(candidate, assignment) if assignment != candidate.estimate['node_memory_mb'] else candidate
                except Exception:  # noqa: BLE001 - a tier the ledger cannot price is skipped
                    continue
                out.append(apply_memory_admission(priced, stats_directory=stats_directory,
                                                  endpoint_statistics=endpoint_statistics))
                rules.append(group['rule'])
    description['memory_admission'] = dict(time=('absolute_source_endpoint_state_upper'
                                                 if endpoint_statistics == 'declared_histogram'
                                                 else 'footer_row_group_time_range_endpoint_upper'),
                                            non_time='v5_1_process_envelope',
                                            prices_and_tiers_preserved=True, rss_bound_certified=False)
    description['groups'] = [dict(rule=g['rule'], key_cuts=g['cuts']) for g in groups]
    return out, rules, description
