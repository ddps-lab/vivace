"""Memory admission for ordinary plans and temporal joins.

A worker's base memory footprint and the memory needed for the assigned
rows determine whether an allocation is feasible. The selector reads the
coefficients from the default planner profile.
"""
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path

from . import source_stats, candidates as geometry
from .state_bounds import projected_state_schema, state_row_bounds
from vivace.observation_exec.serde import decode
from vivace.observation_exec.structural_memory import KERNEL_BYTES

MIB = 1024**2
# Existing callers opt in by passing this value as tier_headroom_fraction.
DEFAULT_TIER_HEADROOM_FRACTION = 0.10
SCHEMA = 'vivace_planner_v5_1_memory_constants_v1'
DERIVED_SCHEMA = 'vivace_planner_v5_1_1_memory_constants_v1'
_PROFILES = Path(__file__).resolve().parents[1] / "planner_fast" / "profiles"
DEFAULT_CONSTANTS = _PROFILES / "default" / "memory_constants.json"
DEFAULT_DERIVED_CONSTANTS = _PROFILES / "base-memory.json"
POLICY_SHA256 = sha256(json.dumps([
    [path.name, sha256(path.read_bytes()).hexdigest()] for path in (
        Path(__file__), Path(projected_state_schema.__code__.co_filename),
        Path(__file__).with_name('candidates.py'), Path(__file__).with_name('union_memory.py'))
], separators=(',', ':')).encode()).hexdigest()
GENERATOR_SHA256 = sha256(Path(__file__).with_name('candidates.py').read_bytes()).hexdigest()
CONSTANT_NAMES = ('process_high_water_floor_bytes', 'time_workspace_bytes_per_state_row',
                  'non_time_workspace_scale')
FIELDS = dict(read_decode='input_rows', merge='received_rows',
              timeline_cleanup='completion_timeline_rows', encode='sent_rows')


@lru_cache(maxsize=8)
def _constants(raw):
    doc = json.loads(raw)
    derived = doc.get('schema') == DERIVED_SCHEMA
    required = CONSTANT_NAMES[1:] if derived else CONSTANT_NAMES
    if doc.get('schema') not in (SCHEMA, DERIVED_SCHEMA) or set(doc.get('constants', {})) != set(required):
        raise ValueError('Versioned v5.1 or v5.1.1 memory constants are required')
    for name, value in doc['constants'].items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
            raise ValueError('A finite nonnegative memory constant is required: '+name)
    tiers = doc.get('workspace_fit_tiers_mb') if derived else doc.get('calibrated_high_water_tiers_mb')
    if (type(doc.get('active_runtime_floor_bytes')) is not int or doc['active_runtime_floor_bytes'] < 0
            or not isinstance(tiers, list) or not tiers
            or any(type(t) is not int or t <= 0 for t in tiers)
            or doc.get('held_out_rows_used') != 0):
        raise ValueError('Invalid calibration domain or held-out separation')
    if derived:
        _validate_derived_floor(doc)
    return doc, sha256(raw).hexdigest()


def _validate_derived_floor(doc):
    floors, proof = doc.get('derived_floor_bytes_by_tier'), doc.get('floor_derivation')
    if not isinstance(floors, dict) or not floors or not isinstance(proof, dict):
        raise ValueError('Derived floors require a fit catalog and tier evidence')
    if proof.get('method') != 'max_task_requirement_in_fully_admitted_fit_plans':
        raise ValueError('Unsupported derived floor method')
    fraction = _headroom_fraction(proof.get('tier_headroom_fraction', 0))
    if doc.get('tier_headroom_fraction', fraction) != fraction:
        raise ValueError('Derived floor headroom differs from its eligibility rule')
    if type(doc.get('held_out_rows_used')) is not int or doc['held_out_rows_used'] != 0:
        raise ValueError('Derived floors must exclude held-out measurements')
    for field in ('catalog_sha256', 'task_manifest_sha256', 'baseline_constants_sha256'):
        value = proof.get(field)
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Derived floor requires catalog SHA evidence: '+field)
    for field in ('catalog_plan_count', 'catalog_task_count'):
        if type(proof.get(field)) is not int or proof[field] < 1:
            raise ValueError('Derived floor requires a positive catalog count: '+field)
    evidence = proof.get('by_tier')
    if not isinstance(evidence, dict) or set(evidence) != set(floors):
        raise ValueError('Derived floor tier evidence differs from its floor map')
    count = 0
    for key, floor in floors.items():
        if not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key or int(key) <= 0:
            raise ValueError('Derived floor tiers must be canonical positive integers')
        if type(floor) is not int or not 0 < floor <= (1-fraction)*int(key)*MIB:
            raise ValueError('A derived floor must be positive and fit its tier headroom budget')
        record = evidence[key]
        if not isinstance(record, dict):
            raise ValueError('Missing derived floor tier record')
        total, admitted = record.get('catalog_task_count'), record.get('admitted_task_count')
        peak = record.get('maximum_task_requirement_bytes')
        if (type(total) is not int or type(admitted) is not int or not 0 < admitted <= total
                or isinstance(peak, bool) or not isinstance(peak, (float, int))
                or not isfinite(peak) or peak <= 0 or ceil(peak) != floor):
            raise ValueError('Derived floor does not match the admitted fit-task maximum')
        count += total
    if count != proof['catalog_task_count']:
        raise ValueError('Derived floor task counts differ from the catalog')
    if 'excluded_catalog_task_count' in proof and proof['excluded_catalog_task_count'] != sum(
            v['catalog_task_count']-v['admitted_task_count'] for v in evidence.values()):
        raise ValueError('Excluded catalog task count differs from the tier evidence')


def process_floor_bytes_by_tier(constants):
    """Return the selected floor map; never derive a floor from a live query.

    A tier without admitted fit-catalog tasks has no derived floor. Its tasks
    keep their own requirement, which includes active_runtime_floor_bytes.
    A separately selected round-two catalog supplies the 10,240 MB floor.
    """
    if constants.get('schema') == DERIVED_SCHEMA:
        return {int(t): value for t, value in constants['derived_floor_bytes_by_tier'].items()}
    return {t: constants['constants']['process_high_water_floor_bytes']
            for t in constants['calibrated_high_water_tiers_mb']}


def workspace_fit_tiers(constants):
    return constants['workspace_fit_tiers_mb'] if constants.get('schema') == DERIVED_SCHEMA else constants['calibrated_high_water_tiers_mb']


def memory_policy_name(constants):
    return 'v5_1_1' if constants.get('schema') == DERIVED_SCHEMA else 'v5_1'


def load_memory_constants(path=None, *, expected_sha256=None):
    path = Path(path or DEFAULT_CONSTANTS).resolve()
    doc, digest = _constants(path.read_bytes())
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('Memory constants SHA mismatch')
    provenance = dict(path=str(path), sha256=digest, policy_sha256=POLICY_SHA256,
                      generator_sha256=GENERATOR_SHA256, fit_manifest_sha256=doc['fit_manifest_sha256'])
    if doc['schema'] == DERIVED_SCHEMA:
        provenance.update(memory_policy='v5_1_1', floor_basis='admitted_fit_catalog_maximum',
                          catalog_sha256=doc['floor_derivation']['catalog_sha256'])
    return doc, provenance


def _name(node):
    return node.get('node_id', node.get('node'))


def _width(quantity, kernel):
    rows = quantity.get('internal_kernel_rows', {}).get(kernel, quantity[FIELDS[kernel]])
    amount = quantity.get('certified_kernel_payload_bytes', {}).get(kernel, 0)
    if rows is None or amount is None or not isfinite(rows) or not isfinite(amount) or rows < 0 or amount < 0:
        raise ValueError('A certified payload width is required')
    if not rows:
        if amount:
            raise ValueError('Nonzero payload without a row population')
        return None
    return amount/rows


def _declared_widths(quantities, roles):
    """Recover schema widths, cancelling the cached population in each ratio.

    All populated nodes of the same role and batch contract must agree. This
    also supplies a type width for an empty cached bucket. No cached row count
    is used as a v5.1 input cardinality.
    """
    widths = {}
    for name, quantity in quantities.items():
        if name not in roles:
            continue
        key = roles[name], bool(quantity.get('chunk_rows'))
        target = widths.setdefault(key, {})
        for kernel in FIELDS:
            width = _width(quantity, kernel)
            if width is None:
                continue
            if kernel in target and abs(target[kernel]-width) > 1e-7:
                raise ValueError('Inconsistent declared payload widths in one kernel role')
            target[kernel] = width
    return widths


def _quantity(template, counts, widths):
    result = deepcopy(template)
    result.pop('internal_kernel_rows', None)
    for kernel, count in counts.items():
        if type(count) is not int or count < 0:
            raise ValueError('Metadata row bounds must be nonnegative integers')
        if count and kernel not in widths:
            raise ValueError('Missing declared width for a newly populated kernel')
        result[FIELDS[kernel]] = count
    result['completion_input_rows'] = result['completion_timeline_rows']
    result['certified_kernel_payload_bytes'] = {
        k: result[FIELDS[k]]*widths.get(k, 0) for k in FIELDS}
    result.update(reasons=[], status='bounded', cardinality_basis='immutable_source_and_endpoint_upper')
    return result


@lru_cache(maxsize=32)
def _stats(directory, source_sha):
    return source_stats.load_source_stats(directory, source_sha)


def _range_shape(raw, directory):
    left, right = raw['left_manifest'], raw['right_manifest']
    stats = _stats(str(Path(directory).resolve()), raw['left_source']['sha256'])
    if stats['object']['rows'] != left['rows'] or stats['object']['bytes'] != raw['left_source']['bytes']:
        raise ValueError('Left source manifest and immutable metadata disagree')
    sketch = stats['join_key_sketches'][raw['affinity']['partition_field']]['all']
    if (sketch['right']['object_sha256'] != raw['right_source']['sha256']
            or sum(sketch['right']['right_rows']) != right['rows']):
        raise ValueError('Right source manifest and immutable join sketch disagree')
    shape = geometry.exact_shape(left, right, sketch)
    if shape['origin']['approximate']:
        # A cut through a bucket keeps the entire intersected bucket on both
        # sides. Assigning a whole bucket only by its low key is not an upper.
        buckets = sketch['buckets']
        if any(a['hi'] != b['lo'] for a, b in zip(buckets, buckets[1:])):
            raise ValueError('A contiguous half-open key-bucket grid is required')
        cuts = [v[0] for v in right['cuts']]
        bounds = [None, *cuts, None]
        received, joined = [], []
        for a, b in zip(bounds, bounds[1:]):
            indices = [i for i, bucket in enumerate(buckets)
                       if (b is None or bucket['lo'] is None or bucket['lo'] < b)
                       and (a is None or bucket['hi'] is None or bucket['hi'] > a)]
            received.append(sum(buckets[i]['rows'] for i in indices))
            joined.append(sum(sketch['right']['join_upper'][i] for i in indices))
        shape = {**shape, 'received_guard': received, 'joined_guard': joined}
    return shape


def _owned_rows(entry):
    """Admission uses a footer cardinality upper; legacy scan counts are exact."""
    value = entry.get('rows_upper', entry['rows'])
    if type(value) is not int or value < 0:
        raise ValueError('A nonnegative integer owned-row upper bound is required')
    return value


def key_exchange_features(candidate, *, stats_directory=None, endpoint_statistics=None):
    """Estimate the input and intermediate row counts for a temporal join."""
    execution, estimate = candidate.execution, candidate.estimate
    raw = execution.get('key_exchange') or execution.get('v5_metadata_raw')
    if raw is None:
        raise ValueError('A bound key-exchange source contract is required')
    schema = projected_state_schema(candidate)
    roles = execution['key_exchange_roles']
    groups = execution['key_exchange_groups']
    names = {role: [n for group in groups for n in group if roles[n] == role]
             for role in set(roles.values())}
    original = estimate['structural_quantities']['nodes']
    widths = _declared_widths(original, roles)
    quantities = deepcopy(original)
    left, right = raw['left_manifest'], raw['right_manifest']
    directory = Path(stats_directory or source_stats.DEFAULT_DIRECTORY)
    shape = _range_shape(raw, directory)
    broadcast = not bool(names.get('key'))
    contributors = len(names.get('key', [])) or len(names.get('producer', []))
    bounds = state_row_bounds(raw, contributors, broadcast=broadcast, stats_directory=directory,
                              endpoint_statistics=endpoint_statistics)
    payload = schema['payload_bytes_per_row']
    parts = raw['time_parts']
    if not broadcast:
        if len(names.get('producer', [])) != len(left['ranges']) or len(names['key']) != len(right['ranges']):
            raise ValueError('Source ranges and physical tasks disagree')
        for i, name in enumerate(names['producer']):
            entry = left['ranges'][i]
            quantities[name] = _quantity(original[name], dict(read_decode=entry['decoded_row_upper'],
                merge=0, timeline_cleanup=_owned_rows(entry), encode=2*_owned_rows(entry)),
                widths[('producer', bool(original[name].get('chunk_rows')))])
        for i, name in enumerate(names['key']):
            previous = original[name]
            joined = shape['joined_guard'][i]
            state = min(2*joined+2, 2*(shape['received_guard'][i]+_owned_rows(right['ranges'][i]))+2)
            sent = state+2*(parts-1)
            retained = 2*state+sent if parts > 1 else state
            w = {**widths[('key', bool(previous.get('chunk_rows')))], 'encode': payload}
            if previous.get('chunk_rows'):
                # These are compiled/enforced batch limits, not observed row
                # populations. Only the complete state needs a new bound.
                counts = dict(read_decode=previous['input_rows'], merge=previous['received_rows'],
                              timeline_cleanup=max(2*previous['chunk_rows'], state), encode=retained)
                w['timeline_cleanup'] = payload
            else:
                counts = dict(read_decode=right['ranges'][i]['decoded_row_upper'],
                              merge=shape['received_guard'][i],
                              timeline_cleanup=max(joined, state), encode=retained)
            quantities[name] = _quantity(previous, counts, w)
    else:
        raise ValueError('Broadcast requires a separately certified compact-index memory envelope')
    time_names = names.get('time', [])
    if not time_names and parts == 1:
        time_names = names.get('root', [])
    if len(time_names) != parts:
        raise ValueError('Time tasks and the source time grid disagree')
    for i, name in enumerate(time_names):
        count = bounds['state_row_upper'][i]
        quantities[name] = _quantity(original[name], dict(read_decode=0, merge=count,
            timeline_cleanup=count, encode=1), dict(read_decode=0, merge=payload,
            timeline_cleanup=payload, encode=16.125))
    for name in names.get('root', []):
        if name not in time_names:
            quantities[name] = _quantity(original[name], dict(read_decode=0,
                merge=len(time_names), timeline_cleanup=1, encode=1),
                dict(read_decode=0, merge=16.125, timeline_cleanup=16.125, encode=16.125))
    features = {}
    for node in estimate['invocations']:
        name = _name(node)
        q = quantities[name]
        features[name] = dict(kind='time' if name in time_names else 'other',
            rows=q['received_rows'] if name in time_names else 0,
            payload_bytes=sum(q['certified_kernel_payload_bytes'].values()),
            workspace_bytes=sum(q[FIELDS[k]]*KERNEL_BYTES[k] for k in FIELDS),
            logical_tier_mb=node['memory_mb'], structural=True)
    return features, quantities, dict(bounds=bounds, schema=schema, time_nodes=time_names,
        broadcast=broadcast, off_bucket_upper=shape['origin']['approximate'],
        source_sha256={side: raw[side+'_source']['sha256'] for side in ('left', 'right')},
        population_basis='source manifests, whole intersected key buckets, join upper and source endpoint histograms',
        empirical_populations_used=False, prices_and_tiers_preserved=True)


def evaluate_process_envelope(features, groups, options, constants):
    values = constants['constants']
    base = constants['active_runtime_floor_bytes']
    own = {n: base+f['payload_bytes']+(values['time_workspace_bytes_per_state_row']*f['rows']
           if f['kind'] == 'time' else values['non_time_workspace_scale']*f['workspace_bytes'])
           for n, f in features.items()}
    physical = {n: {f['logical_tier_mb']} for n, f in features.items()}
    root = groups[-1][0] if len(groups[-1]) == 1 else None
    if root and options.get('root_continuation'):
        eligible = {features[n]['logical_tier_mb'] for n in groups[-2]
                    if features[n]['logical_tier_mb'] >= features[root]['logical_tier_mb']}
        if eligible:
            physical[root] = eligible
    tiers = {tier for choices in physical.values() for tier in choices}
    peaks = {tier: max(v for n, v in own.items() if tier in physical[n]) for tier in tiers}
    if root and options.get('root_continuation'):
        for name in groups[-2]:
            tier = features[name]['logical_tier_mb']
            if tier in physical[root]:
                peaks[tier] = max(peaks[tier], own[name]+own[root]-base)
    for tier, floor in process_floor_bytes_by_tier(constants).items():
        if tier in peaks:
            peaks[tier] = max(peaks[tier], floor)
    nodes = {name: dict(own_bytes=own[name], required_bytes=max(peaks[t] for t in physical[name]),
             effective_tiers_mb=sorted(physical[name]), logical_tier_mb=f['logical_tier_mb'],
             fits=all(peaks[t] <= t*MIB for t in physical[name]),
             cross_tier_extrapolation=any(t not in workspace_fit_tiers(constants) for t in physical[name]))
             for name, f in features.items()}
    return dict(nodes=nodes, admitted=all(n['fits'] for n in nodes.values()),
                peak_required_bytes=max(n['required_bytes'] for n in nodes.values()), tier_peak_bytes=peaks)


def _legacy_floor(candidate, constants, provenance):
    """Preserve other lowering families' admission; max-combine the selected floor.

    The learned floor is below its calibration tier, so this operation cannot
    admit a previously rejected plan or reject a previously admitted one.
    """
    # Reapplying an explicitly selected version must use the original native
    # requirement, including when switching from v5.1.1 back to v5.1.
    candidate = _before_report_floor(candidate)
    original = candidate.estimate or {}
    if not original.get('invocations'):
        return candidate
    previous = original.get('v5_1_memory_admission') or {}
    baseline = previous.get('pre_report_floor_memory') or dict(
        nodes={_name(n): {k: n[k] for k in ('predicted_memory_bytes', 'required_memory_bytes') if k in n}
               for n in original['invocations']},
        summary={k: original[k] for k in ('peak_node', 'peak_node_memory_bytes') if k in original})
    nodes = []
    floors = process_floor_bytes_by_tier(constants)
    for old in original['invocations']:
        floor = floors.get(old['memory_mb'], 0)
        predicted = old.get('predicted_memory_bytes')
        if predicted is None:
            nodes.append(old)
            continue
        required = old.get('required_memory_bytes', predicted)
        nodes.append({**old, 'predicted_memory_bytes': max(predicted, floor),
                      'required_memory_bytes': max(required, floor)})
    peak = max(nodes, key=lambda n: n.get('predicted_memory_bytes') or 0)
    estimate = {**original, 'invocations': nodes, 'peak_node': _name(peak),
                'peak_node_memory_bytes': peak.get('predicted_memory_bytes'),
                'v5_1_memory_admission': dict(constants=provenance, scope='legacy_lowering_with_report_floor',
                    legacy_admission_preserved=True, empirical_populations_replaced=False,
                    pre_report_floor_memory=baseline,
                    allocator_rss_bound_certified=False)}
    return replace(candidate, estimate=estimate)


def _broadcast_time_bound(candidate, constants, provenance, directory, endpoint_statistics=None):
    """Keep the broadcast state bound, and reject its unmodeled index envelope.

    The cached compact-index payload includes a measured encoded object size;
    dividing it by rows would silently reintroduce empirical populations.
    This branch prices nothing and excludes the unsupported memory contract.
    """
    execution = candidate.execution
    raw = execution.get('key_exchange') or execution['v5_metadata_raw']
    roles, groups = execution['key_exchange_roles'], execution['key_exchange_groups']
    schema = projected_state_schema(candidate)
    contributors = sum(role == 'producer' for role in roles.values())
    bounds = state_row_bounds(raw, contributors, broadcast=True, stats_directory=directory,
                              endpoint_statistics=endpoint_statistics)
    time_names = [n for group in groups for n in group if roles[n] == 'time']
    if not time_names and raw['time_parts'] == 1:
        time_names = [n for group in groups for n in group if roles[n] == 'root']
    if len(time_names) != raw['time_parts']:
        raise ValueError('Broadcast time tasks and source grid disagree')
    time_rows = dict(zip(time_names, bounds['state_row_upper']))
    nodes = []
    for old in candidate.estimate['invocations']:
        node = dict(old)
        name = _name(node)
        if name in time_rows:
            own = (constants['active_runtime_floor_bytes'] + 16.125
                   + (2*schema['payload_bytes_per_row']
                      + constants['constants']['time_workspace_bytes_per_state_row'])*time_rows[name])
            required = max(own, process_floor_bytes_by_tier(constants).get(old['memory_mb'], 0))
            node.update(predicted_memory_bytes=required, required_memory_bytes=required,
                        fits_tier=required <= old['memory_mb']*MIB)
        nodes.append(node)
    peak = max(nodes, key=lambda n: n.get('predicted_memory_bytes') or 0)
    estimate = {**candidate.estimate, 'invocations': nodes, 'fits_memory': False,
                'peak_node': _name(peak), 'peak_node_memory_bytes': peak['predicted_memory_bytes'],
                'v5_1_memory_admission': dict(constants=provenance, scope='broadcast_time_only_full_memory_rejected',
                    proof=dict(bounds=bounds, schema=schema, time_nodes=time_names),
                    rejection='compact_index_memory_contract_not_certified_from_source_metadata',
                    empirical_populations_replaced=False, allocator_rss_bound_certified=False)}
    return replace(candidate, estimate=estimate)


def _apply_memory_admission(candidate, *, stats_directory=None, constants_path=None, endpoint_statistics=None):
    constants, provenance = load_memory_constants(constants_path)
    execution = candidate.execution or {}
    raw = execution.get('key_exchange') or execution.get('v5_metadata_raw')
    if raw is None or not any(op.kind == 'at' for op in decode(raw['query']).ops):
        from .union_memory import apply as union_memory_floor
        return _legacy_floor(union_memory_floor(_before_report_floor(candidate)), constants, provenance)
    if 'prepare' in execution.get('key_exchange_roles', {}).values():
        return _broadcast_time_bound(candidate, constants, provenance,
                                     Path(stats_directory or source_stats.DEFAULT_DIRECTORY),
                                     endpoint_statistics=endpoint_statistics)
    features, quantities, proof = key_exchange_features(candidate, stats_directory=stats_directory,
                                                        endpoint_statistics=endpoint_statistics)
    options = {**(candidate.estimate.get('runtime_options') or {}), **(execution.get('runtime_options') or {})}
    result = evaluate_process_envelope(features, execution['key_exchange_groups'], options, constants)
    original = candidate.estimate
    nodes = []
    for old in original['invocations']:
        name = _name(old)
        bound = result['nodes'][name]
        nodes.append({**old, 'predicted_memory_bytes': bound['required_bytes'],
                      'required_memory_bytes': bound['required_bytes'],
                      'fits_tier': bound['fits'] and not bool(old.get('physical_rejection')),
                      'v5_1_own_working_bytes': bound['own_bytes'],
                      'v5_1_effective_tiers_mb': bound['effective_tiers_mb'],
                      'admission_basis': 'v5_1_metadata_state_and_process_envelope'})
    peak = max(nodes, key=lambda n: n['required_memory_bytes'])
    fits = (result['admitted'] and all(n['fits_tier'] for n in nodes)
            and peak['required_memory_bytes'] <= candidate.model.memory_limit_bytes)
    estimate = {**original, 'invocations': nodes, 'peak_node': _name(peak),
                'peak_node_memory_bytes': peak['required_memory_bytes'], 'fits_memory': fits,
                'structural_quantities': {**original['structural_quantities'], 'nodes': quantities},
                'v5_1_memory_admission': dict(constants=provenance, scope='metadata_temporal_key_exchange',
                    proof=proof, features=features, tier_peak_bytes=result['tier_peak_bytes'],
                    effective_tiers={n: v['effective_tiers_mb'] for n, v in result['nodes'].items()},
                    empirical_populations_replaced=True, allocator_rss_bound_certified=False,
                    cross_tier_extrapolation=any(v['cross_tier_extrapolation'] for v in result['nodes'].values()),
                    process_rule=('max same-tier task footprint, possible retained root suffix, and fit-catalog floor'
                                  if constants['schema'] == DERIVED_SCHEMA else
                                  "maximum working memory, retained root buffers and the worker's base memory footprint"))}
    return replace(candidate, estimate=estimate)


def _headroom_fraction(value):
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not 0 <= value < 1:
        raise ValueError('Tier headroom fraction must be finite and in [0, 1)')
    return float(value)


def _before_tier_headroom(candidate):
    estimate = candidate.estimate or {}
    evidence = estimate.get('tier_headroom_admission')
    if not evidence:
        return candidate
    nodes = []
    for node in estimate['invocations']:
        changed = {k: v for k, v in node.items() if k != 'fits_tier'}
        changed.update(evidence['baseline']['nodes'][_name(node)])
        nodes.append(changed)
    restored = {k: v for k, v in estimate.items()
                if k not in ('fits_memory', 'structural_fits_memory', 'tier_headroom_admission')}
    restored.update(evidence['baseline']['summary'], invocations=nodes)
    return replace(candidate, estimate=restored)


def apply_tier_headroom(candidate, *, tier_headroom_fraction=DEFAULT_TIER_HEADROOM_FRACTION):
    """Opt-in global margin on the existing required bytes, including floors.

    Every possible physical invocation tier must satisfy required <= (1-h)*tier.
    This intersects the existing admission and retains all physical rejections.
    Zero disables the additional rule and restores the prior admission flags.
    """
    fraction = _headroom_fraction(tier_headroom_fraction)
    candidate = _before_tier_headroom(candidate)
    original = candidate.estimate or {}
    if not fraction or not original.get('invocations'):
        return candidate
    baseline = dict(nodes={_name(n): {k: n[k] for k in ('fits_tier',) if k in n}
                           for n in original['invocations']},
                    summary={k: original[k] for k in ('fits_memory', 'structural_fits_memory') if k in original})
    nodes, rejections = [], []
    for node in original['invocations']:
        required = node.get('required_memory_bytes', node.get('predicted_memory_bytes'))
        tiers = node.get('v5_1_effective_tiers_mb') or [node['memory_mb']]
        finite = isinstance(required, (float, int)) and not isinstance(required, bool) and isfinite(required) and required >= 0
        failed = [tier for tier in tiers if not finite or required > (1-fraction)*tier*MIB]
        if failed:
            rejections.append(dict(node=_name(node), required_memory_bytes=required,
                effective_tiers_mb=list(tiers), rejected_tiers_mb=failed,
                capacity_bytes_by_tier={str(t): (1-fraction)*t*MIB for t in tiers},
                reason='tier_headroom' if finite else 'memory_requirement_unavailable'))
        nodes.append({**node, 'fits_tier': node.get('fits_tier') is not False
                      and not node.get('physical_rejection') and not failed})
    fits = original.get('fits_memory') is not False and all(n['fits_tier'] for n in nodes)
    return replace(candidate, estimate={**original, 'invocations': nodes, 'fits_memory': fits,
        'tier_headroom_admission': dict(fraction=fraction,
            rule='required_memory_bytes <= (1 - tier_headroom_fraction) * physical_tier_bytes',
            rejections=rejections, baseline=baseline)})


def apply_memory_admission(candidate, *, stats_directory=None, constants_path=None,
                           endpoint_statistics=None, tier_headroom_fraction=None):
    """Apply versioned memory policy and an explicitly requested tier margin.

    None/zero preserves the historical admission. Pass
    DEFAULT_TIER_HEADROOM_FRACTION to enable the round-two policy.
    """
    fraction = _headroom_fraction(tier_headroom_fraction)
    result = _apply_memory_admission(_before_tier_headroom(candidate),
        stats_directory=stats_directory, constants_path=constants_path,
        endpoint_statistics=endpoint_statistics)
    return apply_tier_headroom(result, tier_headroom_fraction=fraction)


def _before_report_floor(candidate):
    candidate = _before_tier_headroom(candidate)
    baseline = ((candidate.estimate or {}).get('v5_1_memory_admission') or {}).get('pre_report_floor_memory')
    if not baseline:
        return candidate
    nodes = []
    for node in candidate.estimate['invocations']:
        changed = {k: v for k, v in node.items() if k not in ('predicted_memory_bytes', 'required_memory_bytes')}
        changed.update(baseline['nodes'][_name(node)])
        nodes.append(changed)
    estimate = {**candidate.estimate, **baseline['summary'], 'invocations': nodes}
    estimate.pop('v5_1_memory_admission', None)
    return replace(candidate, estimate=estimate)


def _uses_temporal_join_memory(candidate):
    execution = candidate.execution or {}
    raw = execution.get('key_exchange') or execution.get('v5_metadata_raw')
    return raw is not None and any(op.kind == 'at' for op in decode(raw['query']).ops)


def root_continuation_memory_variant(candidate, *, stats_directory=None, constants_path=None,
                                     endpoint_statistics=None, tier_headroom_fraction=None):
    """The existing runtime option with v5.1 memory, without a submission graph."""
    from .model import root_continuation_eligible
    ok, reason = root_continuation_eligible(candidate)
    if not ok:
        return None, reason
    raw = candidate.execution.get('key_exchange') or candidate.execution.get('v5_metadata_raw')
    if raw is None or not any(op.kind == 'at' for op in decode(raw['query']).ops):
        # Preserve the existing physical continuation check for other families.
        # Undo the diagnostic REPORT floor before the native memory projection.
        from .model import root_continuation_variant
        original = _before_report_floor(candidate)
        built, reason = root_continuation_variant(original)
        return (None, reason) if built is None else (apply_memory_admission(
            built, stats_directory=stats_directory, constants_path=constants_path,
            endpoint_statistics=endpoint_statistics, tier_headroom_fraction=tier_headroom_fraction), reason)
    previous = (candidate.execution or {}).get('runtime_options') or {}
    options = {**previous, 'time_exchange_objects': previous.get('time_exchange_objects', 'partition_objects'),
               'producer_sort': bool(previous.get('producer_sort', False)), 'root_continuation': True}
    changed = replace(candidate, execution={**candidate.execution, 'runtime_options': options},
                      estimate={**candidate.estimate, 'runtime_options': options})
    return apply_memory_admission(changed, stats_directory=stats_directory, constants_path=constants_path,
                                  endpoint_statistics=endpoint_statistics,
                                  tier_headroom_fraction=tier_headroom_fraction), None


def select_v5_1(candidates, constants, *, stats_directory=None, memory_constants_path=None,
                root_continuation=False, endpoint_statistics=None, tier_headroom_fraction=None,
                **selection_options):
    """Prepare memory-admitted variants, then use the unchanged v5 selector."""
    from . import model
    fraction = _headroom_fraction(tier_headroom_fraction)
    rejections = {}
    def transform(candidate):
        result = apply_memory_admission(candidate, stats_directory=stats_directory,
            constants_path=memory_constants_path, endpoint_statistics=endpoint_statistics,
            tier_headroom_fraction=fraction)
        failures = (result.estimate or {}).get('tier_headroom_admission', {}).get('rejections', [])
        if failures:
            record = dict(plan_id=result.plan.fingerprint, tiers=model.tier_counts(result),
                runtime_options=(result.execution or {}).get('runtime_options', {}),
                terminal_delivery=(result.execution or {}).get('terminal_delivery', 'materialized'),
                nodes=failures)
            rejections[json.dumps(record, sort_keys=True)] = record
        return result
    if fraction:
        selection_options = {**selection_options, 'admission_transform': transform,
            'continuation_builder': lambda c: root_continuation_memory_variant(c,
                stats_directory=stats_directory, constants_path=memory_constants_path,
                endpoint_statistics=endpoint_statistics, tier_headroom_fraction=fraction)}
    policy = memory_policy_name(load_memory_constants(memory_constants_path)[0])
    # Other lowering families retain the complete original selection path,
    # including lazy native continuation checks and all tie-breaking rules.
    if all(not _uses_temporal_join_memory(c) for c in candidates):
        original = [_before_report_floor(c) for c in candidates]
        chosen, report, rows = model.select_v5(original, constants,
            root_continuation=root_continuation, **selection_options)
        if chosen is not None:
            chosen = apply_memory_admission(chosen, stats_directory=stats_directory,
                                            constants_path=memory_constants_path,
                                            endpoint_statistics=endpoint_statistics,
                                            tier_headroom_fraction=fraction)
        return chosen, {**report, 'memory_policy': policy,
                        'legacy_selection_delegated_unchanged': not bool(fraction), 'ready_union_width_floor': True,
                        'tier_headroom_fraction': fraction, 'headroom_rejections': list(rejections.values())}, rows
    prepared, origins = [], []
    for index, candidate in enumerate(candidates):
        base = apply_memory_admission(candidate, stats_directory=stats_directory, constants_path=memory_constants_path,
                                      endpoint_statistics=endpoint_statistics)
        prepared.append(base)
        origins.append((index, None))
        if root_continuation and model.admitted(base, memory_limit_bytes=selection_options.get('memory_limit_bytes')):
            variant, _ = root_continuation_memory_variant(base, stats_directory=stats_directory,
                                                        constants_path=memory_constants_path,
                                                        endpoint_statistics=endpoint_statistics)
            if variant is not None:
                prepared.append(variant)
                origins.append((index, 'root_continuation'))
    chosen, report, rows = model.select_v5(prepared, constants, root_continuation=False, **selection_options)
    for row in rows:
        row['prepared_index'] = row['index']
        row['index'], row['variant'] = origins[row['index']]
    if chosen is not None:
        selected = dict(report['selected'])
        selected['prepared_index'] = selected['index']
        selected['index'], selected['variant'] = origins[selected['index']]
        report = {**report, 'selected': selected}
    report = {**report, 'memory_policy': policy, 'source_candidates': len(candidates),
              'prepared_variants': len(prepared), 'price_and_selection_functions_unchanged': True,
              'tier_headroom_fraction': fraction, 'headroom_rejections': list(rejections.values())}
    return chosen, report, rows


def select_v5_1_1(candidates, constants, *, memory_constants_path=None, **options):
    """Select a plan with memory admission based on the supplied metadata."""
    path = memory_constants_path or DEFAULT_DERIVED_CONSTANTS
    if load_memory_constants(path)[0]['schema'] != DERIVED_SCHEMA:
        raise ValueError('v5.1.1 selection requires derived-floor constants')
    return select_v5_1(candidates, constants, memory_constants_path=path, **options)
