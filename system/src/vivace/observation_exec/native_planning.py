"""Derive native reader alternatives, then price their admitted information states."""

from dataclasses import dataclass, replace
from math import isfinite
from .algebra import NotAdmitted
from .native_objects import monthly_manifest, origin_manifest, validate_sources
from .planner import compile_query, refine_source_bundle, recompile_layout
from .runtime_common import leaf_nodes
from .cost import estimate, CostModel, join_input_rows, price_tier, add_control_cost
from .selection import Candidate, select_candidates, DEFAULT_MEMORY_BYTES
from .input_form_planning import has_form_metadata, physical_source_key


def observation_source_key(source):
    from hashlib import sha256
    from .runtime_common import json_bytes
    identity = {k: source.get(k) for k in
        ('sha256', 'start', 'end', 'storage_manifest_sha256', 'carry_sources', 'join_inputs')}
    identity.update({k: source[k] for k in ('prepared_events', 'sorted_by', 'identity_sort',
                                         'forms', 'form_equivalence', 'key_range',
                                         'key_range_manifest','storage_descriptor','range_statistics') if k in source})
    return sha256(json_bytes(identity)).hexdigest()


def metadata_source_key(source):
    """Physical cardinality identity includes key buckets and row-group pieces."""
    from hashlib import sha256
    from .runtime_common import json_bytes
    return sha256(json_bytes(source)).hexdigest()


@dataclass
class NativeCandidate(Candidate):
    pass


# Include the single-task plan only when its resource requirements can be met.
SINGLE_TASK_NODE = 'read_all'
SINGLE_TASK_RULE = 'read_all: one leaf reads every source tile of the layout; no exchange'


def with_memory_tiers(model, tiers, *, planned_reservation=None):
    """The cost model with a tier list; its memory limit is the largest tier (e.g. 10,240 MB).

    A model priced against a runtime pin (`dispatch_reserved`, and
    `dispatch_pacing_capacity` when recorded) gets a planned reservation for
    every tier the pin does not record, so a tier can be planned before it is
    deployed. The default is the runtime's per-tier reservation
    (dispatch_pacing.RESERVED_PER_TIER, planner_v5 DEFAULT_TIER_SLOTS).
    """
    tiers = tuple(sorted({int(t) for t in tiers}))
    if not tiers or any(t <= 0 for t in tiers):
        raise ValueError('Positive memory tiers required')
    changes = dict(memory_tiers_mb=tiers, memory_limit_bytes=max(tiers) * 1024**2)
    if model.dispatch_reserved is not None:
        from .dispatch_pacing import RESERVED_PER_TIER
        value = RESERVED_PER_TIER if planned_reservation is None else planned_reservation
        if type(value) is not int or value < 1:
            raise ValueError('A planned tier reservation is a positive integer')
        reserved = dict(model.dispatch_reserved)
        missing = [t for t in tiers if t not in reserved]
        reserved.update({t: value for t in missing})
        changes['dispatch_reserved'] = tuple(sorted(reserved.items()))
        if model.dispatch_pacing_capacity is not None:
            capacity = dict(model.dispatch_pacing_capacity)
            capacity.update({t: value for t in missing})
            changes['dispatch_pacing_capacity'] = tuple(sorted(capacity.items()))
    return replace(model, **changes)


def single_task(candidate):
    """Whether a candidate runs as one physical task: no exchange, one leaf and at most a fused root.

    An ordinary graph runs a single-task last stage inside the invocation that
    closes the previous stage (fused root), so a leaf under one root is one
    invocation. Witness rounds add a separate plan and are excluded.
    """
    execution = getattr(candidate, 'execution', None) or {}
    if any(execution.get(k) for k in ('key_exchange', 'exchange_time', 'exchange_key', 'broadcast_exchange')):
        return False
    if (candidate.estimate or {}).get('witness_rounds'):
        return False
    plan = candidate.plan
    if not plan.children:
        return True
    return len(plan.children) == 1 and not plan.children[0].children and not plan.sources


# query_candidates' `single_task` flag shadows the predicate inside it.
is_single_task = single_task


def single_task_compilation(query, spec, *, compilation=None, observer_mode='finite', read_bundle_sizes=(),
                            ignore_completion=False):
    """Compile only the `read_all` tree of a layout (the plan fingerprints equal compile_query's)."""
    from .analysis import analyze
    from .planner import Interface, Tree, _compile_trees
    if compilation is not None:
        if compilation.query != query:
            raise ValueError('Native selection template has a different query')
        analysis, witness, sizes = compilation.analysis, compilation.witness_rounds, compilation.read_bundle_sizes
    else:
        analysis = analyze(query, enabled=True, observer_mode=observer_mode, ignore_completion=ignore_completion)
        witness, sizes = True, tuple(sorted(set(read_bundle_sizes)))
    tree = Tree(SINGLE_TASK_NODE, spec.universe, sources=tuple(t.name for t in spec.tiles))
    result = _compile_trees(query, spec, analysis, (tree,), Interface(len(query.ops)), witness_rounds=witness)
    result.read_bundle_sizes = sizes
    return result


def single_task_candidates(query, layouts, profile, *, model=CostModel(), profiles=None, observer_mode='finite',
                           compilation=None, read_bundle_sizes=(), ignore_completion=False, time_parts_mode='atom'):
    """The L=1 candidates of each layout (read_all), priced at their minimum-fit tier.

    Expand them with tier_variants to price every tier of the model, including
    a 10,240 MB tier when the model carries it (with_memory_tiers).
    """
    result = []
    for name, spec, sources in layouts:
        supplied = profiles[name] if profiles is not None else profile
        template = single_task_compilation(query, spec, compilation=compilation, observer_mode=observer_mode,
                                           read_bundle_sizes=read_bundle_sizes, ignore_completion=ignore_completion)
        found = admitted_layout_candidates(query, [(name, spec, sources)], supplied, model=model,
            observer_mode=observer_mode, time_parts=(1,), compilation=template, fallback_time_parts=(),
            read_bundle_sizes=template.read_bundle_sizes, time_parts_mode=time_parts_mode,
            ignore_completion=ignore_completion)
        for candidate in found:
            candidate.estimate['single_task'] = dict(rule=SINGLE_TASK_RULE, generated=True)
        result.extend(found)
    return result


def co_located_join_layout(query, contract):
    """(name, layout, sources, profile) of a range-exchange contract run as one co-located task.

    One tile owns every key of the contract window (a universal key unit) and
    reads the left relation with the right relation as its declared join
    input, the ordinary co-located join layout (tpcbih_join.bind builds the
    same shape per time tile). Row counts come from the source or the
    contract's footer manifests; the profile bounds keys by rows and counts one
    group for a literal or adapted group column, else one group per row.
    """
    from copy import deepcopy
    from datetime import datetime
    from hashlib import sha256
    from fractions import Fraction
    from .algebra import raw_inputs_of
    from .planner import layout
    from .runtime_common import json_bytes
    from .serde import encode
    sides = {}
    for side in ('left', 'right'):
        source = deepcopy(contract[side + '_source'])
        manifest = contract.get(side + '_manifest') or next(iter(contract.get(side + '_manifests') or ()), None)
        rows = source.get('rows_before_admission', (manifest or {}).get('rows'))
        if type(rows) is not int or rows < 0:
            raise NotAdmitted('SINGLE_TASK', 'A co-located join needs the row count of both relations')
        source['rows_before_admission'] = rows
        sides[side] = source
    left, right = sides['left'], sides['right']
    names = set()
    for op in query.ops:
        if op.kind == 'aligned_join':
            names |= set(raw_inputs_of(query, op.columns[0]))
    if len(names) != 1:
        raise NotAdmitted('SINGLE_TASK', 'A co-located join needs exactly one stored join input')
    if left.get('time_unit') not in (None, 'seconds'):
        raise NotAdmitted('SINGLE_TASK', 'The co-located join layout cuts time in seconds')
    name = next(iter(names))
    left['join_inputs'] = {name: right}

    def seconds(text):
        delta = (datetime.fromisoformat(text.replace('Z', '+00:00'))
                 - datetime.fromisoformat(left['epoch'].replace('Z', '+00:00')))
        return Fraction(delta.days * 86400 + delta.seconds) + Fraction(delta.microseconds, 10**6)
    spec = replace(layout(('all',), (seconds(left['start']), seconds(left['end'])), 'T'),
                   universal_key_unit='all', inputs=(name,))
    sources = {spec.tiles[0].name: left}
    spec = replace(spec, snapshot=sha256(json_bytes(dict(sources=sources, layout=encode(
        replace(spec, snapshot='reference-v1'))))).hexdigest())
    validate_sources(spec, sources)
    rows = left['rows_before_admission']
    literal = left.get('schema_adapter') is not None or 'group_literal_value' in left
    profile = dict(records=rows, keys=rows, groups=1 if literal else max(1, rows), endpoints=2 * rows + 2,
                   object_rows={s['sha256']: s['rows_before_admission'] for s in (left, right) if s.get('sha256')},
                   profile_origin='co-located join: manifest rows, keys <= rows')
    return f"{contract.get('label', 'raw')}/co_located_join", spec, sources, profile


def co_located_join_candidates(query, contracts, *, model=CostModel(), observer_mode='finite'):
    """The L=1 candidates of range-exchange contracts: one co-located task per distinct input pair and window."""
    found, seen = [], set()
    for contract in contracts:
        if 'range' not in contract.get('exchange_kinds', ('range',)):
            continue
        identity = tuple((contract[s + '_source'].get('sha256') or contract[s + '_source'].get('local_path'),
                          contract[s + '_source'].get('start'), contract[s + '_source'].get('end'))
                         for s in ('left', 'right'))
        if identity in seen:
            continue
        seen.add(identity)
        name, spec, sources, profile = co_located_join_layout(query, contract)
        found.extend(single_task_candidates(query, [(name, spec, sources)], profile, model=model,
                                            observer_mode=observer_mode))
    return found


def _ensure_single_task(query, layouts, profile, all_candidates, *, model, profiles, observer_mode, compilation,
                        read_bundle_sizes, ignore_completion, time_parts_mode):
    """Add the read_all candidate of every supplied layout that the enumeration did not price.

    The outcome is recorded in `single_task_audit` of the layout's candidates,
    including its time-refined ones (ownership '<layout>/time/<parts>').
    """
    added = []
    for name, spec, sources in layouts:
        own = [c for c in all_candidates if c.estimate is not None
               and (c.ownership == name or str(c.ownership).startswith(name + '/time/'))]
        if any(c.ownership == name and c.plan.node == SINGLE_TASK_NODE for c in own):
            continue
        try:
            found = single_task_candidates(query, [(name, spec, sources)], profile, model=model, profiles=profiles,
                observer_mode=observer_mode, compilation=compilation, read_bundle_sizes=read_bundle_sizes,
                ignore_completion=ignore_completion, time_parts_mode=time_parts_mode)
            audit = dict(rule=SINGLE_TASK_RULE, status='ADDED', candidates=len(found))
        except NotAdmitted as error:
            found, audit = [], dict(rule=SINGLE_TASK_RULE, status='NOT_ADMITTED', code=error.code, reason=str(error))
        for candidate in [*own, *found]:
            candidate.estimate.setdefault('single_task_audit', audit)
        added.extend(found)
    return added


def _tier_assignment(candidate, assignment, *, model=None):
    """Reprice an unchanged work ledger; no inference or bundle compilation.

    Cardinalities and resource vectors remain fixed. Recompute each round's
    critical path and the descriptor-enabled exchange's fused M2 envelope
    after changing tiers.
    """
    if candidate.execution.get('key_exchange'):
        from .key_exchange_planning import reprice
        return reprice(candidate,assignment,model=model)
    from .side_witness import side_plans
    model = model or candidate.model
    if set(assignment) != set(candidate.estimate['node_memory_mb']):
        raise ValueError('Tier assignment must cover every physical task')
    if any(t not in model.memory_tiers_mb for t in assignment.values()):
        raise ValueError('Tier assignment uses an unavailable tier')
    def reprice(node, tier=None):
        tier = assignment[node['node_id']] if tier is None else tier
        cpu, io = node['reference_cpu_seconds'], node['predicted_io_seconds']
        result = price_tier({**node,'predicted_seconds':cpu+io,'predicted_cpu_seconds':cpu},
                            replace(model,memory_tiers_mb=(tier,)))
        result['node_id'] = node['node_id']
        if node.get('internal_invocations'):
            result['internal_invocations'] = [reprice(n,tier) for n in node['internal_invocations']]
        return result
    nodes = [reprice(n) for n in candidate.estimate['invocations']]
    durations = {n['node_id']:n['predicted_seconds'] for n in nodes}
    def scheduled(comp, root, scope=''):
        visited = set()
        def visit(node):
            name = scope+node.node
            routed=candidate.execution.get('exchange_routes',{}).get(name)
            if routed:
                visited.add(routed)
                return durations[routed]
            critical = max((visit(c) for c in node.children),default=0)
            visited.add(name)
            return critical + durations[name]
        critical = visit(root)
        earlier = sum(scheduled(side,plan,scope+f'witness{at}/')
                      for at,(side,plan) in side_plans(comp,root).items())
        return max(critical,sum(durations[n] for n in visited)/model.concurrency) + earlier
    seconds = scheduled(candidate.compilation,candidate.plan)
    compute = sum(n['predicted_seconds']*n['memory_mb']/1024 for n in nodes)
    cost = {**candidate.estimate,'invocations':nodes,'predicted_seconds':seconds,
            'predicted_compute_gb_seconds':compute,
            'predicted_total_usd':compute*model.compute_gb_second_usd+len(nodes)*model.invocation_usd,
            'node_memory_mb':dict(assignment),'memory_tiers_mb':list(model.memory_tiers_mb),
            'fits_memory':all(n['fits_tier'] and n['predicted_memory_bytes']<=model.memory_limit_bytes for n in nodes)}
    # Keep pre-boundary bundle estimates in the cache. estimate() attaches
    # each bundle's remote output and witness reads at its actual placement.
    overrides = ({name:reprice(node,assignment[name]) for name,node in candidate.leaf_overrides.items()}
                 if candidate.leaf_overrides is not None else None)
    from .latency import add_latency_cost
    cost=add_latency_cost(cost,candidate.compilation,candidate.plan,model,
                          routes=candidate.execution.get('exchange_routes'))
    cost=add_control_cost(cost,model)
    if candidate.estimate.get('axis_fixed_cost'):
        from .axis_cost import add_fixed_cost
        cost=add_fixed_cost(cost,candidate.compilation,candidate.plan,model,
                            routes=candidate.execution.get('exchange_routes'),reset=True)
    changed=replace(candidate,estimate=cost,model=model,
                    leaf_overrides=overrides,time_fallbacks=None)
    if candidate.estimate.get('axis_adaptive') and candidate.execution.get('exchange_time'):
        from .axis_memory import admit_exchange
        changed=admit_exchange(changed,memory_limit_bytes=model.memory_limit_bytes,
            _quantities=candidate.estimate.get('structural_quantities'))
    return changed


def _uniform_tier(candidate, tier):
    return _tier_assignment(candidate,
        {name:tier for name in candidate.estimate['node_memory_mb']},
        model=replace(candidate.model,memory_tiers_mb=(tier,)))


def tier_variants(candidates, *, streaming=None):
    """Minimum fit, uniform tiers, and one-step leaf/reducer promotions.

    Reuse admitted plans and metadata; changing resources cannot change their
    semantic fingerprints. This bounded pool does not enumerate every mixed
    assignment. Two group promotions retain useful mixed maps when a new
    memory fit moves all nodes down to the same tier. They add at most two
    candidates per plan, independent of task count.
    """
    candidates = list(candidates) if streaming is not None else candidates
    result = []
    for candidate in candidates:
        result.append(candidate)
        tiers = candidate.model.memory_tiers_mb
        if not tiers or len(tiers) == 1:
            continue
        seen = {tuple(sorted(candidate.estimate['node_memory_mb'].items()))}
        for tier in tiers:
            alternative = _uniform_tier(candidate,tier)
            priced = alternative.estimate
            assignment = tuple(sorted(priced['node_memory_mb'].items()))
            # Retain rejected uniform assignments for an explicit tier audit.
            if assignment in seen and priced['fits_memory']:
                continue
            seen.add(assignment)
            result.append(alternative)
        # Source-read nodes may also be reducers (e.g. co-located joins).
        # Classify by DAG position, including all witness rounds/producers.
        from .side_witness import round_plans
        if candidate.execution.get('key_exchange'):
            leaves={n for n,role in candidate.execution['key_exchange_roles'].items() if role in ('prepare','producer','key')}
        else:
            leaves=set(candidate.execution.get('exchange_routes',{}).values())
            for scope,_,root,_ in round_plans(candidate.compilation,candidate.plan):
                leaves.update(scope+n.node for n in leaf_nodes(root)
                              if scope+n.node not in candidate.execution.get('exchange_routes',{}))
        minimum=candidate.estimate['node_memory_mb']
        for promote_leaves in (True,False):
            promoted={name:(next((t for t in tiers if t>tier),tier)
                if (name in leaves)==promote_leaves else tier) for name,tier in minimum.items()}
            identity=tuple(sorted(promoted.items()))
            if identity in seen:continue
            seen.add(identity)
            result.append(_tier_assignment(candidate,promoted))
    if streaming is not None:
        from .streaming_memory import variants
        result.extend(variants([c for c in candidates if not c.execution.get('key_exchange')], streaming))
    return result


def bundle_estimate(compilation, node, internal, sources, profile, model):
    """Price one function's serial refinement, without internal object exchange.
    Witness rounds are priced once for the whole plan, not per bundle."""
    measured = estimate(compilation, internal, profile, model, rounds=False, local_exchange=True)
    stages = measured["invocations"]
    output = stages[-1]
    source_bytes = sum(
        sum(obj["bytes"] for obj in [*sources[s].get("carry_sources", ()), sources[s]])
        for s in node.sources
    )
    if 'predicted_primary_source_read_bytes' in measured:
        source_bytes = measured['predicted_primary_source_read_bytes']
    primary_bytes = source_bytes
    gets = sum(1 + len(sources[s].get("carry_sources", ())) for s in node.sources)
    cpu = sum(s.get('reference_cpu_seconds', s["predicted_cpu_seconds"]) for s in stages)
    source_bytes += sum(s.get('predicted_join_read_bytes', 0) for s in stages)
    gets += sum(s.get('predicted_join_gets', 0) for s in stages)
    # The native worker's serial_columnar_local_spill path retains references
    # between stages. Each stage includes its own decoded inputs and output;
    # the final result is then reloaded/encoded by the containing worker.
    final_buffers = 3 * (model.memory_coefficients[1] if model.memory_coefficients else 1) * output['predicted_bytes']
    resident = max(max(s['predicted_memory_bytes'] for s in stages),
                   model.base_memory_bytes + final_buffers)
    from .source_memory import bundle_memory_lifetime
    lifetime = bundle_memory_lifetime(compilation, node)
    if lifetime == 'retained_witness_context':
        resident = max(s['predicted_memory_bytes'] for s in stages) + 3 * (
            model.memory_coefficients[1] if model.memory_coefficients else 1) * sum(s['predicted_bytes'] for s in stages[:-1])
    seconds = (
        model.invocation_seconds + cpu
        + (source_bytes + output["predicted_bytes"]) / model.object_bytes_per_second
        + (gets + 4) * model.object_request_seconds
    )
    features = {}
    if model.kernel_seconds is not None:
        # Internal exchanges are local temporary files, not object-store reads.
        features = {'kernel_rows': [sum(s['kernel_rows'][k] for s in stages) for k in range(5)],
                    'io_bytes': source_bytes + output['predicted_bytes'], 'io_gets': gets,
                    'source_read_bytes': source_bytes, 'source_gets': gets,
                    'operator_input_rows': sum(s.get('operator_input_rows', 0) for s in stages if not s.get('native_internal_plan'))}
        seconds = cpu + features['io_bytes'] / model.object_bytes_per_second + features['io_gets'] * model.object_request_seconds
        if model.latency_coefficients is not None:
            features['source_object_seconds'] = gets*model.latency_coefficients[0]
            seconds += features['source_object_seconds']
    return price_tier({
        "node": node.node, "predicted_rows": output["predicted_rows"],
        "predicted_bytes": output["predicted_bytes"], "predicted_seconds": seconds,
        "predicted_memory_bytes": resident, "predicted_cpu_seconds": cpu,
        "support_items": output.get("support_items", 0),
        **({'carrier_bounds_mode': 'metadata',
            'carrier_bound_supported': output.get('carrier_bound_supported', False)}
           if model.carrier_bounds == 'metadata' else {}),
        **({'predicted_primary_source_bytes': primary_bytes} if profile.get('source_descriptors') else {}),
        "native_internal_plan": internal.fingerprint, "native_source_objects": len(node.sources),
        "internal_invocations": stages, "internal_object_exchange": False,
        "native_bundle_execution": "serial_columnar_local_spill",
        "bundle_memory_lifetime": lifetime,
        "bundle_final_output_buffer_bytes": final_buffers,
        **({'source_input_rows': sum(s.get('source_input_rows', 0) for s in stages)}
           if model.exchange_coefficients is not None else {}),
        **features,
    }, model)


def metadata_profile(sources, profile):
    """Bound clipped primary rows using monthly overlap counts supplied as metadata.

    A sub-month window pays the full overlapping month. Attribute selectivity
    is one. Row-group pieces can tighten this only by their scanned row count.
    """
    if profile.get('point_data_objects') and not all(s.get('_point_data_estimate') for s in sources.values()):
        from .interval_ablation import point_sources
        estimated_sources, estimated_profile = point_sources(sources, profile)
        return metadata_profile(estimated_sources, estimated_profile)
    source_profiles = {}
    for tile, source in sources.items():
        objects = [*source.get('carry_sources', ()), source]
        scanned = sum(profile.get('object_rows', {}).get(o.get('sha256'), source['rows_before_admission']) for o in objects)
        read_bytes = sum(o['bytes'] for o in objects)
        if source.get('row_group_range'):
            scanned = source['rows_before_admission']
            read_bytes *= scanned / max(1, profile.get('object_rows', {}).get(source.get('sha256'), scanned))
        from .storage_pricing import read_footprint
        priced = [read_footprint(o) for o in objects]
        storage = any(p is not None for p in priced)
        owned = scanned
        if storage:
            scanned = sum(p['decoded_rows'] if p is not None else
                profile.get('object_rows',{}).get(o.get('sha256'),source['rows_before_admission'])
                for o,p in zip(objects,priced))
            owned = sum(p['owned_rows'] if p is not None else
                profile.get('object_rows',{}).get(o.get('sha256'),source['rows_before_admission'])
                for o,p in zip(objects,priced))
            read_bytes = sum(p['read_bytes'] if p is not None else o['bytes'] for o,p in zip(objects,priced))
        batch = min(scanned, source.get('batch_rows', 524288))
        count = owned * profile.get('row_selectivity', 1)
        if 'monthly_overlap_rows' in profile:
            from datetime import datetime
            start, end = (datetime.fromisoformat(source[k].replace('Z', '+00:00')) for k in ('start', 'end'))
            count = min(owned, sum(t['rows'] for t in profile['monthly_overlap_rows']
                if datetime.fromisoformat(t['start']) < end and datetime.fromisoformat(t['end']) > start))
        source_profiles[tile] = {
            'observation_source': observation_source_key(source),
            'source_bytes': read_bytes, 'source_gets': len(objects), 'records': count, 'scan_records': scanned,
            'resident_rows': batch,
            'resident_input_bytes': min(read_bytes, profile.get('reader_cache_bytes', 128*1024**2))
                + batch*profile.get('decoded_row_bytes', 64),
            'join_input_rows': join_input_rows(source),
            'join_input_bytes': sum(o['bytes'] for s in source.get('join_inputs', {}).values()
                                    for o in [*s.get('carry_sources', ()), s]),
            'join_input_gets': sum(1 + len(s.get('carry_sources', ())) for s in source.get('join_inputs', {}).values()),
        }
        if storage:
            source_profiles[tile].update(storage_read=priced,owned_rows_upper=owned)
        if 'monthly_overlap_rows' in profile:
            source_profiles[tile].update(endpoints=2 * count + 2, keys=min(profile['keys'], count))
        endpoints = profile.get('source_endpoint_counts', {}).get(observation_source_key(source))
        if endpoints is not None:
            source_profiles[tile]['endpoints'] = endpoints
        # Optional physical footer bounds keyed by the complete source identity.
        # These contain cardinalities only; measured CPU/RSS never enter here.
        supplied_bounds = profile.get('source_metadata_bounds')
        bounds = supplied_bounds.get(metadata_source_key(source), {}) if supplied_bounds else {}
        for key in ('scan_records', 'records', 'keys', 'endpoints'):
            if key in bounds:
                if (not isinstance(bounds[key], (int, float)) or not isfinite(bounds[key]) or bounds[key] < 0):
                    raise ValueError('Nonnegative native metadata bound required')
                source_profiles[tile][key] = bounds[key]
        if storage:
            # Logical cardinality bounds cannot reduce the row groups decoded
            # by the certified physical reader.
            source_profiles[tile]['scan_records'] = scanned
            source_profiles[tile]['records'] = min(owned, source_profiles[tile]['records'])
        from .metadata_bounds import source_statistics, statistics_key, epoch_us, overlap_rows, endpoint_rows
        statistics = source_statistics(source, profile)
        if statistics is not None:
            target = source_profiles[tile]
            start, end = (epoch_us(source[k]) for k in ('start','end'))
            count = min(target['records'], overlap_rows(statistics,start,end))
            target.update(records=count, keys=min(target.get('keys',profile['keys']),statistics['keys'],count),
                endpoints=min(target.get('endpoints',2*count+2),endpoint_rows(statistics,start,end)),
                resident_rows=min(target['resident_rows'],count), physical_statistics=statistics,
                statistics_dataset=source.get('dataset'),
                statistics_group_is_key=source.get('group_literal_value') is not None
                    or source.get('group_column') in source.get('pk_columns',()),
                statistics_object_key=statistics_key(source,unpartitioned=True),
                statistics_start_us=start, statistics_end_us=end,
                endpoint_upper=endpoint_rows(statistics,start,end),
                group_endpoint_upper=endpoint_rows(statistics,start,end,grouped=True))
            whole = profile.get('physical_statistics',{}).get(statistics_key(source,unpartitioned=True))
            if whole is not None:
                target.update(whole_endpoint_upper=endpoint_rows(whole,start,end),
                    whole_group_endpoint_upper=endpoint_rows(whole,start,end,grouped=True))
        # NativeInputs clips each interval relation to its declared window
        # before retaining it. Raw object bytes/GETs remain fully charged.
        if profile.get('physical_statistics') and source.get('join_inputs'):
            joined = 0
            for dependency in source['join_inputs'].values():
                stats = source_statistics(dependency,profile)
                joined += (min(dependency['rows_before_admission'],overlap_rows(stats,
                    epoch_us(dependency['start']),epoch_us(dependency['end'])))
                    if stats is not None else dependency['rows_before_admission'])
            source_profiles[tile]['join_input_rows'] = joined
    return {**profile, 'source_nodes': source_profiles, 'native_source_descriptors': sources,
            **({'source_descriptors': sources} if profile.get('point_data_applied')
               or any(has_form_metadata(s) for s in sources.values()) else {}),
            'join_input_rows': sum(s['join_input_rows'] for s in source_profiles.values()),
            'join_input_bytes': sum(s['join_input_bytes'] for s in source_profiles.values()),
            'join_input_gets': sum(s['join_input_gets'] for s in source_profiles.values()),
            'source_bytes': sum(x['source_bytes'] for x in source_profiles.values())}


def estimate_native_plan(compilation, plan, sources, profile, model):
    """Price fixed native policies with the same serial bundles as candidates."""
    def leaf(comp, node, bound, coefficients):
        internal = refine_source_bundle(comp, node)
        return bundle_estimate(comp, node, internal, sources, bound, coefficients)
    return estimate(compilation, plan, profile, model, leaf_estimator=leaf)


def candidates(
    query,
    manifest_path,
    profile,
    *,
    months=None,
    model=CostModel(),
    observation_aware=True,
):
    result = []
    for mode, builder in [
        ("time", monthly_manifest),
        ("original_rows", origin_manifest),
    ]:
        spec, sources = builder(manifest_path, months=months)
        validate_sources(spec, sources)
        comp = compile_query(query, spec, observation_aware=observation_aware)
        read_bytes = sum(
            sum(x["bytes"] for x in [*s.get("carry_sources", ()), s])
            for s in sources.values()
        )
        source_profiles = {
            name: {
                "source_bytes": sum(x["bytes"] for x in [*s.get("carry_sources", ()), s]),
                "records": s["rows_before_admission"] if mode == "original_rows"
                else profile["records"] / max(1, len(sources)),
                "join_input_rows": join_input_rows(s),
            }
            for name, s in sources.items()
        }
        adjusted = {**profile, "source_bytes": read_bytes, "source_nodes": source_profiles,
                    **({'source_descriptors': sources} if any(has_form_metadata(s) for s in sources.values()) else {}),
                    "join_input_rows": sum(s['join_input_rows'] for s in source_profiles.values())}
        refinements = {}
        for plan in comp.plans:
            overrides = {}
            for node in leaf_nodes(plan):
                if len(node.sources) <= 1:
                    continue
                signature = node.fingerprint
                if signature not in refinements:
                    internal = refine_source_bundle(comp, node)
                    refinements[signature] = bundle_estimate(
                        comp, node, internal, sources, adjusted, model
                    )
                overrides[node.node] = refinements[signature]
            cost = estimate(comp, plan, adjusted, model, leaf_overrides=overrides)
            cost.update(
                source_read_bytes=cost.get('source_read_bytes', cost.get('predicted_primary_source_read_bytes', read_bytes)),
                source_gets=sum(
                    1 + len(s.get("carry_sources", ())) for s in sources.values()
                ),
                ownership=mode,
                native_bundles={k: v["native_internal_plan"] for k, v in overrides.items()},
            )
            result.append(NativeCandidate(mode, comp, sources, plan, cost,
                                          profile=adjusted, model=model, leaf_overrides=overrides))
    return result


def choose_query(query, layouts, profile, *, model=CostModel(), observer_mode='finite',
                 time_parts=(1, 4, 16), objective='latency', max_seconds=None, compilation=None,
                 read_bundle_sizes=(), expand_time_parts=True, profiles=None, time_parts_mode='atom',
                 expand_tiers=True, pareto=False, latency_bound_factor=None, latency_bound_seconds=None,
                 exchange_time_parts=(4,16), admission_mode='model', structural_options=None,
                 key_exchange_inputs=None, read_axis=None, reducer_axis=None, bucket_exchange_parts=(),
                 bucket_footers=None, bucket_integer_keys=False, cost_bound_factor=None, single_task=True):
    """Compare ownership, completion and witness choices across time partitions."""
    from .selection import NoFeasiblePlan
    all_candidates = query_candidates(query, layouts, profile, model=model, observer_mode=observer_mode,
        time_parts=time_parts, compilation=compilation, read_bundle_sizes=read_bundle_sizes,
        expand_time_parts=expand_time_parts, profiles=profiles, time_parts_mode=time_parts_mode,
        exchange_time_parts=exchange_time_parts,key_exchange_inputs=key_exchange_inputs,
        **({'read_axis':read_axis} if read_axis is not None else {}),
        **({'reducer_axis':reducer_axis} if reducer_axis is not None else {}),
        bucket_exchange_parts=bucket_exchange_parts,bucket_footers=bucket_footers,
        bucket_integer_keys=bucket_integer_keys, single_task=single_task)
    if expand_tiers:
        all_candidates=tier_variants(all_candidates)
    chosen, report = select_candidates(all_candidates, objective=objective, max_seconds=max_seconds,
        memory_limit_bytes=model.memory_limit_bytes, pareto=pareto,
        latency_bound_factor=latency_bound_factor,latency_bound_seconds=latency_bound_seconds,
        admission_mode=admission_mode, structural_options=structural_options,
        **({'cost_bound_factor': cost_bound_factor} if cost_bound_factor is not None else {}))
    if read_axis is not None:
        report['read_axis_constraint']=read_axis
    if reducer_axis is not None:
        report['reducer_axis_constraint']=reducer_axis
    if chosen is None:
        raise NoFeasiblePlan('No generated native plan fits the supplied memory model', report)
    return chosen, report


def query_candidates(query, layouts, profile, *, model=CostModel(), observer_mode='finite',
                     time_parts=(1, 4, 16), compilation=None, read_bundle_sizes=(), expand_time_parts=True,
                     profiles=None, time_parts_mode='atom',exchange_time_parts=(4,16),
                     assume_point_data=False, ignore_completion=False, key_exchange_inputs=None,
                     read_axis=None, reducer_axis=None, bucket_exchange_parts=(), bucket_footers=None,
                     bucket_integer_keys=False, single_task=True):
    """Build a single pool of priced candidates for comparison under multiple objectives."""
    layouts = list(layouts)
    from .read_axis import validate_read_axis, validate_reducer_axis
    validate_reducer_axis(reducer_axis)
    if read_axis is not None:
        validate_read_axis(read_axis)
    from .axis_cost import enabled
    if any(enabled(sources) for _,_,sources in layouts):
        from .axis_planning import augment_layouts
        layouts,profiles=augment_layouts(query,layouts,profiles)
    if read_axis is not None:
        from .read_axis import constrain_layouts
        layouts=constrain_layouts(layouts,read_axis)
    if time_parts_mode not in ('atom','window'):
        raise ValueError('Time refinement mode must be atom or window')
    if profiles is not None and any(name not in profiles for name,_,_ in layouts):
        raise ValueError('Each layout alternative needs its own supplied profile')
    if compilation is not None and compilation.analysis.ignore_completion != ignore_completion:
        raise ValueError('Completion ablation flag must match the supplied compilation')
    if assume_point_data:
        for name, _, _ in layouts:
            supplied = profiles[name] if profiles is not None else profile
            if not supplied.get('point_data_requested'):
                raise ValueError('Point-data ablation requires explicit original-history profile metadata')
    all_candidates = []
    for name, spec, sources in layouts:
        parts = (1,) if spec.contribution_partition or (1 in time_parts and not expand_time_parts) else time_parts
        all_candidates.extend(admitted_layout_candidates(query, [(name, spec, sources)],
                              profiles[name] if profiles is not None else profile,
                              model=model, observer_mode=observer_mode, time_parts=parts, compilation=compilation,
                              fallback_time_parts=() if expand_time_parts else tuple(p for p in time_parts if p != 1),
                              read_bundle_sizes=read_bundle_sizes,time_parts_mode=time_parts_mode,
                              ignore_completion=ignore_completion))
        if exchange_time_parts:
            from .time_exchange import candidates as exchange_candidates
            base=(recompile_layout(compilation,spec) if compilation is not None else
                  compile_query(query,spec,observer_mode=observer_mode,read_bundle_sizes=read_bundle_sizes,
                                ignore_completion=ignore_completion))
            from .axis_cost import enabled
            if enabled(sources):
                from .axis_planning import exchange_candidates as adaptive_exchange
                all_candidates.extend(adaptive_exchange(base,sources,
                    profiles[name] if profiles is not None else profile,model,name))
            else:
                for count in exchange_time_parts:
                    all_candidates.extend(exchange_candidates(base,sources,
                        profiles[name] if profiles is not None else profile,model,count,name))
        if bucket_exchange_parts and read_axis!='key':
            from .bucket_exchange import time_owned, family_candidates
            if time_owned(spec):
                base=(recompile_layout(compilation,spec) if compilation is not None else
                      compile_query(query,spec,observer_mode=observer_mode,read_bundle_sizes=read_bundle_sizes,
                                    ignore_completion=ignore_completion))
                found,audit=family_candidates(base,sources,profiles[name] if profiles is not None else profile,
                    model,name,counts=tuple(bucket_exchange_parts),footers=bucket_footers,
                    integer_keys=bucket_integer_keys)
                all_candidates.extend(found)
                # Every candidate of this layout records why the family was or was not admitted.
                for candidate in all_candidates:
                    if ((candidate.ownership == name or str(candidate.ownership).startswith(name + '/'))
                            and candidate.estimate is not None):
                        candidate.estimate.setdefault('exchange_families', {})['time_to_key'] = audit
    if single_task and read_axis is None and reducer_axis in (None, 'root'):
        all_candidates.extend(_ensure_single_task(query, layouts, profile, all_candidates, model=model,
            profiles=profiles, observer_mode=observer_mode, compilation=compilation,
            read_bundle_sizes=read_bundle_sizes, ignore_completion=ignore_completion,
            time_parts_mode=time_parts_mode))
    if key_exchange_inputs and read_axis!='time':
        if assume_point_data or ignore_completion:
            raise NotAdmitted('KEY_EXCHANGE', 'Range exchange requires exact temporal completion')
        if (single_task and read_axis is None and reducer_axis in (None, 'root')
                and not any(is_single_task(c) for c in all_candidates)):
            # The contract's relations joined in one co-located task (L=1).
            all_candidates.extend(co_located_join_candidates(query, key_exchange_inputs, model=model,
                                                             observer_mode=observer_mode))
        from .key_exchange_planning import candidates as range_candidates
        all_candidates.extend(range_candidates(query,key_exchange_inputs,model))
    if reducer_axis is not None:
        from .read_axis import reducer_axis_of
        all_candidates = [c for c in all_candidates if reducer_axis_of(c) == reducer_axis]
    if assume_point_data or ignore_completion:
        from .interval_ablation import semantic_certificate
        certificates = {}
        for candidate in all_candidates:
            key = (candidate.ownership, candidate.plan.fingerprint)
            if key not in certificates:
                certificates[key] = semantic_certificate(candidate.compilation, candidate.plan)
            candidate.estimate.update(semantic_certificate=certificates[key],
                interval_ablation=dict(assume_point_data=assume_point_data, ignore_completion=ignore_completion))
            if assume_point_data and candidate.profile.get('point_data_applied'):
                candidate.estimate['read_estimate']='counterfactual uniform point rows/bytes; immutable execution binding retained'
    return all_candidates


def select(candidates, *, objective="latency", max_seconds=None, memory_limit_bytes=DEFAULT_MEMORY_BYTES):
    chosen, _ = select_candidates(candidates, objective=objective, max_seconds=max_seconds,
                                  memory_limit_bytes=memory_limit_bytes)
    return chosen


def admitted_layout_candidates(query, layouts, profile, *, model, observer_mode="finite", time_parts=(1,), compilation=None,
                               fallback_time_parts=(4, 16), read_bundle_sizes=(),time_parts_mode='atom',
                               ignore_completion=False):
    """Price generated plans for explicit, certified native layout alternatives.

    Each layout tuple is (name, Layout, sources). Resource estimates do not
    establish completion or authorize a reduction. Profile coefficients and
    cardinalities remain visible in the report; source pieces are prepared and
    charged outside this query-time enumeration.
    """
    result = []
    expanded = []
    for name, spec, sources in layouts:
        seen_cuts=set()
        for parts in time_parts:
            if parts == 1:
                expanded.append((name, spec, sources, profile))
                seen_cuts.add(spec.cuts)
            else:
                from .time_tiling import refine_native_time, uniform_cuts, window_cuts
                cuts=(window_cuts if time_parts_mode=='window' else uniform_cuts)(spec,parts)
                if cuts in seen_cuts:
                    continue
                seen_cuts.add(cuts)
                tiled, tiled_sources, parents = refine_native_time(spec, sources, cuts)
                # Refinement keeps the immutable object/key/row-group owner.
                # Footer scan bounds survive the narrower query window.
                bounds=dict(profile.get('source_metadata_bounds',{}))
                for child,parent in parents.items():
                    original=bounds.get(metadata_source_key(sources[parent]))
                    if original:
                        inherited={k:v for k,v in original.items() if k in ('scan_records','records','keys','endpoints')}
                        if 'endpoints' in inherited:
                            inherited['endpoints']+=2  # new clipping boundaries
                        bounds[metadata_source_key(tiled_sources[child])]=inherited
                refined_profile={**profile,'source_metadata_bounds':bounds} if bounds else profile
                expanded.append((f'{name}/time/{parts}', tiled, tiled_sources, refined_profile))
    for name, spec, sources, profile in expanded:
        validate_sources(spec, sources)
        if compilation is not None and compilation.query != query:
            raise ValueError('Native selection template has a different query')
        if compilation is not None and tuple(read_bundle_sizes) != compilation.read_bundle_sizes:
            raise ValueError('Native selection template has different read bundle candidates')
        comp = (recompile_layout(compilation, spec) if compilation is not None
                else compile_query(query, spec, observer_mode=observer_mode, read_bundle_sizes=read_bundle_sizes,
                                   ignore_completion=ignore_completion))
        adjusted = metadata_profile(sources, profile)
        # One lazy expansion per layout, shared by its over-budget candidates.
        def time_variants(name=name, spec=spec, sources=sources, comp=comp, profile=profile, cache=[]):
            if not cache:
                alternatives = []
                if fallback_time_parts and not spec.contribution_partition:
                    for parts in fallback_time_parts:
                        try:
                            alternatives.extend(admitted_layout_candidates(query, [(name, spec, sources)], profile,
                                model=model, observer_mode=observer_mode, time_parts=(parts,),
                                compilation=comp, fallback_time_parts=(), read_bundle_sizes=read_bundle_sizes,
                                time_parts_mode=time_parts_mode,ignore_completion=ignore_completion))
                        except NotAdmitted as error:
                            if error.code != 'TIME_REFINEMENT':
                                raise
                cache.append([c for c in alternatives if c.plan.node == 'time_first'])
            return cache[0]
        refinements, internal_plans = {}, {}
        def price_leaf(compilation, node, profile, model):
            signature = compilation.query, node.fingerprint
            if signature not in internal_plans:
                internal_plans[signature] = refine_source_bundle(compilation, node)
            internal = internal_plans[signature]
            key = (signature, tuple((s, physical_source_key(compilation, sources[s], leaf))
                   for leaf in leaf_nodes(internal) for s in leaf.sources)
                   if profile.get('source_descriptors') else ())
            if key not in refinements:
                refinements[key] = bundle_estimate(compilation, node, internal, sources, profile, model)
            return refinements[key]
        for plan in comp.plans:
            # A serial source bundle needs a separate cumulative-state estimate.
            # Keep its existing estimator; do not price it as one source object.
            overrides = {}
            for node in leaf_nodes(plan):
                if len(node.sources) > 1:
                    overrides[node.node] = price_leaf(comp, node, adjusted, model)
            cost = estimate(comp, plan, adjusted, model, leaf_overrides=overrides,
                            leaf_estimator=price_leaf if model.memory_tiers_mb is not None else None)
            from .axis_cost import enabled,add_fixed_cost
            if enabled(sources):
                cost=add_fixed_cost(cost,comp,plan,model)
            if model.memory_tiers_mb is not None:
                cost.update(task_count=len(cost['invocations']),
                            native_bundles={k: v['native_source_objects'] for k, v in overrides.items()},
                            root=plan.node, layout_snapshot=spec.snapshot)
            cost.update(source_read_bytes=cost.get('source_read_bytes', cost.get('predicted_primary_source_read_bytes', adjusted['source_bytes'])), ownership=name,
                        source_gets=cost.get('source_gets', sum(1+len(s.get('carry_sources',())) for s in sources.values())),
                        read_estimate='whole-object byte upper bound, proportional row-piece estimate; projected range transfer measured separately',
                        working_set='bounded reader cache/batch plus predicted cumulative state; prediction, not admission proof')
            if enabled(sources):
                cost['read_estimate']='descriptor-selected full row groups plus all non-column bytes; owned and decoded rows separate'
            result.append(NativeCandidate(name, comp, sources, plan, cost,
                          profile=adjusted, model=model, leaf_overrides=overrides,
                          time_fallbacks=time_variants if fallback_time_parts else None))
    return result
