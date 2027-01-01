"""Repartition time slices by key. Each producer owns one time slice and routes rows to disjoint key
buckets. Each reducer receives the slices needed to complete its keys."""
from dataclasses import replace
from hashlib import sha256
from math import ceil

from .algebra import NotAdmitted, infer
from .key_buckets import KeyBuckets
from .runtime_common import json_bytes, leaf_nodes

FAMILY = 'time_to_key'
EXCHANGE_AXIS = 'K'
PRODUCER_AXIS = 'T'
POINTWISE = frozenset(('select', 'project', 'map', 'extend'))
LAW_NAMES = {'add': 'additive', 'or': 'or', 'min': 'min', 'max': 'max'}
# Uniform-bucket admission factor: a reducer is admitted for twice its
# expected share of the exchanged rows (stated in the certificate).
UNIFORM_BUCKET_SAFETY = 2.0
# A footer range read that decodes at most this multiple of the object's rows
# marks a key-ordered original; its footer ranges become the bucket bounds.
KEY_ORDER_READ_AMPLIFICATION = 1.5
# Bytes a producer commit spends per committed part reference.
ROUTE_BYTES = 512
LEDGER_ITEM_BUDGET_BYTES = 250_000
DEFAULT_BUCKETS = (16, 32, 64, 128, 256)
BUCKET_KEY = 'key_bucket'


def counter_stripes(stages, routes, *, small_stage_tasks):
    """The graph builder's striping rule (also checked by plain_binding.certify)."""
    result = {stage: (1 if len(nodes) <= small_stage_tasks else 64) for stage, nodes in stages.items()}
    if len(routes) * ROUTE_BYTES > LEDGER_ITEM_BUDGET_BYTES:
        # Producer commits carry one part reference per bucket; a ledger item
        # holding every producer's commit would exceed the item budget.
        result[min(stages)] = 64
    return result


def contract_digest(buckets):
    from .serde import encode
    return sha256(json_bytes(encode(buckets))).hexdigest()


def time_owned(spec):
    """Every tile holds all keys of one time atom (universal key unit), at least two tiles."""
    from .read_axis import layout_read_axes
    return (layout_read_axes(spec) == frozenset(('time',)) and spec.universal_key_unit is not None
            and not spec.inputs and not spec.contribution_partition)


def refine_native_buckets(layout, sources, buckets):
    """Return (layout, sources, parent) of the (bucket x time tile) refinement.

    The refined sources are the parents' identities plus the bucket; no
    reader may execute them (native_objects.validate_source_task): their
    content is published by the parent's producer.
    """
    from .native_objects import validate_sources
    from .planner import Tile
    from .serde import encode
    layout.validate()
    validate_sources(layout, sources)
    if not time_owned(layout):
        raise NotAdmitted('KEY_EXCHANGE_LAYOUT', 'Time-to-key producers read a time-owned original layout')
    buckets.validate()
    columns = {tuple(s.get('pk_columns') or ()) for s in sources.values()}
    if len(columns) != 1:
        raise NotAdmitted('KEY_EXCHANGE_LAYOUT', 'Time tiles must share one native primary key')
    pk = columns.pop()
    expected = pk if buckets.kind != 'range' else pk[:len(buckets.columns)]
    if buckets.columns != expected or (buckets.kind != 'range' and buckets.columns != pk):
        raise NotAdmitted('KEY_BUCKETS', 'Bucket routing must read the native primary key')
    digest = contract_digest(buckets)
    tiles, refined, parents = [], {}, {}
    for tile in layout.tiles:
        times = {t for _, t in tile.cells}
        if len(times) != 1:
            raise NotAdmitted('KEY_EXCHANGE_LAYOUT', 'A time producer owns one time atom')
        time = times.pop()
        for unit in buckets.units:
            name = f'{tile.name}/key/{unit}'
            tiles.append(Tile(name, frozenset({(unit, time)})))
            refined[name] = {**sources[tile.name], BUCKET_KEY: dict(unit=unit, routing_sha256=digest)}
            parents[name] = tile.name
    spec = replace(layout, keys=buckets.units, tiles=tuple(tiles), universal_key_unit=None,
                   key_buckets=buckets, snapshot='reference-v1')
    spec.validate()
    snapshot = sha256(json_bytes({'sources': refined, 'layout': encode(spec)})).hexdigest()
    spec = replace(spec, snapshot=snapshot)
    validate_sources(spec, refined, snapshot_digest=snapshot)
    return spec, refined, parents


def validate_bucket_sources(spec, sources):
    """Each refined source names its tile's bucket and the layout's routing contract."""
    digest = contract_digest(spec.key_buckets)
    for tile in spec.tiles:
        units = {k for k, _ in tile.cells}
        marker = sources[tile.name].get(BUCKET_KEY)
        if (len(units) != 1 or not isinstance(marker, dict) or marker.get('unit') != next(iter(units))
                or marker.get('routing_sha256') != digest):
            raise NotAdmitted('KEY_BUCKETS', 'Bucket source differs from its routing contract')
        if any(sources[tile.name].get(k) for k in ('key_range', 'pk_bucket_partition', 'physical_hash_bucket',
                                                   'row_group_range', 'co_partition', 'owner_unit')):
            raise NotAdmitted('KEY_BUCKETS', 'A bucket cell restricts a whole time tile')


def state_certificate(query, state, leaves):
    """The merge law a key-bucket reducer applies to the producers' parts, or NotAdmitted."""
    schemas, needs = infer(query)
    if any(a.rule == 'WITNESS' for leaf in leaves for a in leaf.actions):
        raise NotAdmitted('KEY_EXCHANGE_WITNESS', 'A witness round needs its separate consumption contract')
    if state.deferred:
        raise NotAdmitted('KEY_EXCHANGE_DEFERRED', 'A deferred gate keeps rows whose decision needs all tiles')
    summary = state.summary
    before = summary.at if summary is not None else state.prefix
    blocked = [op.kind for op in query.ops[:before] if op.kind not in POINTWISE]
    if blocked:
        boundary = {'transition', 'gate', 'fold', 'at', 'reduce'} & set(blocked)
        raise NotAdmitted('KEY_EXCHANGE_BOUNDARY_STATE' if boundary else 'KEY_EXCHANGE_PREFIX',
                          'Operators before the partial state need tile-boundary or cross-key state: '
                          + ','.join(blocked))
    if summary is None:
        schema = schemas[state.prefix]
        if schema.kind != 'timeline' or schema.identity != 'key' or schema.events:
            raise NotAdmitted('KEY_EXCHANGE_STATE_NOT_KEYED', 'Only keyed pointwise timelines move unaggregated')
        return dict(law='step_timeline', laws=['concatenate', 'coalesce_adjacent'], state='pointwise_timeline',
                    operator=None, prefix=state.prefix, rows_upper_basis='at most one row per input interval')
    if summary.functional:
        raise NotAdmitted('KEY_EXCHANGE_BOUNDARY_STATE',
                          'A functional integral/support state needs a tile-boundary proof')
    op = query.ops[summary.at]
    if op.kind not in ('at', 'fold', 'reduce') or op.by != 'key':
        raise NotAdmitted('KEY_EXCHANGE_STATE_NOT_KEYED',
                          f'The {op.kind} state is grouped by {op.by}; a producer cannot restrict it to key buckets')
    laws = summary.merge_laws(query)
    unknown = sorted(set(laws) - set(LAW_NAMES))
    if unknown:
        raise NotAdmitted('KEY_EXCHANGE_LAW', 'Unregistered merge law: ' + ','.join(unknown))
    return dict(law='registered_partial_state', laws=[LAW_NAMES[l] for l in laws],
                state=summary.representation, operator=f'{op.kind}({op.aggregate}, by={op.by})',
                prefix=summary.at, rows_upper_basis='at most one partial row per key and input interval')


def derive(compilation, sources, buckets, plan=None, *, rejections=None):
    """Derive (comp, root, refined, producers, routes, parents, certificate) for every admitted plan."""
    from .planner import Interface, Tree, _compile_trees, trees
    rejections = [] if rejections is None else rejections
    original = compilation.layout
    if compilation.query.inputs or not time_owned(original) or len(original.tiles) < 2:
        rejections.append(dict(code='KEY_EXCHANGE_LAYOUT', detail='Needs a time-owned layout of at least two tiles, no joins'))
        return []
    spec, refined, parents = refine_native_buckets(original, sources, buckets)
    tree = next(t for t in trees(spec) if t.name == 'key_first')
    comp = _compile_trees(compilation.query, spec, compilation.analysis, (tree,),
                          Interface(len(compilation.query.ops)), witness_rounds=False)
    comp.read_bundle_sizes = compilation.read_bundle_sizes
    result, producer_cache, seen = [], {}, set()
    plans = comp.plans if plan is None else [p for p in comp.plans if p.fingerprint == plan.fingerprint]
    for root in plans:
        leaves = list(leaf_nodes(root))
        states = {leaf.interface for leaf in leaves}
        if len(states) != 1:
            rejections.append(dict(code='KEY_EXCHANGE_STATE', detail='Leaves publish different states', plan=root.fingerprint))
            continue
        state = states.pop()
        try:
            law = state_certificate(comp.query, state, leaves)
        except NotAdmitted as error:
            key = (error.code, error.detail)
            if key not in seen:
                seen.add(key)
                rejections.append(dict(code=error.code, detail=error.detail, plan=root.fingerprint))
            continue
        producers, routes, valid = {}, {}, True
        for leaf in leaves:
            parent = parents[leaf.sources[0]]
            key = parent, state
            if key not in producer_cache:
                tile = next(t for t in original.tiles if t.name == parent)
                prefix = _compile_trees(comp.query, original, compilation.analysis,
                                        (Tree('exchange/' + parent, tile.cells, sources=(parent,)),), state,
                                        witness_rounds=False)
                producer_cache[key] = max(prefix.plans, key=lambda p: (p.schedule_score, p.fingerprint)) if prefix.plans else None
            producer = producer_cache[key]
            if producer is None:
                valid = False
                break
            producers[producer.node] = producer
            routes[leaf.node] = producer.node
        if not valid:
            rejections.append(dict(code='KEY_EXCHANGE_PRODUCER', detail='No producer prefix reaches the leaf state',
                                   plan=root.fingerprint))
            continue
        certificate = dict(family=FAMILY, exchange_axis=EXCHANGE_AXIS, producer_axis=PRODUCER_AXIS,
                           state=law, routing=buckets.certificate(), producers=len(producers),
                           reducers=len(root.children), aliases=len(routes),
                           restriction='pointwise prefix + key-grouped state: a bucket part equals its cell state')
        result.append((comp, root, refined, producers, routes, parents, certificate))
    return result


# ---------------------------------------------------------------- bucket rule

def merged_footer(footers):
    """One footer-like index of every row group of several originals (planning only)."""
    groups = [g for f in footers for g in f['row_groups'] if g['rows']]
    groups.sort(key=lambda g: (g['key_min'], g['key_max']))
    return dict(row_groups=[dict(g, index=i) for i, g in enumerate(groups)])


def range_amplification(footer, cuts):
    """Decoded upper rows of a key-range read over `cuts` divided by the object's rows."""
    from .key_ranges import footer_range_manifest
    manifest = footer_range_manifest(footer, cuts)
    return sum(r['decoded_row_upper'] for r in manifest['ranges']) / max(1, footer['rows']), manifest


def rule_for(layout, sources, count, *, footers=None, integer_keys=False):
    """Derive reducer buckets from key ranges when the physical ordering permits it. Otherwise
    partition by a uniform key function."""
    from .key_ranges import footer_equi_cuts, key_source_identity
    if type(count) is not int or count < 2:
        raise NotAdmitted('KEY_BUCKETS', 'At least two key buckets are required')
    pk = tuple(next(iter(sources.values()))['pk_columns'])
    indexes = []
    for source in (sources.values() if footers else ()):
        found = [footers.get(key_source_identity(obj)) for obj in [*source.get('carry_sources', ()), source]]
        if any(f is None for f in found):
            indexes = []
            break
        indexes.extend(found)
    types = tuple(indexes[0]['key_types']) if indexes else None
    if indexes and all(tuple(f['key_columns'][:len(pk)]) == pk for f in indexes):
        cuts = footer_equi_cuts(merged_footer(indexes), count)
        if len(cuts) == count - 1 and all(range_amplification(f, cuts)[0] <= KEY_ORDER_READ_AMPLIFICATION
                                          for f in indexes):
            return KeyBuckets('range', pk[:1], types[:1], count, tuple(tuple(c) for c in cuts))
    if len(pk) == 1 and (integer_keys or (types is not None and types[0] == 'int')):
        return KeyBuckets('modulo', pk, ('int',), count)
    return KeyBuckets('hash', pk, types or tuple('str' for _ in pk), count)


def range_shares(buckets, sources, footers):
    """{tile: [rows upper per bucket]} from each original's footer manifest (range buckets)."""
    from .key_ranges import key_source_identity
    result = {}
    for tile, source in sources.items():
        footer = footers[key_source_identity(source)]
        _, manifest = range_amplification(footer, [list(c) for c in buckets.cuts])
        result[tile] = [r['rows_upper'] for r in manifest['ranges']]
    return result


# ---------------------------------------------------------------- planner candidates

def _tile_rows(source):
    return sum(o.get('rows_before_admission', source.get('rows_before_admission', 0))
               for o in [*source.get('carry_sources', ()), source])


def reducer_need(bound, rows):
    """Bytes the reducer's tier must hold for `rows` received rows (cost.price_tier's inequality)."""
    base = bound['base_bytes'] + bound['bytes_per_row'] * rows
    fixed = min(bound['fixed_bytes'], base)
    return fixed + (base - fixed) * bound['safety']


def candidates(compilation, sources, profile, model, count, label, *, footers=None, integer_keys=False,
               buckets=None, audit=None):
    """Priced T->K candidates of one time-owned layout and bucket count.

    Prices use the model of every other candidate (cost.estimate with the
    same profile). Memory admission uses the metadata bounds of the module
    docstring through the same per-row memory model; a node's admitted
    `predicted_memory_bytes` is its bound, and `model_memory_bytes` keeps the
    expected-cardinality value.
    """
    if model.exchange_coefficients is None or not model.memory_tiers_mb:
        return []
    from .cost import estimate, price_tier, add_control_cost
    from .native_planning import NativeCandidate, metadata_profile
    from .serde import encode
    audit = [] if audit is None else audit
    try:
        buckets = buckets or rule_for(compilation.layout, sources, count, footers=footers, integer_keys=integer_keys)
        proofs = derive(compilation, sources, buckets, rejections=audit)
    except NotAdmitted as error:
        audit.append(dict(code=error.code, detail=error.detail, buckets=count))
        return []
    source_profile = metadata_profile(sources, profile)
    shares = range_shares(buckets, sources, footers) if buckets.kind == 'range' else None
    kernel_row_seconds = (model.kernel_seconds or (model.source_row_seconds,))[0]
    from .native_objects import EXCHANGE_OBJECT_MAX_BYTES
    results = []
    for comp, plan, refined, producers, routes, parents, certificate in proofs:
        produced, bound_rows = {}, {}
        for name, node in producers.items():
            tile = node.sources[0]
            price = estimate(compilation, node, source_profile, model, rounds=False, output_exchange=True)['invocations'][-1]
            upper = _tile_rows(sources[tile])
            # No per-key metadata: the tile's footer rows bound its keys.
            nodes_profile = source_profile.get('source_nodes', {})
            bound_profile = {**source_profile, 'keys': max(1, upper), 'source_nodes': {
                **nodes_profile, tile: {**nodes_profile.get(tile, {}), 'keys': max(1, upper)}}}
            bound = estimate(compilation, node, bound_profile, model, rounds=False, output_exchange=True)['invocations'][-1]
            state_upper = max(upper, 0)
            objects = max(1, ceil(price['predicted_bytes'] / EXCHANGE_OBJECT_MAX_BYTES))
            extra_bytes = ROUTE_BYTES * count
            extra_requests = objects - 1
            cpu = price['reference_cpu_seconds'] + price['predicted_rows'] * kernel_row_seconds
            io = (price['predicted_io_seconds'] + extra_bytes * model.exchange_coefficients[0]
                  + extra_requests * model.object_request_seconds)
            split = state_upper * price['carrier_row_bytes']
            memory = bound['predicted_memory_bytes'] + split
            node_price = price_tier({**price, 'predicted_memory_bytes': memory,
                'model_memory_bytes': price['predicted_memory_bytes'] + price['predicted_bytes'],
                'predicted_cpu_seconds': cpu, 'predicted_seconds': cpu + io,
                'kernel_rows': [(price.get('kernel_rows') or [0.] * 5)[0] + price['predicted_rows'],
                                *(price.get('kernel_rows') or [0.] * 5)[1:]],
                'exchange_write_bytes': price['exchange_write_bytes'] + extra_bytes,
                'exchange_extra_requests': extra_requests, 'exchange_pack_objects': objects,
                'bucket_parts': count, 'state_rows_upper': state_upper,
                'memory_components': {**price['memory_components'], 'bound_state_split_buffers': split,
                                      'bound_source_and_state': bound['predicted_memory_bytes']}}, model)
            produced[name] = node_price
            bound_rows[name] = state_upper
        tiled_profile = metadata_profile(refined, profile)
        overrides, bounded = {}, {}
        for leaf in leaf_nodes(plan):
            producer_name = routes[leaf.node]
            producer = produced[producer_name]
            unit = next(iter(leaf.cells))[0]
            index = buckets.units.index(unit)
            if shares is not None:
                tile = parents[leaf.sources[0]]
                total = max(1, sum(shares[tile]))
                expected_share = shares[tile][index] / total
                upper = shares[tile][index]
                assumption = 'footer range share of the producer state; upper = footer rows_upper of the range'
            else:
                expected_share = 1 / count
                upper = ceil(bound_rows[producer_name] * min(1., UNIFORM_BUCKET_SAFETY / count))
                assumption = f'uniform {buckets.kind} bucket: expected 1/K of the producer state; upper {UNIFORM_BUCKET_SAFETY:g}/K of the tile rows'
            for target, rows in ((overrides, producer['predicted_rows'] * expected_share), (bounded, upper)):
                size = 512 + rows * producer['carrier_row_bytes']
                target[leaf.node] = dict(node=leaf.node, node_id=leaf.node, predicted_rows=rows, predicted_bytes=size,
                    predicted_seconds=0., predicted_memory_bytes=0., predicted_cpu_seconds=0., reference_cpu_seconds=0.,
                    predicted_io_seconds=0., memory_mb=min(model.memory_tiers_mb), required_memory_bytes=0., fits_tier=True,
                    source_read_bytes=0., source_gets=0., io_bytes=0., io_gets=0., kernel_rows=[0.] * 5,
                    exchange_read_bytes=0., exchange_write_bytes=0., exchange_witness_read_bytes=0.,
                    exchange_serialized_rows=0., exchange_decoded_rows=[0.] * 3,
                    exchange_materialized_input=True, slice_cardinality_assumption=assumption)
        priced = estimate(comp, plan, tiled_profile, model, leaf_overrides=overrides, rounds=False)
        upper_priced = estimate(comp, plan, tiled_profile, model, leaf_overrides=bounded, rounds=False)
        upper_nodes = {n['node']: n for n in upper_priced['invocations'] if n['node'] not in bounded}
        reducers = {c.node: [g.node for g in c.children] for c in plan.children}
        received = {name: sum(bounded[a]['predicted_rows'] for a in aliases) for name, aliases in reducers.items()}
        slope, base_bytes = 0., model.base_memory_bytes
        consumers = []
        for node in priced['invocations']:
            if node['node'] in overrides:
                continue
            upper_node = upper_nodes[node['node']]
            bound_memory = max(node['predicted_memory_bytes'], upper_node['predicted_memory_bytes'])
            if node['node'] in received and received[node['node']]:
                slope = max(slope, (upper_node['predicted_memory_bytes'] - base_bytes) / received[node['node']])
            repriced = price_tier({**node, 'predicted_memory_bytes': bound_memory,
                                   'model_memory_bytes': node['predicted_memory_bytes'],
                                   'predicted_cpu_seconds': node['reference_cpu_seconds'],
                                   'predicted_seconds': node['reference_cpu_seconds'] + node['predicted_io_seconds'],
                                   **({'received_rows_upper': received[node['node']]} if node['node'] in received else {})},
                                  model)
            consumers.append(repriced)
        nodes = [*produced.values(), *consumers]
        durations = {n['node_id']: n['predicted_seconds'] for n in nodes}

        def visit(node):
            if node.node in routes:
                return durations[routes[node.node]]
            return max((visit(c) for c in node.children), default=0) + durations[node.node]
        seconds = max(visit(plan), sum(durations.values()) / model.concurrency)
        compute = sum(n['predicted_seconds'] * n['memory_mb'] / 1024 for n in nodes)
        peak = max(nodes, key=lambda n: n['predicted_memory_bytes'])
        guard = dict(reducers={name: dict(rows_upper=ceil(received[name]), aliases=aliases)
                               for name, aliases in reducers.items()},
                     base_bytes=base_bytes, bytes_per_row=slope,
                     fixed_bytes=model.base_memory_bytes if model.memory_coefficients else 0,
                     safety=model.memory_safety_factor,
                     basis=('reducer bytes = base + bytes_per_row x received rows, tier inequality of '
                            'cost.price_tier; checked with committed part rows at the producer barrier'))
        exchange_rows = sum(n['predicted_rows'] for n in overrides.values())
        state = dict(certificate=certificate, buckets=count, bucket_kind=buckets.kind,
                     producer_state_rows_upper=bound_rows, reducer_received_rows_upper={k: v['rows_upper'] for k, v in guard['reducers'].items()},
                     exchange_rows_expected=exchange_rows,
                     exchange_bytes_expected=sum(n['predicted_bytes'] for n in overrides.values()),
                     exchange_rows_upper=sum(bound_rows.values()),
                     exchange_bytes_upper=sum(bound_rows[p] * produced[p]['carrier_row_bytes'] for p in produced),
                     safety=None if shares is not None else UNIFORM_BUCKET_SAFETY,
                     key_count_basis='no per-key metadata: a producer holds at most its tile rows; '
                                     'a bucket at most its share bound of the exchanged rows')
        cost = {**priced, 'invocations': nodes, 'predicted_seconds': seconds, 'predicted_compute_gb_seconds': compute,
            'predicted_total_usd': compute * model.compute_gb_second_usd + len(nodes) * model.invocation_usd,
            'node_memory_mb': {n['node_id']: n['memory_mb'] for n in nodes}, 'task_count': len(nodes),
            'peak_node_memory_bytes': peak['predicted_memory_bytes'], 'peak_node': peak['node'],
            'fits_memory': all(n['fits_tier'] and n['predicted_memory_bytes'] <= model.memory_limit_bytes for n in nodes),
            'source_read_bytes': sum(n['source_read_bytes'] for n in nodes),
            'source_gets': sum(n['source_gets'] for n in nodes),
            'exchange_rows': sum(sum(n['exchange_decoded_rows']) for n in nodes),
            'exchange_bytes': sum(n['exchange_read_bytes'] for n in nodes),
            'exchange_write_bytes': sum(n['exchange_write_bytes'] for n in nodes),
            'ownership': label + '/exchange_key/' + str(count), 'root': plan.node, 'layout_snapshot': comp.layout.snapshot,
            'exchange_axis': EXCHANGE_AXIS, 'producer_axis': PRODUCER_AXIS, 'exchange_family': FAMILY,
            'input_source_tasks': len(producers), 'key_reducers': len(plan.children),
            'time_to_key': state, 'admission_mode': 'time_to_key_metadata_bound',
            'admission_basis': 'metadata_row_bounds_v5_model',
            'slice_cardinality_assumptions': sorted({n['slice_cardinality_assumption'] for n in overrides.values()}),
            'native_bundles': {}}
        cost['resource_vector'] = [cost[k] for k in ('source_read_bytes', 'task_count', 'exchange_rows', 'exchange_bytes',
                                                      'witness_rounds', 'peak_node_memory_bytes')]
        execution = {'exchange_key': dict(source_layout=encode(compilation.layout), buckets=encode(buckets),
                                          sources=sources, guard=guard),
                     'exchange_routes': routes, 'worker_chain': True}
        from .latency import add_latency_cost
        cost = add_latency_cost(cost, comp, plan, model, routes=routes)
        cost = add_control_cost(cost, model)
        from .axis_cost import enabled, add_fixed_cost
        if enabled(sources):
            cost = add_fixed_cost(cost, comp, plan, model, routes=routes)
        results.append(NativeCandidate(cost['ownership'], comp, refined, plan, cost,
                                       profile=tiled_profile, model=model, execution=execution))
    return results


def family_candidates(compilation, sources, profile, model, label, *, counts=DEFAULT_BUCKETS, footers=None,
                      integer_keys=False):
    """Candidates for every bucket count; (candidates, audit) with the refusal reasons."""
    audit, result = [], []
    for count in counts:
        result.extend(candidates(compilation, sources, profile, model, count, label, footers=footers,
                                 integer_keys=integer_keys, audit=audit))
    unique = []
    for item in audit:
        if item not in unique:
            unique.append(item)
    return result, dict(family=FAMILY, exchange_axis=EXCHANGE_AXIS, producer_axis=PRODUCER_AXIS,
                        bucket_counts=list(counts), admitted=len(result), rejections=unique)


def admit(candidate, *, memory_limit_bytes, **_):
    """The family's admission is its metadata bound, computed with the candidate (idempotent)."""
    estimate = candidate.estimate or {}
    nodes = estimate.get('invocations') or []
    fits = bool(nodes) and all(n.get('fits_tier') and n['predicted_memory_bytes'] <= memory_limit_bytes for n in nodes)
    return replace(candidate, estimate={**estimate, 'fits_memory': fits, 'structural_fits_memory': fits,
                                        'admission_mode': 'time_to_key_metadata_bound'})
