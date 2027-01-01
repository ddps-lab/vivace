"""The enumeration estimate (`cost.estimate`, `cost.price_tier`, `exchange_cost`) on stage arrays.

Every function evaluates all nodes of one stage (same interface and actions) at once.
The arithmetic follows the engine's statements in their order; decisions that depend
only on the stage (which operator an action runs, the wire width, the decoder kind,
the reader contract) are taken from the engine on the family's representative node.

Covered: the kernel-row time model with the latency, exchange and five-coefficient
memory options and metadata carrier bounds, for source-reading nodes (one tile, or a
serial bundle of tiles) and merge nodes.  Transitions, co-located joins, witness
rounds, input forms and profile-level physical statistics are outside this slice and
raise `Unsupported`.
"""
from dataclasses import dataclass

import numpy as np

from .engine import engine
from . import terms
from .shape_arrays import ShapeArr, prefix_shapes, group_count


class Unsupported(Exception):
    pass


@dataclass
class StageCost:
    """Per-node results of one stage (arrays over its nodes)."""
    rows: np.ndarray
    bytes: np.ndarray
    support: np.ndarray
    memory: np.ndarray            # predicted_memory_bytes (max of resident bytes and observer envelope)
    resident: np.ndarray          # measured-model resident bytes
    envelope: np.ndarray | None   # observer envelope (None: no observer completion)
    cpu: np.ndarray               # reference_cpu_seconds (tier 5120)
    io: np.ndarray                # predicted_io_seconds
    kernel: tuple                 # five kernel row arrays
    source_read_bytes: np.ndarray
    source_gets: np.ndarray
    decoded: np.ndarray           # exchange_decoded_rows summed over decoder kinds
    serialized: np.ndarray
    kernel_input_rows: np.ndarray  # model.kernel_input_rows(node) of the v5 work
    task_cpu: np.ndarray          # task_cpu_reference_seconds carried by the node
    source_object_cpu: np.ndarray
    extra: dict


class Context:
    """Query-level constants shared by every stage of one condition."""

    def __init__(self, query, model, profile):
        e = engine()
        self.query = query
        self.ops = query.ops
        self.model = model
        self.profile = profile
        self.schemas = e.algebra.infer(query)[0]
        self.physical = e.model_physical.PHYSICAL
        if model.kernel_seconds is None or model.latency_coefficients is None or model.exchange_coefficients is None:
            raise Unsupported('the slice prices the global kernel, latency and exchange model')
        if not model.memory_coefficients or len(model.memory_coefficients) != 5 or model.memory_tiers_mb is None:
            raise Unsupported('five memory coefficients and a tier list are required')
        if model.mechanism_json is not None:
            raise Unsupported('mechanism pricing is outside this slice')
        # 'metadata': operator caps from carrier statistics; 'legacy': the profile-fraction estimate
        self.carrier_metadata = model.carrier_bounds == 'metadata'
        for key in ('physical_statistics', 'source_descriptors', 'monthly_overlap_rows', 'source_endpoint_counts',
                    'node_output_rows', 'point_data_objects', 'witness_fraction',
                    'functional_support_segments_per_group'):
            if profile.get(key):
                raise Unsupported('profile option outside this slice: ' + key)
        # A reference lookup completes where a node owns the whole key scope (planner: COMPLETE) and is
        # priced as an ordinary stage; its output has no shape, so the estimates after it are the
        # legacy ones.  Joins are planned by the join family.
        if any(op.kind == 'aligned_join' for op in query.ops) or query.inputs:
            raise Unsupported('join operators are planned by the join family, not as ordinary stages')
        if profile.get('transition_statistics'):
            raise Unsupported('declared transition statistics (no D1 condition supplies them)')
        self.tiers = np.array(model.memory_tiers_mb, dtype=np.float64)


def tile_profile(ctx, facts):
    """`native_planning.metadata_profile` for descriptor-bound sources (arrays over tiles).

    `facts` holds per tile: owned, decoded, read_bytes, overlap, ep, inside, er, batch_rows.
    """
    profile = ctx.profile
    scanned = facts['decoded']
    owned = facts['owned']
    read_bytes = facts['read_bytes']
    batch = np.minimum(scanned, facts['batch_rows'])
    count = owned * profile.get('row_selectivity', 1)
    # profile['source_metadata_bounds']: per-source caps of records, keys and endpoints (NaN where not supplied)
    nothing = np.full(len(owned), np.nan)
    cap = lambda name, default: np.where(np.isnan(facts.get(name, nothing)), default, facts.get(name, nothing))
    records = np.minimum(owned, cap('bound_records', count))
    count = np.minimum(records, facts['overlap'])
    keys = np.minimum(np.minimum(cap('bound_keys', profile['keys']), facts['stat_keys']), count)
    endpoint_upper = facts['er'] + 2
    return dict(source_bytes=read_bytes, scan_records=scanned, records=count, keys=keys,
                endpoints=np.minimum(cap('bound_endpoints', 2 * count + 2), endpoint_upper),
                resident_rows=np.minimum(batch, count),
                resident_input_bytes=np.minimum(read_bytes, profile.get('reader_cache_bytes', 128 * 1024**2))
                + batch * profile.get('decoded_row_bytes', 64),
                endpoint_upper=endpoint_upper, group_endpoint_upper=facts['ger'] + 2 * facts['stat_groups'],
                owned=owned, overlap=facts['overlap'])


def plain_profile(ctx, facts):
    """`native_planning.metadata_profile` for objects without a storage descriptor or statistics.

    The enumeration estimate knows the object's row count and bytes only: every row may
    be owned, and no key or endpoint count narrows the estimate.
    """
    profile = ctx.profile
    scanned = facts['decoded']
    read_bytes = facts['read_bytes']
    batch = np.minimum(scanned, facts['batch_rows'])
    count = scanned * profile.get('row_selectivity', 1)
    return dict(source_bytes=read_bytes, scan_records=scanned, records=count,
                resident_rows=batch,
                resident_input_bytes=np.minimum(read_bytes, profile.get('reader_cache_bytes', 128 * 1024**2))
                + batch * profile.get('decoded_row_bytes', 64),
                owned=scanned, plain=True)


def carry_profile(ctx, facts, sums, objects):
    """`native_planning.metadata_profile` for tiles over carry objects (arrays over tiles).

    The reader opens every object of the tile: decoded rows, owned rows and read bytes add
    over the objects (`sums`) and each object is one source request.  No statistics step
    narrows the profile (metadata_bounds.source_statistics has no answer for a source with
    carry objects), so the records, keys and endpoints are the profile's per-source caps
    (`source_metadata_bounds`; NaN where the profile supplies none, which leaves the
    estimate's cell-share default in place).
    """
    profile = ctx.profile
    scanned, owned, read_bytes = sums['decoded'], sums['owned'], sums['read_bytes']
    batch = np.minimum(scanned, facts['batch_rows'])
    count = owned * profile.get('row_selectivity', 1)
    nothing = np.full(len(owned), np.nan)
    records = facts.get('bound_records', nothing)
    records = np.minimum(owned, np.where(np.isnan(records), count, records))
    return dict(source_bytes=read_bytes, scan_records=scanned, records=records,
                keys=facts.get('bound_keys', nothing), endpoints=facts.get('bound_endpoints', nothing),
                resident_rows=batch,
                resident_input_bytes=np.minimum(read_bytes, profile.get('reader_cache_bytes', 128 * 1024**2))
                + batch * profile.get('decoded_row_bytes', 64),
                source_gets=objects, owned=owned, plain=True)


def tile_shape(facts, *, keys_cap=None):
    """`carrier_bounds.source_shape` from the footer range statistics (no whole-object cap)."""
    n = facts['overlap']
    shape = ShapeArr(rows=n, endpoints=np.minimum(2 * n, facts['ep'] + 2), keys=np.minimum(n, facts['stat_keys']),
                     groups=np.minimum(n, facts['stat_groups']),
                     group_endpoints=np.minimum(2 * n, facts['gep'] + 2 * facts['stat_groups']),
                     starts=facts['inside'])
    return shape


def carry_shape(parts, tile, count, rows):
    """Shape of tiles that read their key range from several objects: (shape over tiles, tiles with a summed shape).

    `parts` holds the facts of every object of every tile in the tile's window, `tile` the tile of
    each, `rows` the rows of the row groups the reader keeps per tile.  The rows of a tile are the
    union of its objects' rows, so the tile holds at most the sum of what `tile_shape` gives each
    object from the declared histogram of its key range: the declared rows that meet the window,
    and the declared distinct instants of the window plus its two boundaries.  A tile with an
    object that declares no histogram (no `pairs`) keeps the rule without statistics: the kept rows
    and two endpoints per row (structural_memory._Derivation.scope).  The sum is never taken above
    that rule.
    """
    add = lambda v: np.bincount(tile, weights=np.nan_to_num(v), minlength=count)
    declared = np.bincount(tile, weights=~np.isfinite(parts['pairs']), minlength=count) == 0
    part = tile_shape(parts)
    pick = lambda summed, plain: np.where(declared, np.minimum(plain, add(summed)), plain)
    return ShapeArr(rows=pick(part.rows, rows), endpoints=pick(part.endpoints, 2 * rows), keys=pick(part.keys, rows),
                    groups=pick(part.groups, rows), group_endpoints=pick(part.group_endpoints, 2 * rows),
                    starts=pick(part.starts, rows)), declared


def union_shape(shape, starts, *, keys_cap=None, groups=None):
    """`carrier_bounds.union` of the tile shapes of each node (`starts`: first tile of each node).

    `groups`: the distinct declared group values under each node, when every tile declares
    its group values (the union then counts distinct values instead of adding the tiles' counts).
    """
    add = lambda v: np.add.reduceat(v, starts)
    out = ShapeArr(add(shape.rows), add(shape.endpoints), add(shape.keys),
                   add(shape.groups) if groups is None else groups,
                   add(shape.group_endpoints), shape.temporal, add(shape.starts))
    if keys_cap is not None:
        out.keys = np.minimum(out.keys, keys_cap)
    return out


def record_suffix(ops, schemas, node):
    """Whether a merge task runs the rest of its chain in the general executor on records.

    The engine merges the fold states of a task's children in a columnar kernel (fold_merge.try_fold_merge).  When
    the task's first action after MERGE finishes that fold, the columnar finish is taken only where the task emits
    no summary of its own.  A task that goes on to another summary gets the merged rows as records and runs the
    rest of its actions in the general executor, one record at a time.  The time form has no term for that part of
    the chain, so a plan with such a task is no candidate.
    """
    if not node.children:
        return False
    merged = node.children[0].interface.summary
    consumer = next((a for a in node.actions if a.rule != 'MERGE'), None)
    return bool(consumer is not None and merged is not None and consumer.rule == 'FINALIZE' and consumer.summary == merged
                and ops[merged.at].kind in ('fold', 'at', 'reduce') and schemas[merged.end].kind != 'timeline'
                and node.interface.summary is not None)


class StageRule:
    """Stage-level decisions of one (interface, actions) pair, taken from the engine once."""

    def __init__(self, ctx, comp, node, source=None, *, reader=None):
        e = engine()
        query, ops, schemas = ctx.query, ctx.ops, ctx.schemas
        self.node = node
        self.reads = not node.children
        self.actions = node.actions
        self.interface = node.interface
        summary = node.interface.summary
        self.summary = summary
        if any(a.rule in ('WITNESS', 'DEFER') for a in node.actions) or node.interface.deferred:
            raise Unsupported('witness and deferred-gate actions are outside this slice')
        transition = next((a for a in node.actions if a.rule == 'TRANSITION'), None)
        self.transition = None if transition is None else transition.at
        self.transition_fields = 0 if transition is None else len(ops[transition.at].fields)
        # A transition after a gate or an aggregate runs only where the node owns the complete time
        # axis (transitions.boundary_obstacle), so it reads no previous tile; without declared
        # alignment statistics its bound is the same row bound in both cases.
        # `aggregate`: one task priced over the summed profile of several tiles.  The enumeration
        # prices every node over several tiles through its serial refinement instead (bundle_stage).
        self.aggregate = False
        if summary and ops[summary.at].kind != 'rank':
            fields = summary.fields(query)
            self.width = sum(1 if f.startswith('seen_') or f in ('present', 'p') else 8 for f in fields)
        else:
            self.width = 8 * len(schemas[node.interface.prefix].fields)
        self.temporal = schemas[node.interface.prefix].kind == 'timeline'
        self.windows_support = bool(summary and summary.functional and summary.functional.support == 'windows')
        if self.windows_support:
            raise Unsupported('functional window supports are outside this slice')
        self.has_snapshot = any(ops[a.at].kind == 'at' and not a.summary.functional
                                for a in node.actions if a.rule == 'LIFT')
        self.fold_merge = bool(summary and ops[summary.at].kind == 'fold')
        self.fold_by = ops[summary.at].by if self.fold_merge else None
        self.read_only = (not node.children and node.interface.prefix == 0
                          and all(a.rule == 'READ' for a in node.actions))
        if node.children:
            if record_suffix(ops, schemas, node):
                raise Unsupported('a merge task that finishes a fold and continues on records')
            self.decoder = e.exchange_cost.DECODER_KINDS.index(e.exchange_cost.decoder_kind(node, compilation=comp))
            self.observer = e.observer_memory.completes_at_observer(query, node)
            child = node.children[0].interface
            self.child_interface = child
        else:
            self.decoder, self.observer, self.child_interface = None, False, None
        # Reader contract of a source-reading node (source_memory.footprint, leaf_batching).
        if self.aggregate:
            source = None
            self.columns, self.row_width = None, None
            self.selected = self.streaming = self.single = self.partial_at = self.event = False
            self.bound_ranges = self.window_batches = False
            self.select_supported = {}
        if source is not None:
            # The projection, row width and reader contract do not depend on the key range;
            # probing the whole object avoids one manifest lookup per stage.  `reader` is a
            # cached form of the probe (the file catalog keeps it per object and projection).
            self.columns, self.row_width = (reader or reader_probe)(comp, node, source)
            selected = e.leaf_batching.first_partial(comp, node, e.leaf_batching.execution_source(comp, node, source))
            self.selected = selected is not None
            self.streaming = self.selected or e.stream_windows.eligible(comp, node, source)
            self.single = bool(source.get('whole_single_batch')) and source.get('reader_mode') != 'ranges'
            self.partial_at = bool(self.selected and ops[selected[1].at].kind == 'at')
            self.partial_position = selected[1].at if self.selected else None
            self.event_limit = source.get('whole_event_batch_rows', 2097152)
            event = e.leaf_batching.linear_event_lift(comp, node)
            self.event = event is not None and not source.get('prepared_events')
            if self.event:
                self.event_by_all = ops[event.at].by == 'all'
                self.event_row_bytes = e.leaf_batching.event_state_row_bytes(comp, event)
            self.bound_ranges = source.get('read_mode') == 'certified_ranges'
            self.select_supported = {}
            for action in node.actions:
                if action.rule == 'POINTWISE' and ops[action.at].kind == 'select':
                    self.select_supported[action.at] = e.kernel_cardinality.native_select_supported(
                        source, ops[action.at].expression)
            # The reader of a row-local chain that returns key windows (stream_windows.execute without a partial):
            # the source task takes it when no partial lift is selected, the source has no schema adapter and the
            # chain is eligible (native_objects: the dispatch of a source task).  It decodes its objects one after
            # another and keeps the windows of the rows that passed.  A select that does not lower to the native
            # predicate ends that reader (NATIVE_BATCH) and the task reads the whole source instead, so the reader
            # is counted on only when every select of the chain lowers.
            self.window_batches = (not self.selected and not self.single and not source.get('schema_adapter')
                                   and bool(e.stream_windows.eligible(comp, node, source))
                                   and all(self.select_supported.values()))


def schema_origin(source, located=None):
    """Where a reader's column widths come from (source_memory.schema_widths, without opening the footer).

    The engine reads the schema from the object's footer file when that file exists on this
    machine and assumes 16 bytes per projected column otherwise; a probe answer is kept
    under this origin.  `located` is the place the settings name for the record's file (a
    footer container of the run directory); without it the record's own path is asked.
    """
    from pathlib import Path
    if source.get('schema_width_bytes') is not None:
        return 'supplied physical schema'
    if Path(located or source.get('local_path', '')).is_file():
        return 'Parquet footer schema'
    return 'missing schema: 16-byte field assumption'


def reader_probe(comp, node, source):
    """(projected columns, decoded row bytes) of a reader node on one object (source_memory.footprint)."""
    probe = engine().source_memory.footprint(comp, node, probe_source(source), {})
    return tuple(probe['source_loaded_columns']), probe['source_row_width_bytes']


def probe_source(source):
    """A source binding without its key range (stage-level probes read no range-specific fact)."""
    return {**{k: v for k, v in source.items() if k not in ('key_range', 'key_range_manifest', 'key_range_owner',
                                                             'range_statistics')}, 'rows_before_admission': 0}


def _interface_cap(shapes, at_prefix, summary, ops):
    """`carrier_bounds.Bounds.interface`."""
    if summary and summary.functional:
        before = shapes[summary.at]
        return None if before is None else group_count(before, ops[summary.at].by)
    shape = shapes[summary.at + 1] if summary else shapes[at_prefix]
    return None if shape is None else shape.rows


def _actions(ctx, rule, rows, shapes, local_keys, local_points, groups, kernel, *, children,
             native_prefix_rows=None, previous=None, added=None):
    """The action loop of `cost.estimate.visit` (row bounds and kernel rows).

    `previous` holds the left-limit reads of a transition (scan rows, bytes, objects of the
    previous tiles a node does not own); `added` receives the transition's CPU seconds and
    workspace bytes.
    """
    model, ops, schemas = ctx.model, ctx.ops, ctx.schemas
    lifted = bool(children)
    native_open = not children
    for action in rule.actions:
        if action.rule == 'TRANSITION':
            # metadata_bounds.transition_bound without alignment statistics: the event rows are
            # unknown and every row of the previous objects may be a left limit
            scan = previous['scan'] if previous is not None else np.zeros_like(rows)
            width = 32 + 16 * rule.transition_fields
            comparisons = rows * np.maximum(1., np.log2(np.maximum(2., rows)))
            added['cpu'] = added.get('cpu', 0.) + (scan * model.kernel_seconds[0]
                                                   + comparisons * model.scalar_row_seconds)
            added['memory'] = added.get('memory', 0.) + scan * 64 * 3 + rows * width + 3 * (scan * width)
        in_query = action.at < len(ops)
        kind = ops[action.at].kind if in_query else None
        if in_query:
            cpu_rows = np.minimum(rows, native_prefix_rows) if native_open else rows
            if action.rule in ('LIFT', 'COMPLETE', 'APPLY', 'POINTWISE'):
                family = 2 if kind == 'fold' else 4 if kind in ('reduce', 'rank') else 1
                kernel[family] = kernel[family] + cpu_rows
            elif action.rule == 'FINALIZE':
                kernel[4] = kernel[4] + rows
        if action.rule == 'LIFT':
            lifted = True
            op = ops[action.at]
            before = rows
            if op.kind == 'rank':
                rows = np.minimum(rows, op.k * (local_points if schemas[action.at].kind == 'timeline' else 1))
            else:
                ng = local_keys if op.by == 'key' else (groups if op.by == 'group' else 1)
                rows = ng * (local_points if op.kind == 'at' and not action.summary.functional else 1)
                if op.kind == 'at' and not action.summary.functional:
                    rows = np.minimum(rows, 2 * before + ng)
                rows = rows + np.zeros_like(before)
        elif action.rule in ('FINALIZE', 'POINTWISE'):
            if children and action.rule == 'FINALIZE' and kind == 'fold':
                by = ops[action.at].by
                rows = np.minimum(rows, local_keys if by == 'key' else groups if by == 'group' else 1)
        if shapes and in_query:
            cap = None
            if action.rule == 'LIFT':
                cap = _interface_cap(shapes, action.summary.end, action.summary, ops)
            elif action.rule == 'FINALIZE':
                shape = shapes[action.summary.end]
                cap = None if shape is None else shape.rows
            elif action.rule in ('POINTWISE', 'COMPLETE', 'TRANSITION'):
                shape = shapes[action.at + 1]
                cap = None if shape is None else shape.rows
            if cap is not None:
                expands = kind in ('rank', 'at', 'fold', 'reduce')
                rows = cap + np.zeros_like(rows) if expands else np.minimum(rows, cap)
        if native_open:
            supported = action.rule in ('READ', 'POINTWISE')
            if action.rule == 'POINTWISE':
                if kind == 'select':
                    supported = rule.select_supported.get(action.at, False)
                elif kind != 'project':
                    supported = False
            if supported:
                native_prefix_rows = np.minimum(native_prefix_rows, rows)
            else:
                native_open = False
    return rows, native_prefix_rows


def _price(ctx, rule, *, rows, output, support, resident, cpu, seconds, source_object_seconds, envelope,
           read_bytes, decoded, outgoing, local_exchange, internal_task_cpu=None, internal_object_cpu=None,
           bundle=False):
    """`price_tier` then `price_exchange` (reference CPU, I/O seconds, memory)."""
    model = ctx.model
    task = model.task_cpu_seconds or 0.
    if model.task_cpu_seconds is not None:
        delta = model.task_cpu_seconds - (internal_task_cpu if internal_task_cpu is not None else 0)
        cpu = cpu + delta
        seconds = seconds + delta
    if model.source_object_cpu:
        internal = internal_object_cpu if internal_object_cpu is not None else 0.
        cpu = cpu + (source_object_seconds - internal)
        seconds = seconds + (-internal)
    bundle_cpu = np.zeros_like(rows)
    if model.bundle_output_row_seconds is not None:
        bundle_cpu = rows * model.bundle_output_row_seconds if bundle else np.zeros_like(rows)
        cpu = cpu + bundle_cpu
        seconds = seconds + bundle_cpu
    io = seconds - cpu
    memory = resident if envelope is None else np.maximum(resident, envelope)
    byte_s, encode_s, *decode_s = model.exchange_coefficients
    if local_exchange:
        write = np.zeros_like(rows)
        serialized = np.zeros_like(rows)
        read = np.zeros_like(rows)
        codec = np.zeros_like(rows)
        decoded_sum = np.zeros_like(rows)
    else:
        write = output if outgoing else np.zeros_like(rows)
        serialized = rows + support if outgoing else np.zeros_like(rows)
        read = read_bytes if read_bytes is not None else np.zeros_like(rows)
        codec = serialized * encode_s
        decoded_sum = np.zeros_like(rows)
        if decoded is not None:
            codec = codec + decoded * decode_s[rule.decoder]
            decoded_sum = decoded
    transfer = read + write
    total = cpu + io
    seconds = total - transfer / model.object_bytes_per_second + transfer * byte_s + codec
    cpu = cpu + codec
    io = seconds - cpu
    return dict(memory=memory, cpu=cpu, io=io, serialized=serialized, decoded=decoded_sum,
                task_cpu=np.full_like(rows, task, dtype=np.float64), bundle_cpu=bundle_cpu)


def _frame_rows(rule, tiles):
    """Rows retained by a whole-frame read, including every carry object.

    A leading key filter can exclude whole row groups even when a later
    operator (e.g. reference lookup) has no structural output bound. Keep
    the separate batch, output, and endpoint workspace charges unchanged.
    Transitions can also read a predecessor outside the filtered window.
    """
    rows = tiles.get('decoded_objects', tiles['decoded'])
    if rule.bound_ranges and rule.transition is None and 'cohort_rows' in tiles:
        bound = tiles['cohort_rows']
        return np.where(np.isfinite(bound) & (bound >= 0), np.minimum(rows, bound), rows)
    return rows


def leaf_stage(ctx, rule, tiles, profile_arrays, shape, span, *, fractions, outgoing=True, local_exchange=False,
               previous=None):
    """Source-reading nodes.  `tiles` are the per-node tile facts, `span` the request profile.

    One source object per node, or (`rule.aggregate`, a transition over several tiles) the
    summed profile of the node's tiles.  `previous` holds the left-limit reads of a
    transition: scan rows, bytes and objects of the previous tiles outside the node.
    """
    model, ops, schemas, p = ctx.model, ctx.ops, ctx.schemas, ctx.profile
    sp = profile_arrays
    plain = shape is None
    if plain:
        # no carrier statistics for the object: the estimate scales the profile by the node's cell share
        key_fraction, time_fraction = fractions
        shapes = [None] * (len(ops) + 1)
        rows = sp['records']
        local_keys = np.maximum(1, p['keys'] * key_fraction) + np.zeros_like(rows)
        local_points = np.maximum(1, (p['endpoints'] - 1) * time_fraction) + np.zeros_like(rows)
        # per-source caps of the profile replace the cell-share defaults where they are supplied
        if 'keys' in sp:
            local_keys = np.where(np.isnan(sp['keys']), local_keys, sp['keys'])
        if 'endpoints' in sp:
            local_points = np.where(np.isnan(sp['endpoints']), local_points, sp['endpoints'])
        local_keys = np.minimum(local_keys, np.maximum(1, rows))
        resident_rows = sp['resident_rows']
    else:
        shapes = prefix_shapes(shape, ctx.query)
        rows = shape.rows
        local_keys = np.minimum(shape.keys, np.maximum(1, rows))
        local_points = shape.endpoints
        resident_rows = np.minimum(sp['resident_rows'], shape.rows)
    row_width = tiles['row_width'] if tiles is not None and 'row_width' in tiles else rule.row_width
    source_rows = rows
    scan = sp['scan_records']
    zero = np.zeros_like(rows)
    kernel = [scan + zero, zero, zero, zero, zero]
    incoming = sp['source_bytes']
    added = {}
    rows, native_rows = _actions(ctx, rule, rows, shapes, local_keys, local_points, p['groups'], kernel,
                                 children=False, native_prefix_rows=rows, previous=previous, added=added)
    kernel[0] = np.minimum(kernel[0], native_rows)
    cap = _interface_cap(shapes, rule.interface.prefix, rule.summary, ops)
    if cap is not None:
        rows = np.minimum(rows, cap)
    output = 512 + rows * (rule.width + (16 if rule.temporal else 8))
    support = zero
    # Memory (resident inputs, output buffers, source workspace and materialization).
    input_memory = sp['resident_input_bytes'] * 3
    # source_memory.footprint (one bound source object; a node over several tiles has none)
    if rule.aggregate:
        load_rows = zero
        source_load_bytes = zero
        workspace_rows = None
    else:
        load_rows = tiles['decoded']
        contract_kernel = load_rows
        if rule.selected:
            resident = load_rows if rule.single else np.minimum(load_rows, tiles['batch_rows'])
            contract_kernel = resident
            if rule.single and rule.partial_at:
                contract_kernel = np.minimum(load_rows, rule.event_limit)
        owned_upper = tiles['owned'] if plain else np.minimum(tiles['owned'], tiles['overlap'])
        contract_kernel = np.minimum(contract_kernel, owned_upper)
        # Charge one batch for the streaming paths. Other readers retain a frame.
        if rule.selected:
            load_rows = held_rows = resident
        elif rule.streaming:
            load_rows = held_rows = np.minimum(load_rows, tiles['batch_rows'])
        else:
            held_rows = _frame_rows(rule, tiles)
        source_load_bytes = held_rows * row_width
        workspace_rows = contract_kernel if (rule.event or rule.selected) else None
    source_workspace = (workspace_rows if workspace_rows is not None else resident_rows) * (320 if rule.has_snapshot else 160)
    event_buffers = None
    event_rows = None
    if not rule.aggregate and rule.event:
        if plain:
            event_rows = 2 * owned_upper + (2 if rule.event_by_all else 0)
        else:
            field = sp['endpoint_upper'] if rule.event_by_all else sp['group_endpoint_upper']
            event_rows = np.minimum(2 * owned_upper, field) + (2 if rule.event_by_all else 0)
        event_buffers = 3 * event_rows * rule.event_row_bytes
    a, b, c, d, f = model.memory_coefficients
    resident_bytes = model.base_memory_bytes + input_memory * a + output * 3 * b + source_workspace * c
    resident_bytes = resident_bytes + (0. + source_load_bytes * f + (event_buffers * b if event_buffers is not None else 0))
    # Time: kernel rows, request geometry of the bound range reader, source-open seconds.
    cpu = sum(n * c_ for n, c_ in zip(kernel, model.kernel_seconds))
    io_bytes = incoming + output + 0
    if span is not None:
        gets, waves, request_bytes, critical, objects = span
        seconds = cpu + io_bytes / model.object_bytes_per_second + gets * model.object_request_seconds
        seconds = seconds + (terms.read_seconds(waves, critical, ctx.physical)
                             - incoming / model.object_bytes_per_second - gets * model.object_request_seconds)
        source_read_bytes = request_bytes
    else:
        gets = sp['source_gets'] + zero if 'source_gets' in sp else np.ones_like(rows)
        objects = gets
        seconds = cpu + io_bytes / model.object_bytes_per_second + gets * model.object_request_seconds
        source_read_bytes = incoming
    source_object_seconds = (objects + 0) * model.latency_coefficients[0]
    seconds = seconds + source_object_seconds
    if added:
        # the transition's sort proxy and workspace, and the previous tiles it reads for left limits
        extra_bytes = previous['bytes'] if previous is not None else zero
        extra_gets = previous['gets'] if previous is not None else zero
        cpu = cpu + added['cpu']
        resident_bytes = resident_bytes + added['memory']
        seconds = seconds + (added['cpu'] + extra_bytes / model.object_bytes_per_second
                             + extra_gets * model.object_request_seconds) + extra_gets * model.latency_coefficients[0]
        source_read_bytes = source_read_bytes + extra_bytes
        gets = gets + extra_gets
    priced = _price(ctx, rule, rows=rows, output=output, support=support, resident=resident_bytes, cpu=cpu,
                    seconds=seconds, source_object_seconds=source_object_seconds, envelope=None,
                    read_bytes=None, decoded=None, outgoing=outgoing, local_exchange=local_exchange)
    return StageCost(rows=rows, bytes=output, support=support, memory=priced['memory'], resident=resident_bytes,
                     envelope=None,
                     cpu=priced['cpu'], io=priced['io'], kernel=tuple(kernel), source_read_bytes=source_read_bytes,
                     source_gets=gets + zero, decoded=priced['decoded'], serialized=priced['serialized'],
                     kernel_input_rows=_kernel_input(native_rows, source_rows, source_rows, load_rows),
                     task_cpu=priced['task_cpu'], source_object_cpu=source_object_seconds + zero,
                     extra=dict(source_rows=source_rows, native_rows=native_rows, load_rows=load_rows,
                                recorded_zero_input=(native_rows <= 0) & (source_rows <= 0),
                                event_rows=event_rows,
                                batch_enforced=not rule.aggregate and rule.selected and not rule.single,
                                input_buffers=input_memory))


def _kernel_input(native, source_input, operator_input, loaded):
    """model.kernel_input_rows: the first positive of the three ledger fields, else the loaded rows."""
    return np.where(native > 0, native, np.where(source_input > 0, source_input,
                    np.where(operator_input > 0, operator_input, np.maximum(loaded, 0))))


def merge_stage(ctx, rule, child, starts, counts, shape, *, fractions, is_root, child_memory_max=None,
                local_exchange=False, output_exchange=False):
    """Merge nodes: `child` is the children's StageCost, `starts` the first child of each node."""
    model, ops, schemas, p = ctx.model, ctx.ops, ctx.schemas, ctx.profile
    add = lambda v: np.add.reduceat(v, starts)
    rows = add(child.rows)
    incoming = add(child.bytes)
    support_in = add(child.support)
    key_fraction, time_fraction = fractions
    local_keys = np.maximum(1, p['keys'] * key_fraction)
    local_points = np.maximum(1, (p['endpoints'] - 1) * time_fraction)
    shapes = prefix_shapes(shape, ctx.query) if shape is not None else None
    local_keys = np.minimum(local_keys, np.maximum(1, rows))
    zero = np.zeros_like(rows)
    kernel = [zero, zero, zero, zero, rows + support_in]
    cpu_input_rows = rows + support_in
    if shapes and rule.child_interface.summary:
        cap = _interface_cap(shapes, rule.child_interface.prefix, rule.child_interface.summary, ops)
        if cap is not None:
            rows = np.minimum(rows, cap)
    envelope = None
    active_rows = rows
    added = {}
    rows, _ = _actions(ctx, rule, rows, shapes, local_keys, local_points, p['groups'], kernel, children=True,
                       added=added)
    if shapes:
        cap = _interface_cap(shapes, rule.interface.prefix, rule.summary, ops)
        if cap is not None:
            rows = np.minimum(rows, cap)
    if rule.fold_merge:
        rows = np.minimum(rows, local_keys if rule.fold_by == 'key' else p['groups'] if rule.fold_by == 'group' else 1)
    output = 512 + rows * (rule.width + (16 if rule.temporal else 8))
    support = zero
    a, b, c, d, f = model.memory_coefficients
    input_memory = incoming * model.merge_buffer_copies
    resident = model.base_memory_bytes + input_memory * a + output * 3 * b + 0 * c
    # try_fold_merge keeps the child frames while turning each merged full
    # fold state into a Record. A later filter or rank can make the output
    # tiny without reducing this workspace. Both direct and bundle merges
    # enter here. The observation decoder can finish in columns.
    partial = rule.child_interface.summary
    if (partial is not None and partial.representation == 'full' and ops[partial.at].kind == 'fold'):
        groups = np.minimum(active_rows, 1) if ops[partial.at].by == 'all' else active_rows
        resident = resident + groups * engine().structural_memory.KERNEL_BYTES['merge']
    if rule.observer:
        e = engine()
        if model.observer_decode not in e.observer_memory.OBSERVER_BYTES_PER_ROW:
            # the cost model of a source set registered without an observer decode (the monthly files) has no
            # price for an observer stage: the plan is left out
            raise Unsupported('an observer stage under a cost model without an observer decode')
        per_row = e.observer_memory.OBSERVER_BYTES_PER_ROW[model.observer_decode]
        fused = bool(model.fused_root and is_root)
        if child_memory_max is None:
            child_memory_max = np.maximum.reduceat(child.memory, starts)
        retained = (e.observer_memory.FUSED_RETAINED_FRACTION * np.maximum(0., child_memory_max - model.base_memory_bytes)
                    if fused else 0.)
        envelope = model.base_memory_bytes + retained + per_row * active_rows
    cpu = sum(n * c_ for n, c_ in zip(kernel, model.kernel_seconds))
    io_bytes = incoming + output + 0
    seconds = cpu + io_bytes / model.object_bytes_per_second + counts * model.object_request_seconds
    source_object_seconds = zero
    seconds = seconds + source_object_seconds
    if added:
        cpu = cpu + added['cpu']
        resident = resident + added['memory']
        seconds = seconds + added['cpu']
    outgoing = (not is_root) or output_exchange
    priced = _price(ctx, rule, rows=rows, output=output, support=support, resident=resident, cpu=cpu,
                    seconds=seconds, source_object_seconds=source_object_seconds, envelope=envelope,
                    read_bytes=incoming, decoded=add(child.rows + child.support), outgoing=outgoing,
                    local_exchange=local_exchange)
    return StageCost(rows=rows, bytes=output, support=support, memory=priced['memory'], resident=resident,
                     envelope=envelope,
                     cpu=priced['cpu'], io=priced['io'], kernel=tuple(kernel), source_read_bytes=zero,
                     source_gets=zero, decoded=priced['decoded'], serialized=priced['serialized'],
                     kernel_input_rows=_kernel_input(zero, zero, cpu_input_rows, zero),
                     task_cpu=priced['task_cpu'], source_object_cpu=zero, extra=dict(input_buffers=input_memory))


def required_bytes(ctx, cost):
    """`price_tier`: fixed runtime floor plus safety factor on the rest; an observer envelope is a floor."""
    model = ctx.model
    base = cost.resident
    fixed = np.minimum(model.base_memory_bytes, base)
    needed = fixed + (base - fixed) * model.memory_safety_factor
    if cost.envelope is not None:
        needed = np.maximum(needed, cost.envelope)
    return needed


def minimum_tier(ctx, needed):
    """Smallest tier holding `needed`; (tier, fits) with the largest tier for an infeasible node."""
    limits = ctx.tiers * 1024**2
    index = np.searchsorted(limits, needed, side='left')
    fits = index < len(limits)
    return ctx.tiers[np.minimum(index, len(limits) - 1)], fits


def bundle_stage(ctx, leaf_rule, root_rule, leaves, starts, counts, shape, object_bytes, *, fractions, outgoing,
                 gets=None):
    """`native_planning.bundle_estimate`: one task reads its tiles serially (internal leaves, internal root).

    `leaves` is the internal leaf stage in the bundles' read order (priced with local
    exchange), `starts` the first tile of each bundle and `object_bytes` the summed
    whole-object bytes of each bundle's sources.  `gets` is the number of source objects
    of each bundle when a tile reads several (default: one per tile).
    """
    model = ctx.model
    add = lambda v: np.add.reduceat(v, starts)
    root = merge_stage(ctx, root_rule, leaves, starts, counts, shape, fractions=fractions, is_root=True,
                       local_exchange=True)
    gets = counts if gets is None else gets
    cpu = add(leaves.cpu) + root.cpu
    source_bytes = object_bytes
    final_buffers = 3 * model.memory_coefficients[1] * root.bytes
    resident = np.maximum(np.maximum(np.maximum.reduceat(leaves.memory, starts), root.memory),
                          model.base_memory_bytes + final_buffers)
    kernel = tuple(add(a + np.zeros_like(leaves.rows)) + b for a, b in zip(leaves.kernel, root.kernel))
    io_bytes = source_bytes + root.bytes
    seconds = cpu + io_bytes / model.object_bytes_per_second + gets * model.object_request_seconds
    source_object_seconds = gets * model.latency_coefficients[0]
    seconds = seconds + source_object_seconds
    priced = _price(ctx, root_rule, rows=root.rows, output=root.bytes, support=root.support, resident=resident,
                    cpu=cpu, seconds=seconds, source_object_seconds=source_object_seconds, envelope=None,
                    read_bytes=None, decoded=None, outgoing=outgoing, local_exchange=False,
                    internal_task_cpu=add(leaves.task_cpu) + root.task_cpu,
                    internal_object_cpu=add(leaves.source_object_cpu) + root.source_object_cpu, bundle=True)
    source_input = add(leaves.extra['source_rows'])
    operator_input = source_input + root.kernel_input_rows
    zero = np.zeros_like(root.rows)
    return StageCost(rows=root.rows, bytes=root.bytes, support=root.support, memory=priced['memory'],
                     resident=resident, envelope=None, cpu=priced['cpu'], io=priced['io'], kernel=kernel,
                     source_read_bytes=source_bytes + zero, source_gets=gets + zero, decoded=priced['decoded'],
                     serialized=priced['serialized'],
                     kernel_input_rows=np.where(source_input > 0, source_input, operator_input),
                     task_cpu=priced['task_cpu'], source_object_cpu=source_object_seconds + zero,
                     extra=dict(internal_leaves=leaves, internal_root=root,
                                recorded_zero_input=(source_input <= 0) & (operator_input <= 0)))
