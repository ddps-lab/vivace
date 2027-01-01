"""Read a leaf in bounded batches under its ownership, ordering and state requirements. The reader
checks the physical key order as it consumes the source."""
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import polars as pl

from .algebra import NotAdmitted
from .ordering_statistics import KEY_ORDER, KEY_TIME_ORDER, KeyOrderGuard


@dataclass
class PublishedReady:
    reference: dict
    rows: int


def ordering_contract(compilation, node, source, *, selected=None):
    """Return the ordering contract for a bounded leaf or the reason it cannot use one."""
    from .key_ranges import range_descriptor
    if compilation.layout.key_range_ownership is not None and range_descriptor(source, source) is not None:
        return KEY_ORDER, None
    if source.get('schema_adapter'):
        return None, 'adapted_original_requires_key_range_ownership'
    return (KEY_ORDER if selected is not None else KEY_TIME_ORDER), None


def eligibility(compilation, node, source):
    if source.get('from_column', 'From') != 'From' or source.get('to_column', 'To') != 'To':
        return 'requires_native_From_To_columns'
    if (node.children or len(node.sources) != 1 or compilation.query.inputs
            or source.get('carry_sources') or source.get('prepared_events')):
        return 'requires_single_interval_source'
    rules = [a.rule for a in node.actions]
    if not rules or rules[0] != 'READ' or any(r not in ('READ', 'DEFER', 'POINTWISE') for r in rules[1:]):
        return 'requires_READ_DEFER_POINTWISE_chain'
    if (node.interface.summary is not None
            or compilation.analysis.live[node.interface.prefix] != frozenset({'key'})):
        return 'requires_temporal_key_windows'
    for a in node.actions[1:]:
        op = compilation.query.ops[a.at]
        if a.rule == 'DEFER' and (op.kind != 'gate' or op.by not in ('key', 'all')):
            return 'unsupported_deferred_identity'
        if a.rule == 'POINTWISE' and op.kind not in ('select', 'project'):
            return 'unsupported_pointwise_operator'
    return None


def batch_lift(compilation, node, source):
    """A bag-compatible first aggregate, before any completion-dependent step."""
    from .algebra import AGGREGATE_CONTRACTS
    if (node.children or len(node.sources) != 1 or compilation.query.inputs
            or source.get('carry_sources') or source.get('prepared_events')
            or source.get('from_column', 'From') != 'From' or source.get('to_column', 'To') != 'To'):
        return None
    gates = []
    for index, action in enumerate(node.actions):
        if action.rule == 'LIFT':
            op = compilation.query.ops[action.at]
            if (op.kind in ('at', 'fold') and op.aggregate in AGGREGATE_CONTRACTS
                    and not action.summary.functional
                    and (not gates or op.kind == 'fold' and op.by == 'key'
                         and node.interface.summary is not None and node.interface.summary != action.summary)):
                return index, action
            return None
        if action.rule == 'COMPLETE':
            op = compilation.query.ops[action.at]
            if op.kind == 'gate' and op.by == 'key':
                gates.append(action.at)
                continue
        if action.rule not in ('READ', 'POINTWISE'):
            return None
    return None


def _defer_key_gates(compilation, node):
    """A key-preserving local prefix can delay its complete key gate to a seam."""
    gates = tuple(a.at for a in node.actions if a.rule == 'COMPLETE'
                  and compilation.query.ops[a.at].kind == 'gate'
                  and compilation.query.ops[a.at].by == 'key')
    return replace(node, actions=tuple(replace(a, rule='DEFER') if a.rule == 'COMPLETE' and a.at in gates
                                      else a for a in node.actions),
                   interface=replace(node.interface, deferred=tuple(sorted(set(node.interface.deferred) | set(gates))))), gates


def _compact_events(accumulator):
    """Reduce every incoming event run before the next input batch is decoded.

    Additive coordinates share the existing exact scale/bound checks; ordered
    atoms use the registered range extrema law, never signed subtraction.
    """
    if len(accumulator.frames) < 2:
        for f in accumulator.frames:
            f['events'] = _own_groups(f['events'])
            if f.get('extrema') is not None:
                f['extrema'] = _own_groups(f['extrema'])
        return
    events, projection, scales, working, time_scale, spans, by = accumulator._summed_events()
    extrema = None
    if projection.atoms:
        from .extrema import extrema_rows
        extrema = extrema_rows(events, list(projection.atoms))
        events = events.drop(*projection.atoms)
    accumulator.frames = [dict(kind='at_events', events=_own_groups(events), projection=projection,
        scales=scales, working=working, time_scale=time_scale, spans=spans, by=by,
        extrema=_own_groups(extrema) if extrema is not None else None)]


def _own_groups(frame):
    """Reduced identities must not retain every source batch's StringViews."""
    return frame.with_columns(pl.Series('_g', frame['_g'].to_list(), dtype=pl.String))


class _EventRuns:
    """Binary reduced runs keep merge work logarithmic in the batch count.

    Retained runs share the explicit state reserve. Every merge uses the same
    registered coordinate/extrema laws as the one-run accumulator, and no
    completion-dependent continuation runs until finish() has joined all runs.
    """
    def __init__(self, accumulator):
        self.accumulator = accumulator
        self.levels = []
        self.merges = self.input_rows = self.peak_runs = 0

    def merge(self, left, right):
        self.merges += 1
        self.input_rows += left['events'].height + right['events'].height
        self.accumulator.frames = [left, right]
        _compact_events(self.accumulator)
        return self.accumulator.frames.pop()

    def add(self):
        if not self.accumulator.frames:
            return
        _compact_events(self.accumulator)
        run = self.accumulator.frames.pop()
        level = 0
        while level < len(self.levels) and self.levels[level] is not None:
            run = self.merge(self.levels[level], run)
            self.levels[level] = None
            level += 1
        if level == len(self.levels):
            self.levels.append(run)
        else:
            self.levels[level] = run
        self.peak_runs = max(self.peak_runs, sum(r is not None for r in self.levels))

    def state_bytes(self):
        return sum(f['events'].estimated_size() + (f['extrema'].estimated_size()
                   if f.get('extrema') is not None else 0) for f in self.levels if f is not None)

    def finish(self):
        merged = None
        for i, run in enumerate(self.levels):
            if run is not None:
                merged = run if merged is None else self.merge(merged, run)
                self.levels[i] = None
        self.accumulator.frames = [merged] if merged is not None else []


def _compact_moments(accumulator):
    """The registered add/min/max moment laws at common exact scales."""
    from math import lcm
    from .algebra import STATE_COMPONENTS
    frames = accumulator.frames
    if len(frames) < 2:
        for f in frames:
            f['frame'] = _own_groups(f['frame'])
        return
    first = frames[0]
    if any(any(f[k] != first[k] for k in ('by', 'moments', 'order')) for f in frames):
        raise NotAdmitted('STATE_SCHEMA', 'Chunk moment layouts differ')
    value = lcm(*(f['value_scale'] for f in frames))
    weight = lcm(*(f['weight_scale'] for f in frames))
    def scales(v, w):
        return dict(s=v*w, q=v*v*w, n=w, rows=w, lo=v, hi=v)
    common = scales(value, weight)
    columns = [*first['moments'], *first['order']]
    parts = []
    for f in frames:
        own = scales(f['value_scale'], f['weight_scale'])
        expressions = []
        for name in columns:
            factor = common[name] // own[name]
            series = f['frame'][name]
            bound = max(abs(int(series.min() or 0)), abs(int(series.max() or 0)))
            if factor >= 2**126 or bound * factor >= 2**126:
                raise NotAdmitted('ARITHMETIC_BOUND', 'Chunk moment rescaling exceeds Int128')
            expressions.append((pl.col(name).cast(pl.Int128) * pl.lit(factor, dtype=pl.Int128)).alias(name))
        parts.append(f['frame'].select(pl.col('_g').cast(pl.String), *expressions))
    table = pl.concat(parts)
    laws = {c.moment: c.merge for c in STATE_COMPONENTS.values()}
    for name in first['moments']:
        if table.height * max(abs(int(table[name].min() or 0)), abs(int(table[name].max() or 0))) >= 2**126:
            raise NotAdmitted('ARITHMETIC_BOUND', 'Chunk moment sum exceeds Int128')
    merged = table.group_by('_g').agg(
        (pl.col(n).sum() if laws[n] == 'add' else pl.col(n).min()
         if laws[n] == 'min' else pl.col(n).max()).alias(n) for n in columns)
    accumulator.frames = [{**first, 'frame': _own_groups(merged), 'value_scale': value, 'weight_scale': weight}]


class _KeyFold:
    """Complete a native key only after its last chunk; keep one key's moments.

    The continuation produces a global reduce/rank partial, merged with the
    same registered law as ordinary partial messages. It never sees a key's
    per-chunk mean or rank as a completed input value.
    """
    def __init__(self, compilation, node, selected):
        from .algebra import infer
        self.compilation, self.node, self.selected = compilation, node, selected
        self.schemas = infer(compilation.query)[0]
        self.records = []
        self.witnesses = {a.at: set() for a in node.actions[:selected[0]] if a.rule == 'COMPLETE'}

    def state_bytes(self):
        from fractions import Fraction
        def size(value):
            own = sys.getsizeof(value)
            if isinstance(value, dict):
                return own + sum(size(k) + size(v) for k, v in value.items())
            if isinstance(value, (tuple, list, set, frozenset)):
                return own + sum(map(size, value))
            if isinstance(value, Fraction):
                return own + sys.getsizeof(value.numerator) + sys.getsizeof(value.denominator)
            return own
        return size(self.witnesses) + size(self.records) + sum(sys.getsizeof(r) + size(r.data) for r in self.records)

    def consume(self, accumulator, last_key):
        from .scalar_kernels import try_fold
        from .codec import decode_records
        from .kernels import merge_partial
        from .ready_merge import ColumnarReady
        if not accumulator.frames:
            self.witnesses = {at: found & {last_key} for at, found in self.witnesses.items()}
            return
        f = accumulator.frames[0]
        table = f['frame']
        carry = table.filter(pl.col('_g') == last_key) if last_key is not None else table.head(0)
        complete = table.filter(pl.col('_g') != last_key) if last_key is not None else table
        for found in self.witnesses.values():
            complete = complete.filter(pl.col('_g').is_in(sorted(found)))
        self.witnesses = {at: found & {last_key} for at, found in self.witnesses.items()}
        # Copy scalars so the one-key carry cannot retain a source StringView.
        carry = pl.DataFrame(carry.rows(), schema=carry.schema, orient='row')
        accumulator.frames = [{**f, 'frame': carry}] if carry.height else []
        if not complete.height:
            return
        ready = try_fold(self.compilation, self.node, self.selected[0], complete,
                         f['value_scale'], f['weight_scale'])
        if not isinstance(ready, ColumnarReady):
            raise NotAdmitted('CHUNK_KERNEL', 'Completed key needs an exact columnar scalar continuation')
        incoming = decode_records(ready.table, ready.description)
        self.records = merge_partial(self.compilation.query, self.node.interface.summary,
                                     [*self.records, *incoming], self.schemas)

    def finish(self, accumulator):
        from .kernels import Message, query_id
        self.consume(accumulator, None)
        if not self.records:
            return accumulator.finish(columnar_ready=True)
        return Message(self.node.node, self.node.cells, query_id(self.compilation.query),
                       self.compilation.layout.snapshot, self.node.interface, self.records)


def _finish_batch_state(accumulator):
    """Finalize only after all required contributions have merged."""
    from .ready_merge import ColumnarReady
    comp, node = accumulator.compilation, accumulator.node
    op = comp.query.ops[accumulator.summary.at]
    if not accumulator.frames:
        # Construct the registered empty state; no raw rows enter this path.
        return accumulator.finish(columnar_ready=True)
    if op.kind == 'fold':
        from .scalar_kernels import try_fold
        f = accumulator.frames[0]
        result = try_fold(comp, node, accumulator.index, f['frame'], f['value_scale'], f['weight_scale'])
    else:
        remaining = node.actions[accumulator.index + 1:]
        if not remaining:
            return accumulator._merged_event_state()
        if remaining[0].rule != 'FINALIZE' or remaining[0].summary != accumulator.summary:
            raise NotAdmitted('CHUNK_KERNEL', 'Unsupported continuation of a chunked at state')
        from .projected_events import sweep_events, projected_active_frame
        from .scalar_kernels import _complete_scope
        from .fast import _plain_at_ready, try_leaf
        from .partial_columnar import decode_observer
        _complete_scope(comp, node, accumulator.summary)
        events, projection, scales, working, time_scale, spans, by = accumulator._summed_events()
        active = sweep_events(events, projection, scales, working, time_scale, spans, by, records=False)
        active, bounds = projected_active_frame(active, projection, scales)
        if accumulator.summary.observation is None:
            table, header = _plain_at_ready(comp, accumulator.summary, active, scales, time_scale)
        else:
            table, header = decode_observer(comp, accumulator.summary, active, scales, time_scale, bounds)
        result = (try_leaf(comp, replace(node, actions=remaining[1:]), table, header,
                           initial_prefix=accumulator.summary.end, columnar_ready=True)
                  if remaining[1:] else ColumnarReady(table, header['records']))
    if not isinstance(result, ColumnarReady):
        raise NotAdmitted('CHUNK_KERNEL', 'Chunk completion needs an exact columnar continuation')
    return result


def _open_batch_source(compilation, node, task, store, options):
    from vivace.core.config import resolve_dataset_spec
    from .native_objects import validate_source_task
    from .native_dependencies import ensure_arrow
    from .native_range import open_parquet_object, selected_keys
    from .structural_memory import chunk_memory_contract
    source = task['inputs'][0]
    memory = chunk_memory_contract(task.get('memory_mb', 5120),
        [compilation.query.ops[a.at].kind for a in node.actions if a.rule not in ('READ', 'FINALIZE')],
        max_chunk_rows=options.get('max_chunk_rows'))
    validate_source_task(compilation, node, source)
    dataset = resolve_dataset_spec(source['dataset'])
    if tuple(source['pk_columns']) != dataset.pk_columns:
        raise NotAdmitted('NATIVE_SCHEMA', 'Primary key differs from native dataset')
    client = getattr(store, 'client', None)
    measured = ensure_arrow(client)
    needed = [source.get('extra_columns', {}).get(n, n)
              for n in compilation.analysis.live[0] - {'key', 'group', 'value'}]
    columns = list(dict.fromkeys([*dataset.pk_columns, 'From', 'To', source['group_column'],
        source['value_column'], *needed, *dataset.sentinel_columns, 'Ceased']))
    keys = selected_keys(compilation.query)
    handle = open_parquet_object(source, {**source, 'hedge': False}, client=client,
        columns=columns, keys=keys, start_transfer=False, pipelined_prefetch=False)
    return handle, dataset, keys, memory, measured


def execute_batches(compilation, node, task, store, options, contract, selected):
    """Read a footer-bound source once; retain reduced states, never input frames."""
    from .stream_windows import iter_bounded_batches
    from .stream_partials import PartialAccumulator
    from .fast import try_leaf
    from .original_scd2 import raw_key_columns
    source, client = task['inputs'][0], getattr(store, 'client', None)
    guard = KeyOrderGuard(raw_key_columns(source))
    accumulator = PartialAccumulator(compilation, node, selected)
    op = compilation.query.ops[selected[1].at]
    event_runs = _EventRuns(accumulator) if op.kind == 'at' else None
    key_fold = (_KeyFold(compilation, node, selected)
                if op.kind == 'fold' and op.by == 'key' and node.interface.summary is not None
                and node.interface.summary != selected[1].summary else None)
    if key_fold and key_fold.witnesses:
        from .planner import contextual_infer, missing_axes
        needs = contextual_infer(compilation.query, compilation.layout)[1]
        if any(missing_axes(node.cells, needs[at], compilation.layout) for at in key_fold.witnesses):
            raise NotAdmitted('INCOMPLETE_SCOPE', 'Chunk gate needs complete key history ownership')
        accumulator.partial_node = replace(accumulator.partial_node,
            actions=tuple(replace(a, rule='DEFER') if a.at in key_fold.witnesses and a.rule == 'COMPLETE'
                          else a for a in accumulator.partial_node.actions),
            interface=replace(accumulator.partial_node.interface, deferred=tuple(sorted(key_fold.witnesses))))
    details, admitted_rows, max_state = [], 0, 0
    began = perf_counter()
    handle, dataset, keys, memory, measured = _open_batch_source(compilation, node, task, store, options)
    try:
        # The reader already checked the opened footer against the planned
        # object identity (key_ranges.range_group_selector).
        for frame, loaded, last_values in iter_bounded_batches(handle, memory['max_chunk_rows'], keys=keys,
                                                               guard=guard):
            last_key = _identity(last_values, source['pk_columns'])
            table, header, prefix, offset, admitted = _bind(
                frame, compilation, accumulator.partial_node, source, dataset)
            del frame
            if table.height and key_fold and key_fold.witnesses:
                from .planner import Interface
                from .ready_merge import ColumnarReady
                prefix_node = replace(accumulator.partial_node,
                    actions=accumulator.partial_node.actions[offset:selected[0]],
                    interface=Interface(selected[1].at, deferred=tuple(sorted(key_fold.witnesses))))
                ready = try_leaf(compilation, prefix_node, table, header,
                                 columnar_ready=True, initial_prefix=prefix)
                if not isinstance(ready, ColumnarReady):
                    raise NotAdmitted('CHUNK_KERNEL', 'Key-gate prefix requires columnar windows')
                for at, found in ready.witnesses.items():
                    key_fold.witnesses[at].update(found)
                table, header = ready.table, {'records': ready.description}
                prefix, offset = selected[1].at, selected[0]
                del ready
            if table.height:
                trace = {}
                result = try_leaf(compilation,
                    replace(accumulator.partial_node, actions=accumulator.partial_node.actions[offset:],
                            interface=replace(accumulator.partial_node.interface, deferred=())),
                    table, header, initial_prefix=prefix, partial_frames=accumulator.frames, trace=trace)
                if result is None or not trace.get('columnar_partial_batch'):
                    raise NotAdmitted('CHUNK_KERNEL', 'Batch needs the exact columnar partial-state kernel: ' + str(trace))
                del result
                if op.kind == 'at':
                    event_runs.add()
                else:
                    _compact_moments(accumulator)
            if key_fold and last_key is not None:
                key_fold.consume(accumulator, last_key)
            del table
            admitted_rows += admitted
            size = event_runs.state_bytes() if event_runs else sum(f['frame'].estimated_size() for f in accumulator.frames)
            if key_fold:
                size += key_fold.state_bytes()
            max_state = max(max_state, size)
            if size > memory['max_state_bytes']:
                raise NotAdmitted('CHUNK_STATE', 'Reduced chunk state exceeds its reserved state budget')
            details.append(dict(chunk=len(details), input_rows=loaded, admitted_rows=admitted,
                                state_bytes=size))
        if event_runs:
            event_runs.finish()
        result = key_fold.finish(accumulator) if key_fold else _finish_batch_state(accumulator)
        measured.update(guard.metrics())
        from .native_range import width_metrics
        measured.update(width_metrics(handle))
        measured.update(leaf_execution_requested='chunked', leaf_execution_mode='chunked',
            leaf_ordering_contract=contract, native_read_mode='bounded_aggregate_batches',
            native_rows=admitted_rows, native_chunks=len(details), native_chunk_details=details,
            native_decoded_rows=sum(d['input_rows'] for d in details),
            native_max_chunk_rows=max((d['input_rows'] for d in details), default=0),
            native_state_bytes=max_state, source_row_groups=handle.parquet.num_row_groups,
            native_chunk_memory_contract=memory,
            source_row_groups_read=len(handle.kept),
            source_row_groups_pruned=getattr(handle, 'row_groups_pruned', 0),
            native_source_bytes=handle.file.bytes_read if client is not None else source['bytes'],
            native_source_gets=handle.file.requests if client is not None else 0,
            native_kernel_seconds=perf_counter()-began)
        if event_runs:
            measured.update(native_event_merge_input_rows=event_runs.input_rows,
                            native_event_merge_count=event_runs.merges,
                            native_peak_event_runs=event_runs.peak_runs)
        return result, measured
    finally:
        handle.file.close()


def execute_window_batches(compilation, node, task, store, options, contract):
    """Key order without within-key time order: retain the open key's windows."""
    from .stream_windows import iter_bounded_batches
    from .streaming_io import BufferedOutput
    from .fast import try_leaf, _ready_table, bindings
    from .algebra import infer
    from .ready_merge import ColumnarReady
    from .coalesce import coalesce
    from .serde import encode, encode_cells
    from .kernels import query_id
    from .original_scd2 import raw_key_columns
    source, client = task['inputs'][0], getattr(store, 'client', None)
    guard = KeyOrderGuard(raw_key_columns(source))
    working_node, local_gates = _defer_key_gates(compilation, node)
    if local_gates:
        from .planner import contextual_infer, missing_axes
        needs = contextual_infer(compilation.query, compilation.layout)[1]
        if any(missing_axes(node.cells, needs[at], compilation.layout) for at in local_gates):
            raise NotAdmitted('INCOMPLETE_SCOPE', 'Chunk gate needs complete key history ownership')
    handle, dataset, keys, memory, measured = _open_batch_source(compilation, node, task, store, options)
    parts, witnesses, details = [], {}, []
    description = carry = None
    rows = admitted_rows = max_state = 0
    began = perf_counter()
    def publish(table):
        nonlocal rows
        if not table.height and parts:
            return
        parts.append(store.write_columnar_message(f"{task['output_name']}/part-{len(parts):06}",
            table, {**description, 'rows': table.height}, {}))
        rows += table.height
    output = BufferedOutput(publish, options.get('io_buffer_bytes'))
    try:
        for frame, loaded, last_values in iter_bounded_batches(handle, memory['max_chunk_rows'], keys=keys,
                                                               guard=guard):
            last_key = _identity(last_values, source['pk_columns'])
            table, header, prefix, offset, admitted = _bind(frame, compilation, working_node, source, dataset)
            del frame
            if table.height:
                result = try_leaf(compilation, replace(working_node, actions=working_node.actions[offset:]), table, header,
                                  columnar_ready=True, initial_prefix=prefix)
            else:
                empty, desc = _ready_table(table, bindings(table, header['records']), {'key'},
                                          infer(compilation.query)[0][node.interface.prefix])
                result = ColumnarReady(empty, desc)
            del table
            if not isinstance(result, ColumnarReady):
                raise NotAdmitted('CHUNK_KERNEL', 'Chunk windows need exact columnar encoding')
            if description is None:
                description = result.description
                names = description['fields']
                key, start, end = (names[n]['column'] for n in ('key', '$from', '$to'))
                carry = result.table.select(key, start, end).head(0)
            elif description['fields'] != result.description['fields']:
                raise NotAdmitted('CHUNK_SCHEMA', 'Chunk window encoding changed')
            for at, found in result.witnesses.items():
                witnesses.setdefault(at, set()).update(found)
            merged = coalesce(pl.concat([carry, result.table.select(key, start, end)]), [key], from_column=start, to_column=end)
            carry = merged.filter(pl.col(key) == last_key) if last_key is not None else merged
            completed = merged.filter(pl.col(key) != last_key) if last_key is not None else merged.head(0)
            for at in local_gates:
                completed = completed.filter(pl.col(key).is_in(sorted(witnesses.get(at, ()))))
                if last_key is not None:
                    witnesses[at] = witnesses.get(at, set()) & {last_key}
            # Detach the open key from the decoded batch's string allocations.
            carry = pl.DataFrame(carry.rows(), schema=carry.schema, orient='row')
            output.add(completed)
            del result, merged, completed
            size = carry.estimated_size() + sum(sys.getsizeof(v) + sum(sys.getsizeof(k) for k in v)
                                               for v in witnesses.values())
            max_state = max(max_state, size)
            if size > memory['max_state_bytes']:
                raise NotAdmitted('CHUNK_STATE', 'Open key windows exceed their reserved state budget')
            admitted_rows += admitted
            details.append(dict(chunk=len(details), input_rows=loaded, admitted_rows=admitted, state_bytes=size))
        if carry is None:
            # A no-row-group object still supplies its typed empty schema.
            frame = pl.from_arrow(handle.parquet.read_row_groups([], columns=handle.columns))
            from .original_scd2 import adapt_original
            table, header, _, _, _ = _bind(adapt_original(frame, source), compilation, node, source, dataset)
            carry, description = _ready_table(table, bindings(table, header['records']), {'key'},
                                               infer(compilation.query)[0][node.interface.prefix])
            names = description['fields']
            key, start, end = (names[n]['column'] for n in ('key', '$from', '$to'))
            carry = carry.select(key, start, end)
        for at in local_gates:
            carry = carry.filter(pl.col(key).is_in(sorted(witnesses.pop(at, ()))))
        output.add(carry)
        output.flush()
        if not parts:
            publish(carry.head(0))
        metadata = dict(owner=node.node, cells=encode_cells(node.cells), query_id=query_id(compilation.query),
            snapshot=compilation.layout.snapshot, interface=encode(node.interface),
            records={**description, 'rows': rows}, encoding='columnar_parts', fragments=parts,
            witnesses={str(k): sorted(v) for k, v in witnesses.items()},
            ordering_contract=contract, globally_sorted=False)
        reference = store.put(task['output_name']+'.json', json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode())
        reference['payload_bytes'] = sum((p['message_bytes'] if p.get('message_object') else p['bytes'] + p['payload_bytes']) for p in parts)
        measured.update(guard.metrics())
        from .native_range import width_metrics
        measured.update(width_metrics(handle))
        measured.update(leaf_execution_requested='chunked', leaf_execution_mode='chunked',
            leaf_ordering_contract=contract, native_read_mode='bounded_key_window_batches',
            native_rows=admitted_rows, native_chunks=len(details), native_chunk_details=details,
            native_decoded_rows=sum(d['input_rows'] for d in details),
            native_max_chunk_rows=max((d['input_rows'] for d in details), default=0),
            native_state_bytes=max_state, native_chunk_memory_contract=memory,
            native_output_parts=len(parts), native_output_buffer_bytes=output.maximum,
            source_row_groups=handle.parquet.num_row_groups, source_row_groups_read=len(handle.kept),
            source_row_groups_pruned=getattr(handle, 'row_groups_pruned', 0),
            native_source_bytes=handle.file.bytes_read if client is not None else source['bytes'],
            native_source_gets=handle.file.requests if client is not None else 0,
            native_kernel_seconds=perf_counter()-began)
        return PublishedReady(reference, rows), measured
    finally:
        handle.file.close()


def chunks(groups, row_counts, max_rows):
    """Maximal consecutive groups within the row target (one RG is indivisible)."""
    if type(max_rows) is not int or max_rows < 1:
        raise ValueError('Positive integer chunk row target required')
    batch, rows = [], 0
    for i in groups:
        n = row_counts[i]
        if batch and (i != batch[-1] + 1 or rows + n > max_rows):
            yield batch
            batch, rows = [], 0
        batch.append(i)
        rows += n
    if batch:
        yield batch


class WindowCarry:
    """One scalar-owned interval; global native/wire lexical order is unnecessary."""
    def __init__(self, description, emit):
        fields = description['fields']
        self.key, self.start, self.end = (fields[n]['column'] for n in ('key', '$from', '$to'))
        self.columns = [self.key, self.start, self.end]
        self.schema = {self.key: pl.String, self.start: pl.Int64, self.end: pl.Int64}
        self.emit, self.last = emit, None

    def frame(self):
        return pl.DataFrame([self.last] if self.last else [], schema=self.schema, orient='row')

    def accept(self, table, raw_last_key):
        from .coalesce import coalesce
        table = table.select(self.columns)
        self.schema = dict(table.schema)
        if self.last is not None:
            table = coalesce(pl.concat([self.frame(), table]), [self.key],
                             from_column=self.start, to_column=self.end)
        self.last = None
        if table.height and raw_last_key is not None:
            tail = table.filter(pl.col(self.key) == raw_last_key)
            if tail.height:
                # Copy scalars to release StringView backing from the chunk.
                self.last = tail.sort(self.start).row(-1)
                table = table.filter(~((pl.col(self.key) == self.last[0])
                                      & (pl.col(self.start) == self.last[1])))
        self.emit(table)

    def finish(self):
        if self.last is not None:
            self.emit(self.frame())
            self.last = None

    def state_bytes(self):
        return sys.getsizeof(self.last) + sum(sys.getsizeof(v) for v in (self.last or ()))


def state_bytes(witnesses, carry):
    return (sys.getsizeof(witnesses) + sum(sys.getsizeof(k) + sys.getsizeof(v)
            + sum(sys.getsizeof(s) for s in v) for k, v in witnesses.items()) + carry.state_bytes())


class _KeepOpen:
    def __init__(self, file): self.file = file
    def close(self): pass
    def __getattr__(self, name): return getattr(self.file, name)


def _identity(values, columns):
    if values is None: return None
    frame = pl.DataFrame({k: [v] for k, v in zip(columns, values)})
    return frame.select(pl.struct([pl.col(k).cast(pl.String) for k in columns]).struct.json_encode()).item()


def _bind(frame, compilation, node, source, dataset):
    from vivace.core.interval import _finalize_pre_materialized_intervals
    from .native import to_utc
    from .native_objects import source_table
    from .native_predicate import select_prefix
    if source.get('group_literal_value') is not None:
        frame = frame.with_columns(pl.lit(source['group_literal_value']).alias(source['group_column']))
    extra = [source.get('extra_columns', {}).get(n, n)
             for n in compilation.analysis.live[0] - {'key', 'group', 'value'}]
    needed = list(dict.fromkeys([source['group_column'], source['value_column'], *extra]))
    frame = _finalize_pre_materialized_intervals(dataset, list(dataset.pk_columns), frame.lazy(),
        to_utc(source['start']), to_utc(source['end']), include_ceased=False,
        filter_sentinels=True, required_columns=needed)
    if frame[source['group_column']].null_count():
        raise NotAdmitted('GROUP_DOMAIN', 'Known native group required')
    value_type = frame.schema[source['value_column']]
    if value_type != pl.Null and not value_type.is_numeric():
        raise NotAdmitted('NUMERIC_DOMAIN', 'Bind a numeric native value column')
    for name in needed:
        if frame.schema[name] in (pl.Float32, pl.Float64) and not frame[name].is_finite().all():
            raise NotAdmitted('NUMERIC_DOMAIN', 'Finite native values required')
    admitted = frame.height
    frame, prefix, offset = select_prefix(compilation, node, frame, source)
    # Physical key order does not imply lexical order of encoded wire keys.
    table, header = source_table(frame, {**source, 'sorted_by': []}, compilation.analysis.live[prefix])
    return table, header, prefix, offset, admitted


def execute(compilation, node, task, store, options, contract):
    """Row-group chunks with a one-interval window carry (native key/start order, checked)."""
    from vivace.core.config import resolve_dataset_spec
    from .original_scd2 import raw_key_columns
    from .native_objects import validate_source_task
    from .native_dependencies import ensure_arrow
    from .native_range import open_parquet_object, decode_parquet_object, selected_keys
    from .fast import try_leaf
    from .ready_merge import ColumnarReady
    from .serde import encode, encode_cells
    from .kernels import query_id
    from .streaming_io import BufferedOutput, ChunkRanges, BUFFER_BYTES
    source = task['inputs'][0]
    validate_source_task(compilation, node, source)
    dataset = resolve_dataset_spec(source['dataset'])
    if tuple(source['pk_columns']) != dataset.pk_columns:
        raise NotAdmitted('NATIVE_SCHEMA', 'Primary key differs from native dataset')
    client = getattr(store, 'client', None)
    measured = ensure_arrow(client)
    needed = [source.get('extra_columns', {}).get(n, n)
              for n in compilation.analysis.live[0] - {'key', 'group', 'value'}]
    columns = list(dict.fromkeys([*dataset.pk_columns, 'From', 'To', source['group_column'],
        source['value_column'], *needed, *dataset.sentinel_columns, 'Ceased']))
    keys = selected_keys(compilation.query)
    # Drain every request before advancing the chunk. A losing hedge could
    # otherwise retain a previous chunk's buffers while the next begins.
    handle = open_parquet_object(source, {**source, 'hedge': False}, client=client, columns=columns, keys=keys,
        start_transfer=False, pipelined_prefetch=False)
    witnesses, parts, details = {}, [], []
    description = carry = None
    rows = admitted_rows = max_state = max_witness = 0
    began = perf_counter()
    def publish(table):
        nonlocal rows
        if not table.height: return
        reference = store.write_columnar_message(f"{task['output_name']}/part-{len(parts):06}",
            table, {**description, 'rows': table.height}, {})
        parts.append(reference)
        rows += table.height
    io_limit = options.get('io_buffer_bytes', BUFFER_BYTES)
    output = BufferedOutput(publish, io_limit)
    guard = KeyOrderGuard(raw_key_columns(source), time_column='From')
    try:
        # Row counts come from the footer the reader has just checked.
        counts = [handle.parquet.metadata.row_group(i).num_rows for i in range(handle.parquet.num_row_groups)]
        if any(counts[i] > options['max_chunk_rows'] for i in handle.kept):
            raise NotAdmitted('CHUNK_ROWS', 'A row group exceeds the admitted chunk row limit')
        batches = list(chunks(handle.kept, counts, options['max_chunk_rows'])) or [[]]
        ranges = ChunkRanges(handle, batches, io_limit) if client is not None else None
        for index, groups in enumerate(batches):
            local = SimpleNamespace(**vars(handle))
            local.kept, local.file = groups, _KeepOpen(handle.file)
            if client is not None:
                ranges.prepare(index)
            frame, read = decode_parquet_object(local, keys=keys, observe=guard.observe)
            table, header, prefix, offset, admitted = _bind(frame, compilation, node, source, dataset)
            del frame
            if table.height:
                result = try_leaf(compilation, replace(node, actions=node.actions[offset:]), table, header,
                                  columnar_ready=True, initial_prefix=prefix)
            else:
                from .fast import _ready_table, bindings
                from .algebra import infer
                empty, desc = _ready_table(table, bindings(table, header['records']), {'key'},
                                          infer(compilation.query)[0][node.interface.prefix])
                result = ColumnarReady(empty, desc, {a.at: frozenset() for a in node.actions if a.rule == 'DEFER'})
            del table
            if not isinstance(result, ColumnarReady):
                raise NotAdmitted('CHUNK_KERNEL', 'Chunk leaf requires exact columnar key windows')
            if description is None:
                description = result.description
                carry = WindowCarry(description, output.add)
            elif description['fields'] != result.description['fields']:
                raise NotAdmitted('CHUNK_SCHEMA', 'Chunk window encoding changed')
            for at, found in result.witnesses.items(): witnesses.setdefault(at, set()).update(found)
            # The open key is the last decoded row's key, before any filter.
            last = _identity(guard.last_key, source['pk_columns']) if groups and guard.last_key else None
            carry.accept(result.table, last)
            del result
            admitted_rows += admitted
            size = state_bytes(witnesses, carry)
            nw = sum(len(v) for v in witnesses.values())
            max_state, max_witness = max(max_state, size), max(max_witness, nw)
            details.append(dict(chunk=index, row_groups=groups, input_rows=sum(counts[i] for i in groups),
                admitted_rows=admitted, state_bytes=size, witness_keys=nw, live_endpoints=2 if carry.last else 0))
        carry.finish()
        output.flush()
        if not parts:
            parts.append(store.write_columnar_message(task['output_name']+'/part-000000',
                carry.frame(), {**description, 'rows': 0}, {}))
        metadata = dict(owner=node.node, cells=encode_cells(node.cells), query_id=query_id(compilation.query),
            snapshot=compilation.layout.snapshot, interface=encode(node.interface),
            records={**description, 'rows': rows}, encoding='columnar_parts', fragments=parts,
            witnesses={str(k): sorted(v) for k, v in witnesses.items()},
            ordering_contract=contract, globally_sorted=False)
        reference = store.put(task['output_name']+'.json', json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode())
        reference['payload_bytes'] = sum((p['message_bytes'] if p.get('message_object') else p['bytes'] + p['payload_bytes']) for p in parts)
        measured.update(guard.metrics())
        from .native_range import width_metrics
        measured.update(width_metrics(handle))
        measured.update(leaf_execution_requested='chunked', leaf_execution_mode='chunked',
            leaf_ordering_contract=contract, native_read_mode='chunked_footer_ranges',
            native_rows=admitted_rows, native_chunks=len(details), native_chunk_details=details,
            native_max_chunk_rows=max(d['input_rows'] for d in details), native_state_bytes=max_state,
            native_output_parts=len(parts), native_output_buffer_bytes=output.maximum,
            native_io_buffer_limit_bytes=io_limit,
            native_range_windows=ranges.requests if ranges else 0,
            native_prefetch_max_bytes=ranges.maximum if ranges else 0,
            native_witness_keys=max_witness, native_live_endpoints=max(d['live_endpoints'] for d in details),
            source_row_groups=handle.parquet.num_row_groups, source_row_groups_read=len(handle.kept),
            source_row_groups_pruned=getattr(handle, 'row_groups_pruned', 0),
            native_source_bytes=handle.file.bytes_read if client is not None else source['bytes'],
            native_source_gets=handle.file.requests if client is not None else 0,
            native_kernel_seconds=perf_counter()-began)
        return PublishedReady(reference, rows), measured
    finally:
        handle.file.close()


def execute_source_chunks(compilation, node, source, *, s3_client=None, columnar_ready=False):
    """The same opt-in reader for in-process callers of execute_source.

    That API returns a resident result. Window output materialization here is
    explicit; the task API retains its published, bounded output fragments.
    """
    from tempfile import TemporaryDirectory
    from .codec import ObjectStore, decode_records
    from .ready_merge import ColumnarReady
    from .kernels import Message, query_id
    task = dict(inputs=[source], leaf_execution=source['leaf_execution'],
                memory_mb=source.get('memory_mb', 5120), output_name='chunk-source', vectorized=True)
    with TemporaryDirectory(prefix='vivace-chunk-source-') as directory:
        store = ObjectStore(Path(directory))
        if s3_client is not None:
            store.client = s3_client
        result, measured = try_execute(compilation, node, task, store)
        if isinstance(result, PublishedReady):
            table, header = store.read_table(result.reference)
            result = ColumnarReady(table, header['records'],
                {int(k): frozenset(v) for k, v in header.get('witnesses', {}).items()})
            measured['native_chunk_output_materialized'] = True
        if isinstance(result, ColumnarReady) and not columnar_ready:
            result = Message(node.node, node.cells, query_id(compilation.query), compilation.layout.snapshot,
                             node.interface, decode_records(result.table, result.description), result.witnesses)
        return result, measured


def try_execute(compilation, node, task, store):
    from .transitions import local_transition
    if local_transition(node):
        return None, {'chunked_fallback_reason': 'transition_requires_previous_tile_reader'}
    options = task.get('leaf_execution')
    if options is None and len(task.get('inputs', ())) == 1:
        # Existing graph reader knobs reach native sources, including exchange
        # producers, without changing the compiler or graph construction.
        options = task['inputs'][0].get('leaf_execution')
    if options is None: return None, {}
    if not isinstance(options, dict) or options.get('mode') != 'chunked':
        raise NotAdmitted('CHUNK_OPTIONS', 'leaf_execution requires mode=chunked')
    if set(options) - {'mode', 'max_chunk_rows', 'io_buffer_bytes'}:
        # Check key order while reading each batch.
        raise NotAdmitted('CHUNK_OPTIONS', 'Unknown chunked leaf option')
    reason = None
    selected = batch_lift(compilation, node, task['inputs'][0]) if len(task['inputs']) == 1 else None
    range_windows = (len(task['inputs']) == 1 and compilation.layout.key_range_ownership is not None
                     and eligibility(compilation, _defer_key_gates(compilation, node)[0], task['inputs'][0]) is None)
    if not task.get('vectorized', True) or task.get('time_exchange_output') and selected is None:
        reason = 'requires_columnar_message_output'
    elif len(task['inputs']) != 1:
        reason = 'requires_single_interval_source'
    else:
        reason = None if selected is not None or range_windows else eligibility(compilation, node, task['inputs'][0])
    if selected is None and not range_windows and (type(options.get('max_chunk_rows')) is not int or options['max_chunk_rows'] < 1):
        raise NotAdmitted('CHUNK_OPTIONS', 'Positive max_chunk_rows required')
    from .streaming_io import BUFFER_BYTES
    if ('io_buffer_bytes' in options and (type(options['io_buffer_bytes']) is not int
            or not 0 <= options['io_buffer_bytes'] <= BUFFER_BYTES)):
        raise NotAdmitted('CHUNK_OPTIONS', 'I/O buffer must be within the global byte cap')
    contract = None
    if reason is None:
        contract, reason = ordering_contract(compilation, node, task['inputs'][0], selected=selected)
    if reason is None and contract is not None:
        from .key_ranges import range_descriptor
        source = task['inputs'][0]
        keyed = (compilation.layout.key_range_ownership is not None
                 and range_descriptor(source, source) is not None)
        if selected is not None:
            return execute_batches(compilation, node, task, store, options, contract, selected)
        if keyed:
            return execute_window_batches(compilation, node, task, store, options, contract)
        return execute(compilation, node, task, store, options, contract)
    return None, dict(leaf_execution_requested='chunked', leaf_execution_mode='whole',
                      leaf_execution_fallback=reason)
