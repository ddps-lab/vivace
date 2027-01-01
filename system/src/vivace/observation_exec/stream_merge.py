"""Bounded input merge of ordered, single-group additive child change streams.

Each cursor holds one Parquet batch. The next merge ends at the earliest batch
endpoint, so equal timestamps from every child are combined together. Running
state crosses both Parquet and merge boundaries. Final output remains columnar;
its resident size is separate from the bounded input working set.
"""
from contextlib import ExitStack
from math import lcm
from time import perf_counter
import json
import polars as pl

from .algebra import NotAdmitted
from .fast import Unavailable
from .kernels import Message, validate_messages
from .ready_merge import ColumnarReady, scope_spans
from .serde import decode
from .native import largest


class ChangeCursor:
    def __init__(self, store, header, spans, width, dimensions, scales, time_scale, batch_rows):
        self.header, self.width, self.dimensions = header, width, dimensions
        self.scales, self.time_scale, self.spans = scales, time_scale, spans
        desc = header['records']
        self.fields = desc['fields']
        self.layout = desc['event_layout']
        self.kept = self.layout['kept']
        self.constants = {int(k): v for k, v in self.layout['constants'].items()}
        self.own = {k: self.fields[f'$s{i}'] for i, k in enumerate(self.kept)}
        self.running = {k: 0 for k in self.kept}
        self.active, self.previous_time, self.rows, self.batches = 0, None, 0, 0
        self.iterator = store.iter_table_batches(header, batch_rows=batch_rows)
        self.frame = None

    def close(self):
        self.iterator.close()

    def load(self):
        table = next(self.iterator, None)
        if table is None:
            if any(self.running.values()) or self.active:
                raise NotAdmitted('EVENT_CLOSURE', 'Unclosed transported state')
            if self.rows != self.header['records']['rows']:
                raise NotAdmitted('STATE_SCHEMA', 'Partial row count differs')
            self.frame = None
            return
        self.rows += table.height
        self.batches += 1
        time = self.fields['__event_time']
        ts = int(time['scale'])
        if ts <= 0:
            raise NotAdmitted('STATE_SCHEMA', 'Nonpositive time scale')
        t = table[time['column']]
        if t.null_count() or not t.dtype.is_integer():
            raise Unavailable('Streaming merge needs integer change times')
        if (not t.is_sorted() or t.n_unique() != len(t)
                or self.previous_time is not None and int(t[0]) <= self.previous_time):
            raise Unavailable('Streaming merge needs ordered unique change times')
        self.previous_time = int(t[-1])
        a, b = self.spans[0]
        if t[0] < a * ts or t[-1] > b * ts:
            raise NotAdmitted('STATE_SCOPE', 'Partial state lies outside its cells')
        factor = self.time_scale // ts
        if max(abs(int(t[0])), abs(int(t[-1]))) * factor >= 2**63:
            raise Unavailable('Temporal endpoint sort needs Int64 coordinates')
        columns = [(t.cast(pl.Int64) * factor).alias('_t')]
        states = {}
        for k, d in self.own.items():
            values = table[d['column']]
            if values.null_count() or not values.dtype.is_integer():
                raise Unavailable('Streaming change coordinates need non-null integers')
            bound = max(abs(int(values.min() or 0)), abs(int(values.max() or 0)))
            if abs(self.running[k]) + table.height * bound >= 2**126:
                raise Unavailable('Streaming accumulator exceeds Int128')
            state = values.cast(pl.Int128).cum_sum() + pl.Series([self.running[k]], dtype=pl.Int128)
            states[k] = state
            self.running[k] = int(state[-1])
        positive = self.layout['positive']
        if positive is None:
            d = self.fields['__active']
            if int(d['scale']) != 1:
                raise Unavailable('Activity changes need unit scale')
            values = table[d['column']]
            if values.null_count() or not values.dtype.is_integer():
                raise NotAdmitted('EVENT_OWNERSHIP', 'Invalid activity changes')
            active = values.cast(pl.Int128).cum_sum() + pl.Series([self.active], dtype=pl.Int128)
            delta = values.cast(pl.Int128)
        else:
            active = (states[positive] > 0).cast(pl.Int128)
            delta = active - active.shift(1).fill_null(self.active)
        if not active.is_in([0, 1]).all():
            raise NotAdmitted('EVENT_OWNERSHIP', 'Overlapping reconstructed traces')
        self.active = int(active[-1])
        for k, state in states.items():
            if ((active == 0) & (state != 0)).any():
                raise NotAdmitted('STATE_SCHEMA', 'State outside the active trace')
            scale = int(self.own[k]['scale'])
            if scale <= 0:
                raise NotAdmitted('STATE_SCHEMA', 'Nonpositive scale')
            if self.layout['booleans'][k] and not state.is_in([0, scale]).all():
                raise NotAdmitted('EVENT_BOOLEAN', 'Invalid transported Boolean')
        for k in range(self.width):
            if k in self.constants:
                values = delta * pl.Series([int(self.constants[k])], dtype=pl.Int128)
            else:
                values = table[self.own[k]['column']].cast(pl.Int128)
                scale = int(self.own[k]['scale'])
                if k < self.dimensions:
                    factor = self.scales[k] // scale
                    bound = max(abs(int(values.min() or 0)), abs(int(values.max() or 0)))
                    if factor >= 2**126 or bound * factor >= 2**126:
                        raise Unavailable('Streaming scale conversion exceeds Int128')
                    values = values * pl.Series([factor], dtype=pl.Int128)
                else:
                    values = values // pl.Series([scale], dtype=pl.Int128)
            columns.append(values.alias(f'_d{k}'))
        columns.append(delta.alias('_da'))
        self.frame = pl.DataFrame(columns)


def complete(compilation, node, store, references, summary, trace, *, batch_rows=65536):
    """Return None for other wire/continuation shapes; never weaken admission."""
    from .partial_columnar import decode_observer, coalesce_exact

    pr = summary.observation.projection
    if pr.atoms or summary.end != len(compilation.query.ops):
        return None
    began = perf_counter()
    headers = [store.read_header(ref) for ref in references]
    width, dimensions = len(pr.fields), len(pr.basis)
    groups, spans, own_scales, times = [], [], [], []
    by = compilation.query.ops[summary.at].by
    for h in headers:
        desc = h['records']
        layout = desc.get('event_layout')
        if (desc.get('encoding') != 'state_changes' or not isinstance(layout, dict)
                or desc['rows'] == 0 or h.get('witnesses')):
            return None
        boolean, kept = layout['booleans'], layout['kept']
        constants = {int(k): v for k, v in layout['constants'].items()}
        if (len(boolean) != width or sorted([*kept, *constants]) != list(range(width))
                or any(not isinstance(v, bool) or k < dimensions for k, v in constants.items())
                or any(boolean[k] != (k >= dimensions) for k in range(width))):
            raise NotAdmitted('STATE_SCHEMA', 'Invalid event coordinate layout')
        positive = layout['positive']
        if positive is not None and (positive not in kept or boolean[positive]):
            raise NotAdmitted('STATE_SCHEMA', 'Invalid positive-coordinate proof')
        fields = desc['fields']
        if any(fields.get(f'$s{i}', {}).get('kind') != 'scaled' for i in range(len(kept))):
            return None
        if fields.get('__event_time', {}).get('kind') != 'scaled':
            return None
        if positive is None and fields.get('__active', {}).get('kind') != 'scaled':
            raise NotAdmitted('STATE_SCHEMA', 'Missing activity change')
        group = fields.get(by, {}) if by != 'all' else {'kind': 'literal', 'value': '*'}
        if group.get('kind') != 'literal' or not isinstance(group.get('value'), str):
            return None
        groups.append(group['value'])
        spans.append(scope_spans(decode(h['cells']), compilation.layout.cuts))
        if len(spans[-1]) != 1:
            return None
        own_scales.append({k: int(fields[f'$s{i}']['scale']) for i, k in enumerate(kept)})
        times.append(int(fields['__event_time']['scale']))
    if len(set(groups)) != 1:
        return None
    messages = [Message(h['owner'], decode(h['cells']), h['query_id'], h['snapshot'], decode(h['interface']), []) for h in headers]
    validate_messages(node, messages, compilation.query, compilation.layout)
    if any(s <= 0 for values in own_scales for s in values.values()) or any(s <= 0 for s in times):
        raise NotAdmitted('STATE_SCHEMA', 'Nonpositive scale')
    scales = [lcm(*(s[k] for s in own_scales if k in s)) for k in range(dimensions)]
    time_scale = lcm(*times)
    names = [f'_d{i}' for i in range(width)] + ['_da']
    carry = {n: 0 for n in names}
    pending = None
    outputs, description = [], None
    peak_rows = 0
    with ExitStack() as stack:
        cursors = []
        for h, coverage in zip(headers, spans):
            cursor = ChangeCursor(store, h, coverage, width, dimensions, scales, time_scale, batch_rows)
            stack.callback(cursor.close)
            cursor.load()
            cursors.append(cursor)
        while any(c.frame is not None for c in cursors):
            cutoff = min(int(c.frame['_t'][-1]) for c in cursors if c.frame is not None)
            parts = []
            for c in cursors:
                if c.frame is None:
                    continue
                length = int(c.frame['_t'].search_sorted(cutoff, side='right'))
                if length:
                    parts.append(c.frame.slice(0, length))
                    c.frame = c.frame.slice(length)
                    if not c.frame.height:
                        c.load()
            raw = pl.concat(parts)
            for n in names:
                bound = max(abs(int(raw[n].min() or 0)), abs(int(raw[n].max() or 0)))
                if abs(carry[n]) + raw.height * bound >= 2**126:
                    raise Unavailable('Streaming endpoint accumulator exceeds Int128')
            events = raw.group_by('_t').agg(pl.all().sum()).sort('_t')
            peak_rows = max(peak_rows, sum(p.height for p in parts))
            for n in names:
                bound = max(abs(int(events[n].min() or 0)), abs(int(events[n].max() or 0)))
                if abs(carry[n]) + events.height * bound >= 2**126:
                    raise Unavailable('Streaming merged accumulator exceeds Int128')
            states = events.with_columns((pl.col(n).cum_sum() + pl.lit(carry[n], dtype=pl.Int128)).alias(n) for n in names)
            carry = {n: int(states[n][-1]) for n in names}
            if pending is not None:
                states = pl.concat([pending, states])
            pending = states.tail(1)
            active = states.with_columns(pl.col('_t').shift(-1).alias('_to')).filter(pl.col('_to').is_not_null() & (pl.col('_da') > 0))
            values = []
            for i in range(width):
                value = pl.col(f'_d{i}') if i < dimensions else pl.col(f'_d{i}') > 0
                if i < dimensions and pr.cap is not None:
                    cap = pr.cap * scales[i]
                    if dimensions != 1 or cap.denominator != 1:
                        raise Unavailable('Capped state requires one exact coordinate')
                    value = value.clip(upper_bound=pl.lit(int(cap), dtype=pl.Int128))
                values.append(value.alias(f'_s{i}'))
            active = active.select(pl.lit(groups[0]).alias('_g'), '_t', '_to', pl.col('_da').alias('_coverage'), *values)
            bounds = [int(largest(active[f'_s{i}'])) for i in range(dimensions)]
            table, header = decode_observer(compilation, summary, active, scales, time_scale, bounds)
            if description is not None and header['records']['fields'] != description['fields']:
                raise Unavailable('Streaming output descriptor changes between batches')
            description = header['records']
            if table.height:
                outputs.append(table)
        input_rows, batches = sum(c.rows for c in cursors), sum(c.batches for c in cursors)
    if any(carry.values()):
        raise NotAdmitted('EVENT_CLOSURE', 'Unclosed merged stream')
    combined = pl.concat(outputs) if outputs else table
    fields = description['fields']
    keys = [fields[by]['column']] if by != 'all' and by in fields and 'column' in fields[by] else []
    if not keys:
        combined = combined.with_columns(pl.lit('*').alias('_world'))
        keys = ['_world']
    payload = [d[k] for name, d in fields.items() if name not in ('$from', '$to', by)
               for k in ('column', 'numerator', 'denominator') if k in d]
    combined = coalesce_exact(combined, keys, payload, fields, from_column='_t', to_column='_to')
    if '_world' in combined.columns:
        combined = combined.drop('_world')
    trace.update(native_partial_actual='streaming_observer_finalize', native_partial_merge_domain='row_groups',
                 native_partial_input_rows=input_rows, native_partial_stream_batches=batches,
                 native_partial_stream_peak_rows=peak_rows, native_partial_decoded_rows=combined.height,
                 native_partial_merge_seconds=perf_counter() - began)
    return ColumnarReady(combined, {**description, 'rows': combined.height})
