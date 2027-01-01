"""Certified filtering interval broadcast, with left-identity ownership."""
from dataclasses import dataclass, replace
from fractions import Fraction
import io
import json
from math import lcm
from time import perf_counter

import polars as pl

from .algebra import Expr, NotAdmitted, Op, Query, expr, lit
from .key_ranges import KeyRangeOwnership

PREP_BATCH_ROWS = 131072
PAYLOAD_ROW_BYTES = 24


@dataclass(frozen=True)
class BroadcastCoPartition:
    fields: tuple[tuple[str, str], ...]
    ownership: KeyRangeOwnership
    right_footer_sha256: str
    affinity_sha256: str

    def validate(self, keys, inputs):
        self.ownership.validate(keys)
        if (type(self.fields) is not tuple or len(inputs) != 1 or set(dict(self.fields)) != {'history', *inputs}
                or len(self.fields) != 2 or dict(self.fields)[inputs[0]] != 'key'
                or any(not isinstance(f,str) or not f or f.startswith(('$','__')) for _,f in self.fields)
                or self.ownership.key_encoding != 'tpcbih_scd2_v1'
                or any(len(v) != 64 or any(c not in '0123456789abcdef' for c in v)
                       for v in (self.right_footer_sha256, self.affinity_sha256))):
            raise NotAdmitted('BROADCAST_CONTRACT', 'Complete immutable RHS and left key ownership required')

    def unit_of(self, values, relation='history'):
        if relation != 'history':
            raise NotAdmitted('BROADCAST_CONTRACT', 'Replicated RHS is bound by the broadcast task')
        return self.ownership.unit_of(values['key'])


def filtering_contract(query, analysis=None):
    """Separate conjuncts only where dropping RHS payload preserves observation.

    Supported consumers are pointwise snapshot aggregation, or key existence
    observed through count(fold-count). Imported values cannot escape selection.
    """
    from .analysis import analyze
    from .key_exchange import producer_query
    producer_query(query)  # The original inner join/identity preconditions.
    aliases = {alias: value.args[0] for alias, value in query.ops[0].assignments
               if isinstance(value, Expr) and value.op == 'field'}
    if len(aliases) != len(query.ops[0].assignments) or set(aliases.values()) != {'value'}:
        raise NotAdmitted('BROADCAST_QUERY', 'Filtering broadcast imports only the RHS value')

    def conjuncts(value):
        return [x for arg in value.args for x in conjuncts(arg)] if value.op == 'and' else [value]

    def rebound(value):
        if value.op == 'field': return replace(value, args=(aliases[value.args[0]],))
        return replace(value, args=tuple(rebound(v) if isinstance(v, Expr) else v for v in value.args))

    left, right, prefix = [], [], 1
    for op in query.ops[1:]:
        if op.kind != 'select': break
        for term in conjuncts(op.expression):
            fields = term.fields()
            if not fields & aliases.keys(): left.append(term)
            elif fields <= aliases.keys(): right.append(rebound(term))
            else: raise NotAdmitted('BROADCAST_QUERY', 'Mixed-side predicates require the full join payload')
        prefix += 1
    if not right or set((analysis or analyze(query)).live[prefix]) & aliases.keys():
        raise NotAdmitted('BROADCAST_QUERY', 'RHS values must be consumed by the pushed filter')
    tail = query.ops[prefix:]
    timed = bool(tail and tail[0].kind == 'at' and tail[0].by == 'all')
    existence = (len(tail) == 2 and tail[0].kind == 'fold' and tail[0].aggregate == 'count'
        and tail[0].by == 'key' and tail[1].kind == 'reduce' and tail[1].aggregate == 'count'
        and tail[1].by == 'all')
    if not (timed or existence):
        raise NotAdmitted('BROADCAST_QUERY', 'Projected intervals need snapshot or key-existence observation')
    def conjunction(terms):
        result = lit(True)
        for term in terms: result = expr('and', result, term)
        return result
    return dict(prefix=prefix, right_predicate=conjunction(right), left_predicate=conjunction(left),
                completion='time' if timed else 'existence')


def prepare(store, name, source, predicate, binding):
    """Stream the immutable RHS into one compact, self-describing Parquet."""
    from .native_dependencies import ensure_arrow
    # A cold worker installs Arrow from its archive on first use, and Polars'
    # Arrow interop is refreshed by the same call: bootstrap before any import.
    dependency = ensure_arrow(getattr(store, 'client', None))
    import pyarrow as pa
    import pyarrow.parquet as pq
    from .fast import bindings, evaluate
    from .native import to_utc
    from .native_objects import _microseconds
    from .native_range import open_parquet_object
    from .serde import encode
    if source.get('schema_adapter', {}).get('relation') != 'customer_balance_state':
        raise NotAdmitted('BROADCAST_SOURCE', 'Compact broadcast requires the original integer customer timeline')
    began = perf_counter()
    epoch = to_utc(source['epoch'])
    zero = to_utc('1970-01-01T00:00:00+00:00')
    epoch_us = _microseconds(epoch-zero)
    start = _microseconds(to_utc(source['start'])-zero)
    end = _microseconds(to_utc(source['end'])-zero)
    header = dict(kind='runtime_interval_broadcast_v1', binding=binding,
        predicate=encode(predicate), source_footer_sha256=source['footer_sha256'],
        time_scale=1 if source.get('time_unit') == 'microseconds' else 1000000,
        start=start-epoch_us, end=end-epoch_us, history_validation='filtered_intervals_sorted_and_nonoverlapping',
        fields=['custkey','from_us','to_us'])
    schema = pa.schema([(n,pa.int64()) for n in header['fields']],
                       metadata={b'vivace.broadcast':json.dumps(header,sort_keys=True).encode()})
    output = io.BytesIO()
    handle = open_parquet_object(source, {**source,'hedge':False}, client=getattr(store,'client',None),
        columns=['custkey','acctbal_cents','sys_start','sys_end'],keys=None,
        start_transfer=False,pipelined_prefetch=False)
    loaded = rows = 0
    compact_parts=[]
    try:
        with pq.ParquetWriter(output,schema,compression='zstd') as writer:
            for batch in handle.parquet.iter_batches(batch_size=PREP_BATCH_ROWS, row_groups=handle.kept,
                    columns=handle.columns,use_threads=False):
                frame = pl.from_arrow(batch)
                loaded += frame.height
                if not frame.height: continue
                if any(frame[c].dtype != pl.Int64 or frame[c].null_count() for c in ('custkey','sys_start','sys_end')):
                    raise NotAdmitted('BROADCAST_SOURCE','Native keys and endpoints must be non-null Int64')
                if (frame['sys_start'] >= frame['sys_end']).any():
                    raise NotAdmitted('BROADCAST_HISTORY','RHS intervals must have positive duration')
                env = bindings(frame,dict(fields={'value':dict(kind='scaled',column='acctbal_cents',scale='100')}))
                frame = frame.filter(evaluate(predicate,env).expression.fill_null(False)
                    & (pl.col('sys_start') < end) & (pl.col('sys_end') > start))
                compact = frame.select('custkey',
                    (pl.max_horizontal(pl.col('sys_start'),pl.lit(start))-epoch_us).alias('from_us'),
                    (pl.min_horizontal(pl.col('sys_end'),pl.lit(end))-epoch_us).alias('to_us'))
                rows += compact.height
                compact_parts.append(compact)
            # The source certificate proves key order only. Retain just the
            # three-column filtered side; its full size is charged in admission.
            compact=(pl.concat(compact_parts).sort(['custkey','from_us']) if compact_parts else
                     pl.DataFrame(schema={n:pl.Int64 for n in header['fields']}))
            compact_parts.clear()
            same=compact['custkey']==compact['custkey'].shift(1)
            if (same & (compact['from_us'] < compact['to_us'].shift(1))).fill_null(False).any():
                raise NotAdmitted('BROADCAST_HISTORY','Qualified RHS intervals overlap for one identity')
            writer.write_table(compact.to_arrow().cast(schema),row_group_size=PREP_BATCH_ROWS)
        reference = {**store.put(name+'.parquet',output.getvalue()),'rows':rows}
        metrics = dict(broadcast_rows=rows,broadcast_payload_bytes=rows*PAYLOAD_ROW_BYTES,
            broadcast_write_bytes=reference['bytes'],broadcast_objects_written=1,
            broadcast_prepare_batch_rows=PREP_BATCH_ROWS,rows_loaded=loaded,
            source_row_groups_read=len(handle.kept),native_source_bytes=handle.file.bytes_read if handle.client else 0,
            source_row_groups_pruned=getattr(handle, 'row_groups_pruned', 0),
            native_source_gets=handle.file.requests if handle.client else 0,
            native_kernel_seconds=perf_counter()-began,kernel='broadcast_filter_projection',**dependency)
        return reference, metrics
    finally:
        handle.file.close()


def read(store, reference, binding, predicate, source):
    from .serde import encode
    from .native import to_utc
    from .native_objects import _microseconds
    body = store.get(reference)
    try: header = json.loads(pl.read_parquet_metadata(io.BytesIO(body))['vivace.broadcast'])
    except (KeyError,TypeError,ValueError) as error:
        raise NotAdmitted('BROADCAST_BINDING','Missing broadcast object contract') from error
    epoch=to_utc(source['epoch'])
    if (header.get('kind') != 'runtime_interval_broadcast_v1' or header.get('binding') != binding
            or header.get('predicate') != encode(predicate)
            or header.get('source_footer_sha256') != source['footer_sha256']
            or header.get('start') != _microseconds(to_utc(source['start'])-epoch)
            or header.get('end') != _microseconds(to_utc(source['end'])-epoch)
            or header.get('time_scale') != (1 if source.get('time_unit')=='microseconds' else 1000000)
            or header.get('history_validation') != 'filtered_intervals_sorted_and_nonoverlapping'):
        raise NotAdmitted('BROADCAST_BINDING','Broadcast belongs to a different query or snapshot')
    table = pl.read_parquet(io.BytesIO(body))
    if (table.columns != ['custkey','from_us','to_us'] or table.dtypes != [pl.Int64]*3
            or table.height != reference['rows'] or any(table.null_count().row(0))
            or (table['from_us'] >= table['to_us']).any()
            or (table['from_us'] < header['start']).any() or (table['to_us'] > header['end']).any()):
        raise NotAdmitted('BROADCAST_BINDING','Broadcast row, schema or half-open coverage changed')
    return table, header, dict(broadcast_rows=table.height,broadcast_objects_read=1,
                              broadcast_read_bytes=len(body),broadcast_payload_bytes=table.height*PAYLOAD_ROW_BYTES)


def intersect(left, description, right, header, field):
    """Hash-index the compact RHS and intersect only this owner's order rows."""
    from .native_join import _aligned_times, _scaled, _coalesced
    if not left.height:return left,description,0
    desc = description['fields'][field]
    column = pl.col(desc['column'])
    if desc['kind'] == 'json_struct': column = column.struct.field('key')
    elif desc['kind'] == 'string': column = column.str.json_decode(pl.Struct({'key':pl.String})).struct.field('key')
    else: raise NotAdmitted('BROADCAST_KEY','Expected the original integer foreign key')
    key = column.cast(pl.Int64,strict=True)
    if left.select(key.is_null().any() | (key.cast(pl.String) != column).any()).item():
        raise NotAdmitted('BROADCAST_KEY','Foreign key is not canonical native Int64')
    (a,b,c,d),scale = _aligned_times([_scaled(description,'$from'),_scaled(description,'$to'),
        (pl.col('from_us'),header['time_scale']),(pl.col('to_us'),header['time_scale'])])
    frame = (left.lazy().with_columns(key.alias('_broadcast_key'))
        .join(right.lazy(),left_on='_broadcast_key',right_on='custkey',how='inner')
        .with_columns(pl.max_horizontal(a,c).alias('_broadcast_from'),pl.min_horizontal(b,d).alias('_broadcast_to'))
        .filter(pl.col('_broadcast_from') < pl.col('_broadcast_to')))
    fields = {**description['fields'],
        '$from':dict(kind='scaled',column='_broadcast_from',scale=str(scale)),
        '$to':dict(kind='scaled',column='_broadcast_to',scale=str(scale))}
    physical = list(dict.fromkeys(v['column'] for v in fields.values() if 'column' in v))
    table = frame.select(physical).collect(engine='streaming')
    output,shape=_coalesced(table,{**description,'fields':fields,'rows':table.height},'key')
    return output,shape,table.height
