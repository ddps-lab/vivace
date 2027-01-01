"""Observation-preserving projection for a range-exchanged inner temporal join."""
from dataclasses import replace
from fractions import Fraction
from time import perf_counter

import polars as pl

from .algebra import NotAdmitted, expr, field
from .broadcast_join import filtering_contract
from .fast import Column, Unavailable, evaluate
from .original_scd2 import interval_columns
from .serde import decode, encode

FORMAT = 'projected_join_intervals_v1'


def bindings(fields, frame=None):
    """Check expressions with the complete Int64 domain before choosing the wire format."""
    env = {}
    for name, (kind, column, *rest) in fields.items():
        if kind == 'key':
            value = pl.struct(pl.col(column).cast(pl.String).alias('key')).struct.json_encode()
            env[name] = Column(value, 'string', 1, 1)
        elif kind == 'number':
            bound = 2**63
            if frame is not None and frame.schema.get(column) in (pl.UInt64, pl.Int128):
                data = frame[column]
                bound = max(abs(int(data.min() or 0)), abs(int(data.max() or 0)))
            env[name] = Column(pl.col(column), kind, rest[0], bound)
        elif kind == 'literal':
            env[name] = Column(pl.lit(column), 'string', 1, 1)
        else:
            env[name] = Column(pl.col(column), kind, 1, 1)
    return env


def derive(query, analysis, left, right, affinity):
    """Derive one certificate, or leave the existing hash exchange in effect.

    The caller has already verified the immutable identity/route affinity.
    Liveness includes hidden key identity; a by-all snapshot consumes a bag
    of values and removes identity, while a count of key-fold results observes
    exactly which identities have a witness (even a fold-count of zero exists).
    """
    from .analysis import analyze
    if (left.get('carry_sources') or right.get('carry_sources')
            or left.get('epoch') != right.get('epoch')
            or left.get('start') != right.get('start') or left.get('end') != right.get('end')
            or left.get('time_unit','seconds') not in ('seconds','microseconds')
            or left.get('time_unit','seconds') != right.get('time_unit','seconds')
            or affinity.get('partition_type') != 'int' or not affinity.get('immutable')):
        return None
    analysis = analysis or analyze(query)
    try:
        contract = filtering_contract(query, analysis)
        rhs, route, rk, identity = query.ops[0].columns[:4]
        lc, rc = interval_columns(left, route), interval_columns(right, rk)
        if not lc or not rc or identity != 'key' or rk != 'key':
            return None
        for pred, schema in ((contract['left_predicate'], lc), (contract['right_predicate'], rc)):
            if not pred.fields() <= schema.keys() or evaluate(pred, bindings(schema)).kind != 'bool':
                return None
    except (Unavailable, NotAdmitted):
        return None
    prefix = contract['prefix']
    witness = contract['completion'] == 'existence'
    left_predicate = contract['left_predicate']
    if witness and query.ops[prefix].domain == 'observed':
        # In an observed key domain a fold-count with only NULL values emits
        # no key. In the existing domain it emits the known scalar zero.
        left_predicate = expr('and', left_predicate, expr('known', field('value')))
    payload = {'key'} if witness else set(analysis.live[prefix]) - {'key'}
    if not payload <= lc.keys() or (not witness and payload - {'value', 'group'}):
        return None
    # The adapter's group is a literal. Rebind it at the consumer without a wire column.
    return dict(format=FORMAT, right_input=rhs, route=route, prefix=prefix,
                mode='witness' if witness else 'snapshot_bag',
                payload=sorted(payload), time_scale=1 if left.get('time_unit')=='microseconds' else 1_000_000,
                value_scale=lc['value'][2],
                left_predicate=encode(left_predicate), right_predicate=encode(contract['right_predicate']))


def shape(rule, relation, rows):
    field = rule['route'] if relation == 'history' else 'key'
    return dict(format=FORMAT, relation=relation, rows=rows,
                fields={field: dict(kind='native_integer_key', column='route')})


def predicate_mask(predicate, fields, frame):
    env = bindings(fields,frame)
    try:
        return evaluate(predicate,env).expression.fill_null(False)
    except Unavailable:
        # A wider integer in an otherwise compatible original can exceed the
        # static Int64 arithmetic bound. Keep exact SQL truth on that range.
        names = sorted(predicate.fields())
        if not names:
            return pl.lit(predicate.eval({}) is True)
        values = frame.select(env[name].expression.alias(name) for name in names)
        def passes(row):
            data = {name: Fraction(int(v),env[name].scale) if v is not None and env[name].kind=='number'
                    else v for name,v in zip(names,row)}
            return predicate.eval(data) is True
        return pl.Series('passes',(passes(row) for row in values.iter_rows()),dtype=pl.Boolean)


def read_intervals(source, rule, *, left, s3_client):
    """Apply the admitted one-side predicate on the original owned, clipped rows."""
    from .key_ranges import filter_key_range, range_descriptor
    from .native import to_utc
    from .native_dependencies import ensure_arrow
    from .native_objects import _microseconds
    from .native_range import open_parquet_object, width_metrics
    from .original_scd2 import OPEN_END, OPEN_END_US
    from .coalesce import coalesce
    from .runtime_common import mark_rss
    started = perf_counter()
    deps = ensure_arrow(s3_client)
    route = rule['route'] if left else 'key'
    fields = interval_columns(source, route)
    predicate = decode(rule['left_predicate' if left else 'right_predicate'])
    wanted = predicate.fields() | {'key', route} | (set(rule['payload']) if left else set())
    from .planned_reads import windowed
    copied = windowed(source, sorted(wanted), s3_client)        # Decode the planned window.
    if copied is not None:
        handle, frame, transfer = copied
    else:
        handle = open_parquet_object(source, source, client=s3_client, columns=sorted(wanted), project=True)
    metrics = None
    try:
        if copied is None:
            frame = pl.from_arrow(handle.parquet.read_row_groups(handle.kept, columns=handle.columns, use_threads=False))
        handle.width_guard.observe(frame)
        mark_rss('decode')
        frame = filter_key_range(frame, range_descriptor(handle.obj, source))
        original_rows = frame.height
        key_column, route_column = fields['key'][1], fields[route][1]
        for name in {key_column, route_column, 'sys_start', 'sys_end'}:
            if frame.schema.get(name) != pl.Int64:
                raise NotAdmitted('NATIVE_SCHEMA', 'Integral keys and microsecond endpoints required')
        if frame[route_column].null_count() or frame[key_column].null_count():
            raise NotAdmitted('IDENTITY_AFFINITY', 'A retained history lacks a stable routing key')
        if 'value' in wanted and not frame.schema[fields['value'][1]].is_integer():
            raise NotAdmitted('NATIVE_SCHEMA', 'Original amount must be an integer')
        zero = to_utc('1970-01-01T00:00:00+00:00')
        epoch, lo, hi = (_microseconds(to_utc(source[n])-zero) for n in ('epoch','start','end'))
        stop = pl.col('sys_end')
        if hi > OPEN_END_US:
            stop = pl.when(stop == OPEN_END_US).then(pl.lit(_microseconds(OPEN_END-zero))).otherwise(stop)
        lo_expr = pl.col('sys_start').clip(lower_bound=lo)
        hi_expr = stop.clip(upper_bound=hi)
        selected = frame.filter((lo_expr < hi_expr) & predicate_mask(predicate,fields,frame))
        columns = [pl.col(route_column).alias('route'), (lo_expr-epoch).alias('start'), (hi_expr-epoch).alias('end')]
        if left:
            columns.append(pl.col(key_column).alias('identity'))
            if 'value' in rule['payload']:
                amount = fields['value'][1]
                dtype = pl.Int128 if frame.schema[amount] in (pl.UInt64,pl.Int128) else pl.Int64
                columns.append(pl.col(amount).cast(dtype).alias('value'))
        intervals = selected.select(columns)
        read_seconds = perf_counter()-started
        if left:
            values = ['route'] + (['value'] if 'value' in rule['payload'] else [])
            intervals = coalesce(intervals, ['identity'], values, from_column='start', to_column='end')
            if 'key' not in rule['payload']:
                intervals = intervals.drop('identity')
        else:
            intervals = coalesce(intervals, ['route'], from_column='start', to_column='end')
        relation = 'history' if left else rule['right_input']
        if s3_client is None:
            col_indices = [handle.names.index(c) for c in handle.columns]
            source_bytes = sum(handle.parquet.metadata.row_group(i).column(j).total_compressed_size
                               for i in handle.kept for j in col_indices)
        else:
            source_bytes = handle.file.bytes_read if copied is None else transfer['bytes']
        metrics = dict(**deps, **width_metrics(handle), native_rows=original_rows,
                       native_rows_after_prefix=selected.height, native_read_seconds=read_seconds,
                       native_kernel_seconds=perf_counter()-started-read_seconds,
                       source_row_groups_read=len(handle.kept), source_row_groups_pruned=handle.row_groups_pruned,
                       native_source_gets=(transfer['gets'] if copied is not None else
                                           handle.file.requests if s3_client is not None else 0),
                       native_source_bytes=source_bytes,
                       **({'source_read_ahead': 'copied'} if copied is not None else {}),
                       **({'source_read_ahead': handle.file.read_ahead}
                          if getattr(handle.file, 'read_ahead', None) else {}),
                       compact_join_rule=rule['mode'], native_kernel_trace=dict(actual_kernel=FORMAT))
        return intervals, {'records': shape(rule, relation, intervals.height)}, metrics
    finally:
        handle.file.close()
        # The transfer profile becomes final at close. These intervals
        # overlap the footer and decoder work. Do not add them to read time.
        if metrics is not None and s3_client is not None:
            phase = (transfer['profile'] if copied is not None else getattr(handle.file, "transfer_profile", None)) or {}
            metrics.update(source_footer_ms=round(handle.footer_seconds * 1000, 2),
                           source_span_ms=round(phase.get("wall_s", 0.) * 1000, 2),
                           source_first_chunk_ms=round(phase.get("first_chunk_max_s", 0.) * 1000, 2),
                           source_hedges=transfer['hedged'] if copied is not None else getattr(handle.file, "hedged", 0))


def concatenate(pairs, rule):
    """The exchange reader has already checked its producer, destination and binding."""
    expected = {'route','start','end'}
    if 'key' in rule['payload']:
        expected.add('identity')
    if 'value' in rule['payload']:
        expected.add('value')
    for table, desc in pairs:
        if (desc != shape(rule, 'history', table.height) or set(table.columns) != expected
                or any(dtype != pl.Int64 and not (col == 'value' and dtype == pl.Int128)
                       for col,dtype in table.schema.items())):
            raise NotAdmitted('KEY_EXCHANGE_SCHEMA', 'Unexpected projected interval fields')
    return pl.concat([t for t, _ in pairs], rechunk=False)


def _dense_witnesses(left, right):
    """Find one intersection per left row with a short, densely keyed history.

    One sorted run of right rows occupies consecutive positions for each
    integer route. Two flat arrays locate the run without reordering the
    left input. Its intervals need not be disjoint or ordered in time.
    """
    if not left.height or not right.height or max(left.height, right.height) >= 2**32:
        return None
    for data in (left, right):
        if any(data.schema[c] != pl.Int64 or data[c].null_count() for c in ("route", "start", "end")):
            return None
    keys, routes = right["route"], left["route"]
    if not keys.is_sorted():
        return None
    low = min(routes.min(), keys[0])
    span = max(routes.max(), keys[-1]) - low + 1
    # Cap each transient UInt32 map at 16 MiB and one right key column.
    if span > min(2 * right.height, 1 << 22):
        return None
    runs = keys.rle().struct
    lengths = runs.field("len")
    depth = lengths.max()
    # A probe needs one gather round per remaining interval. Long runs
    # are better served by the ordered predecessor or general algorithm.
    if depth > 8:
        return None
    slots = (runs.field("value") - low).cast(pl.UInt32)
    probes = (routes - low).cast(pl.UInt32)

    def lookup(values):
        index = pl.repeat(0, span, dtype=pl.UInt32, eager=True)
        return index.scatter(slots, values).gather(probes)

    first = lookup(lengths.cum_sum() - lengths)
    count = lookup(lengths)
    begin, end = left["start"], left["end"]
    start, stop = right["start"], right["end"]
    # An absent key maps to position zero with count zero, never a match.
    hit = (count > 0) & (begin < stop.gather(first)) & (end > start.gather(first))
    found = [left["identity"].filter(hit)]
    if depth > 1:
        pending = ((count > 1) & ~hit).arg_true()
        for offset in range(1, depth):
            if not len(pending):
                break
            pos = first.gather(pending) + offset
            hit = ((begin.gather(pending) < stop.gather(pos))
                   & (end.gather(pending) > start.gather(pos)))
            found.append(left["identity"].gather(pending.filter(hit)))
            pending = pending.filter((count.gather(pending) > offset + 1) & ~hit)
    return pl.concat(found, rechunk=False)


def _ordered_witnesses(left, right):
    """Return witnesses for disjoint, ordered right histories, or None to use the general path.

    All starts and exclusive ends are Int64 ticks in the same coordinate
    system under the compact join contract. Within a route, the last start
    strictly below the requested end also has the greatest end seen so far.
    """
    if not left.height or not right.height:
        return None
    for table in (left, right):
        for column in ("route", "start", "end"):
            if table.schema[column] != pl.Int64 or table[column].null_count():
                return None
    route = pl.col("route")
    start = pl.col("start")
    end = pl.col("end")
    overlaps = (route == route.shift()) & (start < end.shift())
    if not right["route"].is_sorted() or right.select(
        ((end <= start) | overlaps).fill_null(False).any()
    ).item():
        return None

    # Disjoint integer bands preserve the lexicographic order of
    # (route, endpoint), even with negative route IDs or endpoints.
    x, y = left["end"], right["start"]
    low = min(x.min(), y.min())
    high = max(x.max(), y.max())
    stride = high - low + 1
    max_route = max(
        abs(value)
        for table in (left, right)
        for value in (table["route"].min(), table["route"].max())
    )
    if (1 + max_route) * stride + max(abs(low), abs(high)) >= 2**126:
        return None

    def key(column):
        packed = route.cast(pl.Int128) * pl.lit(stride, dtype=pl.Int128)
        return (packed + column.cast(pl.Int128)).alias("_order")

    ends = right.select(key(start).set_sorted(), right_route=route, right_end=end)
    ordered = left.select("identity", route, start, key(end)).sort("_order")
    matches = ordered.join_asof(
        ends, on="_order", strategy="backward", allow_exact_matches=False,
    )
    # The predecessor can belong to an earlier route. Exclude it and
    # enforce strict half-open overlap at the other endpoint.
    return matches.filter((route == pl.col("right_route")) & (pl.col("right_end") > start))["identity"]


def witness_identities(left, right):
    """Return one identity per left row with a half-open overlap on the same route."""
    dense = _dense_witnesses(left, right)
    if dense is not None:
        return dense
    fast = _ordered_witnesses(left, right)
    if fast is not None:
        return fast
    r = right.rename({'start': 'rs', 'end': 're'})
    r = r.sort('route','rs').with_columns(pl.col('re').cum_max().over('route'))
    found = (left.sort('route','end').join_asof(r, left_on='end', right_on='rs', by='route',
              strategy='backward', allow_exact_matches=False, check_sortedness=False)
             .filter(pl.col('re') > pl.col('start')))
    return found['identity']


def qualifying_pieces(left, right):
    """Retain every clipped pair, with its multiplicity at each instant."""
    r = right.rename({'start': 'rs', 'end': 're'})
    keep = ['value'] if 'value' in left.columns else []
    return (left.lazy().join(r.lazy(), on='route', how='inner')
            .filter((pl.col('start') < pl.col('re')) & (pl.col('rs') < pl.col('end')))
            .select(*keep, pl.max_horizontal('start','rs').alias('start'),
                    pl.min_horizontal('end','re').alias('end')).collect(engine='streaming'))


def finish(comp, node, rule, left, right):
    """Bind the proven prefix to the original certified continuation, including empty domains."""
    from .codec import decode_records
    from .fast import try_leaf
    from .algebra import Record
    from .kernels import Message, execute_node, query_id
    from .planner import Interface
    from .ready_merge import ColumnarReady
    start = perf_counter()
    if rule['mode'] == 'witness':
        # All versions of each identity have the same owner. The final COUNT
        # observes one non-NULL fold result per witness, including count zero
        # in the existing domain. Use the node's own registered partial state.
        n = witness_identities(left,right).n_unique()
        summary = node.interface.summary
        state = summary.lift(comp.query,1,n) if n else summary.combine(comp.query, [])
        record = Record(None,None,{'__state__':state})
        message = Message(node.node,node.cells,query_id(comp.query),comp.layout.snapshot,node.interface,[record])
        trace = dict(actual_kernel='join_witness_count',native_join=dict(rows=n,method='witness',position=0))
        return message, dict(native_kernel_trace=trace,native_kernel_seconds=perf_counter()-start,
                             compact_join_rule=rule['mode'],native_join_columnar=False)
    pieces = qualifying_pieces(left, right)
    # The AT consumes the bag of active values before any later step can observe
    # a key. Fresh piece identities meet its typed interface and preserve that bag.
    pieces = pieces.with_row_index('identity')
    table = pieces.with_columns(pl.struct(pl.col('identity').cast(pl.String).alias('key')).alias('key')).drop('identity')
    if 'value' not in table.columns:
        table = table.with_columns(pl.lit(1, dtype=pl.Int64).alias('value'))
    elif table.schema['value'] == pl.Int64 and table['value'].min() == -(2**63):
        # The legacy bindings inspect absolute values. Widen the exceptional
        # signed minimum before they compute the aggregate's overflow guard.
        table = table.with_columns(pl.col('value').cast(pl.Int128))
    fields = {k:dict(kind='scaled',column=c,scale=str(scale)) for k,c,scale in (
        ('$from','start',rule['time_scale']), ('$to','end',rule['time_scale']), ('value','value',rule['value_scale']))}
    fields.update(key=dict(kind='json_struct',column='key'), group=dict(kind='literal',value='all'))
    desc = dict(fields=fields,rows=table.height,temporal=True,state_width=0,has_state=False)
    prefix = rule['prefix']
    suffix = replace(node, actions=tuple(a for a in node.actions if a.rule != 'READ' and a.at >= prefix))
    trace = {}
    result = try_leaf(comp,suffix,table,{'records':desc},initial_prefix=prefix,columnar_ready=True,trace=trace)
    if result is None:
        result = execute_node(comp,suffix,initial=(Interface(prefix),decode_records(table,desc)))
        trace['actual_kernel'] = 'general_exact'
    trace['native_join'] = dict(rows=pieces.height, method=rule['mode'], position=0)
    return result, dict(native_kernel_trace=trace, native_kernel_seconds=perf_counter()-start,
                        compact_join_rule=rule['mode'], native_join_columnar=isinstance(result,ColumnarReady))
