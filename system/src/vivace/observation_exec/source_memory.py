"""Metadata-only footprint of the columns materialized by a native reader.

String views cost 16 bytes per row; their backing payload and simultaneous
kernel representations are covered by one global fitted copy multiplier.
Parquet uncompressed pages remain dictionary encoded and are not RAM sizes.
"""
from functools import lru_cache
from pathlib import Path


def bundle_memory_lifetime(compilation, node):
    """A supplied witness set remains resident in the containing worker.

Ordinary serial bundles keep only local object references between stages.
Witness consumers retain the existing conservative envelope until that shared
parent context has its own quantified lifetime contract.
"""
    if compilation.witness_sets or any(a.rule == 'WITNESS' for a in node.actions):
        return 'retained_witness_context'
    return 'serial_columnar_local_spill'


@lru_cache(maxsize=2048)
def _schema(path, size, modified):
    import pyarrow as pa
    import pyarrow.parquet as pq
    fields = pq.ParquetFile(path).schema_arrow
    def width(t):
        if pa.types.is_dictionary(t): return width(t.value_type)
        if pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_binary(t) or pa.types.is_large_binary(t):
            return 16
        if pa.types.is_boolean(t): return 1/8
        if pa.types.is_fixed_size_binary(t): return t.byte_width
        try: return t.bit_width / 8
        except (AttributeError, ValueError): return 16
    return {f.name: width(f.type) + (1/8 if f.nullable else 0) for f in fields}


def schema_widths(source):
    if source.get('schema_width_bytes') is not None:
        return source['schema_width_bytes'], 'supplied physical schema'
    path = Path(source.get('local_path', ''))
    if path.is_file():
        stat = path.stat()
        return _schema(str(path.resolve()), stat.st_size, stat.st_mtime_ns), 'Parquet footer schema'
    return None, 'missing schema: 16-byte field assumption'


def footprint(compilation, node, source, original):
    """Full source materialization unless the actual consumer accepts batches."""
    from .stream_windows import eligible
    from .stream_partials import first_lift, identity_insensitive_prefix
    from .input_form_planning import selected_binding
    source = selected_binding(compilation, source, node)
    if original.get('layout_form'):
        form = source['prepared_events']
        return dict(source_load_bytes=form['decoded_bytes'], source_loaded_rows=form['rows'],
            source_load_mode='prepared_event_frame', source_schema_origin='prepared decoded bytes')
    from .leaf_batching import execution_source, partial_contract, linear_event_lift, event_state_row_bytes
    source = execution_source(compilation, node, source)
    selected = first_lift(compilation, node, source)
    streaming = selected is not None or eligible(compilation, node, source)
    rows = original.get('scan_records', source['rows_before_admission'])
    from .storage_pricing import read_footprint
    physical = read_footprint(source)
    if physical is not None:
        rows = physical['decoded_rows']
    total_rows = rows
    contract = partial_contract(compilation, node, source, rows)
    # Decode can include boundary row groups. The operator only receives the
    # owned, clipped rows, whose immutable range/histogram upper may be smaller.
    owned_upper = physical['owned_rows'] if physical is not None else total_rows
    if original.get('physical_statistics') is not None:
        from .metadata_bounds import overlap_rows, epoch_us
        owned_upper = min(owned_upper, overlap_rows(original['physical_statistics'],
            epoch_us(source['start']), epoch_us(source['end'])))
    contract['kernel_rows'] = min(contract['kernel_rows'], owned_upper)
    if contract['raw_event_rows']:
        contract['raw_event_rows'] = 2*contract['kernel_rows']
    if selected is not None:
        rows = contract['resident_rows']
    elif streaming:
        rows = min(rows, source.get('batch_rows', 524288))
    elide = (selected is not None and source.get('identity_elision', 'auto') != 'disabled'
             and identity_insensitive_prefix(compilation, selected))
    pk = [] if elide else source.get('pk_columns', ())
    extra = [source.get('extra_columns', {}).get(n, n)
             for n in compilation.analysis.live[0] - {'key','group','value'}]
    sentinels = ()
    if source.get('dataset'):
        from vivace.core.config import resolve_dataset_spec
        sentinels = resolve_dataset_spec(source['dataset']).sentinel_columns
    columns = set([*pk, 'From', 'To', source['group_column'], source['value_column'],
                   *extra, *sentinels, 'Ceased'])
    if source.get('pk_bucket_partition'):
        columns.add(source['pk_bucket_partition']['pk_column'])
    if physical is not None and source.get('schema_adapter'):
        from .original_scd2 import physical_columns
        columns = set(physical_columns(source, columns))
    schema, origin = schema_widths(source)
    if schema is not None:
        columns &= schema.keys()
        row_width = sum(schema[c] for c in columns)
    else:
        # Exclude optional control fields when their existence is unknown.
        columns.discard('Ceased')
        row_width = len(columns) * 16
    event = linear_event_lift(compilation, node)
    event_fields = {}
    if event is not None and not source.get('prepared_events'):
        op = compilation.query.ops[event.at]
        field = 'endpoint_upper' if op.by == 'all' else 'group_endpoint_upper'
        # These fields are created from immutable source_statistics by
        # metadata_profile. An old cost-model endpoint estimate is not a bound.
        endpoint_upper = original.get(field)
        endpoint_upper = min(2*owned_upper, endpoint_upper) if endpoint_upper is not None else 2*owned_upper
        boundary = 2 if op.by == 'all' else 0
        event_fields = dict(source_raw_event_rows_upper=2*contract['kernel_rows'],
            source_event_state_rows_upper=endpoint_upper+boundary,
            source_event_state_row_bytes=event_state_row_bytes(compilation,event),
            source_event_state_bound_basis=('immutable_endpoint_upper' if original.get(field) is not None
                                           else 'twice_physical_input_rows_plus_scope_boundaries'),
            source_workspace_rows=contract['kernel_rows'])
    elif selected is not None:
        event_fields = dict(source_workspace_rows=contract['kernel_rows'])
    return dict(source_load_bytes=rows*row_width, source_loaded_rows=rows,
        source_load_mode='consumer_batches' if streaming and (selected is None or contract['batch_enforced']) else 'whole_source_frame',
        source_rows_before_batches=total_rows,
        **({'source_batch_contract':contract} if selected is not None or event is not None else {}),
        source_row_width_bytes=row_width, source_loaded_columns=sorted(columns),
        source_schema_origin=origin,
        **event_fields,
        **({'source_owned_rows':physical['owned_rows'],'source_read_bytes':physical['read_bytes']}
           if physical is not None else {}))


def descriptor_time_overlap(obj, source, kept, metadata=None):
    """(row groups of `kept` whose descriptor time range meets the source window, pruned count).

    A row group whose footer minimum start is at or after the window end, or
    whose footer maximum end is at or before the window start, holds no row
    that meets [start, end); the certified range reader skips exactly such a
    group (native_range.open_parquet_object). The descriptor rounds both
    bounds outward, so it never drops a group the reader keeps. Missing
    statistics keep the row group. For a schema-adapter source the reader
    prunes only groups whose sys_start/sys_end statistics have no nulls, so
    with the open footer (`metadata`) such a group is kept too, and without
    the footer no adapter group is pruned.
    """
    from datetime import datetime, timezone
    from .storage_pricing import _load_read_descriptor

    def moment(value):
        if value is None:
            return None
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    _, descriptor = _load_read_descriptor(obj)
    groups = descriptor['row_groups']
    start, end = moment(source['start']), moment(source['end'])
    adapter = bool(source.get('schema_adapter'))
    positions = None
    if adapter:
        if metadata is None:
            return list(kept), 0
        names = [metadata.schema.column(i).path for i in range(metadata.num_columns)]
        positions = [names.index(c) if c in names else None for c in ('sys_start', 'sys_end')]

    def certified(index):
        if not adapter:
            return True
        if None in positions:
            return False
        for position in positions:
            stats = metadata.row_group(index).column(position).statistics
            if stats is None or not stats.has_min_max or stats.null_count != 0:
                return False
        return True
    result = []
    for index in kept:
        group = groups[index]
        low, high = moment(group.get('from_min')), moment(group.get('to_max'))
        if ((low is not None and low >= end) or (high is not None and high <= start)) and certified(index):
            continue
        result.append(index)
    return result, len(kept) - len(result)


def structural_input(source, *, columns=None, keys=None, measured_widths=None, object_descriptor=None):
    """Cached footer accounting, invalidated by file size and modification time."""
    import json
    from copy import deepcopy
    path = Path((object_descriptor or source).get('local_path', ''))
    stat = path.stat() if path.is_file() else None
    payload = json.dumps(dict(source=source, columns=columns, keys=keys,
                              measured_widths=measured_widths, object_descriptor=object_descriptor), sort_keys=True)
    return deepcopy(_structural_input_cached(payload, stat.st_size if stat else None,
                                             stat.st_mtime_ns if stat else None))


@lru_cache(maxsize=2048)
def _structural_input_cached(payload, size, modified):
    import json
    return _structural_input(**json.loads(payload))


def _structural_input(source, *, columns=None, keys=None, measured_widths=None, object_descriptor=None):
    """Count the declared reader's row groups using local Parquet footers only.

    Range readers reuse their exact pruning routine without starting transfers
    or decoding a row. Other readers charge all object row groups. Variable
    data never receives a fixed-width guarantee; optional observed widths are
    returned separately for an explicitly measured diagnostic.
    """
    import math
    import pyarrow as pa
    import pyarrow.parquet as pq
    obj = source if object_descriptor is None else object_descriptor
    path = Path(obj.get('local_path', ''))
    if not path.is_file():
        return dict(status='unbounded', input_rows=None, row_groups=None,
                    reasons=['missing_local_footer'], object_sha256=obj.get('sha256'))
    if obj.get('bytes') is not None and path.stat().st_size != obj['bytes']:
        raise ValueError('Structural footer differs from immutable source size')
    handle = None
    parquet = pq.ParquetFile(path)
    wanted = list(columns if columns is not None else parquet.schema_arrow.names)
    if obj.get('storage_descriptor') and source.get('schema_adapter'):
        from .original_scd2 import physical_columns
        wanted = physical_columns(source, wanted)
    try:
        from .storage_pricing import read_footprint
        physical = read_footprint(obj)
        if physical is not None:
            # Pricing and Q1 share a conservative decode envelope. Planning
            # reads the immutable descriptor/footer, without executing the
            # reader's full local-file digest check for every virtual slice.
            kept = list(physical['row_groups'])
            scope = 'certified descriptor row groups before optional time pruning'
            if source.get('read_mode') == 'certified_ranges':
                # The reader uses the key ranges declared by the registered footer.
                kept, pruned = descriptor_time_overlap(obj, source, kept, parquet.metadata)
                if pruned:
                    scope = 'certified descriptor row groups after footer time-range pruning'
        elif source.get('read_mode') == 'certified_ranges':
            from .native_range import open_parquet_object
            parquet.close()
            handle = open_parquet_object(obj, source, client=None, columns=wanted,
                                         keys=keys, start_transfer=False)
            parquet, kept = handle.parquet, list(handle.kept)
            scope = 'declared certified range reader after time/key pruning'
        else:
            piece = obj.get('row_group_range')
            if piece is not None:
                if (piece.get('total') != parquet.num_row_groups
                        or any(type(piece.get(k)) is not int for k in ('start', 'stop', 'total'))
                        or not 0 <= piece['start'] <= piece['stop'] <= parquet.num_row_groups):
                    raise ValueError('Row-group piece differs from footer')
                kept = list(range(piece['start'], piece['stop']))
            else:
                kept = list(range(parquet.num_row_groups))
            scope = 'whole projected object; no unproved reader pruning'
        rows = sum(parquet.metadata.row_group(i).num_rows for i in kept)
        fixed, conditional, reasons, variable, fields = 0., 0., [], [], {}
        measured_widths = measured_widths or {}
        for name in wanted:
            if name not in parquet.schema_arrow.names:
                reasons.append('missing_column:' + name)
                continue
            field = parquet.schema_arrow.field(name)
            kind = field.type.value_type if pa.types.is_dictionary(field.type) else field.type
            nulls = 1/8 if field.nullable else 0
            footer_value = None
            if (pa.types.is_string(kind) or pa.types.is_large_string(kind)
                    or pa.types.is_binary(kind) or pa.types.is_large_binary(kind)):
                variable.append(name)
                reasons.append('variable_width:' + name)
                width = None
                # Account for the largest single encoded value in the buffer.
                from .width_contracts import footer_value_bytes
                footer_value = footer_value_bytes(parquet.metadata, name, kept)
                observed = measured_widths.get(name)
                if observed is not None:
                    if isinstance(observed, bool) or not isinstance(observed, (int, float)) or not math.isfinite(observed) or observed < 0:
                        raise ValueError('Observed column widths must be finite nonnegative bytes')
                    conditional += 16 + observed + nulls
                else:
                    conditional = float('nan')
            else:
                try:
                    width = (kind.byte_width if pa.types.is_fixed_size_binary(kind) else kind.bit_width/8) + nulls
                except (AttributeError, ValueError):
                    width = None
                    reasons.append('unsupported_width:' + name)
                if width is not None:
                    fixed += width
                    conditional += width
                else:
                    conditional = float('nan')
            fields[name] = dict(type=str(kind), fixed_width_bytes=width,
                                **({'footer_value_bytes_upper': footer_value} if footer_value is not None else {}))
        # An empty input has no variable-width payload to allocate.
        if not rows:
            reasons = []
        return dict(status='unbounded' if reasons else 'bounded', input_rows=rows,
            row_groups=kept, row_group_rows=[parquet.metadata.row_group(i).num_rows for i in kept],
            rows_basis='Parquet footer num_rows', scope=scope, fields=fields,
            row_width_bytes=None if reasons else fixed,
            measured_row_width_bytes=conditional if math.isfinite(conditional) else None,
            variable_columns=variable, reasons=reasons, object_sha256=obj.get('sha256'),
            source_path=str(path), source_bytes=path.stat().st_size,
            **({'owned_rows_upper':physical['owned_rows'],
                'priced_input_rows':physical['decoded_rows'],'priced_read_bytes':physical['read_bytes'],
                'ownership_rows_basis':physical['row_count_basis']}
               if physical is not None else {}))
    finally:
        if handle is not None:
            handle.file.close()
        parquet.close()
