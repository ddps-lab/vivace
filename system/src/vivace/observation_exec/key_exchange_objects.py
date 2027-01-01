"""One immutable Parquet per producer, with authenticated range manifests.

The manifest occupies the Parquet footer. Its byte-range reference and the
whole-object reference are committed together; they name one physical object.
Every data span has its own digest, so a reducer can authenticate just its
partition. Typed empty partitions are present in the manifest without data RGs.
"""
from contextlib import contextmanager
from hashlib import sha256
import io
import json
from tempfile import TemporaryFile

import polars as pl

from .algebra import NotAdmitted
from .exchange_io import KEY_READER_PARALLELISM, ordered_map, read_exact_range
from .runtime_common import json_bytes
from .serde import encode

KIND = 'runtime_key_row_groups_v1'
OBJECT_FORMAT = 'runtime_key_range_object_v1'
MANIFEST_FORMAT = 'runtime_key_range_footer_v1'
SPAN_BYTES = 4 * 1024 * 1024
FOOTER_BYTES = 16 * 1024 * 1024
META = b'vivace.key_exchange_manifest'


def native_key(table, description, field):
    desc = description.get('fields', {}).get(field, {})
    value = pl.col(desc.get('column', ''))
    if desc.get('kind') == 'json_struct':
        value = value.struct.field('key')
    elif desc.get('kind') == 'string':
        from .key_exchange import canonical_key
        fast = canonical_key(table[desc['column']]) if table.height else None
        if fast is not None:
            # Canonical integer text: the decoded key is that integer (checked there).
            return pl.lit(fast[1].cast(pl.Int64, strict=True))
        value = value.str.json_decode(pl.Struct({'key': pl.String})).struct.field('key')
    elif desc.get('kind') == 'literal' and isinstance(desc.get('value'), str):
        value = pl.lit(desc['value']).str.json_decode(pl.Struct({'key': pl.String})).struct.field('key')
    else:
        raise NotAdmitted('KEY_EXCHANGE_KEY', 'Native integer identity encoding required')
    number = value.cast(pl.Int64, strict=True)
    if table.height and table.select(number.is_null().any() | (number.cast(pl.String) != value).any()).item():
        raise NotAdmitted('KEY_EXCHANGE_KEY', 'Noncanonical or null native integer key')
    return number


def arrow_wire(table):
    """Arrow cannot read Parquet's Int128 integer extension; keep both words."""
    names, expressions, words = set(table.columns), [], {}
    for index, (name, dtype) in enumerate(table.schema.items()):
        if dtype != pl.Int128:
            expressions.append(pl.col(name))
            continue
        hi, lo = f'__vivace_i128_{index}_hi', f'__vivace_i128_{index}_lo'
        if hi in names or lo in names:
            raise NotAdmitted('KEY_EXCHANGE_SCHEMA', 'Reserved wide-integer columns are occupied')
        divisor = pl.lit(2**64, dtype=pl.Int128)
        expressions += [(pl.col(name) // divisor).cast(pl.Int64).alias(hi),
                        (pl.col(name) % divisor).cast(pl.UInt64).alias(lo)]
        words[name] = [hi, lo]
    return table.select(expressions), dict(int128=words, columns=table.columns)


def restore_wire(table, wire):
    for name, (hi, lo) in wire['int128'].items():
        if table[hi].null_count() != table[lo].null_count():
            raise NotAdmitted('KEY_EXCHANGE_SCHEMA', 'Wide integer validity words differ')
        table = table.with_columns((pl.col(hi).cast(pl.Int128) * pl.lit(2**64, dtype=pl.Int128)
                                    + pl.col(lo).cast(pl.Int128)).alias(name)).drop(hi, lo)
    return table.select(wire['columns'])


def _offset_digest(manifest):
    return sha256(json_bytes({k: manifest[k] for k in
        ('partitions', 'ranges', 'row_groups', 'spans', 'data_end', 'row_group_rows', 'span_bytes')})).hexdigest()


def write_producer_object(store, prefix, table, description, *, producer, contract, binding,
                          row_group_rows=131072, span_bytes=SPAN_BYTES,producer_sort=False):
    from .native_dependencies import ensure_arrow
    ensure_arrow(getattr(store, 'client', None))
    import pyarrow.parquet as pq
    from .key_exchange import range_indices
    from .native_objects import _exchange_binding, _exchange_partitions
    _exchange_binding(binding)
    units = contract.ownership.units
    _exchange_partitions(units)
    if (not producer or description.get('rows') != table.height
            or type(row_group_rows) is not int or not 1 <= row_group_rows <= 131072
            or type(span_bytes) is not int or not 1 <= span_bytes <= SPAN_BYTES):
        raise NotAdmitted('KEY_EXCHANGE_SCHEMA', 'Positive bounded row groups and matching row count required')
    route = dict(contract.fields)['history']
    key = native_key(table, description, route) if table.height else pl.lit(None, dtype=pl.Int64)
    table = table.with_columns(key.alias('__vivace_join_key'))
    # Equal-key order is deterministic. The logical identity need not use the
    # same order as the native routing key.
    fields = description['fields']
    ordering = ['__vivace_join_key', *[fields[n]['column'] for n in ('key', '$from')
                                      if n in fields and 'column' in fields[n]]]
    if producer_sort and table.height:
        ordering=['__vivace_join_key',fields['$from']['column'],fields['key']['column']]
    table = table.sort(ordering)
    parts = (range_indices(table, description, contract) if table.height
             else pl.Series('partition', [], dtype=pl.UInt32))
    wire_table, wire = arrow_wire(table)
    schema = wire_table.to_arrow().schema
    output = io.BytesIO()
    ranges, ownership = {}, []
    with pq.ParquetWriter(output, schema, compression='zstd') as writer:
        for number, unit in enumerate(units):
            frame = wire_table.filter(parts == number)
            groups = []
            for offset in range(0, frame.height, row_group_rows):
                groups.append(len(ownership)); ownership.append(unit)
                writer.write_table(frame.slice(offset, row_group_rows).to_arrow(), row_group_size=row_group_rows)
            ranges[unit] = dict(rows=frame.height, row_groups=groups, spans=[])
    body = output.getvalue()
    metadata = pq.read_metadata(io.BytesIO(body))
    footer_start = len(body) - int.from_bytes(body[-8:-4], 'little') - 8
    spans, groups = [], []
    for index in range(metadata.num_row_groups):
        group = metadata.row_group(index)
        pieces = []
        for column_index in range(group.num_columns):
            column = group.column(column_index)
            begin = min(x for x in (column.dictionary_page_offset, column.data_page_offset)
                        if x is not None and x >= 4)
            pieces.append((begin, begin + column.total_compressed_size))
        start, stop = min(a for a, _ in pieces), max(b for _, b in pieces)
        ids = []
        for begin in range(start, stop, span_bytes):
            end = min(stop, begin + span_bytes)
            ids.append(len(spans))
            spans.append(dict(start=begin, stop=end, sha256=sha256(body[begin:end]).hexdigest()))
        groups.append(dict(index=index, rows=group.num_rows, spans=ids))
        ranges[ownership[index]]['spans'].extend(ids)
    manifest = dict(kind=KIND, producer=producer, binding=dict(binding),
        routing_sha256=sha256(json_bytes(encode(contract))).hexdigest(),
        partitions=list(units), ranges=ranges, row_groups=groups, spans=spans,
        records=dict(description), wire=wire, data_end=footer_start,
        row_group_rows=row_group_rows, span_bytes=span_bytes,
        ordering='native_join_key_then_identity_then_start')
    if producer_sort:
        manifest.update(ordering='native_join_key_then_start_then_identity',sorted_by=[route,'$from'])
    manifest['offsets_sha256'] = _offset_digest(manifest)
    footer = io.BytesIO()
    # write_metadata preserves physical RG offsets. Replace just the original
    # footer, retaining every data page and its independently recorded digest.
    pq.write_metadata(schema.with_metadata({**(schema.metadata or {}), META: json_bytes(manifest)}),
                      footer, metadata_collector=[metadata])
    tail = footer.getvalue()[4:]
    if len(tail) > FOOTER_BYTES:
        raise NotAdmitted('KEY_EXCHANGE_MEMORY', 'Range footer exceeds the bounded metadata reserve')
    data = body[:footer_start] + tail
    reference = {**store.put(prefix + '.parquet', data), 'rows': table.height}
    footer_ref = dict(key=reference['key'], bytes=len(tail), sha256=sha256(tail).hexdigest(),
                      rows=table.height, byte_range=[footer_start, len(data)])
    return dict(object=reference, manifest=footer_ref), manifest


def validate_publication(contract, manifest, reference, footer, *, producer, binding):
    """RangeCoPartition's dynamic object/offset proof, bound by the commit."""
    units = list(contract.ownership.units)
    if (manifest.get('kind') != KIND or manifest.get('producer') != producer
            or manifest.get('binding') != binding
            or manifest.get('routing_sha256') != sha256(json_bytes(encode(contract))).hexdigest()
            or manifest.get('partitions') != units or set(manifest.get('ranges', {})) != set(units)
            or manifest.get('data_end') != footer['byte_range'][0]
            or manifest.get('records', {}).get('rows') != reference['rows']
            or manifest.get('offsets_sha256') != _offset_digest(manifest)
            or (manifest.get('ordering'),manifest.get('sorted_by')) not in (
                ('native_join_key_then_identity_then_start',None),
                ('native_join_key_then_start_then_identity',[dict(contract.fields)['history'],'$from']))):
        raise NotAdmitted('KEY_EXCHANGE_IDENTITY', 'Object, offset manifest or routing binding changed')
    spans, groups = manifest['spans'], manifest['row_groups']
    if (type(manifest.get('span_bytes')) is not int or not 1 <= manifest['span_bytes'] <= SPAN_BYTES
            or type(manifest.get('row_group_rows')) is not int or not 1 <= manifest['row_group_rows'] <= 131072):
        raise NotAdmitted('KEY_EXCHANGE_OFFSET', 'Invalid bounded data-span or row-group limit')
    end = 4
    for span in spans:
        if (type(span.get('start')) is not int or type(span.get('stop')) is not int
                or not end <= span['start'] < span['stop'] <= manifest['data_end']
                or span['stop'] - span['start'] > manifest['span_bytes']
                or len(span.get('sha256', '')) != 64):
            raise NotAdmitted('KEY_EXCHANGE_OFFSET', 'Data spans overlap or escape the committed object')
        end = span['stop']
    if [g['index'] for g in groups] != list(range(len(groups))):
        raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Row-group indices must be complete and unique')
    owned_groups, owned_spans = [], []
    for unit in units:
        part = manifest['ranges'][unit]
        ids = part['row_groups']
        if (any(type(i) is not int or not 0 <= i < len(groups) for i in ids)
                or part['rows'] != sum(groups[i]['rows'] for i in ids)
                or part['spans'] != [s for i in ids for s in groups[i]['spans']]):
            raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Range rows and spans differ from row groups')
        owned_groups.extend(ids); owned_spans.extend(part['spans'])
    if (owned_groups != list(range(len(groups))) or owned_spans != list(range(len(spans)))
            or sum(p['rows'] for p in manifest['ranges'].values()) != reference['rows']
            or any(not 0 < g['rows'] <= manifest['row_group_rows'] for g in groups)):
        raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'All producer rows and offsets require one owner')
    return dict(object_sha256=reference['sha256'], manifest_sha256=footer['sha256'],
                offsets_sha256=manifest['offsets_sha256'])


def checked_publications(publications, producers):
    publications = list(publications)
    if (not producers or len(producers) != len(set(producers))
            or len(publications) != len(producers)
            or {p.get('producer') for p in publications} != set(producers)):
        raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Every producer must commit exactly one object and manifest')
    by_name, seen = {p['producer']: p for p in publications}, set()
    for publication in publications:
        obj, footer = publication['object'], publication['manifest']
        bounds = footer.get('byte_range')
        if (obj['key'] in seen or footer.get('key') != obj['key']
                or not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or any(type(v) is not int for v in bounds) or not 4 <= bounds[0] < bounds[1] == obj['bytes']
                or bounds[1] - bounds[0] != footer['bytes'] or footer['rows'] != obj['rows']
                or any(len(r.get('sha256', '')) != 64 for r in (obj, footer))):
            raise NotAdmitted('KEY_EXCHANGE_OFFSET', 'Publication references require one immutable object and footer')
        seen.add(obj['key'])
    return [by_name[p] for p in producers]


@contextmanager
def open_partition(store, publication, *, partition, contract, binding, metrics,scratch_budget=None):
    from .native_dependencies import ensure_arrow
    ensure_arrow(getattr(store, 'client', None))
    import pyarrow.parquet as pq
    from .key_exchange import validate_range_table
    obj, footer = publication['object'], publication['manifest']
    if footer['bytes'] > FOOTER_BYTES:
        raise NotAdmitted('KEY_EXCHANGE_MEMORY', 'Range footer exceeds the bounded metadata reserve')
    start, stop = footer['byte_range']
    data = read_exact_range(store, obj, start, stop, footer['sha256'])
    store.gets += 1; store.read_bytes += len(data)
    metrics['key_exchange_range_gets'] += 1
    metrics['key_exchange_read_bytes'] += len(data)
    metadata = pq.read_metadata(io.BytesIO(b'PAR1' + data))
    try:
        manifest = json.loads(metadata.metadata[META])
    except (KeyError, TypeError, ValueError) as error:
        raise NotAdmitted('KEY_EXCHANGE_IDENTITY', 'Missing authenticated row-group manifest') from error
    contract.certify_object(manifest, obj, footer, producer=publication['producer'], binding=binding)
    if partition not in manifest['ranges']:
        raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Unknown range partition')
    part = manifest['ranges'][partition]
    if metadata.num_row_groups != len(manifest['row_groups']) or any(
        metadata.row_group(i).num_rows != g['rows'] for i, g in enumerate(manifest['row_groups'])):
        raise NotAdmitted('KEY_EXCHANGE_OFFSET', 'Parquet footer differs from its row-group manifest')
    for index, group in enumerate(manifest['row_groups']):
        chunks = [metadata.row_group(index).column(i) for i in range(metadata.row_group(index).num_columns)]
        starts = [min(v for v in (c.dictionary_page_offset, c.data_page_offset)
                      if v is not None and v >= 4) for c in chunks]
        group_start, group_stop = min(starts), max(a+c.total_compressed_size for a,c in zip(starts,chunks))
        spans = [manifest['spans'][i] for i in group['spans']]
        if (not spans or spans[0]['start'] != group_start or spans[-1]['stop'] != group_stop
                or any(a['stop'] != b['start'] for a,b in zip(spans,spans[1:]))):
            raise NotAdmitted('KEY_EXCHANGE_OFFSET', 'Row-group spans must cover exactly the Parquet column chunks')
    from contextlib import nullcontext
    selected = [manifest['spans'][i] for i in part['spans']]
    scratch=len(data)+sum(s['stop']-s['start'] for s in selected)+4096*(len(selected)+2)
    with (scratch_budget.reserve(scratch) if scratch_budget else nullcontext()), TemporaryFile() as handle:
        handle.write(b'PAR1'); handle.seek(start); handle.write(data)
        def fetch(span):
            return span, read_exact_range(store, obj, span['start'], span['stop'], span['sha256'])
        for span, body in ordered_map(fetch, selected, KEY_READER_PARALLELISM):
            handle.seek(span['start']); handle.write(body)
            store.gets += 1; store.read_bytes += len(body)
            metrics['key_exchange_range_gets'] += 1
            metrics['key_exchange_read_bytes'] += len(body)
        handle.seek(0)
        metrics['key_exchange_objects_read'] += 1
        metrics['key_exchange_partition_rows'] += part['rows']
        metrics['key_exchange_row_groups_read'] += len(part['row_groups'])
        yield pq.ParquetFile(handle), manifest, part


def iter_partition_tables(store, publications, *, partition, producers, contract, binding,
                          batch_rows, metrics,scratch_budget=None,reroute=True):
    """`reroute=False` trusts each span's committed SHA-256 and the authenticated
    footer manifest for range ownership instead of re-routing every row."""
    from .key_exchange import validate_range_table
    if type(batch_rows) is not int or batch_rows < 1:
        raise NotAdmitted('KEY_EXCHANGE_BATCH', 'A positive decode batch size is required')
    for publication in checked_publications(publications, producers):
        with open_partition(store, publication, partition=partition, contract=contract,
                            binding=binding, metrics=metrics,scratch_budget=scratch_budget) as (parquet, manifest, part):
            total = 0
            batches = parquet.iter_batches(row_groups=part['row_groups'], batch_size=batch_rows, use_threads=False)
            found = False
            for batch in batches:
                found = True
                table = restore_wire(pl.from_arrow(batch), manifest['wire'])
                shape = {**manifest['records'], 'rows': table.height}
                if 'sorted_by' in manifest:shape['sorted_by']=manifest['sorted_by']
                if reroute:
                    validate_range_table(table, shape, contract, partition)
                total += table.height
                yield table, shape
            if not found:
                table = restore_wire(pl.from_arrow(parquet.read_row_groups([])), manifest['wire'])
                yield table, {**manifest['records'], 'rows': 0,
                    **({'sorted_by':manifest['sorted_by']} if 'sorted_by' in manifest else {})}
            if total != part['rows']:
                raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Decoded range does not match its committed row count')


def range_metrics():
    return dict(key_exchange_range_gets=0, key_exchange_read_bytes=0, key_exchange_objects_read=0,
                key_exchange_partition_rows=0, key_exchange_row_groups_read=0)


def read_partition_tables(store, publications, *, partition, producers, contract, binding, reroute=True):
    measured = range_metrics()
    pairs = list(iter_partition_tables(store, publications, partition=partition, producers=producers,
        contract=contract, binding=binding, batch_rows=131072, metrics=measured, reroute=reroute))
    measured['key_exchange_input_rows'] = measured['key_exchange_partition_rows']
    return pairs, measured
