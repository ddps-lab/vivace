"""Disjoint original-row ownership over immutable materialized interval files."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .algebra import NotAdmitted
from .runtime_common import json_bytes
from .native_objects import validate_sources
from .planner import layout
from .serde import encode
from .native import to_utc


def original_row_pieces(old_spec, sources, *, max_rows):
    import pyarrow.parquet as pq
    if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 1:
        raise ValueError('max_rows must be a positive integer')
    validate_sources(old_spec, sources)
    began = perf_counter()
    common = ('dataset', 'format', 'pk_columns', 'group_column', 'value_column', 'extra_columns', 'group_literal_value')
    first = next(iter(sources.values()))
    if any(to_utc(s['epoch']) != to_utc(first['epoch']) for s in sources.values()):
        raise NotAdmitted('SOURCE_OWNERSHIP', 'Original row pieces require one common time origin')
    if any(any(s.get(k) != first.get(k) for k in common) for s in sources.values()):
        raise NotAdmitted('SOURCE_OWNERSHIP', 'Pieces require one native row interpretation')
    objects = {}
    for s in sources.values():
        for obj in [*s.get('carry_sources', ()), s]:
            if obj['s3_uri'] in objects and any(objects[obj['s3_uri']].get(k) != obj.get(k)
                                                for k in ('sha256', 'bytes', 'etag', 'footer_sha256')):
                raise NotAdmitted('SOURCE_OWNERSHIP', 'One immutable version per original object')
            objects[obj['s3_uri']] = obj
    start = min((s['start'] for s in sources.values()), key=to_utc)
    end = max((s['end'] for s in sources.values()), key=to_utc)
    prepared, footer_bytes, original_rows = [], 0, 0
    from .key_ranges import footer_digest
    for uri, obj in sorted(objects.items()):
        # Bind row pieces to the immutable input object.
        path = Path(obj['local_path'])
        with path.open('rb') as f:
            footer_sha256 = footer_digest(f)
            f.seek(-8, 2)
            footer_bytes += int.from_bytes(f.read(4), 'little') + 8
        if (path.stat().st_size != obj['bytes']
                or obj.get('footer_sha256') is not None and footer_sha256 != obj['footer_sha256']):
            raise NotAdmitted('NATIVE_SNAPSHOT', 'Original file differs from its manifest')
        footer = pq.ParquetFile(path).metadata
        original_rows += footer.num_rows
        begin, rows = 0, 0
        ranges = []
        for i in range(footer.num_row_groups):
            n = footer.row_group(i).num_rows
            if rows and rows + n > max_rows:
                ranges.append((begin, i, rows));begin, rows = i, 0
            rows += n
        if begin < footer.num_row_groups:
            ranges.append((begin, footer.num_row_groups, rows))
        if not ranges:
            # An empty file contributes the identity but remains in coverage.
            ranges.append((0, 0, 0))
        for lo, hi, rows in ranges:
            source = {k:first[k] for k in common if k in first}
            source.update({k:obj[k] for k in ('local_path', 's3_uri', 'bytes', 'sha256', 'etag') if obj.get(k)})
            source['footer_sha256'] = footer_sha256
            source.update(start=start, end=end, epoch=first['epoch'], read_mode='certified_ranges',
                          rows_before_admission=rows,
                          row_group_range={'start':lo, 'stop':hi, 'total':footer.num_row_groups},
                          storage_manifest_sha256=first.get('storage_manifest_sha256'))
            prepared.append(source)
    units = tuple('rows-'+str(i) for i in range(len(prepared)))
    spec = replace(layout(units, (old_spec.cuts[0], old_spec.cuts[-1]), 'K', shards=len(units)),
                   contribution_partition=True)
    result = {}
    for tile, unit, source in zip(spec.tiles, units, prepared):
        result[tile.name] = {**source, 'owner_unit':unit}
    spec = replace(spec, snapshot=sha256(json_bytes({'sources':result,'layout':encode(spec)})).hexdigest())
    validate_sources(spec, result)
    return spec, result, {'original_objects':len(objects), 'pieces':len(result), 'original_rows':original_rows,
                          'footer_bytes_read':footer_bytes, 'max_rows_target':max_rows,
                          'largest_piece_rows':max(s['rows_before_admission'] for s in result.values()),
                          'preparation_seconds':perf_counter()-began, 'preparation_role':'footer identity verification and footer partition; no data read or rewrite'}


def validate_piece_coverage(sources):
    groups = {}
    for s in sources.values():
        groups.setdefault(s['s3_uri'], []).append(s)
    for group in groups.values():
        if not any('row_group_range' in s for s in group):
            if len(group) != 1:
                raise NotAdmitted('SOURCE_OWNERSHIP', 'Original object has multiple owners')
            continue
        if not all('row_group_range' in s for s in group):
            raise NotAdmitted('SOURCE_OWNERSHIP', 'Cannot mix whole and sliced ownership')
        common = {k:v for k,v in group[0].items() if k not in ('row_group_range','owner_unit','rows_before_admission')}
        end, total = 0, group[0]['row_group_range']['total']
        for s in sorted(group, key=lambda s:s['row_group_range']['start']):
            r = s['row_group_range']
            if ({k:v for k,v in s.items() if k not in ('row_group_range','owner_unit','rows_before_admission')} != common
                or any(not isinstance(r.get(k),int) or isinstance(r[k],bool) for k in ('start','stop','total'))
                or r['total'] != total or r['start'] != end
                or not 0 <= r['start'] <= r['stop'] <= total
                or (r['start'] == r['stop'] and (total != 0 or len(group) != 1))):
                raise NotAdmitted('SOURCE_OWNERSHIP', 'Pieces need disjoint complete original row coverage')
            end = r['stop']
        if end != total:
            raise NotAdmitted('SOURCE_OWNERSHIP', 'Missing original row-group suffix')
