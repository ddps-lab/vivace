"""Optional full-scan range/time metadata for axis-adaptive planning.

The scan is offline preparation. Query planning reads the immutable sidecar;
it never opens source data to infer a distribution or fit a coefficient.
"""
from collections import Counter
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path

from .storage_pricing import _reference


def _binding(source):
    return {k:source.get(k) for k in ('format','schema_adapter','pk_columns','group_column',
                                     'group_literal_value','extra_columns','time_unit')}


def scan_range_statistics(source,*,bin_us=86_400_000_000,batch_rows=65536):
    """Scan every row once; count rows per manifest key range exactly.

    The manifest supplies the ranges. A footer manifest's apportioned count of
    a range that shares a row group with its neighbour is replaced by the
    scanned count, which must lie within the manifest's rows_upper.
    """
    import pyarrow.parquet as pq
    import polars as pl
    from .key_ranges import filter_key_range,footer_digest
    from .original_scd2 import raw_key_columns,adapter_relation
    if type(bin_us) is not int or bin_us<=0 or type(batch_rows) is not int or batch_rows<=0:
        raise ValueError('Positive integer bin and batch sizes required')
    _,manifest=_reference(source['key_range_manifest'])
    from .storage_pricing import read_footprint
    priced=read_footprint(source)
    if priced is None or priced['storage_axis']!='key':
        raise ValueError('Exact range key counts require a key-ordered storage descriptor')
    path=Path(source['local_path'])
    with path.open('rb') as handle:
        if source.get('sha256') and file_digest(handle,'sha256').hexdigest()!=source['sha256']:
            raise ValueError('Range statistics require the immutable source')
        footer=footer_digest(handle)
    recorded=manifest['object']
    if (recorded['bytes']!=path.stat().st_size or (source.get('footer_sha256') and footer!=source['footer_sha256'])
            or any(k in recorded and source.get(k) and recorded[k]!=source[k] for k in ('sha256','footer_sha256'))):
        raise ValueError('Range statistics manifest differs from immutable source')
    raw=adapter_relation(source)
    start,end=('sys_start','sys_end') if raw else ('From','To')
    keys=raw_key_columns(source)
    columns=list(dict.fromkeys([*keys,start,end]))
    state=[dict(rows=0,keys=0,last=None,starts=Counter(),ends=Counter(),endpoints=Counter())
           for _ in manifest['ranges']]
    scanned=0
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(columns=columns,batch_size=batch_rows):
            frame=pl.from_arrow(batch);scanned+=frame.height
            if not raw:
                frame=frame.with_columns(pl.col(c).dt.epoch('us') for c in (start,end))
            if frame.select(pl.any_horizontal(pl.col(c).is_null() for c in [*keys,start,end]).any()).item():
                raise ValueError('Range statistics require known keys and endpoints')
            if frame.select((pl.col(start)>=pl.col(end)).any()).item():
                raise ValueError('Range statistics require positive half-open intervals')
            for piece,acc in zip(manifest['ranges'],state):
                part=filter_key_range(frame,piece['key_range'])
                if not part.height:continue
                first=tuple(part.select(keys).row(0));last=tuple(part.select(keys).row(-1))
                acc['rows']+=part.height
                acc['keys']+=part.select(pl.struct(keys).n_unique()).item()-(first==acc['last'])
                acc['last']=last
                for column,target in ((start,'starts'),(end,'ends')):
                    hist=part.select((pl.col(column)//bin_us*bin_us).alias('bin')).group_by('bin').len()
                    acc[target].update({int(b):int(n) for b,n in hist.iter_rows()})
                # A by-all state can change only at a distinct endpoint.
                # Sum per-batch distinct counts: duplicates across batches
                # remain over-counted, so memory stays bounded by batch_rows
                # while the resulting histogram remains an upper bound.
                points=pl.concat([part[start],part[end]]).unique().to_frame('time')
                hist=points.select((pl.col('time')//bin_us*bin_us).alias('bin')).group_by('bin').len()
                acc['endpoints'].update({int(b):int(n) for b,n in hist.iter_rows()})
    if scanned!=manifest['rows'] or any(
            a['rows']!=r['rows'] if r.get('rows_exact',True) else a['rows']>r['rows_upper']
            for a,r in zip(state,manifest['ranges'])):
        raise ValueError('Full-scan counts differ from the range manifest')
    def finish(acc):
        n=acc['rows'];g=(1 if n else 0) if raw or 'group_literal_value' in source else n
        occurrences=acc['starts']+acc['ends']
        constant_group=bool(raw) or 'group_literal_value' in source
        return dict(schema=1,object_sha256=source.get('sha256'),rows=n,keys=acc['keys'],groups=g,
            starts=[[b,b+bin_us,count] for b,count in sorted(acc['starts'].items())],
            ends=[[b,b+bin_us,count] for b,count in sorted(acc['ends'].items())],
            endpoints=[[b,b+bin_us,count,count if constant_group else occurrences[b]]
                       for b,count in sorted(acc['endpoints'].items())],
            **({'group_values':['all'] if n else []} if raw else {}),
            row_count_basis='full_scan_range_counts',time_count_basis='full_scan_endpoint_histogram_upper',
            endpoint_count_basis='sum_of_batch_distinct_counts_upper')
    whole=dict(rows=scanned,keys=sum(a['keys'] for a in state),
        starts=sum((a['starts'] for a in state),Counter()),ends=sum((a['ends'] for a in state),Counter()),
        endpoints=sum((a['endpoints'] for a in state),Counter()))
    return dict(kind='native_range_statistics_v1',object_sha256=source.get('sha256'),
        object_bytes=path.stat().st_size,footer_sha256=footer,rows_verified=scanned,
        range_manifest_sha256=source['key_range_manifest']['sha256'],binding=_binding(source),
        bin_us=bin_us,batch_rows=batch_rows,verification='full_scan',whole=finish(whole),
        ranges=[dict(key_range=p['key_range'],statistics=finish(a)) for p,a in zip(manifest['ranges'],state)])


def source_range_statistics(source):
    # Validate each immutable reference before reusing its bound statistics.
    # Query windows are applied later and are not part of a full-range count.
    stats_path,_=_reference(source['range_statistics'])
    manifest_path,_=_reference(source['key_range_manifest'])
    selected=source.get('key_range')
    key={k:selected.get(k) for k in ('columns','lo','hi')} if selected else None
    return _validated_statistics(str(stats_path),source['range_statistics']['sha256'],
        str(manifest_path),source['key_range_manifest']['sha256'],source.get('sha256'),source.get('bytes'),
        json.dumps(_binding(source),sort_keys=True),json.dumps(key,sort_keys=True))


@lru_cache(maxsize=2048)
def _validated_statistics(stats_path,stats_sha,manifest_path,manifest_sha,object_sha,object_bytes,binding,key):
    _,document=_reference(dict(path=stats_path,sha256=stats_sha))
    _,manifest=_reference(dict(path=manifest_path,sha256=manifest_sha))
    if (document.get('kind')!='native_range_statistics_v1' or document.get('verification')!='full_scan'
            or document.get('object_sha256')!=object_sha
            or document.get('object_bytes')!=object_bytes
            or document.get('rows_verified')!=manifest['rows']
            or document.get('range_manifest_sha256')!=manifest_sha
            or document.get('binding')!=json.loads(binding)):
        raise ValueError('Range statistics must match the immutable object, range manifest and binding')
    key=json.loads(key)
    choices=[p['statistics'] for p in document['ranges'] if p['key_range']==key] if key else [document['whole']]
    if len(choices)!=1:
        raise ValueError('Range statistics have no exact ownership match')
    stats=choices[0]
    expected=manifest['rows']
    if key:
        entry=next(p for p in manifest['ranges'] if p['key_range']==key)
        expected=entry['rows']
        if not entry.get('rows_exact',True):
            # The footer manifest apportioned this range; the scan counted it.
            if type(stats.get('rows')) is not int or not 0<=stats['rows']<=entry['rows_upper']:
                raise ValueError('Invalid immutable range histogram counts')
            expected=stats['rows']
    distinct=stats.get('endpoint_count_basis')=='sum_of_batch_distinct_counts_upper'
    endpoint_count=sum(row[2] for row in stats['endpoints'])
    grouped_count=sum(row[3] for row in stats['endpoints'])
    valid_endpoints=(0<=endpoint_count<=grouped_count<=2*expected and
                     (not expected or endpoint_count>=2)) if distinct else endpoint_count==grouped_count==2*expected
    if (stats.get('schema')!=1 or stats.get('object_sha256')!=object_sha or stats['rows']!=expected
            or any(type(stats[k]) is not int or not 0<=stats[k]<=expected for k in ('keys','groups'))
            or any(sum(row[2] for row in stats[k])!=expected for k in ('starts','ends'))
            or not valid_endpoints
            or any(not a<b or type(e) is not int or type(g) is not int or not 0<=e<=g
                   for a,b,e,g in stats['endpoints'])
            or any(not a<b or type(n) is not int or n<0 for k in ('starts','ends') for a,b,n in stats[k])):
        raise ValueError('Invalid immutable range histogram counts')
    return stats
