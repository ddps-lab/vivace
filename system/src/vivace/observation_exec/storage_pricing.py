"""Read-volume evidence for descriptor-enabled planner candidates.

Owned rows are distinct from decoded row-group rows. Key-range row groups come
from the descriptor's leading-key footer bounds (key_ranges.group_overlaps);
no key-range certificate is read. These costs grant no ownership or
completion contract; the planner validates those separately.
"""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from functools import lru_cache

from .storage_descriptors import load_descriptor


def has_read_descriptor(source):
    """Path/digest references opt into axis pricing; inline widths stay M2-only."""
    ref=source.get('storage_descriptor')
    return isinstance(ref,dict) and 'path' in ref


def _reference(ref):
    if not isinstance(ref,dict) or not isinstance(ref.get('path'),str) or not ref.get('sha256'):
        raise ValueError('Immutable metadata reference requires path and sha256')
    path=Path(ref['path'])
    stat=path.stat()
    return path,_read_reference(str(path),ref['sha256'],stat.st_size,stat.st_mtime_ns)


@lru_cache(maxsize=2048)
def _read_reference(path,digest,size,modified):
    path=Path(path)
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError('Immutable metadata reference digest mismatch')
    return json.loads(gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw)


@lru_cache(maxsize=2048)
def _validated_descriptor(path,digest,expected):
    return load_descriptor(path,expected_object=dict(expected))


def _load_read_descriptor(source):
    """Load the footer descriptor referenced by the input."""
    ref=source['storage_descriptor']
    path,_=_reference(ref)
    expected=tuple((k,source[k]) for k in ('sha256','bytes','etag','footer_sha256') if k in source)
    return path,_validated_descriptor(str(path),ref['sha256'],expected)


def descriptor_key_groups(groups,lo,hi,width):
    """Row groups a key-range reader opens, by the descriptor's leading-key footer bounds."""
    from .key_ranges import group_overlaps
    selected=[]
    for g in groups:
        if not g['rows']:continue
        if g.get('leading_key_min') is None or g.get('leading_key_max') is None:
            raise ValueError('Key-range pricing needs leading-key footer bounds')
        if group_overlaps(g['rows'],g['leading_key_min'],g['leading_key_max'],lo,hi,width):
            selected.append(g['index'])
    return selected


def read_footprint(source):
    """Return priced rows/bytes, or None for the unchanged legacy path."""
    ref=source.get('storage_descriptor')
    if ref is None:
        return None
    # M2 also accepts inline width contracts or registry paths. Preserve that
    # interface; read pruning/pricing requires the explicit immutable sidecar.
    if isinstance(ref,(str,Path)) or isinstance(ref,dict) and ref.get('kind')=='storage_descriptor_v1':
        return None
    path,descriptor=_load_read_descriptor(source)
    obj=descriptor['object'];groups=descriptor['row_groups']
    axis='key' if source.get('key_range') else 'time'
    selected=list(range(len(groups)))
    owned=obj['rows']
    basis='whole_object_upper'
    key_range=source.get('key_range')
    indexed=bool(key_range) and descriptor['keys']['physical_columns'][:len(key_range['columns'])]==key_range['columns']
    if key_range and (indexed or descriptor['ordering']['axis']=='key'):
        # Footer bounds of the physical key select row groups whatever the
        # physical order; a key range over other columns reads the object.
        _,manifest=_reference(source.get('key_range_manifest'))
        recorded=manifest.get('object',{})
        if (manifest.get('kind')!='native_key_range_manifest_v1'
                or recorded.get('bytes')!=obj['bytes']
                or any(k in recorded and k in obj and recorded[k]!=obj[k] for k in ('sha256','footer_sha256'))
                or manifest['rows']!=obj['rows']
                or sum(r['rows'] for r in manifest['ranges'])!=obj['rows']
                or manifest.get('coverage')!='exhaustive_disjoint_native_tuple_half_open'):
            raise ValueError('Range manifest does not describe this complete immutable object')
        key={k:source['key_range'].get(k) for k in ('columns','lo','hi')}
        matches=[r for r in manifest['ranges'] if r['key_range']==key]
        if len(matches)!=1:
            raise ValueError('Requested key range has no manifest count')
        piece=matches[0]
        # Footer manifests apportion a group that straddles a cut; the owned
        # count used as an upper is then the manifest's valid rows_upper.
        owned=piece['rows'] if piece.get('rows_exact',True) else piece['rows_upper']
        width=len(key['columns']);lo,hi=key['lo'],key['hi']
        if (manifest.get('key_columns')!=key['columns']
                or descriptor['keys']['physical_columns'][:width]!=key['columns']):
            raise ValueError('Range manifest key columns differ from the physical key')
        # The range reader opens each group that can overlap the requested keys.
        selected=descriptor_key_groups(groups,lo,hi,width)
        listed=set(piece['row_groups'])
        if (not (listed==set(selected) if width==1 else listed<=set(selected))
                or type(owned) is not int or not 0<=owned<=sum(groups[i]['rows'] for i in selected)):
            raise ValueError("Range manifest row groups disagree with the footer's overlapping row groups")
        basis='footer_range_manifest' if piece.get('rows_exact',True) else 'footer_range_manifest_upper'
    elif not source.get('key_range') and source.get('row_group_range') is not None:
        piece=source['row_group_range']
        if (piece.get('total')!=len(groups)
                or any(type(piece.get(k)) is not int for k in ('start','stop','total'))
                or not 0<=piece['start']<=piece['stop']<=len(groups)):
            raise ValueError('Row-group piece differs from descriptor footer')
        selected=list(range(piece['start'],piece['stop']))
        owned=sum(groups[i]['rows'] for i in selected)
        basis='certified_row_group_piece'
    decoded=sum(groups[i]['rows'] for i in selected)
    # Charge every non-column byte (footer, indexes, padding) once, plus all
    # columns of selected groups. No row-fraction estimate is used.
    payload=sum(g['compressed_bytes'] for g in groups)
    overhead=max(0,obj['bytes']-payload)
    volume=overhead+sum(groups[i]['compressed_bytes'] for i in selected)
    return dict(read_axis=axis,storage_axis=descriptor['ordering']['axis'],
        row_groups=selected,owned_rows=owned,decoded_rows=decoded,read_bytes=volume,
        row_count_basis=basis,byte_basis='selected full row groups plus all non-column bytes',
        descriptor_sha256=ref['sha256'],footer_sha256=obj['footer_sha256'],
        source_gets=1,request_basis='one object; range HTTP request multiplicity unquantified')


def group_contained(key_min,key_max,lo,hi,width):
    """Whether every key of a row group with leading-key bounds [key_min, key_max] lies in [lo, hi).

    Only the leading column is bounded by the footer: for a composite cut a
    group whose minimum equals lo[0] can hold a smaller tuple, so that side is
    strict there (hi is exclusive for every width).
    """
    if lo is not None and (key_min<lo[0] if width==1 else key_min<=lo[0]):
        return False
    if hi is not None and key_max>=hi[0]:
        return False
    return True


WIDE=2**127


def footer_time_statistics(source,physical,descriptor):
    """Bound a key owner's time statistics from the ranges of its retained row groups."""
    from .metadata_bounds import epoch_us
    if descriptor['time_pruning'].get('physical_unit') not in ('timestamp','epoch_us'):
        return None
    groups=descriptor['row_groups'];n=physical['owned_rows']
    by_manifest=physical['row_count_basis'] in ('footer_range_manifest','footer_range_manifest_upper')
    key=source.get('key_range') or {}
    width=len(key.get('columns') or ())

    def moment(value):
        # Descriptor time statistics are normalized ISO UTC strings for both
        # timestamp columns and native epoch-microsecond integer columns.
        return None if value is None else epoch_us(value)
    whole,pooled=[],[]
    for index in physical['row_groups']:
        g=groups[index]
        if not g['rows']:
            continue
        times=tuple(moment(g.get(k)) for k in ('from_min','from_max','to_max'))
        owned=(not by_manifest or group_contained(g['leading_key_min'],g['leading_key_max'],
                                                    key.get('lo'),key.get('hi'),width))
        (whole if owned and None not in times else pooled).append((g['rows'],*times))
    rest=n-sum(r for r,*_ in whole)
    if rest<0:
        raise ValueError('Owned rows are fewer than the rows of fully owned row groups')
    bins=[(r,a,f,t) for r,a,f,t in whole]
    if rest:
        if not pooled:
            raise ValueError('Owned rows outside fully owned row groups need a straddling row group')
        lows=[a for _,a,_,_ in pooled];firsts=[f for _,_,f,_ in pooled];lasts=[t for _,_,_,t in pooled]
        bins.append((rest,-WIDE if None in lows else min(lows),WIDE if None in firsts else max(firsts),
                     WIDE if None in lasts else max(lasts)))
    return dict(schema=1,object_sha256=source.get('sha256'),rows=n,keys=n,groups=n,
        starts=[[a,f,r] for r,a,f,t in bins],ends=[[a,t,r] for r,a,f,t in bins],
        endpoints=[row for r,a,f,t in bins for row in ([a,f,r,r],[a,t,r,r])],
        row_count_basis=physical['row_count_basis'],
        time_count_basis='footer row-group time ranges of fully owned row groups; straddling groups pooled',
        fully_owned_row_groups=len(whole),pooled_row_groups=len(pooled),pooled_rows=rest)


def range_statistics(source):
    """Return ownership counts and bounds for endpoints, keys and groups. Use the declared range
    histogram when available."""
    physical=read_footprint(source)
    if source.get('range_statistics'):
        from .axis_statistics import source_range_statistics
        return source_range_statistics(source)
    _,descriptor=_reference(source['storage_descriptor'])
    statistics=footer_time_statistics(source,physical,descriptor)
    if statistics is not None:
        return statistics
    from .metadata_bounds import epoch_us
    envelope=descriptor['file_time_scope']['interval_envelope']
    a,b=envelope.get('from_min'),envelope.get('to_max')
    unit=descriptor['time_pruning']['physical_unit']
    if a is None or b is None or unit not in ('timestamp','epoch_us'):
        # A wide bin also covers a later refinement of this query window.
        a,b=-WIDE,WIDE
    else:
        a,b=epoch_us(a),epoch_us(b)
    n=physical['owned_rows']
    return dict(schema=1,object_sha256=source.get('sha256'),rows=n,keys=n,groups=n,
        starts=[[a,b,n]],ends=[[a,b,n]],endpoints=[[a,b,2*n,2*n]],
        row_count_basis=physical['row_count_basis'],
        time_count_basis='whole ownership range upper; no time histogram')


def range_requests_from_spans(ranges, *, footer_requests=1, workers=16,
                              span_bytes=4*1024**2, prefetch_limit=128*1024**2,
                              block_bytes=256*1024, gap_bytes=512*1024):
    """HTTP calls and exposed waves; raw requests never become serial latency.

    Normal prefetch follows the reader's gap merge/4-MiB split. Above its
    prefetch cap, the existing block fallback is a conservative upper count.
    Retry/hedge duplicates are not known before execution and are excluded.
    """
    from math import ceil
    from .native_range import coalesced_spans
    if any(type(v) is not int or v<1 for v in (workers,span_bytes,prefetch_limit,block_bytes)):
        raise ValueError('Positive reader geometry required')
    if type(footer_requests) is not int or footer_requests<0 or type(gap_bytes) is not int or gap_bytes<0:
        raise ValueError('Nonnegative footer calls and gap required')
    if any(len(r)!=2 or any(type(v) is not int or v<0 for v in r) or r[1]<r[0] for r in ranges):
        raise ValueError('Ordered nonnegative byte spans required')
    merged=coalesced_spans(ranges,gap_bytes=gap_bytes,limit=2**63-1)
    volume=sum(b-a for a,b in merged)
    fallback=volume>prefetch_limit
    block=block_bytes if fallback else span_bytes
    count=sum(ceil((b-a)/block) for a,b in merged)
    return dict(requests=footer_requests+count,waves=footer_requests+(count if fallback else ceil(count/workers)),
        data_requests=count,footer_requests=footer_requests,data_bytes=volume,workers=workers,
        span_bytes=block,prefetch_limit=prefetch_limit,
        basis='block_fallback_upper_bound' if fallback else 'coalesced_row_group_spans',
        retry_hedge_requests=0,excluded='unobserved retries, hedges and cache reuse')


@lru_cache(maxsize=2048)
def _footer_request_ranges(path,size,modified,footer_sha256):
    from .key_ranges import footer_digest
    from .streaming_io import column_ranges
    import pyarrow.parquet as pq
    with Path(path).open('rb') as stream:
        if not footer_sha256 or footer_digest(stream)!=footer_sha256:
            raise ValueError('Range request geometry needs the matching immutable footer')
        stream.seek(0);parquet=pq.ParquetFile(stream);names=parquet.schema_arrow.names
        return tuple(names),tuple({name:column_ranges(parquet.metadata,names,[name],[i])[0]
            for name in names} for i in range(parquet.num_row_groups))


def block_cache_request_profile(ranges,object_bytes,*,block_bytes=256*1024,cache_blocks=32,tail_bytes=None,
                                seed_footer=True):
    """Metadata-only simulation of synchronous RangeFile column reads.

    Preserve each column read boundary and the 32-block LRU. The reader can
    fetch several blocks in one call, so a block count is only an upper bound.
    No Parquet rows or zero-filled stand-in payloads are materialized here.
    """
    from collections import OrderedDict
    if any(type(n) is not int or n<1 for n in (object_bytes,block_bytes,cache_blocks)):
        raise ValueError('Positive block cache geometry required')
    tail=tail_bytes if tail_bytes is not None else max(block_bytes,min(4*1024**2,object_bytes//1024))
    cache=OrderedDict();requests=volume=0
    for first,stop in ([ (object_bytes-1,object_bytes) ] if seed_footer else [])+list(ranges):
        if not 0<=first<=stop<=object_bytes:raise ValueError('Column span outside object')
        position=first
        while position<stop:
            block=position//block_bytes
            if block not in cache:
                last=min((stop-1)//block_bytes,block+cache_blocks-1)
                end=min(object_bytes,(last+1)*block_bytes)
                begin=block*block_bytes;start_block=block
                if end==object_bytes and tail>end-begin:
                    start_block=max(0,object_bytes-tail)//block_bytes;begin=start_block*block_bytes
                requests+=1;volume+=end-begin
                for index in range(start_block,last+1):cache[index]=None
                while len(cache)>cache_blocks:cache.popitem(last=False)
            cache.move_to_end(block);position=min(stop,(block+1)*block_bytes)
    return dict(requests=requests,waves=requests,request_bytes=volume,critical_bytes=volume,
        data_bytes=sum(b-a for a,b in ranges),footer_requests=int(seed_footer),
        basis='synchronous_column_sequence_block_cache_estimate',span_bytes=block_bytes,
        cache_blocks=cache_blocks,request_order='given projected columns within selected row groups',
        excluded='reader reordering, retries, hedges and cross-invocation reuse')


def reader_request_profile(ranges, object_bytes, *, prefetch=True, workers=16,
                           tail_bytes=None, seed_footer=True, gap_bytes=512*1024):
    """Mirror bounded prefetch or synchronous column reads with actual call sizes.

    This is a metadata-only estimate of the reader's requests, not measured
    GETs. It preserves column boundaries above the prefetch cap. Bytes on the
    critical path are the maximum span per parallel wave, plus the footer.
    """
    from .native_range import coalesced_spans
    from math import ceil
    if type(workers) is not int or workers < 1:
        raise ValueError('Positive reader concurrency required')
    spans = coalesced_spans(ranges, gap_bytes=gap_bytes, limit=2**63-1)
    if not prefetch or sum(b-a for a,b in spans) > 128*1024**2:
        return block_cache_request_profile(ranges, object_bytes, tail_bytes=tail_bytes,
                                            seed_footer=seed_footer)
    pieces = coalesced_spans(ranges, gap_bytes=gap_bytes, limit=4*1024**2)
    sizes = [b-a for a,b in pieces]
    footer = block_cache_request_profile([], object_bytes, tail_bytes=tail_bytes,
                                         seed_footer=seed_footer)
    return dict(requests=footer['requests']+len(sizes), waves=footer['waves']+ceil(len(sizes)/workers),
        request_bytes=footer['request_bytes']+sum(sizes),
        critical_bytes=footer['request_bytes']+sum(max(sizes[i:i+workers]) for i in range(0,len(sizes),workers)),
        data_bytes=sum(sizes), data_requests=len(sizes), footer_requests=footer['requests'],
        footer_request_bytes=footer['request_bytes'], workers=workers, span_bytes=4*1024**2,
        basis='coalesced_row_group_spans', retry_hedge_requests=0,
        excluded='unobserved retries, hedges and cross-invocation reuse')


def range_request_profile(source, *, columns=None, chunked_batches=None, chunk_rows=None, buffer_bytes=None,prefetch=True):
    """Resolve descriptor ownership to projection spans using its bound footer.

    This opt-in accessor never changes the legacy read_footprint result. A
    descriptor can point to a local metadata copy of the immutable Parquet
    object; no remote reads occur. A key range's full footer index provides
    the same footer/object binding when a separate descriptor is unavailable.
    """
    if has_read_descriptor(source):
        physical=read_footprint(source)
        _,descriptor=_load_read_descriptor(source)
        obj=descriptor['object'];selected=physical['row_groups'];groups=descriptor['row_groups']
        basis='storage_descriptor_and_verified_footer'
    else:
        from .key_ranges import INDEX_KIND, footer_groups
        key=source.get('key_range') or {}
        footer=key.get('footer')
        if not isinstance(footer,dict) or footer.get('kind')!=INDEX_KIND:
            raise ValueError('Range requests require an immutable descriptor or a full footer index')
        if footer.get('bytes')!=source.get('bytes') or footer.get('footer_sha256')!=source.get('footer_sha256'):
            raise ValueError('Request geometry footer differs from source identity')
        obj=source;groups=footer['row_groups']
        width=len(key['columns']);lo,hi=key.get('lo'),key.get('hi')
        if footer['key_columns'][:width]!=key['columns']:raise ValueError('Request geometry key prefix mismatch')
        selected=footer_groups(footer,lo,hi,width)
        if source.get('row_group_range'):
            r=source['row_group_range'];selected=[i for i in selected if r['start']<=i<r['stop']]
        basis='footer_index_and_verified_footer'
    path=Path(source.get('local_path') or obj.get('local_path') or '')
    if not path.is_file():raise ValueError('Local bound footer metadata is required; AWS reads are disabled')
    stat=path.stat()
    if stat.st_size!=obj['bytes']:raise ValueError('Descriptor and local object byte lengths differ')
    names,ranges=_footer_request_ranges(str(path.resolve()),stat.st_size,stat.st_mtime_ns,obj.get('footer_sha256'))
    requested=tuple(names if columns is None else columns)
    if len(set(requested))!=len(requested) or any(c not in names for c in requested):
        raise ValueError('Projection names must identify distinct physical columns')
    spans=[ranges[i][name] for i in selected for name in requested]
    if chunk_rows is not None:
        if chunked_batches is not None:raise ValueError('Choose a row target or explicit batches')
        from .chunked_leaf import chunks
        chunked_batches=list(chunks(selected,{g['index']:g['rows'] for g in groups},chunk_rows))
    if not prefetch or chunked_batches is None:
        result=reader_request_profile(spans,obj['bytes'],prefetch=prefetch,
            workers=source.get('prefetch_workers',16),tail_bytes=source.get('footer_tail_bytes'))
    else:
        from .streaming_io import prefetch_plan
        if sorted(i for batch in chunked_batches for i in batch)!=sorted(selected):
            raise ValueError('Chunked request batches must cover every selected row group once')
        footer=block_cache_request_profile([],obj['bytes'],tail_bytes=source.get('footer_tail_bytes'))
        profiles=[reader_request_profile(p,obj['bytes'],seed_footer=False,gap_bytes=0,
            workers=source.get('prefetch_workers',16)) for _,_,p in prefetch_plan(chunked_batches,
                {i:[ranges[i][n] for n in requested] for i in selected},buffer_bytes)]
        result={k:footer[k]+sum(p[k] for p in profiles)
                for k in ('requests','waves','request_bytes','critical_bytes')}
        result.update(data_bytes=sum(b-a for a,b in spans),basis='chunked_reader_request_profile',
            footer_requests=1,retry_hedge_requests=0,excluded='unobserved retries, hedges and cache reuse')
    tail=source.get('footer_tail_bytes')
    tail=min(obj['bytes'],max(256*1024,min(4*1024**2,obj['bytes']//1024)) if tail is None else tail)
    return dict(result,row_groups=selected,columns=list(requested),footer_verified=True,
        **({'chunked_batches':chunked_batches} if chunked_batches is not None else {}),
        metadata_basis=basis,object_sha256=obj.get('sha256'),footer_sha256=obj['footer_sha256'],
        request_bytes=result.get('request_bytes',result['data_bytes']+tail),footer_request_bytes=tail)


def source_io_profile(source, *, columns=None):
    """Default planner I/O for sources whose native reader uses bound ranges.

    Unbound legacy sources retain their existing path. Each bound source
    charges actual request geometry; object-open CPU still counts objects.
    """
    objects = [*source.get('carry_sources', ()), source]
    if not any(s.get('read_mode') == 'certified_ranges' for s in objects):
        return None
    profiles = []
    for obj in objects:
        if obj.get('read_mode') != 'certified_ranges':
            profiles.append(dict(requests=1,waves=1,request_bytes=obj['bytes'],critical_bytes=obj['bytes']))
        elif has_read_descriptor(obj) or isinstance((obj.get('key_range') or {}).get('footer'),dict) and (
                obj['key_range']['footer'].get('row_groups') is not None):
            profiles.append(range_request_profile(obj,columns=columns))
        else:
            return None
    return dict(gets=sum(p['requests'] for p in profiles),waves=sum(p['waves'] for p in profiles),
        request_bytes=sum(p['request_bytes'] for p in profiles),
        critical_bytes=sum(p['critical_bytes'] for p in profiles),objects=len(objects),
        basis='bound_footer_reader_geometry',profiles=profiles)
