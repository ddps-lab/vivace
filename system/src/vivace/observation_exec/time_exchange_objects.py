"""One immutable time-exchange Parquet with authenticated partition spans."""
from base64 import b64decode,urlsafe_b64encode
from hashlib import sha256
import io
import json
from tempfile import TemporaryFile

import polars as pl

from .algebra import NotAdmitted
from .exchange_io import ordered_map,read_exact_range,KEY_READER_PARALLELISM
from .key_exchange_objects import arrow_wire,restore_wire,SPAN_BYTES,FOOTER_BYTES
from .runtime_common import json_bytes

FORMAT='observation_time_partition_v1'
OBJECT_FORMAT='observation_time_object_v1'
KIND='time_partition_row_groups_v1'
META=b'vivace.time_exchange_manifest'
FRAGMENT='#vivace-time='


def write_object(store,name,parts,*,producer,source_snapshot,row_group_rows=131072):
    """Write all typed partitions and their message headers in one footer."""
    from .native_dependencies import ensure_arrow
    ensure_arrow(getattr(store,'client',None))
    import pyarrow.parquet as pq
    if type(row_group_rows) is not int or not 1<=row_group_rows<=131072:
        raise NotAdmitted('TIME_EXCHANGE_OBJECT','Bounded row groups required')
    output=io.BytesIO();writer=None;schema=wire=None;headers={};ranges={};owners=[]
    try:
        for partition,table,header in parts:
            if partition in headers or header['owner']!=partition or header['records']['rows']!=table.height:
                raise NotAdmitted('TIME_EXCHANGE_OBJECT','Unique partition identity and exact rows required')
            frame,encoded=arrow_wire(table)
            physical=frame.to_arrow()
            if writer is None:
                schema,wire=physical.schema,encoded
                writer=pq.ParquetWriter(output,schema,compression='zstd')
            elif physical.schema!=schema or encoded!=wire:
                raise NotAdmitted('TIME_EXCHANGE_OBJECT','Partitions require one physical schema')
            ids=[]
            for start in range(0,frame.height,row_group_rows):
                ids.append(len(owners));owners.append(partition)
                writer.write_table(physical.slice(start,row_group_rows),row_group_size=row_group_rows)
            headers[partition]=header
            ranges[partition]=dict(rows=frame.height,row_groups=ids,spans=[])
    finally:
        if writer is not None:writer.close()
    if not headers:raise NotAdmitted('TIME_EXCHANGE_OBJECT','Partition coverage cannot be empty')
    body=output.getvalue();metadata=pq.read_metadata(io.BytesIO(body))
    end=len(body)-int.from_bytes(body[-8:-4],'little')-8
    spans=[];groups=[]
    for index in range(metadata.num_row_groups):
        group=metadata.row_group(index);offsets=[]
        for i in range(group.num_columns):
            column=group.column(i)
            start=min(v for v in (column.dictionary_page_offset,column.data_page_offset) if v is not None and v>=4)
            offsets.append((start,start+column.total_compressed_size))
        first,last=min(a for a,b in offsets),max(b for a,b in offsets)
        ids=[]
        for start in range(first,last,SPAN_BYTES):
            stop=min(last,start+SPAN_BYTES);ids.append(len(spans))
            spans.append(dict(start=start,stop=stop,sha256=sha256(body[start:stop]).hexdigest()))
        groups.append(dict(index=index,rows=group.num_rows,spans=ids))
        ranges[owners[index]]['spans'].extend(ids)
    manifest=dict(kind=KIND,producer=producer,source_snapshot=source_snapshot,
        partitions=list(headers),headers=headers,ranges=ranges,row_groups=groups,spans=spans,
        wire=wire,data_end=end,row_group_rows=row_group_rows,rows=sum(r['rows'] for r in ranges.values()))
    footer=io.BytesIO()
    pq.write_metadata(schema.with_metadata({**(schema.metadata or {}),META:json_bytes(manifest)}),
        footer,metadata_collector=[metadata])
    tail=footer.getvalue()[4:]
    if len(tail)>FOOTER_BYTES:raise NotAdmitted('TIME_EXCHANGE_OBJECT','Time footer exceeds metadata budget')
    data=body[:end]+tail
    obj=store.put(name+'.time.parquet',data)
    footer_ref=dict(start=end,stop=len(data),sha256=sha256(tail).hexdigest())
    references={partition:{**obj,'time_partition':partition,'producer':producer,
        'footer':footer_ref,'rows':part['rows']} for partition,part in ranges.items()}
    return {**obj,'time_exchange_object':True,'payload_bytes':len(data),'message_bytes':len(data),
        'exchange_parts':references},manifest['rows']


def encode_reference(uri,reference):
    proof=dict(partition=reference['time_partition'],producer=reference['producer'],**reference['footer'])
    return uri+FRAGMENT+urlsafe_b64encode(json_bytes(proof)).decode()


def decode_reference(exchange):
    try:
        uri,encoded=exchange['uri'].rsplit(FRAGMENT,1)
        proof=json.loads(b64decode(encoded,altchars=b'-_',validate=True))
        if (set(proof)!={'partition','producer','start','stop','sha256'}
                or not isinstance(proof['partition'],str) or not proof['partition']
                or proof['producer']!=exchange['task_id']
                or type(proof['start']) is not int or type(proof['stop']) is not int
                or not 4<=proof['start']<proof['stop']==exchange['bytes']
                or proof['stop']-proof['start']>FOOTER_BYTES
                or len(proof['sha256'])!=64):
            raise ValueError('invalid footer binding')
    except (KeyError,TypeError,ValueError) as error:
        raise NotAdmitted('TIME_EXCHANGE_OBJECT','Invalid committed time partition reference') from error
    return uri,dict(time_partition=proof['partition'],producer=proof['producer'],rows=exchange['rows'],
        footer={k:proof[k] for k in ('start','stop','sha256')})


def read_partition(store,reference):
    """Authenticate footer and selected row-group spans, then restore a message."""
    from .native_dependencies import ensure_arrow
    ensure_arrow(getattr(store,'client',None))
    import pyarrow.parquet as pq
    footer=reference['footer'];start,stop=footer['start'],footer['stop']
    if stop-start>FOOTER_BYTES:raise NotAdmitted('TIME_EXCHANGE_OBJECT','Time footer exceeds metadata budget')
    data=read_exact_range(store,reference,start,stop,footer['sha256'])
    store.gets+=1;store.read_bytes+=len(data)
    metadata=pq.read_metadata(io.BytesIO(b'PAR1'+data))
    try:manifest=json.loads(metadata.metadata[META])
    except (KeyError,TypeError,ValueError) as error:
        raise NotAdmitted('TIME_EXCHANGE_OBJECT','Missing authenticated time partition manifest') from error
    parts=manifest.get('partitions',[]);ranges=manifest.get('ranges',{});headers=manifest.get('headers',{})
    groups=manifest.get('row_groups',[]);spans=manifest.get('spans',[])
    if (manifest.get('kind')!=KIND or manifest.get('producer')!=reference['producer']
            or not parts or len(set(parts))!=len(parts) or set(parts)!=set(ranges) or set(parts)!=set(headers)
            or manifest.get('data_end')!=start or reference['time_partition'] not in parts
            or metadata.num_row_groups!=len(groups) or metadata.num_rows!=manifest.get('rows')):
        raise NotAdmitted('TIME_EXCHANGE_OBJECT','Object and time partition identity differ')
    last=4
    for span in spans:
        if (type(span.get('start')) is not int or type(span.get('stop')) is not int
                or not last<=span['start']<span['stop']<=start
                or span['stop']-span['start']>SPAN_BYTES or len(span.get('sha256',''))!=64):
            raise NotAdmitted('TIME_EXCHANGE_OBJECT','Invalid time data span')
        last=span['stop']
    owned=[];covered=[]
    for partition in parts:
        part=ranges[partition];ids=part['row_groups']
        if (any(type(i) is not int or not 0<=i<len(groups) for i in ids)
                or part['rows']!=sum(groups[i]['rows'] for i in ids)
                or part['spans']!=[s for i in ids for s in groups[i]['spans']]
                or headers[partition].get('owner')!=partition
                or headers[partition].get('records',{}).get('rows')!=part['rows']):
            raise NotAdmitted('TIME_EXCHANGE_OBJECT','Time partition rows and spans differ')
        owned.extend(ids);covered.extend(part['spans'])
    if owned!=list(range(len(groups))) or covered!=list(range(len(spans))):
        raise NotAdmitted('TIME_EXCHANGE_OBJECT','Time row groups require exactly one owner')
    for index,group in enumerate(groups):
        physical=metadata.row_group(index)
        if group['index']!=index or physical.num_rows!=group['rows']:
            raise NotAdmitted('TIME_EXCHANGE_OBJECT','Parquet row-group identity differs')
        offsets=[]
        for i in range(physical.num_columns):
            column=physical.column(i)
            a=min(v for v in (column.dictionary_page_offset,column.data_page_offset) if v is not None and v>=4)
            offsets.append((a,a+column.total_compressed_size))
        try:selected=[spans[i] for i in group['spans']]
        except (IndexError,TypeError) as error:
            raise NotAdmitted('TIME_EXCHANGE_OBJECT','Unknown row-group span') from error
        if (not selected or selected[0]['start']!=min(a for a,b in offsets)
                or selected[-1]['stop']!=max(b for a,b in offsets)
                or any(a['stop']!=b['start'] for a,b in zip(selected,selected[1:]))):
            raise NotAdmitted('TIME_EXCHANGE_OBJECT','Time spans must cover exactly their column chunks')
    partition=reference['time_partition'];part=ranges[partition]
    if reference['rows']!=part['rows']:raise NotAdmitted('TIME_EXCHANGE_OBJECT','Committed partition row count differs')
    with TemporaryFile() as handle:
        handle.write(b'PAR1');handle.seek(start);handle.write(data)
        def fetch(span):return span,read_exact_range(store,reference,span['start'],span['stop'],span['sha256'])
        for span,body in ordered_map(fetch,[spans[i] for i in part['spans']],KEY_READER_PARALLELISM):
            handle.seek(span['start']);handle.write(body)
            store.gets+=1;store.read_bytes+=len(body)
        handle.seek(0)
        table=restore_wire(pl.from_arrow(pq.ParquetFile(handle).read_row_groups(part['row_groups'],use_threads=False)),manifest['wire'])
    if table.height!=part['rows']:raise NotAdmitted('TIME_EXCHANGE_OBJECT','Decoded time partition row count differs')
    return table,headers[partition]
