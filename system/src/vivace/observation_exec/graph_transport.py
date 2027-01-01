"""Lossless graph transport; the decoded graph still needs normal certification.

Source values are immutable plan metadata, as in the worker graph cache. The
dictionary shares repeated values without changing source bindings or stages.
ObjectStore digests cover the complete stored envelope and every definition has
its own content digest. Control always certifies the expanded graph as before.
"""
from collections import Counter
from hashlib import sha256
from time import perf_counter
import base64
import gzip
import json

from .algebra import NotAdmitted
from .runtime_common import json_bytes

PLAIN = 'plain_json'
DICTIONARY = 'source_dictionary_v1'
# The source dictionary shares repeated source fields and nested values.
DICTIONARY_V2 = 'source_dictionary_v2'
NESTED_DEPTH = 3
# Bound exchange and large ordinary graphs use a core and task documents.
# Smaller graphs use dictionary-v2 JSON; both are xz-compressed.
PARTS = 'graph_parts_v1'
DEFAULT_INLINE_MAX_BYTES = 128*1024
ORDINARY_PARTS_MIN_BYTES = 1_000_000


def _shares(count, size):
    """v1's byte-saving rule for one shared value (definition plus references)."""
    return size >= 128 and (count - 1) * size > count * 70 + 68


def _encode_nested(graph, raw, metrics):
    """source_dictionary_v2: share every repeated source value up to NESTED_DEPTH levels deep."""
    sources = graph['sources']
    began = perf_counter()
    counts, values, cache = Counter(), {}, {}

    def digest(value):
        identity = (type(value), id(value))
        if identity not in cache:
            body = json_bytes(value)
            cache[identity] = (sha256(body).hexdigest(), len(body), value)
        return cache[identity]

    def visit(value, depth):
        key, size, _ = digest(value)
        counts[key] += 1
        values[key] = (value, size)
        if isinstance(value, dict) and depth < NESTED_DEPTH:
            for item in value.values():
                visit(item, depth + 1)
    for source in sources.values():
        for value in source.values():
            visit(value, 0)
    shared = {key for key, count in counts.items() if _shares(count, values[key][1])}
    used = set()

    def tagged(value, depth):
        key = digest(value)[0]
        if key in shared:
            used.add(key)
            return [1, key]
        if isinstance(value, dict) and depth < NESTED_DEPTH:
            inner = {name: tagged(item, depth + 1) for name, item in value.items()}
            if any(pair[0] for pair in inner.values()):
                return [2, inner]
        return [0, value]
    entries = {name: {key: tagged(value, 0) for key, value in source.items()} for name, source in sources.items()}
    metrics['source_dictionary_seconds'] = perf_counter() - began
    if not used:
        return raw, metrics
    envelope = dict(graph_wire_format=DICTIONARY_V2, graph={**graph, 'sources': entries},
                    source_values={key: values[key][0] for key in sorted(used)}, expanded_json_bytes=len(raw))
    began = perf_counter()
    packed = json_bytes(envelope)
    metrics['graph_serialize_seconds'] += perf_counter() - began
    if len(packed) >= len(raw):
        return raw, metrics
    metrics.update(wire_format=DICTIONARY_V2, graph_wire_json_bytes=len(packed), source_dictionary_values=len(used))
    return packed, metrics


def encode_graph(graph, wire_format=PLAIN):
    if wire_format not in (PLAIN, DICTIONARY, DICTIONARY_V2):
        raise NotAdmitted('GRAPH_TRANSPORT', 'Unknown graph wire format')
    began=perf_counter();raw=json_bytes(graph)
    metrics=dict(wire_format=PLAIN,requested_wire_format=wire_format,
        graph_json_bytes=len(raw),graph_wire_json_bytes=len(raw),
        graph_serialize_seconds=perf_counter()-began,source_dictionary_seconds=0.,source_dictionary_values=0)
    sources=graph.get('sources')
    if wire_format==PLAIN or not sources or not isinstance(sources,dict) or any(not isinstance(s,dict) for s in sources.values()):
        return raw,metrics
    if wire_format==DICTIONARY_V2:
        return _encode_nested(graph,raw,metrics)
    began=perf_counter();counts=Counter();values={};sizes={};fields={};cache={}
    for name,source in sources.items():
        fields[name]={}
        for key,value in source.items():
            identity=(type(value),id(value))
            if identity not in cache:
                body=json_bytes(value);cache[identity]=(sha256(body).hexdigest(),len(body))
            digest,size=cache[identity]
            counts[digest]+=1;values[digest]=value;sizes[digest]=size;fields[name][key]=digest
    # Include the definition and every reference in the byte-saving check.
    shared={h for h,count in counts.items() if sizes[h]>=128 and (count-1)*sizes[h]>count*70+68}
    if not shared:
        metrics['source_dictionary_seconds']=perf_counter()-began
        return raw,metrics
    entries={name:{key:[1,h] if h in shared else [0,values[h]] for key,h in row.items()}
             for name,row in fields.items()}
    envelope=dict(graph_wire_format=DICTIONARY,graph={**graph,'sources':entries},
        source_values={h:values[h] for h in sorted(shared)},expanded_json_bytes=len(raw))
    metrics['source_dictionary_seconds']=perf_counter()-began
    began=perf_counter();packed=json_bytes(envelope);metrics['graph_serialize_seconds']+=perf_counter()-began
    if len(packed)>=len(raw):return raw,metrics
    metrics.update(wire_format=DICTIONARY,graph_wire_json_bytes=len(packed),source_dictionary_values=len(shared))
    return packed,metrics


def decode_graph(payload):
    began=perf_counter()
    try:document=json.loads(payload)
    except (TypeError,ValueError) as error:raise NotAdmitted('GRAPH_TRANSPORT','Invalid graph JSON') from error
    parsed=perf_counter()
    if not isinstance(document,dict):raise NotAdmitted('GRAPH_TRANSPORT','Graph must be an object')
    metrics=dict(wire_format=PLAIN,graph_json_bytes=len(payload),graph_wire_json_bytes=len(payload),
                 graph_json_parse_seconds=parsed-began,graph_dictionary_decode_seconds=0.,source_dictionary_values=0)
    if 'graph_wire_format' not in document:return document,metrics
    if (set(document)!={'graph_wire_format','graph','source_values','expanded_json_bytes'}
            or document['graph_wire_format'] not in (DICTIONARY,DICTIONARY_V2) or not isinstance(document['graph'],dict)
            or not isinstance(document['source_values'],dict) or type(document['expanded_json_bytes']) is not int
            or document['expanded_json_bytes']<1):
        raise NotAdmitted('GRAPH_TRANSPORT','Invalid source dictionary envelope')
    graph=document['graph'];definitions=document['source_values'];used=set()
    if not isinstance(graph.get('sources'),dict):raise NotAdmitted('GRAPH_TRANSPORT','Missing source bindings')
    for digest,value in definitions.items():
        if sha256(json_bytes(value)).hexdigest()!=digest:
            raise NotAdmitted('GRAPH_TRANSPORT','Changed source definition')
    # v1 tags a source field 0 (value) or 1 (definition); v2 adds 2, a dict
    # of tagged values, at most NESTED_DEPTH levels deep.
    nested=document['graph_wire_format']==DICTIONARY_V2

    def restore(pair,depth):
        if (not isinstance(pair,list) or len(pair)!=2 or type(pair[0]) is not int
                or pair[0] not in ((0,1,2) if nested and depth<NESTED_DEPTH else (0,1))):
            raise NotAdmitted('GRAPH_TRANSPORT','Invalid source value tag')
        tag,value=pair
        if tag==1:
            if not isinstance(value,str) or value not in definitions:
                raise NotAdmitted('GRAPH_TRANSPORT','Missing source definition')
            used.add(value);return definitions[value]
        if tag==2:
            if not isinstance(value,dict):raise NotAdmitted('GRAPH_TRANSPORT','Invalid nested source value')
            return {key:restore(item,depth+1) for key,item in value.items()}
        return value
    sources={}
    for name,source in graph['sources'].items():
        if not isinstance(source,dict):raise NotAdmitted('GRAPH_TRANSPORT','Invalid source entry')
        sources[name]={key:restore(pair,0) for key,pair in source.items()}
    if used!=set(definitions):raise NotAdmitted('GRAPH_TRANSPORT','Unused source definition')
    graph={**graph,'sources':sources}
    metrics.update(wire_format=document['graph_wire_format'],graph_json_bytes=document['expanded_json_bytes'],
                   graph_dictionary_decode_seconds=perf_counter()-parsed,source_dictionary_values=len(definitions))
    return graph,metrics


def submission_payload(graph,store,*,wire_format=PLAIN,inline_max_bytes=DEFAULT_INLINE_MAX_BYTES,gzip_level=1):
    if type(inline_max_bytes) is not int or not 0<inline_max_bytes<=4_000_000:
        raise NotAdmitted('GRAPH_TRANSPORT','Inline limit must be in (0, 4000000]')
    if type(gzip_level) is not int or not 1<=gzip_level<=9:
        raise NotAdmitted('GRAPH_TRANSPORT','Gzip level must be in [1, 9]')
    if wire_format==PARTS:
        return _xz_payload(graph,store,inline_max_bytes)
    body,metrics=encode_graph(graph,wire_format)
    began=perf_counter();compressed=gzip.compress(body,compresslevel=gzip_level,mtime=0)
    compressed_seconds=perf_counter()-began
    began=perf_counter();encoded=base64.b64encode(compressed).decode()
    payload=dict(action='submit',graph_gz=encoded,profile_submit=True)
    inline_bytes=len(json_bytes(payload));encoded_seconds=perf_counter()-began
    put_seconds=0.
    if inline_bytes<=inline_max_bytes:
        transport='inline_gz'
    else:
        name=f"jobs/{graph['job_id']}/input_graph.json.gz"
        expected=dict(key=name,bytes=len(compressed),sha256=sha256(compressed).hexdigest())
        began=perf_counter();reference=store.put(name,compressed);put_seconds=perf_counter()-began
        if reference!=expected:raise NotAdmitted('GRAPH_REFERENCE','Stored submission graph changed')
        payload=dict(action='submit',graph_ref=reference,profile_submit=True);transport='graph_ref'
    metrics.update(submit_transport=transport,client_serialize_seconds=metrics['graph_serialize_seconds'],
        client_dictionary_seconds=metrics['source_dictionary_seconds'],client_gzip_seconds=compressed_seconds,
        client_base64_payload_seconds=encoded_seconds,client_s3_put_seconds=put_seconds,
        client_payload_bytes=len(json_bytes(payload)),client_inline_candidate_bytes=inline_bytes,
        client_graph_gzip_bytes=len(compressed),client_inline_max_bytes=inline_max_bytes,client_gzip_level=gzip_level)
    metrics.update(getattr(graph, 'compile_submission', {}))
    return payload,metrics


def _xz_payload(graph,store,inline_max_bytes):
    """graph_parts_v1: supported large/bound graphs as task documents; smaller graphs as dictionary JSON.

    A synchronous invoke accepts a 6 MB request, so the compressed graph rides
    in the submit payload whenever it fits `inline_max_bytes`; no S3 put.
    """
    from . import graph_parts
    began=perf_counter()
    prepared = isinstance(graph, graph_parts.SplitGraph)
    use_parts = graph_parts.eligible(graph)
    encoded = None
    if use_parts and graph_parts.ordinary(graph) and not prepared:
        encoded = encode_graph(graph, DICTIONARY_V2)
        use_parts = len(encoded[0]) > ORDINARY_PARTS_MIN_BYTES
    if use_parts:
        core,parts=(dict(graph),graph.parts) if prepared else graph_parts.split(graph)
        split_seconds=perf_counter()-began
        began=perf_counter();body=graph_parts.encode_envelope(core,parts)
        metrics=dict(wire_format=PARTS,requested_wire_format=PARTS,graph_json_bytes=len(body),
            graph_wire_json_bytes=len(body),graph_serialize_seconds=perf_counter()-began,
            source_dictionary_seconds=0.,source_dictionary_values=0,graph_parts=len(parts))
    else:
        split_seconds=0.
        body,metrics=encoded or encode_graph(graph,DICTIONARY_V2)
        metrics['requested_wire_format']=PARTS
    began=perf_counter();compressed=graph_parts.compress(body);compressed_seconds=perf_counter()-began
    began=perf_counter();encoded=base64.b64encode(compressed).decode()
    payload=dict(action='submit',graph_xz=encoded,profile_submit=True)
    inline_bytes=len(json_bytes(payload));encoded_seconds=perf_counter()-began
    put_seconds=0.
    if inline_bytes<=inline_max_bytes:
        transport='inline_xz'
    else:
        name=f"jobs/{graph['job_id']}/input_graph.json.xz"
        expected=dict(key=name,bytes=len(compressed),sha256=sha256(compressed).hexdigest())
        began=perf_counter();reference=store.put(name,compressed);put_seconds=perf_counter()-began
        if reference!=expected:raise NotAdmitted('GRAPH_REFERENCE','Stored submission graph changed')
        payload=dict(action='submit',graph_ref=reference,profile_submit=True);transport='graph_ref'
    metrics.update(submit_transport=transport,client_compression='xz',client_split_seconds=split_seconds,
        client_serialize_seconds=metrics['graph_serialize_seconds'],
        client_dictionary_seconds=metrics['source_dictionary_seconds'],client_gzip_seconds=compressed_seconds,
        client_base64_payload_seconds=encoded_seconds,client_s3_put_seconds=put_seconds,
        client_payload_bytes=len(json_bytes(payload)),client_inline_candidate_bytes=inline_bytes,
        client_graph_gzip_bytes=len(compressed),client_inline_max_bytes=inline_max_bytes,client_gzip_level=None)
    metrics.update(getattr(graph, 'compile_submission', {}))
    return payload,metrics


def _decoded(body):
    """The graph in submitted bytes: a task-document envelope or (dictionary) JSON."""
    from . import graph_parts
    if not graph_parts.is_envelope(body):
        return decode_graph(body)
    began=perf_counter();graph=graph_parts.decode_envelope(body)
    return graph,dict(wire_format=PARTS,graph_json_bytes=len(body),graph_wire_json_bytes=len(body),
        graph_json_parse_seconds=perf_counter()-began,graph_dictionary_decode_seconds=0.,
        source_dictionary_values=0,graph_parts=len(graph.parts))


def decode_submission(event,store,keep=None):
    """(graph, metrics) of a submit event; `keep` (a dict) receives the inline xz bytes as `compressed`."""
    began=perf_counter();fetch_seconds=inflate_seconds=0.
    if isinstance(event.get('graph'),dict):
        if 'graph_wire_format' not in event['graph']:
            graph=event['graph'];size=len(json_bytes(graph))
            return graph,dict(wire_format=PLAIN,graph_json_bytes=size,graph_wire_json_bytes=size,
                graph_json_parse_seconds=0.,graph_dictionary_decode_seconds=0.,source_dictionary_values=0,
                control_graph_transport='inline_json',control_graph_fetch_seconds=0.,control_graph_inflate_seconds=0.,
                control_graph_decode_seconds=perf_counter()-began)
        body=json_bytes(event['graph']);transport='inline_json'
    elif event.get('graph_gz'):
        started=perf_counter()
        try:body=gzip.decompress(base64.b64decode(event['graph_gz'],validate=True))
        except (TypeError,ValueError,OSError) as error:raise NotAdmitted('GRAPH_TRANSPORT','Invalid compressed graph') from error
        inflate_seconds=perf_counter()-started;transport='inline_gz'
    elif event.get('graph_xz'):
        from .graph_parts import decompress
        started=perf_counter()
        try:compressed=base64.b64decode(event['graph_xz'],validate=True)
        except (TypeError,ValueError) as error:raise NotAdmitted('GRAPH_TRANSPORT','Invalid compressed graph') from error
        body=decompress(compressed);inflate_seconds=perf_counter()-started;transport='inline_xz'
        if keep is not None:keep['compressed']=compressed
    else:
        started=perf_counter();body=store.get(event['graph_ref']);fetch_seconds=perf_counter()-started;transport='graph_ref'
    graph,metrics=_decoded(body)
    key=event['graph_ref']['key'] if transport=='graph_ref' else ''
    compression=('xz' if transport=='inline_xz' or key.endswith('.xz') else
                 'gzip' if transport=='inline_gz' or key.endswith('.gz') else 'none')
    metrics.update(control_graph_transport=transport,control_graph_fetch_seconds=fetch_seconds,
        control_graph_inflate_seconds=inflate_seconds,control_graph_decode_seconds=perf_counter()-began,
        control_graph_compression=compression)
    return graph,metrics
