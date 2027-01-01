"""Restrict a partial state to a half-open interval, preserving its initial value and all changes
inside the slice."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from math import lcm

import polars as pl

from .algebra import NotAdmitted
from .serde import encode,decode,encode_cells
from .native import largest


def _cut_prefixes(frame, numeric, offsets):
    """Exact prefix sums at exclusive row offsets, including the terminal sum.

    Many groups have very few changes between cuts. Use a single vectorized
    scan there. For a long stream with relatively few cuts, reduce the
    disjoint segments once and keep just their running totals.
    """
    stops = sorted({frame.height, *(i for _, _, first, last in offsets for i in (first, last))})
    totals = {0: (0,) * len(numeric)}
    columns = [pl.col(k).cast(pl.Int128) for k in numeric]
    # Amortize a Polars reduction over a block of at least 1K changes on average.
    if frame.height < len(stops) * 1024:
        prefix = frame.select(expr.cum_sum() for expr in columns)
        totals.update((end, prefix.row(end - 1)) for end in stops if end)
    else:
        start = 0
        for end in stops:
            if end == start:
                continue
            block = frame.slice(start, end - start).select(expr.sum() for expr in columns).row(0)
            totals[end] = tuple(a + b for a, b in zip(totals[start], block))
            start = end
    if any(totals[frame.height]):
        raise NotAdmitted('TIME_EXCHANGE', 'Published change stream must close at its boundary')
    return totals


def slices(table,description,bounds,by,*,narrow_time=False):
    """Return columnar slices; event work is one prefix pass per group.

    `narrow_time` (ready-row exchange only) casts the clipped `$from`/`$to`
    back to Int64 when every value fits; the interval step-state path keeps
    Int128. A slice of signed changes carries its change columns as Int64
    when every change and carry fits.
    """
    desc=deepcopy(description)
    if not table.height:
        desc['rows']=0
        desc.pop('decoded_rows',None)
        for _ in bounds:
            yield table,deepcopy(desc)
        return
    if desc.get('encoding')!='state_changes':
        fields=desc['fields'];a,b=fields.get('$from',{}),fields.get('$to',{})
        if not desc.get('temporal') or any(d.get('kind')!='scaled' for d in (a,b)):
            raise NotAdmitted('TIME_EXCHANGE','Interval time coordinates need exact uniform scales')
        scale=lcm(int(a['scale']),int(b['scale']),*(x.denominator for pair in bounds for x in pair))
        start=pl.col(a['column']).cast(pl.Int128)*(scale//int(a['scale']))
        end=pl.col(b['column']).cast(pl.Int128)*(scale//int(b['scale']))
        if scale>=2**120 or any(abs(x*scale)>=2**126 for pair in bounds for x in pair):
            raise NotAdmitted('TIME_EXCHANGE','Time restriction exceeds exact integer range')
        for left,right in bounds:
            lo,hi=int(left*scale),int(right*scale)
            part=table.filter((end>lo)&(start<hi)).with_columns(
                pl.max_horizontal(start,pl.lit(lo,dtype=pl.Int128)).alias(a['column']),
                pl.min_horizontal(end,pl.lit(hi,dtype=pl.Int128)).alias(b['column']))
            if narrow_time and -2**63<=lo and hi<2**63:
                # Clipped endpoints lie in [lo, hi], so both columns fit Int64.
                part=part.with_columns(pl.col(a['column']).cast(pl.Int64),pl.col(b['column']).cast(pl.Int64))
            shape=deepcopy(desc);shape['rows']=part.height
            shape['fields']['$from']['scale']=shape['fields']['$to']['scale']=str(scale)
            yield part,shape
        return
    field=desc['fields'].get('__event_time',{})
    if field.get('kind')!='scaled':
        raise NotAdmitted('TIME_EXCHANGE','Change time coordinates need exact uniform scales')
    old=int(field['scale']);scale=lcm(old,*(x.denominator for pair in bounds for x in pair))
    time=field['column']
    if scale>=2**120 or any(abs(x*scale)>=2**63 for pair in bounds for x in pair):
        raise NotAdmitted('TIME_EXCHANGE','Change time restriction exceeds Int64')
    if scale != old or table.schema[time] != pl.Int64:
        table=table.with_columns((pl.col(time).cast(pl.Int128)*(scale//old)).cast(pl.Int64).alias(time))
    desc['fields']['__event_time']['scale']=str(scale)
    numeric=[]
    for name,d in desc['fields'].items():
        if name.startswith('$s') or name=='__active':
            if d.get('kind')!='scaled':
                raise NotAdmitted('TIME_EXCHANGE','Change coordinates must be scaled additive deltas')
            numeric.append(d['column'])
    group=desc['fields'].get(by,{}) if by!='all' else {}
    if by=='all' or group.get('kind')=='literal':
        groups=[table]
    elif group.get('kind') in ('string','scaled','bool'):
        groups=table.partition_by(group['column'],maintain_order=True)
    else:
        raise NotAdmitted('TIME_EXCHANGE','Unsupported group identity encoding')
    pieces=[[] for _ in bounds]
    for frame in groups:
        if not frame.height:
            continue
        if not frame[time].is_sorted():
            frame = frame.sort(time)
        if frame[time].null_count() or frame.select((pl.col(time) == pl.col(time).shift()).any()).item():
            raise NotAdmitted('TIME_EXCHANGE','A group change stream needs unique time coordinates')
        narrow = len(groups) == 1
        for column in numeric:
            series = frame[column]
            if series.null_count():
                raise NotAdmitted('TIME_EXCHANGE','Change carry exceeds exact accumulator range')
            magnitude = max(abs(series.min()), abs(series.max()))
            if magnitude * frame.height >= 2**126:
                raise NotAdmitted('TIME_EXCHANGE','Change carry exceeds exact accumulator range')
            narrow = narrow and series.dtype == pl.Int64 and magnitude < 2**63
        offsets = []
        for left,right in bounds:
            lo,hi=int(left*scale),int(right*scale)
            first=int(frame[time].search_sorted(lo,side='right'))
            last=int(frame[time].search_sorted(hi,side='left'))
            offsets.append((lo, hi, first, last))
        if not numeric:
            raise NotAdmitted('TIME_EXCHANGE', 'A change stream needs a state or activity coordinate')
        totals = _cut_prefixes(frame, numeric, offsets)
        # Single-group Int64 inputs can share their interior buffers when
        # the two carries (including a negated right carry) fit as well.
        narrow = narrow and all(abs(x) < 2**63 for row in totals.values() for x in row)
        dtype = pl.Int64 if narrow else pl.Int128
        if not narrow:
            frame = frame.with_columns(pl.col(c).cast(dtype) for c in numeric)
        for i, (lo, hi, first, last) in enumerate(offsets):
            # The inclusive left prefix applies changes at the cut exactly
            # once; the right prefix excludes events at the next tile.
            edge=frame.head(1)
            begin=edge.with_columns(pl.lit(lo,dtype=pl.Int64).alias(time),
                *(pl.lit(v,dtype=dtype).alias(c) for c,v in zip(numeric, totals[first])))
            finish=edge.with_columns(pl.lit(hi,dtype=pl.Int64).alias(time),
                *(pl.lit(-v,dtype=dtype).alias(c) for c,v in zip(numeric, totals[last])))
            pieces[i].append(pl.concat([begin,frame.slice(first,max(0,last-first)),finish]))
    for group_parts in pieces:
        part=pl.concat(group_parts) if group_parts else table.head(0)
        # The prefix pass runs in Int128; changes and carries that fit Int64
        # travel as Int64, the width an ordinary partial's changes have
        # (projected_events._narrow).
        fits=[c for c in numeric if part.schema[c]==pl.Int128 and (largest(part[c]))<2**63]
        if fits:part=part.with_columns(pl.col(c).cast(pl.Int64) for c in fits)
        shape=deepcopy(desc);shape['rows']=part.height
        shape.pop('decoded_rows',None)
        yield part,shape


# Bytes after which a producer's pack object is sent, and the least a last object holds. A second PUT costs $5e-6, what
# a 10 GB function costs in 0.04 s.
TIME_OBJECT_BYTES,TIME_TAIL_BYTES=3*1024*1024,1024*1024


def publish(store,name,compilation,node,result,contract,*,max_workers=1):
    from .ready_merge import ColumnarReady
    from .codec import encode_records
    from .kernels import query_id
    target=decode(contract['layout'])
    rows=ready_rows_interface(compilation,node.interface)
    if contract['source_snapshot']!=compilation.layout.snapshot or (node.interface.summary is None and not rows):
        raise NotAdmitted('TIME_EXCHANGE','Exchange must bind its producing snapshot and partial state')
    if rows:
        by=None
    else:
        summary=node.interface.summary
        op=compilation.query.ops[summary.at]
        if summary.functional or node.interface.deferred or op.kind!='at':
            raise NotAdmitted('TIME_EXCHANGE','Only completed-prefix step states can be restricted in time')
        by=op.by
    # The coordinate system and all key/input ownership contracts stay fixed.
    if replace(target,cuts=compilation.layout.cuts,tiles=compilation.layout.tiles,
               snapshot=compilation.layout.snapshot)!=compilation.layout:
        raise NotAdmitted('TIME_EXCHANGE','Time exchange cannot change key ownership or input contracts')
    old_times={t for _,t in node.cells}
    if len(old_times)!=1:
        raise NotAdmitted('TIME_EXCHANGE','A producer owns one prepared time atom')
    t=old_times.pop();a,b=compilation.layout.cuts[t:t+2]
    keys={k for k,_ in node.cells}
    expected=frozenset((k,i) for k in keys for i,(lo,hi) in enumerate(zip(target.cuts,target.cuts[1:])) if a<=lo<hi<=b)
    targets=[decode(x) for x in contract['targets']]
    seen=set();bounds=[]
    for child in targets:
        times={t for _,t in child.cells}
        if len(times)!=1 or {k for k,_ in child.cells}!=keys or child.interface!=node.interface or seen&child.cells:
            raise NotAdmitted('TIME_EXCHANGE','Slice ownership or state differs from its producer')
        seen.update(child.cells);index=times.pop();bounds.append(target.cuts[index:index+2])
    if frozenset(seen)!=expected:
        raise NotAdmitted('TIME_EXCHANGE','Slices must cover the producer exactly once')
    if isinstance(result,ColumnarReady):
        table,description=result.table,result.description
        witnesses=result.witnesses
    else:
        table,description=encode_records(result.records);description['encoding']='intervals'
        witnesses=result.witnesses
    if witnesses:
        raise NotAdmitted('TIME_EXCHANGE','Witness sets need their separate consumption contract')
    if rows and table.height and (description.get('encoding')!='intervals' or not description.get('temporal')
                                  or description.get('has_state') or description.get('state_width')):
        raise NotAdmitted('TIME_EXCHANGE','A ready-row exchange publishes interval rows without partial state')
    if contract.get('time_exchange_objects')=='single':
        from .time_exchange_objects import write_object
        def parts():
            for child,(frame,shape) in zip(targets,slices(table,description,bounds,by,narrow_time=rows),strict=True):
                yield child.node,frame,dict(owner=child.node,cells=encode_cells(child.cells),
                    query_id=query_id(compilation.query),snapshot=target.snapshot,
                    interface=encode(child.interface),records=shape)
        return write_object(store,name,parts(),producer=node.node,source_snapshot=compilation.layout.snapshot)
    # Each slice occupies one independently readable segment in its producer's object.
    items=[];written=0
    for child,(frame,shape) in zip(targets,slices(table,description,bounds,by,narrow_time=rows),strict=True):
        items.append((child.node,frame,shape,dict(owner=child.node,cells=encode_cells(child.cells),
            query_id=query_id(compilation.query),snapshot=target.snapshot,interface=encode(child.interface))))
        written+=frame.height
    objects,parts,payload=store.write_message_segments(name+'.time.pack',items,max_workers=max_workers,compact=True,
        max_object_bytes=TIME_OBJECT_BYTES,min_object_bytes=TIME_OBJECT_BYTES,tail_bytes=TIME_TAIL_BYTES)
    return {**objects[0],'time_pack':True,'payload_bytes':payload,'message_bytes':sum(o['bytes'] for o in objects),
            'pack_objects':len(objects),'exchange_parts':parts},written


def ready_rows_interface(compilation,interface):
    """A ready-row producer interface: no summary, at a K-complete `at` after a pointwise prefix."""
    from .algebra import infer
    from .time_exchange import POINTWISE
    a=interface.prefix;ops=compilation.query.ops
    if interface.summary is not None or interface.deferred or a>=len(ops) or ops[a].kind!='at':
        return False
    if any(op.kind not in POINTWISE for op in ops[:a]):
        return False
    schemas,needs=infer(compilation.query)
    return 'K' in needs[a] and schemas[a].kind=='timeline'


def resolve(store,reference,producer,child,snapshot):
    import json
    index=json.loads(store.get(reference))
    if (index.get('format')!='time_exchange_v1' or index.get('producer')!=producer
            or index.get('target_snapshot')!=snapshot or child not in index.get('parts',{})):
        raise NotAdmitted('TIME_EXCHANGE','Committed exchange index differs from the graph route')
    return index['parts'][child]


def execute_local(compilation,plan,sources,contract,*,node_memory_mb):
    """Run the certified producer/reducer workers without an entrypoint adapter."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from .codec import ObjectStore
    from .kernels import query_id
    from .task_exec import worker
    from .time_exchange import derive
    from .runtime_common import leaf_nodes
    original=decode(contract['source_layout'])
    proofs=derive(replace(compilation,layout=original),contract['sources'],contract['parts'],plan,
        payload=contract.get('payload','state'),completion=contract.get('completion','reducer'))
    if len(proofs)!=1:
        raise NotAdmitted('TIME_EXCHANGE','Local exchange needs one certified physical derivation')
    comp,root,refined,producers,routes,_=proofs[0]
    if comp.layout!=compilation.layout or refined!=sources:
        raise NotAdmitted('TIME_EXCHANGE','Local refinement differs from its input sources')
    aliases={n.node:n for n in leaf_nodes(root)}
    with TemporaryDirectory(prefix='vivace-exchange-serial-') as directory:
        store=ObjectStore(Path(directory));committed={};metrics=[]
        def run(node,spec,inputs,output=None):
            shallow=replace(node,children=tuple(replace(c,children=(),actions=()) for c in node.children))
            task=dict(job_id='local-exchange',stage_id='serial',task_id=node.node,
                query_id=query_id(compilation.query),query=encode(compilation.query),layout=encode(spec),
                node=encode(shallow),observation_aware=bool(plan.compression),
                observer_mode=compilation.analysis.observer_mode,vectorized=True,inputs=inputs,
                output_name='outputs/'+node.node,memory_mb=node_memory_mb[node.node])
            if output is not None:task['time_exchange_output']=output
            result=worker(directory,None,object_store=store,task_document=task)
            metrics.append({'owner':node.node,**result['metrics']})
            return result
        for name,node in producers.items():
            output=dict(layout=encode(comp.layout),source_snapshot=original.snapshot,
                targets=[encode(aliases[alias]) for alias,producer in routes.items() if producer==name])
            result=run(node,original,[contract['sources'][s] for s in node.sources],output)
            committed.update(result['exchange_parts'])
        def visit(node):
            if node.node in committed:return
            for child in node.children:visit(child)
            committed[node.node]=run(node,comp.layout,[committed[c.node] for c in node.children])['output']
        visit(root)
        return store.read_message(committed[root.node]),metrics
