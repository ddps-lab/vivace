"""Broadcast task kernels under the existing durable barrier handler."""
from dataclasses import replace
from time import perf_counter

from .algebra import NotAdmitted
from .serde import decode


def execute_task(graph,node,store,jobs,*,output_name):
    from .analysis import analyze
    from .planner import Compilation,Interface
    from .broadcast_join import prepare,read,intersect
    from .key_exchange_async import _commits,_publish_message,execute_reducer
    from .native_objects import execute_source
    from .codec import encode_records,decode_records
    from .ready_merge import ColumnarReady
    from .fast import try_leaf
    from .kernels import execute_node
    from .async_backend import object_reference
    role=graph['roles'][node.node]
    filtering=decode(graph['filtering'])
    if role=='prepare':
        reference,metrics=prepare(store,output_name,graph['prepare_source'],filtering['right_predicate'],graph['binding'])
        return {'broadcast':reference},metrics
    if role!='producer':return execute_reducer(graph,node,store,jobs,output_name=output_name)
    prior=_commits(graph,['prepare'],jobs)['prepare']
    if set(prior['outputs'])!={'broadcast'}:
        raise NotAdmitted('BROADCAST_COVERAGE','One committed complete broadcast is required')
    reference=prior['outputs']['broadcast']
    if reference.get('format')!='runtime_broadcast_parquet_v1' or reference.get('task_id')!='prepare':
        raise NotAdmitted('BROADCAST_BINDING','Unexpected broadcast producer or encoding')
    right,header,metrics=read(store,{**object_reference(store,reference),'rows':reference['rows']},
                              graph['binding'],filtering['right_predicate'],graph['prepare_source'])
    query,spec=decode(graph['query']),decode(graph['producer_layout'])
    comp=Compilation(query,spec,[],[],analyze(query,enabled=graph['observation_aware'],observer_mode=graph['observer_mode']))
    reader=decode(graph['reader_query'])
    reader_comp=Compilation(reader,decode(graph['reader_layout']),[],[],analyze(reader))
    read_node=decode(graph['reader_nodes'][node.node])
    from .reader_knobs import bind_reader
    result,source_metrics=execute_source(reader_comp,read_node,bind_reader(graph['sources'][read_node.sources[0]],graph.get('reader')),
        s3_client=getattr(store,'client',None),columnar_ready=True)
    table,description=((result.table,result.description) if isinstance(result,ColumnarReady) else encode_records(result.records))
    input_rows=table.height;began=perf_counter()
    joined,description,intersection_rows=intersect(table,description,right,header,query.ops[0].columns[1])
    joined_rows=joined.height
    del right,table,result
    continuation=replace(node,actions=tuple(a for a in node.actions if a.rule!='READ'
        and (a.summary.at if a.summary is not None else a.at)>=filtering['prefix']))
    trace={}
    result=try_leaf(comp,continuation,joined,{'records':description},initial_prefix=filtering['prefix'],
                    columnar_ready=True,event_kernel='projected',trace=trace)
    if result is None:
        result=execute_node(comp,continuation,initial=(Interface(filtering['prefix']),decode_records(joined,description)))
    metrics.update(source_metrics,broadcast_join_input_rows=input_rows,broadcast_join_output_rows=joined_rows,
        broadcast_intersection_rows=intersection_rows,
        broadcast_state_rows=result.table.height if isinstance(result,ColumnarReady) else len(result.records),
        broadcast_join_seconds=perf_counter()-began,broadcast_index_kind='native_integer_hash_intersection',
        native_kernel_trace=trace,native_join_columnar=isinstance(result,ColumnarReady),
        kernel=trace.get('actual_kernel','general_exact'))
    if node.node in graph['time_outputs']:
        from .time_exchange_transport import publish
        ref,rows=publish(store,output_name,comp,node,result,graph['time_outputs'][node.node],max_workers=16)
        metrics.update(time_exchange_rows=rows,time_exchange_payload_bytes=ref['payload_bytes'],
                       time_exchange_parts=len(ref['exchange_parts']))
        return {'time/'+alias:part for alias,part in ref['exchange_parts'].items()},metrics
    return {'message':_publish_message(store,output_name,comp,node,result)},metrics
