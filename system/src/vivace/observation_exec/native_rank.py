"""Bounded columnar ranking at an already certified completion scope."""
from dataclasses import replace
from math import lcm
import polars as pl

from .algebra import infer,NotAdmitted
from .codec import decode_records
from .kernels import execute_node
from .planner import Interface,contextual_infer,missing_axes,summary_axes


def complete_rank(compilation,node,table,description,index,action,trace=None):
    """Leaf whose LIFT(rank) is immediately finalized at a complete scope."""
    q=compilation.query;op=q.ops[action.at]
    if op.kind!='rank' or action.rule!='LIFT' or index+1>=len(node.actions):return None
    finish=node.actions[index+1]
    if finish.rule!='FINALIZE' or finish.summary!=action.summary:return None
    remaining=replace(node,actions=node.actions[index+2:])
    return _finish_rank(compilation,node,table,description,action.summary,remaining,trace)


def _finish_rank(compilation,node,table,description,summary,remaining,trace,witnesses=None):
    ranked=rank_ready(compilation,node,table,description,summary,trace=trace)
    if ranked is None:return None
    ready,desc=ranked
    if remaining.actions and trace is not None:
        trace['rank_suffix_general_exact']=True
    if ready is None:
        return execute_node(compilation,remaining,initial=(Interface(summary.end),[]),initial_witnesses=witnesses)
    return execute_node(compilation,remaining,initial=(Interface(summary.end),decode_records(ready,desc)),initial_witnesses=witnesses)


def rank_ready(compilation,node,table,description,summary,*,trace=None):
    """Global top-k per elementary interval over candidate rows at the rank scope.

    Returns (ready, description) carrying the rank field, (None, None) when no
    candidate has a score, or None when the replication bound refuses the grid.
    The candidates may come from one leaf or from the union of children that
    each kept their own local top-k; the same interval-uniqueness rule applies.
    """
    from .fast import bindings,_ready_table
    q=compilation.query;op=q.ops[summary.at]
    schemas,needs=contextual_infer(q,compilation.layout);before=schemas[summary.at]
    if before.identity not in ('key','group'):return None
    if missing_axes(node.cells,summary_axes(summary,needs),compilation.layout):return None
    if summary not in compilation.analysis.summaries[summary.at]:
        raise NotAdmitted('UNCERTIFIED_STATE','Rank summary was not derived')
    if before.kind=='value':
        from .fast import Unavailable
        from .ready_merge import ColumnarReady
        from .scalar_kernels import _rank
        try:
            from .exact_columns import scaled_fractions
            table,description=scaled_fractions(table,description)
            result=_rank(compilation,node,ColumnarReady(table,description),summary)
        except Unavailable as error:
            if trace is not None:trace['rank_fallback_reason']=str(error)
            return None
        if result is None:return None
        if trace is not None:trace.update(actual_kernel='native_scalar_rank',rank_output_rows=result.table.height)
        return result.table,result.description
    if before.kind!='timeline':return None
    env=bindings(table,description,before.types)
    a,b=env['$from'],env['$to'];scale=lcm(a.scale,b.scale)
    bound=max(a.bound*(scale//a.scale),b.bound*(scale//b.scale))
    if scale>=2**126 or bound>=2**126:return None
    time_dtype=pl.Int64 if bound<2**63 else pl.Int128
    live=compilation.analysis.live[summary.end]
    names=sorted((set(live)-{'rank'})|{before.identity,'value'})
    columns={name:f'_nr_p{i}' for i,name in enumerate(names)}
    expressions=[(a.numerator()*(scale//a.scale)).cast(time_dtype).alias('_nr_a'),
                 (b.numerator()*(scale//b.scale)).cast(time_dtype).alias('_nr_b')]
    output_fields={}
    for name,column in columns.items():
        value=env[name];expressions.append(value.expression.alias(column))
        output_fields[name]={'kind':'scaled','column':column,'scale':str(value.scale)} if value.kind=='number' else {'kind':value.kind,'column':column}
    frame=table.select(expressions).filter(pl.col(columns['value']).is_not_null())
    identity=columns[before.identity];value=columns['value']
    frame=frame.sort(identity,'_nr_a','_nr_b')
    if frame.height and frame.select((pl.col('_nr_a')<pl.col('_nr_b').shift(1).over(identity)).any()).item():
        raise NotAdmitted('CANDIDATE_IDENTITY','Candidate intervals overlap at this rank scope')
    if not frame.height:
        return None,None
    points=pl.concat([frame.select(pl.col('_nr_a').alias('_nr_t')),frame.select(pl.col('_nr_b').alias('_nr_t'))]).unique().sort('_nr_t')
    points=points.with_columns(pl.col('_nr_t').shift(-1).alias('_nr_end')).drop_nulls('_nr_end')
    keys=frame.select(identity).unique().sort(identity).with_row_index('_nr_entity')
    # A worst observed string width guards replication of a long-lived payload.
    width=32
    for name,dtype in frame.schema.items():
        width+=(frame[name].str.len_bytes().max() or 0)+8 if dtype==pl.String else 16
    grid_rows=keys.height*points.height;grid_bytes=grid_rows*width
    if trace is not None:trace.update(rank_grid_rows=grid_rows,rank_grid_bytes_bound=grid_bytes)
    if grid_bytes>128*1024*1024:
        if trace is not None:trace['rank_fallback_reason']='grid_working_set_bound'
        return None
    frame=frame.join(keys,on=identity,how='left').sort('_nr_entity','_nr_a')
    grid=keys.select('_nr_entity').join(points,how='cross').sort('_nr_entity','_nr_t')
    joined=grid.join_asof(frame,left_on='_nr_t',right_on='_nr_a',by='_nr_entity',strategy='backward',check_sortedness=False)
    joined=joined.filter(pl.col('_nr_t')<pl.col('_nr_b')).sort('_nr_t',value,'_nr_entity',descending=[False,op.descending,False])
    joined=joined.with_columns(pl.col('_nr_entity').cum_count().over('_nr_t').alias('_nr_rank')).filter(pl.col('_nr_rank')<=op.k)
    output_fields.update({'$from':{'kind':'scaled','column':'_nr_t','scale':str(scale)},
                          '$to':{'kind':'scaled','column':'_nr_end','scale':str(scale)},
                          'rank':{'kind':'scaled','column':'_nr_rank','scale':'1'}})
    desc={'rows':joined.height,'temporal':True,'fields':output_fields,'state_width':0,'has_state':False}
    ready,desc=_ready_table(joined,bindings(joined,desc,schemas[summary.end].types),live,schemas[summary.end])
    if trace is not None:trace.update(actual_kernel='native_complete_rank',rank_grid_rows=grid_rows,rank_output_rows=ready.height)
    return ready,desc


def finalize_rank_root(compilation,node,store,references,trace=None):
    """Root whose children carry a rank summary: union each child's local top-k
    candidates (plain rows at the rank scope, no state) and finish the global
    rank columnar. Declines (None) whenever the general backend must decide."""
    from .kernels import Message,validate_messages
    from .serde import decode
    from .ready_merge import scope_spans,check_scope
    from .read_bundle import combine
    if not node.children:return None
    child=node.children[0].interface
    if any(c.interface!=child for c in node.children) or child.summary is None:return None
    summary=child.summary;q=compilation.query
    if q.ops[summary.at].kind!='rank':return None
    merges=[a.rule=='MERGE' for a in node.actions]
    if not merges or not merges[0]:return None
    k=merges.index(False) if False in merges else len(merges)
    if k>=len(node.actions) or node.actions[k].rule!='FINALIZE' or node.actions[k].summary!=summary:return None
    if len(references)!=len(node.children):
        raise NotAdmitted('COMPLETION_SET','Missing rank child')
    pairs=store.read_tables(references);headers=[h for t,h in pairs]
    if any(h['records'].get('state_width') or h['records'].get('has_state')
           or h['records'].get('encoding')=='state_changes' for h in headers):
        return None
    skeletons=[Message(h['owner'],decode(h['cells']),h['query_id'],h['snapshot'],decode(h['interface']),[]) for h in headers]
    validate_messages(replace(node,actions=tuple(node.actions[:k])),skeletons,q,compilation.layout)
    schemas=infer(q)[0]
    temporal=schemas[summary.at].kind=='timeline'
    if any(t.height and bool(h['records']['temporal'])!=temporal for t,h in pairs):
        return None
    if temporal:
        for message,(table,header) in zip(skeletons,pairs):
            check_scope(table,header['records'],scope_spans(message.cells,compilation.layout.cuts))
    remaining=replace(node,children=(),actions=node.actions[k+1:])
    from .codec import header_witnesses
    from .kernels import merge_witnesses
    for message,header in zip(skeletons,headers):message.witnesses=header_witnesses(header)
    witnesses=merge_witnesses(skeletons)
    bundled=combine(compilation,[t for t,h in pairs],headers,prefix=summary.at)
    if bundled is None:
        if any(t.height for t,h in pairs):return None
        if remaining.actions and trace is not None:trace['rank_suffix_general_exact']=True
        return execute_node(compilation,remaining,initial=(Interface(summary.end),[]),initial_witnesses=witnesses)
    table,header=bundled
    if trace is not None:trace.update(rank_children=len(pairs),rank_candidate_rows=table.height)
    result=_finish_rank(compilation,node,table,header['records'],summary,remaining,trace,witnesses)
    if result is not None and trace is not None:trace['actual_kernel']='native_rank_root'
    return result
