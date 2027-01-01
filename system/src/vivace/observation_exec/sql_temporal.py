"""Native temporal-column adapter for typed SQL plans.

Snapshot sum/count/mean reuse the existing compiler, sufficient-state analysis,
and projected-event kernel. Scalar duration moments reuse the shared carrier.
All timeline operations below are Polars expressions, joins or aggregations.
"""
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
from time import perf_counter
import polars as pl

from .algebra import AGGREGATES, Expr, Op, Query, NotAdmitted, field
from .fast import try_leaf, Unavailable
from .planner import compile_query, layout
from .ready_merge import ColumnarReady
from .sql_types import TemporalValue

ID, A, B, N, D = '__v_id', '__v_a', '__v_b', '__v_n', '__v_d'


def empty_value(kind='temporal', dtype=pl.Int64, time_dtype=pl.Int64, time_scale=1):
    frame=pl.DataFrame(schema={ID:pl.UInt64,A:pl.Int64,B:pl.Int64,N:pl.Int128,D:pl.Int128})
    if dtype==pl.Boolean:
        frame=frame.with_columns(pl.col(N).cast(pl.Boolean))
    return TemporalValue(frame,kind,dtype,time_dtype,time_scale)


def embed(series):
    """Exact fixed-scale embedding; no row-wise decimal/Fraction conversion."""
    if series.null_count()==len(series):
        return series.cast(pl.Int128),1
    if series.dtype==pl.Boolean:
        return series.cast(pl.Int128),1
    if series.dtype.is_integer():
        return series.cast(pl.Int128),1
    if isinstance(series.dtype,pl.Decimal):
        scale=10**series.dtype.scale
        return (series*scale).cast(pl.Int128),scale
    if series.dtype.is_float():
        from .native_objects import vectorized_decimal_embedding
        result=vectorized_decimal_embedding(pl.DataFrame([series]),series.name)
        if result is not None:
            scale,values=result
            return pl.DataFrame([series]).select(values.cast(pl.Int128).alias(series.name)).to_series(),scale
    raise NotAdmitted('SQL_NUMERIC','Temporal numeric input needs an exact native fixed-scale representation')


def coalesce(value):
    from .coalesce import coalesce as run
    payload=[] if value.kind=='periods' else [N,D]
    if value.kind=='periods':
        value=replace(value,frame=value.frame.select(ID,A,B))
    if value.frame.height:
        frame=run(value.frame,[ID],payload,from_column=A,to_column=B)
        return replace(value,frame=frame)
    return value


@lru_cache(maxsize=128)
def prepare_kernel(aggregate, observations, window):
    ops=[Op('at',aggregate,'group',domain='observed')]
    if observations:
        ops.append(Op('extend',assignments=tuple((f'obs{i}',e) for i,e in enumerate(observations))))
        ops.append(Op('project',columns=('group',*(f'obs{i}' for i in range(len(observations))))))
    spec=replace(layout(('sql-source',),window,'T'),universal_key_unit='sql-source')
    compilation=compile_query(Query(tuple(ops)),spec)
    candidates=[p for p in compilation.plans if not p.children]
    # The existing planner's same policy, restricted to the single local task.
    from .planner import preferred_plan
    plan=preferred_plan(candidates)
    return compilation,plan


def snapshot(value, mapping, aggregate, kernel, trace):
    """Aggregate temporal values after mapping input row IDs to output groups."""
    if not value.frame.height:
        from .algebra import infer
        types=infer(kernel[0].query)[0][-1].types
        names=[f'obs{i}' for i in range(len(kernel[0].query.ops[-1].columns)-1)] if len(kernel[0].query.ops)>1 else ['value']
        return {name:empty_value(dtype=pl.Boolean if types[name]=='bool' else pl.Float64,
                                 time_dtype=value.time_dtype,time_scale=value.time_scale) for name in names}
    joined=value.frame.join(mapping,on=ID,how='inner')
    scales=joined[D].drop_nulls().unique()
    if len(scales)!=1:
        raise NotAdmitted('SQL_TEMPORAL_SCALE','Snapshot inputs currently need a common exact numeric scale')
    scale=int(scales.item())
    if aggregate in ('min','max'):
        # A vectorized range join over distinct endpoints, followed by the
        # registered order reduction. No Python active-set/row loop.
        endpoints=pl.concat([joined.select('__v_group',pl.col(A).alias(A)),
                             joined.select('__v_group',pl.col(B).alias(A))]).unique().sort('__v_group',A)
        cells=endpoints.with_columns(pl.col(A).shift(-1).over('__v_group').alias(B)).drop_nulls(B)
        expanded=cells.join(joined.rename({A:'__v_input_a',B:'__v_input_b'}),on='__v_group').filter(
            (pl.col(A)>=pl.col('__v_input_a'))&(pl.col(A)<pl.col('__v_input_b')))
        reduction=pl.col(N).min() if aggregate=='min' else pl.col(N).max()
        frame=expanded.group_by('__v_group',A,B).agg(reduction.alias(N)).rename({'__v_group':ID}).with_columns(pl.lit(scale,dtype=pl.Int128).alias(D))
        trace.update(actual_kernel='polars_interval_order',python_record_rows=0,input_intervals=joined.height)
        return {'value':coalesce(TemporalValue(frame,dtype=value.dtype,time_dtype=value.time_dtype,time_scale=value.time_scale))}
    table=joined.select(pl.col('__v_group').cast(pl.String).alias('_g'),pl.col(A).alias('_a'),
                        pl.col(B).alias('_b'),pl.col(N).alias('_v'))
    fields={'key':{'kind':'literal','value':'sql-source'},'group':{'kind':'string','column':'_g'},
            'value':{'kind':'scaled','column':'_v','scale':str(scale)},
            '$from':{'kind':'scaled','column':'_a','scale':str(value.time_scale)},
            '$to':{'kind':'scaled','column':'_b','scale':str(value.time_scale)}}
    compilation,plan=kernel
    ready=try_leaf(compilation,plan,table,{'records':{'fields':fields,'rows':table.height,'temporal':True}},
                   columnar_ready=True,trace=trace)
    if not isinstance(ready,ColumnarReady):
        if ready is not None and not ready.records:
            return {'value':empty_value(time_dtype=value.time_dtype,time_scale=value.time_scale)}
        raise NotAdmitted('SQL_NATIVE_KERNEL','This SQL temporal computation has no native lowering')
    trace['python_record_rows']=0
    descriptions=ready.description['fields']
    identity=descriptions['group']['column']
    start,end=descriptions['$from'],descriptions['$to']
    if start['scale']!=end['scale']:
        raise NotAdmitted('SQL_TIME_SCALE','Mismatched native time scales')
    outputs={}
    for name,desc in descriptions.items():
        if name in ('group','$from','$to'):
            continue
        cols=[pl.col(identity).cast(pl.UInt64).alias(ID),pl.col(start['column']).alias(A),pl.col(end['column']).alias(B)]
        dtype=pl.Int64 if aggregate in ('count','count_all','sum') and value.dtype==pl.Boolean else value.dtype
        if aggregate in ('count','count_all'):dtype=pl.Int64
        if aggregate=='mean':dtype=pl.Float64
        if desc['kind']=='fraction':
            cols.extend([pl.col(desc['numerator']).cast(pl.Int128).alias(N),pl.col(desc['denominator']).cast(pl.Int128).alias(D)])
        else:
            dtype=pl.Boolean if desc['kind']=='bool' else dtype
            cols.extend([pl.col(desc['column']).alias(N),pl.lit(int(desc.get('scale',1)),dtype=pl.Int128).alias(D)])
        frame=ready.table.select(cols).filter(pl.col(N).is_not_null())
        outputs[name]=TemporalValue(frame,dtype=dtype,time_dtype=value.time_dtype,time_scale=int(start['scale']))
    return outputs


def boolean_periods(value):
    if value.dtype!=pl.Boolean:
        raise NotAdmitted('SQL_TYPE','whenTrue requires a temporal Boolean')
    frame=value.frame.filter(pl.col(N).fill_null(False)).select(ID,A,B)
    return coalesce(replace(value,frame=frame,kind='periods'))


def packed(value, name):
    frame=value.frame
    bounds=[pl.col(A).alias('start'),pl.col(B).alias('end')]
    if value.time_dtype.is_temporal():
        bounds=[pl.col(A).cast(pl.Datetime('us','UTC')).alias('start'),pl.col(B).cast(pl.Datetime('us','UTC')).alias('end')]
    if value.kind!='periods':
        bounds += [pl.col(N).alias('value')] if value.dtype==pl.Boolean else [pl.col(N).alias('numerator'),pl.col(D).alias('denominator')]
    return frame.sort(ID,A).group_by(ID).agg(pl.struct(bounds).alias(name))


def weighted_mean(value):
    """Use the shared duration carrier; SQL twAvg returns Float64.

    Fixed-scale input uses exact integer moments before its final Float64
    conversion. Rational temporal results use native Float64 division for the
    SQL scalar result, never Python Fraction iteration.
    """
    from vivace.carriers.duration_partials import weighted_moments_lazy
    scales=value.frame[D].drop_nulls().unique()
    if len(scales)>1:
        frame=value.frame.with_columns((pl.col(N).cast(pl.Float64)/pl.col(D)).alias('__v_float'))
        moments=weighted_moments_lazy(frame.lazy(),value_column='__v_float',weight=pl.col(B)-pl.col(A),
                                     group_columns=[ID],moments=('s','n'),arithmetic_dtype=pl.Float64).collect()
        return moments.select(ID,pl.when(pl.col('n')>0).then(pl.col('s')/pl.col('n')).alias('value'))
    scale=int(scales.item()) if len(scales) else 1
    bound=int(value.frame[N].cast(pl.Int128).abs().max() or 0)
    weight=int(value.frame.select((pl.col(B)-pl.col(A)).max()).item() or 0)
    if bound*weight*max(1,value.frame.height)>=2**126:
        raise NotAdmitted('SQL_NUMERIC_BOUND','Duration moments exceed checked Int128 arithmetic')
    frame=weighted_moments_lazy(value.frame.lazy(),value_column=N,weight=pl.col(B)-pl.col(A),
                               group_columns=[ID],moments=('s','n'),arithmetic_dtype=pl.Int128).collect()
    return frame.select(ID,pl.when(pl.col('n')>0).then(pl.col('s')/pl.col('n')/scale).alias('value'))


def integral(value):
    """Duration integral using the registered native weighted-moment carrier."""
    from vivace.carriers.duration_partials import weighted_moments_lazy
    scales=value.frame[D].drop_nulls().unique()
    scale=int(scales.item()) if len(scales)==1 else 1
    if len(scales)>1:
        frame=value.frame.with_columns((pl.col(N).cast(pl.Float64)/pl.col(D)).alias('__v_integrand'))
        column='__v_integrand';dtype=pl.Float64
    else:
        frame=value.frame;column=N;dtype=pl.Int128
        magnitude=int(frame[N].cast(pl.Int128).abs().max() or 0)
        duration=int(frame.select((pl.col(B)-pl.col(A)).max()).item() or 0)
        if magnitude*duration*max(1,frame.height)>=2**126:
            raise NotAdmitted('SQL_NUMERIC_BOUND','Duration integral exceeds checked Int128 arithmetic')
    result=weighted_moments_lazy(frame.lazy(),value_column=column,weight=pl.col(B)-pl.col(A),
                                 group_columns=[ID],moments=('s','n'),arithmetic_dtype=dtype).collect()
    return result.select(ID,pl.when(pl.col('n')>0).then(pl.col('s')/scale/value.time_scale).alias('value'))
