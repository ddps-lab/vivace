"""Native additive/support temporal merge followed by a certified FINALIZE."""
from dataclasses import replace
from fractions import Fraction as F
from math import lcm
from time import perf_counter
import polars as pl

from .algebra import Expr, NotAdmitted, expr, field, lit
from .codec import decode_records
from .fast import Column, Unavailable, evaluate, numeric, try_leaf
from .kernels import Message, validate_messages, execute_node
from .observation_partition import FiniteMeanProgram
from .planner import Interface, contextual_infer, missing_axes, summary_axes
from .ready_merge import check_scope, scope_spans
from .serde import decode
from .symbolic import is_linear, coordinates, variable, UnsupportedSymbolic
from .native import largest


def _bound(series):
    lo,hi=series.min(),series.max()
    return max(abs(int(lo or 0)),abs(int(hi or 0)))


def _scaled(table, description, scale, *, nullable=False):
    """Exact Int128 image of a scaled coordinate at ``scale``. Only an ordered
    atom may be NULL (no known value is active)."""
    if nullable and description.get('kind')=='null':
        return pl.lit(None,dtype=pl.Int128),0
    if description.get('kind')!='scaled' or not table.schema[description['column']].is_integer():
        raise Unavailable('Partial coordinate needs exact scaled integers')
    old=int(description['scale'])
    if old<=0 or scale%old or scale>=2**126:
        raise Unavailable('Unrepresentable coordinate scale')
    factor=scale//old;series=table[description['column']]
    if series.null_count() and not nullable:raise NotAdmitted('STATE_SCHEMA','Numeric partial coordinate is NULL')
    bound=_bound(series)*factor
    if bound>=2**126 or factor>=2**126:raise Unavailable('Scaled partial exceeds Int128')
    return pl.col(description['column']).cast(pl.Int128)*pl.lit(factor,dtype=pl.Int128),bound


def _flag(table, description):
    if description.get('kind')=='literal' and isinstance(description.get('value'),bool):
        return pl.lit(description['value']).cast(pl.Int128)
    if description.get('kind')=='bool' and table.schema[description['column']]==pl.Boolean:
        if table[description['column']].null_count():raise NotAdmitted('STATE_SCHEMA','NULL support flag')
        return pl.col(description['column']).cast(pl.Int128)
    raise Unavailable('Support requires Boolean encoding')


def reduce_fractions(table, fields):
    """Put exact per-row fractions in lowest terms with a positive denominator.

    Equal values then share one representation, so step-timeline coalescing by
    column equality merges them exactly as value equality would. Vectorized
    Euclid on Int128; NULL rows stay NULL."""
    for d in fields.values():
        if d.get('kind')!='fraction':continue
        n,den=d['numerator'],d['denominator']
        t=table.with_columns(pl.col(n).cast(pl.Int128,strict=False).alias('_fn'),pl.col(den).cast(pl.Int128,strict=False).alias('_fd'))
        if t.select(((pl.col('_fn').is_null()&pl.col(n).is_not_null())|(pl.col('_fd').is_null()&pl.col(den).is_not_null())).any()).item():
            raise Unavailable('Fraction exceeds Int128')
        t=t.with_columns(pl.col('_fn').abs().alias('_ga'),pl.col('_fd').abs().alias('_gb'))
        for _ in range(400):
            if not t.select((pl.col('_gb').fill_null(0)!=0).any()).item():break
            t=t.with_columns(pl.when(pl.col('_gb')!=0).then(pl.col('_gb')).otherwise(pl.col('_ga')).alias('_ga'),
                             pl.when(pl.col('_gb')!=0).then(pl.col('_ga')%pl.col('_gb')).otherwise(pl.lit(0,dtype=pl.Int128)).alias('_gb'))
        else:raise Unavailable('Fraction reduction did not converge')
        t=t.with_columns((pl.col('_fn')//pl.col('_ga')).alias('_fn'),(pl.col('_fd')//pl.col('_ga')).alias('_fd'))
        negative=pl.col('_fd')<0
        t=t.with_columns(pl.when(negative).then(pl.col('_fn')*pl.lit(-1,dtype=pl.Int128)).otherwise(pl.col('_fn')).alias('_fn'),
                         pl.col('_fd').abs().alias('_fd'))
        table=t.with_columns(pl.col('_fn').cast(pl.String).alias(n),pl.col('_fd').cast(pl.String).alias(den)).drop('_fn','_fd','_ga','_gb')
    return table


def coalesce_exact(table, keys, payload, fields, *, from_column, to_column, known_sorted_by=()):
    """Merge adjacent intervals of equal payload, with exact fraction equality.

    Scan rows in (key, start) order. Merge adjacent intervals when all
    payload values agree. Compare fractions in lowest terms. Each merged interval keeps the stored
    numerator/denominator of its first piece. The unreduced form is what the
    producer wrote (few distinct denominators), and it encodes smaller."""
    fractions={name:d for name,d in fields.items() if d.get('kind')=='fraction'}
    if not fractions:
        from .coalesce import coalesce
        return coalesce(table, keys, payload, from_column=from_column, to_column=to_column,
                        known_sorted_by=known_sorted_by)
    probes={};stored=set()
    for i,(name,d) in enumerate(fractions.items()):
        probes[name]={'kind':'fraction','numerator':f'_eq{i}_n','denominator':f'_eq{i}_d'}
        stored.update((d['numerator'],d['denominator']))
    table=table.with_columns(*(pl.col(d[k]).alias(probes[n][k]) for n,d in fractions.items() for k in ('numerator','denominator')))
    table=reduce_fractions(table,probes).sort(*keys,from_column)
    compared=[c for c in payload if c not in stored]+[p[k] for p in probes.values() for k in ('numerator','denominator')]
    changed=(pl.col(to_column).shift(1).over(keys).is_null()|(pl.col(from_column)!=pl.col(to_column).shift(1).over(keys)))
    for c in compared:changed=changed|pl.col(c).ne_missing(pl.col(c).shift(1).over(keys))
    table=table.with_columns(changed.cast(pl.Int32).cum_sum().over(keys).alias('_eq_run'))
    probe_columns={p[k] for p in probes.values() for k in ('numerator','denominator')}
    carried=[c for c in table.columns if c not in (*keys,from_column,to_column,'_eq_run',*probe_columns)]
    return (table.group_by(*keys,'_eq_run')
            .agg(pl.col(from_column).min(),pl.col(to_column).max(),*(pl.col(c).first() for c in carried))
            .drop('_eq_run').sort(*keys,from_column))


def restore_table(table,desc,by):
    """Restore each child's signed transport before OR or saturation merging."""
    layout=desc.get('event_layout',desc.get('booleans'))
    if not isinstance(layout,dict):raise Unavailable('Legacy event layout needs reference restoration')
    bools=layout['booleans'];kept=layout['kept'];constants={int(k):v for k,v in layout['constants'].items()}
    if sorted([*kept,*constants])!=list(range(len(bools))):
        raise NotAdmitted('STATE_SCHEMA','Invalid event coordinate layout')
    time=desc['fields'].get('__event_time',{})
    if time.get('kind')!='scaled':raise Unavailable('Nonuniform event time')
    time_scale=int(time['scale']);t,bound=_scaled(table,time,time_scale)
    if bound>=2**63:raise Unavailable('Event time exceeds Int64')
    columns=[t.cast(pl.Int64).alias('_event_t')];fields={}
    if by!='all':
        group=desc['fields'].get(by,{})
        if group.get('kind')=='literal':g=pl.lit(group['value'])
        elif group.get('kind')=='string':g=pl.col(group['column'])
        else:raise Unavailable('Event group encoding')
        columns.append(g.alias('_event_g'));fields[by]={'kind':'string','column':'_event_g'}
    else:columns.append(pl.lit('*').alias('_event_g'))
    sums=[]
    for index,coordinate in enumerate(kept):
        d=desc['fields'][f'$s{index}']
        if d.get('kind')!='scaled':raise Unavailable('Event deltas need scaled integers')
        scale=int(d['scale']);value,bound=_scaled(table,d,scale)
        if table.height*bound>=2**126:raise Unavailable('Event restoration accumulator bound')
        name=f'_restore{coordinate}';columns.append(value.alias(name));sums.append(name)
        fields[f'$s{coordinate}']={'kind':'scaled','column':name,'scale':str(scale)}
    positive=layout['positive']
    if positive is not None:
        if positive not in kept or bools[positive]:raise NotAdmitted('STATE_SCHEMA','Invalid positive-coordinate proof')
    else:
        d=desc['fields'].get('__active',{})
        value,bound=_scaled(table,d,1)
        if bound*table.height>=2**126:raise Unavailable('Event active-counter bound')
        columns.append(value.alias('_restore_active'));sums.append('_restore_active')
    active=table.select(columns).sort('_event_g','_event_t')
    active=active.with_columns(*(pl.col(n).cum_sum().over('_event_g') for n in sums))
    if positive is not None:active=active.with_columns((pl.col(f'_restore{positive}')>0).cast(pl.Int128).alias('_restore_active'))
    if active.select((~pl.col('_restore_active').is_in([0,1])).any()).item():
        raise NotAdmitted('EVENT_OWNERSHIP','Overlapping reconstructed traces')
    for i,v in constants.items():
        if not isinstance(v,bool):raise NotAdmitted('STATE_SCHEMA','Invalid Boolean event constant')
        active=active.with_columns((pl.col('_restore_active')*int(v)).alias(f'_restore{i}'))
        fields[f'$s{i}']={'kind':'scaled','column':f'_restore{i}','scale':'1'}
    terminal=active.group_by('_event_g').agg(*(pl.col(f'_restore{i}').last() for i in range(len(bools))),pl.col('_restore_active').last())
    if terminal.select(pl.any_horizontal(pl.col(n)!=0 for n in terminal.columns if n!='_event_g').any()).item():
        raise NotAdmitted('EVENT_CLOSURE','Unclosed transported state')
    active=active.with_columns(pl.col('_event_t').shift(-1).over('_event_g').alias('_event_end'))
    active=active.filter((pl.col('_restore_active')==1)&pl.col('_event_end').is_not_null())
    for i,boolean in enumerate(bools):
        if boolean:
            d=fields[f'$s{i}'];scale=int(d['scale']);name=d['column']
            if active.select((~pl.col(name).is_in([0,scale])).any()).item():
                raise NotAdmitted('EVENT_BOOLEAN','Invalid transported Boolean')
            active=active.with_columns((pl.col(name)>0).alias(name));fields[f'$s{i}']={'kind':'bool','column':name}
    fields.update({'$from':{'kind':'scaled','column':'_event_t','scale':str(time_scale)},
                   '$to':{'kind':'scaled','column':'_event_end','scale':str(time_scale)}})
    return active,{'fields':fields,'rows':active.height,'temporal':True,'has_state':True,'state_width':len(bools),'encoding':'intervals'}


def merge_tables(compilation,node,summary,pairs,trace,*,checks=True):
    """Merge child partial traces pointwise: additive coordinates and support
    flags through summed endpoint deltas, ordered atoms as range extrema over
    the same endpoints. Coordinates ``_s{i}``: basis, atoms, then flags.

    Without ordered atoms the merge runs on the children's signed changes
    (`_merge_changes`); ordered atoms need the restored intervals."""
    pr=summary.observation.projection
    width=len(pr.fields)
    messages=[Message(h['owner'],decode(h['cells']),h['query_id'],h['snapshot'],decode(h['interface']),[]) for _,h in pairs]
    validate_messages(node,messages,compilation.query,compilation.layout)
    children=[];by=compilation.query.ops[summary.at].by
    for message,(table,header) in zip(messages,pairs):
        desc=header['records']
        if table.height!=desc['rows']:raise NotAdmitted('STATE_SCHEMA','Partial row count differs')
        if table.height:children.append((table,desc,scope_spans(message.cells,compilation.layout.cuts)))
    if not children:raise Unavailable('Empty partial relation uses public-domain fallback')
    if not pr.atoms:
        return _merge_changes(summary,children,by,trace,checks=checks)
    live=[]
    for table,desc,spans in children:
        if desc.get('encoding')=='state_changes':table,desc=restore_table(table,desc,by)
        live.append((_interval_child(table,desc,spans,width),desc))
    return _merge_intervals(summary,live,by,trace)


def _interval_child(table,desc,spans,width):
    if not desc.get('temporal') or not desc.get('has_state') or desc['state_width']!=width:
        raise NotAdmitted('STATE_SCHEMA','Wrong temporal partial schema')
    check_scope(table,desc,spans)
    required={'$from','$to',*(f'$s{i}' for i in range(width))}
    if not required<=desc['fields'].keys():raise NotAdmitted('STATE_SCHEMA','Missing partial coordinate')
    return table


def _group_of(desc,by,table):
    """('all',) | ('literal', value) | ('column', name) for one child."""
    if by=='all':return ('all',)
    g=desc['fields'].get(by,{})
    if g.get('kind')=='literal' and isinstance(g.get('value'),str):return ('literal',g['value'])
    if g.get('kind')=='string' and table.schema.get(g['column'])==pl.String:
        if table[g['column']].null_count():raise NotAdmitted('STATE_SCHEMA','Unknown group')
        return ('column',g['column'])
    raise Unavailable('Unsupported group representation')


def _child_changes(table,desc,spans,by,width,dimensions,checks=True):
    """Convert a child's partial intervals into signed changes by group and boundary. Validate the
    state and scope before merging the changes."""
    group=_group_of(desc,by,table)
    gcols=['_g'] if group[0]=='column' else []
    gexpr=[pl.col(group[1]).alias('_g')] if gcols else []
    over=(lambda e:e.over(gcols)) if gcols else (lambda e:e)
    if desc.get('encoding')=='state_changes' and len(spans)==1:
        layout=desc.get('event_layout')
        if not isinstance(layout,dict):raise Unavailable('Legacy event layout needs reference restoration')
        bools=layout['booleans'];kept=layout['kept'];constants={int(k):v for k,v in layout['constants'].items()}
        if len(bools)!=width or sorted([*kept,*constants])!=list(range(width)):
            raise NotAdmitted('STATE_SCHEMA','Invalid event coordinate layout')
        fields=desc['fields'];time=fields.get('__event_time',{})
        if time.get('kind')!='scaled':raise Unavailable('Nonuniform event time')
        coords={}
        for index,coordinate in enumerate(kept):
            d=fields.get(f'$s{index}',{})
            if d.get('kind')!='scaled':raise Unavailable('Event deltas need scaled integers')
            coords[coordinate]=d
        positive=layout['positive']
        if positive is not None and (positive not in kept or bools[positive]):
            raise NotAdmitted('STATE_SCHEMA','Invalid positive-coordinate proof')
        if positive is None and fields.get('__active',{}).get('kind')!='scaled':
            raise NotAdmitted('STATE_SCHEMA','Missing activity change')
        # Running sums stay in Int64 while rows x largest change stays below
        # 2**62 (no partial sum leaves Int64); a larger trace uses Int128.
        changes=[d['column'] for d in coords.values()]+([fields['__active']['column']] if positive is None else [])
        if any(not table.schema[c].is_integer() for c in changes):
            raise Unavailable('Event deltas need scaled integers')
        narrow=(all(table.height*_bound(table[c])<2**62 for c in changes)
                and all(0<int(d['scale'])<2**62 for d in coords.values()))
        dtype=pl.Int64 if narrow else pl.Int128
        frame=table.select(*gexpr,pl.col(time['column']).cast(pl.Int64).alias('_ct'),
                           *(pl.col(d['column']).cast(dtype).alias(f'_c{i}') for i,d in coords.items()),
                           *([pl.col(fields['__active']['column']).cast(dtype).alias('_ca')] if positive is None else []))
        # A producer writes its changes in time order; an all-group trace
        # already in order is not sorted again.
        if gcols or not frame['_ct'].is_sorted():frame=frame.sort(*gcols,'_ct')
        if checks and frame.select(over(pl.col('_ct').diff()).le(0).any()).item():
            raise NotAdmitted('STATE_SCHEMA','Unordered state changes')
        running=frame.select(*gcols,*(over(pl.col(f'_c{i}').cum_sum()).alias(f'_r{i}') for i in coords),
                             *([over(pl.col('_ca').cum_sum()).alias('_ra')] if positive is None else []))
        continuous = False
        if positive is not None and not gcols and len(coords) == 1 and frame.height >= 2:
            # With a single numeric coordinate, a strictly positive prefix
            # and a zero terminal state prove closure and activity directly.
            # The only inactive point is the last, whose state is zero.
            values = running[f"_r{positive}"]
            continuous = (not values.null_count() and values[-1] == 0
                          and values.head(len(values) - 1).min() > 0)
        if continuous:
            changes = pl.repeat(0, frame.height, dtype=dtype, eager=True)
            changes = changes.scatter([0, frame.height - 1], [1, -1])
            frame = frame.with_columns(changes.alias("_ca"))
        elif positive is not None:
            # Activity is not transported: the child is active while its
            # positive coordinate is.
            running=running.with_columns((pl.col(f'_r{positive}')>0).cast(dtype).alias('_ra'))
            change=pl.col('_ra')-over(pl.col('_ra').shift(1)).fill_null(0)
            frame=frame.with_columns(running.select(change.alias('_ca')).to_series())
        if checks and not continuous:
            if running.select((~pl.col('_ra').is_in([0,1])).any()).item():
                raise NotAdmitted('EVENT_OWNERSHIP','Overlapping reconstructed traces')
            terminal=running.group_by(gcols).agg(pl.all().last()) if gcols else running.tail(1)
            if terminal.select(pl.any_horizontal(pl.col(n)!=0 for n in terminal.columns if n!='_g')).to_series().any():
                raise NotAdmitted('EVENT_CLOSURE','Unclosed transported state')
            if coords and running.select(pl.any_horizontal((pl.col('_ra')==0)&(pl.col(f'_r{i}')!=0) for i in coords)).to_series().any():
                raise NotAdmitted('STATE_SCHEMA','State outside the active trace')
        scales={};bounds={}
        for i,d in coords.items():
            scale=int(d['scale'])
            if scale<=0:raise NotAdmitted('STATE_SCHEMA','Nonpositive scale')
            if bools[i]:
                if checks and running.select((~pl.col(f'_r{i}').is_in([0,scale])).any()).item():
                    raise NotAdmitted('EVENT_BOOLEAN','Invalid transported Boolean')
                if scale!=1:frame=frame.with_columns((pl.col(f'_c{i}')//scale).alias(f'_c{i}'))
            else:
                scales[i]=scale;bounds[i]=int(largest(running[f'_r{i}']))
        a,b=spans[0];tscale=int(time['scale'])
        lo,hi=frame['_ct'].min(),frame['_ct'].max()
        if lo<a*tscale or hi>b*tscale:
            raise NotAdmitted('STATE_SCOPE','Partial state lies outside its cells')
        flags={i:bool(v) for i,v in constants.items()}
        return frame,tscale,scales,bounds,flags,group
    # Interval transport, or a state-change transport over separated spans:
    # restore the intervals and take +value at `$from`, -value at `$to`.
    if desc.get('encoding')=='state_changes':
        table,desc=restore_table(table,desc,by)
        group=_group_of(desc,by,table)
        gcols=['_g'] if group[0]=='column' else []
        gexpr=[pl.col(group[1]).alias('_g')] if gcols else []
    table=_interval_child(table,desc,spans,width)
    fields=desc['fields'];ts=[fields['$from'],fields['$to']]
    if any(d.get('kind')!='scaled' or not table.schema[d['column']].is_integer() for d in ts):
        raise Unavailable('Time scope needs rational fallback')
    tscale=lcm(*(int(d['scale']) for d in ts))
    if any(_bound(table[d['column']])*(tscale//int(d['scale']))>=2**63 for d in ts):
        raise Unavailable('Temporal endpoint sort needs Int64 coordinates')
    start=(pl.col(ts[0]['column']).cast(pl.Int64)*(tscale//int(ts[0]['scale']))).alias('_ct')
    end=(pl.col(ts[1]['column']).cast(pl.Int64)*(tscale//int(ts[1]['scale']))).alias('_ct')
    scales={};bounds={};columns=[];negated=[]
    for i in range(width):
        d=fields[f'$s{i}']
        if i<dimensions:
            if d.get('kind')!='scaled' or not table.schema[d['column']].is_integer():
                raise Unavailable('Partial coordinate needs exact scaled integers')
            if table[d['column']].null_count():raise NotAdmitted('STATE_SCHEMA','Numeric partial coordinate is NULL')
            scales[i]=int(d['scale']);bounds[i]=table.height*_bound(table[d['column']])
            value=pl.col(d['column']).cast(pl.Int128)
        else:
            value=_flag(table,d)
        columns.append(value.alias(f'_c{i}'));negated.append((value*pl.lit(-1,dtype=pl.Int128)).alias(f'_c{i}'))
    one=pl.lit(1,dtype=pl.Int128)
    frame=pl.concat([table.select(*gexpr,start,*columns,one.alias('_ca')),
                     table.select(*gexpr,end,*negated,(-one).alias('_ca'))])
    frame=frame.group_by(*gcols,'_ct').agg(pl.all().sum()).sort(*gcols,'_ct')
    return frame,tscale,scales,bounds,{},group


def _form(table,desc,spans,width):
    """What a state-change child of an all-group merge shares with the children it can be taken together with, else None."""
    layout=desc.get('event_layout')
    if desc.get('encoding')!='state_changes' or len(spans)!=1 or not isinstance(layout,dict):return None
    fields=desc['fields'];bools=layout['booleans'];kept=layout['kept'];positive=layout['positive']
    names=['__event_time',*(f'$s{j}' for j in range(len(kept))),*(['__active'] if positive is None else [])]
    if (len(bools)!=width or sorted([*kept,*(int(k) for k in layout['constants'])])!=list(range(width))
            or positive is not None and (positive not in kept or bools[positive])
            or any(fields.get(n,{}).get('kind')!='scaled' or not 0<int(fields[n]['scale'])<2**62
                   or not table.schema.get(fields[n]['column'],pl.String).is_integer() for n in names)):
        return None
    return (tuple((fields[n]['column'],int(fields[n]['scale'])) for n in names),tuple(kept),tuple(bools),positive,
            tuple(sorted((int(k),bool(v)) for k,v in layout['constants'].items())))


def _changes_together(children,form):
    """`_child_changes`, without its transport checks, of several children of one form at once.

    One pass over a column serves all of them: a reducer of 64 children spent more time on the calls for each of them than
    on their rows. Where activity is transported, no running state is needed: the absolute changes of a coordinate add up to
    a bound of all the children's states together. Where it is not, a child is active while its positive coordinate is. The
    changes of a child add up to zero, because its state is closed, so one running sum over the children's changes, one
    child after the other, is every child's own running state.

    Returns the part `_child_changes` returns for one child, with the bounds of the children's states added up, and how the
    children are covered: (first boundary, last boundary, heights) where every child is active from the same first to the same
    last boundary (the activity changes are then left out of the frame, `_with_activity`), else None. Returns None where
    the children are not in time order, do not add up to zero or need wider sums; they are taken one by one.
    """
    columns,kept,bools,positive,constants=form
    (time,tscale),*coords=columns
    frame=pl.concat([t.select([c for c,_ in columns]) for t,_,_ in children]).select(pl.all().cast(pl.Int64))
    heights=[t.height for t,_,_ in children];starts=[];n=0
    for h in heights:starts.append(n);n+=h
    ends=[s+h-1 for s,h in zip(starts,heights)]
    times=frame[time]
    if not all(times.slice(s,h).is_sorted() for s,h in zip(starts,heights)):return None
    first,last=times.gather(starts).to_list(),times.gather(ends).to_list()
    for (_,_,((a,b),)),lo,hi in zip(children,first,last):
        if lo<a*tscale or hi>b*tscale:raise NotAdmitted('STATE_SCOPE','Partial state lies outside its cells')
    out=[times.alias('_ct')];scales={};bounds={};active=None
    for i,(column,scale) in zip(kept,coords):
        change=frame[column]
        if bools[i]:
            out.append((change if scale==1 else change//scale).alias(f'_c{i}'))
            continue
        total=change.abs().sum() if n*_bound(change)<2**62 else change.abs().cast(pl.Float64).sum()*(1+2**-20)+1
        if total>=2**62:return None
        scales[i]=scale;bounds[i]=int(total)
        out.append(change.alias(f'_c{i}'))
        if i==positive:
            state=_running_sum(change)
            if any(state.gather(ends).to_list()):return None
            active=state>0
    # Active from its first boundary to its last one: with a positive coordinate every state but the last (zero) is above
    # zero, with transported activity its only changes are +1 at the first and -1 at the last boundary.
    if positive is None:
        change=frame[coords[len(kept)][0]]
        whole=(int(change.abs().sum())==2*len(heights) and all(v==1 for v in change.gather(starts))
               and all(v==-1 for v in change.gather(ends)))
    else:
        whole=int(active.sum())==n-len(heights)
        if not whole:
            active=active.cast(pl.Int64);change=active-active.shift(1).fill_null(0)
    whole=whole and min(heights)>=2
    if whole and first[0]<last[0] and len(set(first))==1 and len(set(last))==1:
        return pl.DataFrame(out),tscale,scales,bounds,dict(constants),('all',),(first[0],last[0],heights)
    if positive is not None and whole:change=_with_activity(None,(0,0,heights))
    return pl.DataFrame([*out,change.alias('_ca')]),tscale,scales,bounds,dict(constants),('all',),None


def _running_sum(changes):
    """Compute integer prefix sums in parallel blocks when the sums fit the column type."""
    from .runtime_common import processors
    width=processors();n=len(changes)
    if width<2 or n<2**18:return changes.cum_sum()
    from concurrent.futures import ThreadPoolExecutor
    from itertools import accumulate
    share=-(-n//width);parts=[changes.slice(i,share) for i in range(0,n,share)]
    with ThreadPoolExecutor(max_workers=width) as pool:
        before=accumulate(pool.map(lambda p:p.sum(),parts[:-1]),initial=0)
        return pl.concat(list(pool.map(lambda p,b:p.cum_sum()+b if b else p.cum_sum(),parts,before)))


def _with_activity(frame,cover):
    """`frame` with the activity changes of children that are active from their first to their last boundary (alone: None)."""
    if frame is not None and '_ca' in frame.columns:return frame
    starts=[];n=0
    for h in cover[2]:starts.append(n);n+=h
    change=pl.zeros(n,dtype=pl.Int64,eager=True).scatter(starts,1).scatter([s+h-1 for s,h in zip(starts,cover[2])],-1)
    return change if frame is None else frame.with_columns(change.alias('_ca'))


def _one_coverage(covers):
    """Whether all parts are active without interruption over one shared span: the activity of the merge is their number."""
    return None not in covers and len(set(covers))==1


def _parts(children,by,width,dimensions,checks):
    """The changes of the children, those of one form together where the merge has a single group, else one by one."""
    from .runtime_common import processors

    def one(child):
        part=_child_changes(*child,by,width,dimensions,checks);frame=part[0]
        covered=part[5][0]!='column' and _constant_coverage([frame.select(pl.col('_ct').alias('_t'),pl.col('_ca').alias('_da'))])
        return *part,((frame['_ct'][0],frame['_ct'][-1],[frame.height]) if covered else None)
    if by!='all' or checks:return _side_by_side(one,children)
    forms={}
    for child in children:forms.setdefault(_form(*child,width),[]).append(child)
    work=[(None,[child]) for child in forms.pop(None,[])];share=max(1,-(-len(children)//processors()))
    for form,mine in forms.items():work+=[(form,mine[i:i+share]) for i in range(0,len(mine),share)]

    def take(item):
        form,mine=item
        part=_changes_together(mine,form) if form is not None else None
        return [part] if part is not None else [one(child) for child in mine]
    return [part for parts in _side_by_side(take,work) for part in parts]


def _side_by_side(work,children):
    """`work` of every child, in order. The children are independent and their column work runs outside Python's lock,
    so workers with multiple cores process them in parallel. Errors propagate in child order."""
    from .runtime_common import processors
    width=min(processors(),len(children))
    if width<2:return [work(child) for child in children]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=width) as pool:return list(pool.map(work,children))


def _constant_coverage(frames):
    """Exact coverage over a shared, uninterrupted span of one group.

    The per-child checks still run first. All changes must be +1 on the
    first boundary and -1 on the last, with no interior gaps or overlaps.
    Unequal scaled boundaries, disjoint spans or nullable changes retain
    the general signed coverage sweep.
    """
    start = end = None
    for frame in frames:
        times, active = frame["_t"], frame["_da"]
        if (frame.height < 2 or times.null_count() or not times.is_sorted() or active.null_count()
                or active[0] != 1 or active[-1] != -1):
            return False
        if start is None:
            start, end = times[0], times[-1]
        if (times[0] != start or times[-1] != end or start >= end
                or (active.slice(1, len(active) - 2) != 0).any()):
            return False
    return True


def _merge_changes(summary,children,by,trace,*,checks=True):
    """Merge the children's traces as signed changes at their boundaries.

    The state-change transport already holds, per group, each coordinate's
    signed change and the activity change at every boundary where the child's
    state changes. The merged trace is the running sum of all children's
    changes in time order, one row per distinct boundary, kept where at least
    one child is active; it equals the endpoint merge of the restored
    intervals. Sums stay Int64 while the children's largest states add up to
    less than 2**62, else Int128. A flag that every child transports as the
    same constant is its coverage (or false) and needs no column."""
    pr=summary.observation.projection
    width=len(pr.fields);dimensions=len(pr.basis);began=perf_counter()
    parts=_parts(children,by,width,dimensions,checks)
    time_scale=lcm(*(p[1] for p in parts))
    scales=[lcm(*(p[2][i] for p in parts if i in p[2])) if any(i in p[2] for p in parts) else 1 for i in range(dimensions)]
    constant={i:parts[0][4][i] for i in range(dimensions,width)
              if all(i in p[4] and p[4][i]==parts[0][4][i] for p in parts)}
    totals=[sum((p[3].get(i,0)*(scales[i]//p[2][i]) if i in p[2] else 0) for p in parts) for i in range(dimensions)]
    wide=[i for i in range(dimensions) if 2*totals[i]>=2**62]
    if any(2*t>=2**126 for t in totals):raise Unavailable('Endpoint accumulator bound exceeds Int128')
    groups=sorted({p[5][1] for p in parts if p[5][0]=='literal'})
    keyed=any(p[5][0]=='column' for p in parts) or len(groups)>1
    names=None
    if keyed:
        uniques=set(groups)
        for p in parts:
            if p[5][0]=='column':uniques.update(p[0]['_g'].unique().to_list())
        names=sorted(uniques);enum=pl.Enum(names)
    # Exact coverage over a shared, uninterrupted span of one group needs no activity changes.
    covers=[p[6] and (p[6][0]*(time_scale//p[1]),p[6][1]*(time_scale//p[1])) for p in parts]
    coverage=len(children) if not keyed and _one_coverage(covers) else None
    frames=[]
    for frame,tscale,cscales,cbounds,flags,group,cover in parts:
        factor=time_scale//tscale
        if not coverage or any(i not in constant for i in flags):frame=_with_activity(frame,cover)
        if (max(abs(frame['_ct'].min()),abs(frame['_ct'].max()))*factor)>=2**63:
            raise Unavailable('Temporal endpoint sort needs Int64 coordinates')
        columns=[]
        if keyed:
            code=(pl.lit(group[1]) if group[0]=='literal' else pl.col('_g')).cast(enum).to_physical()
            columns.append(code.alias('_g'))
        columns.append((pl.col('_ct')*factor).alias('_t'))
        for i in range(width):
            if i in constant:continue
            dtype=pl.Int128 if i in wide else pl.Int64
            if i<dimensions:
                # A change is the difference of two running states, so a
                # rescaled change is within twice the child's share of
                # `totals`: it fits `dtype` before the multiplication. A
                # child whose state stays zero contributes zero changes.
                rescale=scales[i]//cscales[i] if i in cscales else 0
                if not rescale or not cbounds.get(i,0):value=pl.lit(0)
                elif rescale==1:value=pl.col(f'_c{i}')
                else:value=pl.col(f'_c{i}').cast(dtype)*pl.lit(rescale,dtype=dtype)
            elif f'_c{i}' in frame.columns:value=pl.col(f'_c{i}')
            else:value=pl.col('_ca')*int(flags[i])
            columns.append(value.cast(dtype).alias(f'_d{i}'))
        if not coverage:columns.append(pl.col('_ca').cast(pl.Int64).alias('_da'))
        frames.append(frame.select(columns))
    del parts
    keys=['_g','_t'] if keyed else ['_t']
    sums=[c for c in frames[0].columns if c.startswith('_d')]
    events=pl.concat(frames).sort(keys);del frames
    endpoint_rows=events.height
    running=[pl.col(c).cum_sum().over('_g').alias(c) if keyed else _running_sum(events[c]) for c in sums]
    last=pl.col('_t')!=pl.col('_t').shift(-1)
    if keyed:last=last|(pl.col('_g')!=pl.col('_g').shift(-1))
    active=events.with_columns(running).filter(last.fill_null(True));del events
    nxt=pl.col('_t').shift(-1).over('_g') if keyed else pl.col('_t').shift(-1)
    if coverage:
        active = active.with_columns(nxt.alias("_to"), pl.lit(coverage, dtype=pl.Int64).alias("_da"))
        active = active.slice(0, active.height - 1)
    else:
        active=active.with_columns(nxt.alias('_to')).filter(pl.col('_to').is_not_null()&(pl.col('_da')>0))
    active=active.with_columns(pl.Series('_g',names,dtype=pl.String).gather(active['_g']) if keyed
                               else pl.lit(next(iter(groups),'*'),dtype=pl.String).alias('_g'))
    outputs=[]
    for i in range(width):
        if i<dimensions:
            value=pl.col(f'_d{i}').cast(pl.Int128)
            if pr.cap is not None:
                if dimensions!=1:raise Unavailable('Capped state requires one coordinate')
                cap=pr.cap*scales[0]
                if cap.denominator!=1 or abs(cap.numerator)>=2**126:raise Unavailable('Capped literal does not fit')
                value=value.clip(upper_bound=pl.lit(int(cap),dtype=pl.Int128))
        elif i in constant:value=pl.lit(constant[i])
        else:value=pl.col(f'_d{i}')>0
        outputs.append(value.alias(f'_s{i}'))
    # `_coverage` (the number of active children) keeps its Int64 sum: no consumer reads it as Int128.
    active=active.select(pl.col('_g'),pl.col('_t'),*outputs,pl.col('_da').alias('_coverage'),pl.col('_to'))
    bounds=[2*t for t in totals]
    trace.update(native_partial_input_rows=sum(t.height for t,_,_ in children),native_partial_endpoint_rows=endpoint_rows,
                 native_partial_merged_rows=active.height,native_partial_merge_seconds=perf_counter()-began,
                 native_partial_state_dimensions=dimensions,native_partial_ordered_atoms=0,
                 native_partial_boolean_flags=width-dimensions,native_partial_merge_domain='changes')
    return active,scales,time_scale,bounds


def _merge_intervals(summary,live,by,trace):
    pr=summary.observation.projection
    width=len(pr.fields);dimensions=len(pr.basis);numeric=dimensions+len(pr.atoms)
    def scale_for(names,nullable=False):
        values=[]
        for _,d in live:
            for name in names:
                part=d['fields'][name]
                if nullable and part.get('kind')=='null':continue
                if part.get('kind')!='scaled':raise Unavailable('Nonuniform partial denominators')
                scale=int(part['scale'])
                if scale<=0:raise NotAdmitted('STATE_SCHEMA','Nonpositive scale')
                values.append(scale)
        return lcm(*values)
    time_scale=scale_for(('$from','$to'))
    scales=[scale_for((f'$s{i}',),nullable=i>=dimensions) for i in range(numeric)]
    frames=[];bounds=[0]*numeric
    for table,desc in live:
        start,ab=_scaled(table,desc['fields']['$from'],time_scale)
        end,bb=_scaled(table,desc['fields']['$to'],time_scale)
        if max(ab,bb)>=2**63:raise Unavailable('Temporal endpoint sort needs Int64 coordinates')
        if by=='all':group=pl.lit('*')
        else:
            g=desc['fields'].get(by,{})
            if g.get('kind')=='literal' and isinstance(g.get('value'),str):group=pl.lit(g['value'])
            elif g.get('kind')=='string' and table.schema[g['column']]==pl.String:
                if table[g['column']].null_count():raise NotAdmitted('STATE_SCHEMA','Unknown group')
                group=pl.col(g['column'])
            else:raise Unavailable('Unsupported group representation')
        columns=[group.alias('_g'),start.cast(pl.Int64).alias('_a'),end.cast(pl.Int64).alias('_b')]
        for i,scale in enumerate(scales):
            if i<dimensions:
                value,bound=_scaled(table,desc['fields'][f'$s{i}'],scale)
                bounds[i]+=2*table.height*bound
                if bounds[i]>=2**126:raise Unavailable('Endpoint accumulator bound exceeds Int128')
            else:
                value,bound=_scaled(table,desc['fields'][f'$s{i}'],scale,nullable=True)
                bounds[i]=max(bounds[i],bound)
            columns.append(value.alias(f'_s{i}'))
        for i in range(numeric,width):columns.append(_flag(table,desc['fields'][f'$s{i}']).alias(f'_s{i}'))
        frames.append(table.select(columns))
    frame=pl.concat(frames);del frames
    atoms=[f'_s{i}' for i in range(dimensions,numeric)]
    frame=frame.with_columns(pl.lit(1,dtype=pl.Int128).alias('_coverage'))
    additive=[*(f'_s{i}' for i in range(width) if not dimensions<=i<numeric),'_coverage'];began=perf_counter()
    events=pl.concat([frame.select('_g',pl.col('_a').alias('_t'),*additive),
                      frame.select('_g',pl.col('_b').alias('_t'),*((pl.col(k)*pl.lit(-1,dtype=pl.Int128)).alias(k) for k in additive))])
    events=events.group_by('_g','_t').agg(*(pl.col(k).sum() for k in additive)).sort('_g','_t')
    if atoms:
        from .extrema import atom_law, attach_extrema
        events=attach_extrema(events,frame.select('_g','_a','_b',*atoms),{c:atom_law(a) for c,a in zip(atoms,pr.atoms)})
        events=events.with_columns(*(pl.col(c).cast(pl.Int128) for c in atoms))
    active=events.with_columns(*(pl.col(k).cum_sum().over('_g') for k in additive))
    active=active.with_columns(pl.col('_t').shift(-1).over('_g').alias('_to')).filter(pl.col('_to').is_not_null()&(pl.col('_coverage')>0))
    if pr.cap is not None:
        if dimensions!=1:raise Unavailable('Capped state requires one coordinate')
        cap=pr.cap*scales[0]
        if cap.denominator!=1 or abs(cap.numerator)>=2**126:raise Unavailable('Capped literal does not fit')
        active=active.with_columns(pl.col('_s0').clip(upper_bound=pl.lit(int(cap),dtype=pl.Int128)))
    active=active.with_columns(*((pl.col(f'_s{i}')>0).alias(f'_s{i}') for i in range(numeric,width)))
    trace.update(native_partial_input_rows=frame.height,native_partial_endpoint_rows=events.height,
                 native_partial_merged_rows=active.height,native_partial_merge_seconds=perf_counter()-began,
                 native_partial_state_dimensions=dimensions,native_partial_ordered_atoms=len(atoms),
                 native_partial_boolean_flags=width-numeric)
    return active,scales,time_scale,bounds


def _polynomial_expr(poly, projection):
    if not is_linear(poly):
        # Reconstruct one preimage of the additive projection. The derived
        # polynomial is invariant on its nullspace, so free coordinates may
        # be zero, exactly as in Projection.polynomial's rational decoder.
        env = {name: lit(0) for name in projection.names}
        for i in reversed(range(len(projection.basis))):
            row = projection.basis[i]
            pivot = next(j for j,c in enumerate(row) if c)
            value = field(f'__observer_state_{i}')
            for j,(name,c) in enumerate(zip(projection.names,row)):
                if j != pivot and c:
                    value = expr('sub',value,expr('mul',lit(c),env[name]))
            env[projection.names[pivot]] = expr('div',value,lit(row[pivot]))
        env.update({name:field(f'__observer_state_{len(projection.basis)+i}')
                    for i,name in enumerate(projection.atoms)})
        result = lit(0)
        for powers,c in poly:
            term = lit(c)
            for name in powers:
                term = expr('mul',term,env[name])
            result = expr('add',result,term)
        return result
    constant=sum(c for powers,c in poly if not powers)
    additive=tuple((powers,c) for powers,c in poly if powers and powers[0] not in projection.atoms)
    coefficients=coordinates(additive,projection.names,projection.basis) if additive else ()
    result=lit(constant)
    for i,c in enumerate(coefficients):
        if c:result=expr('add',result,expr('mul',lit(c),field(f'__observer_state_{i}')))
    for powers,c in poly:
        if powers and powers[0] in projection.atoms:
            i=len(projection.basis)+projection.atoms.index(powers[0])
            result=expr('add',result,expr('mul',lit(c),field(f'__observer_state_{i}')))
    return result


def _observer_expr(e,projection):
    if e.op=='poly':return _polynomial_expr(e.args[0],projection)
    if e.op=='ratio':
        numerator,denominator=e.args
        if any(p for p,c in denominator):raise Unavailable('Varying denominator needs general exact values')
        return expr('div',_polynomial_expr(numerator,projection),lit(sum(c for p,c in denominator)))
    if e.op=='positive':
        name=e.args[0].args[0]
        if name in projection.supports:return field(f'__observer_state_{len(projection.basis)+len(projection.atoms)+projection.supports.index(name)}')
        if name=='n' and projection.atoms:return expr('known',field(f'__observer_state_{len(projection.basis)}'))
        return expr('gt',_polynomial_expr(variable(name),projection),lit(0))
    if e.op=='field' and e.args[0] in (*projection.names,*projection.atoms):
        return _polynomial_expr(variable(e.args[0]),projection)
    return Expr(e.op,tuple(_observer_expr(a,projection) if isinstance(a,Expr) else a for a in e.args))


def _evaluate(e,env):
    if e.op=='guard':
        condition,value=(_evaluate(a,env) for a in e.args)
        return replace(value,expression=pl.when(condition.expression.fill_null(False)).then(value.expression).otherwise(None))
    if e.op=='all_guards':
        return Column(pl.all_horizontal([_evaluate(a,env).expression.fill_null(False) for a in e.args]),'bool',1,1)
    if e.op in ('field','lit'):return evaluate(e,env)
    if any(isinstance(a,Expr) and a.op in ('guard','all_guards') for a in e.args):
        local={f'argument_{i}':_evaluate(a,env) for i,a in enumerate(e.args)}
        return evaluate(Expr(e.op,tuple(field(k) for k in local)),local)
    # Recursively lower guards even when nested under arithmetic/Boolean nodes.
    args=[_evaluate(a,env) for a in e.args]
    local={f'argument_{i}':a for i,a in enumerate(args)}
    # Native division requires a literal denominator to retain exact scale.
    if e.op=='div' and e.args[1].op=='lit':
        return evaluate(expr('div',field('argument_0'),e.args[1]),local)
    return evaluate(Expr(e.op,tuple(field(k) for k in local)),local)


def _fraction_output(e, projection, env):
    """Exact numeric output with a varying denominator, encoded per row."""
    if e.op == 'guard':
        condition = _evaluate(_observer_expr(e.args[0],projection),env).expression.fill_null(False)
        numerator,denominator = _fraction_output(e.args[1],projection,env)
        return (pl.when(condition).then(numerator).otherwise(None),
                pl.when(condition).then(denominator).otherwise(None))
    if e.op == 'ratio':
        numerator,denominator = (_evaluate(_polynomial_expr(p,projection),env) for p in e.args)
        if max(numerator.bound*denominator.scale,denominator.bound*numerator.scale) >= 2**126:
            raise Unavailable('Rational output exceeds Int128')
        n = numerator.numerator()*pl.lit(denominator.scale,dtype=pl.Int128)
        d = denominator.numerator()*pl.lit(numerator.scale,dtype=pl.Int128)
        defined = n.is_not_null() & d.is_not_null() & (d != 0)
        return pl.when(defined).then(n).otherwise(None),pl.when(defined).then(d).otherwise(None)
    value = _evaluate(_observer_expr(e,projection),env)
    if value.kind not in ('number','bool'):
        raise Unavailable('Rational output requires a numeric expression')
    n = value.numerator()
    return n,pl.when(n.is_not_null()).then(pl.lit(value.scale,dtype=pl.Int128)).otherwise(None)


def decode_observer(compilation,summary,active,scales,time_scale,bounds,*,metadata=None,active_sorted_by=(),profile=None,
                    observer_decode='legacy',coalesce_output=True):
    """Finalize the merged trace into the observed relation.

    `coalesce_output=False` leaves adjacent rows of equal payload unmerged: the
    rows are the merged trace's pieces, a split form of the same relation. The
    caller passes it when the consumer cannot observe where an interval is
    split (`split_invariant_consumer`)."""
    if observer_decode not in ('legacy','bounded_scan'):
        raise NotAdmitted('OBSERVER_DECODE','Unknown observer decode option')
    started=perf_counter()
    program=summary.observation;pr=program.projection
    schemas,_=contextual_infer(compilation.query,compilation.layout);schema=schemas[summary.end]
    by=compilation.query.ops[summary.at].by
    env={f'__observer_state_{i}':numeric(pl.col(f'_s{i}'),scale,bound) for i,(scale,bound) in enumerate(zip(scales,bounds))}
    env.update({f'__observer_state_{i}':Column(pl.col(f'_s{i}'),'bool',1,1) for i in range(len(scales),len(pr.fields))})
    if metadata is not None:env.update(metadata)
    elif by!='all':env[by]=Column(pl.col('_g'),'string')
    present=pl.col(f'_s{len(pr.fields)-1}') if pr.presence else pl.lit(True)
    if isinstance(program,FiniteMeanProgram):
        undefined=pl.lit(False)
        if pr.supports:undefined=~pl.col(f'_s{len(pr.basis)}')
        if len(program.cuts)>=2 or program.encoding=='moments':
            undefined=undefined | (pl.col('_s1')==0)
            comparisons=[evaluate(expr('sub',field('__observer_state_0'),expr('mul',lit(cut),field('__observer_state_1'))),env).expression for cut in program.cuts]
        else:comparisons=[pl.col('_s0')] if program.cuts else []
        branches=[];remaining=~undefined
        for i,z in enumerate(comparisons):
            branches.extend([(remaining&(z<0),program.cells[2*i]),(remaining&(z==0),program.cells[2*i+1])])
            remaining=remaining&(z>0)
        branches.extend([(remaining,program.cells[-1]),(undefined,program.undefined)])
    else:
        predicate=pl.lit(True)
        for e in getattr(program,'predicates',()):predicate=predicate & _evaluate(_observer_expr(e,pr),env).expression.fill_null(False)
        present=present & predicate
        branches=[(pl.lit(True),program.outputs)]
    emit=pl.lit(False)
    for mask,row in branches:
        if row is not None:emit=emit|mask
    filtering=perf_counter()
    table=active.filter((present&emit).fill_null(False))
    selecting=perf_counter()
    columns=[pl.col('_t'),pl.col('_to')];fields={'$from':{'kind':'scaled','column':'_t','scale':str(time_scale)},'$to':{'kind':'scaled','column':'_to','scale':str(time_scale)}}
    for index,name in enumerate(sorted(compilation.analysis.live[summary.end])):
        typ=schema.types[name];choices=[]
        if not isinstance(program,FiniteMeanProgram) and typ == 'number':
            value = dict(program.outputs)[name]
            try:
                _evaluate(_observer_expr(value,pr),env)
            except Unavailable:
                numerator,denominator = _fraction_output(value,pr,env)
                n,d = f'_out{index}_n',f'_out{index}_d'
                columns.extend([numerator.cast(pl.String).alias(n),denominator.cast(pl.String).alias(d)])
                fields[name] = {'kind':'fraction','numerator':n,'denominator':d}
                continue
        for mask,row in branches:
            if row is None:continue
            value=dict(row)[name]
            if value is None:choices.append((mask,None));continue
            value=value if isinstance(value,Expr) else lit(value)
            col=_evaluate(value if isinstance(program,FiniteMeanProgram) else _observer_expr(value,pr),env)
            if col.kind!=typ and not (typ=='number' and col.kind=='bool'):raise Unavailable('Observer output kind requires exact fallback')
            choices.append((mask,col))
        scale=lcm(*(c.scale for _,c in choices if c is not None)) if typ=='number' else 1
        dtype={'number':pl.Int128,'bool':pl.Boolean,'string':pl.String}[typ]
        output=pl.lit(None,dtype=dtype)
        for mask,c in reversed(choices):
            value=pl.lit(None,dtype=dtype)
            if c is not None:
                factor=scale//c.scale
                if factor>=2**126 or c.bound*factor>=2**126:raise Unavailable('Decoded output arithmetic bound')
                value=(c.numerator()*factor) if typ=='number' else c.expression
            output=pl.when(mask).then(value).otherwise(output)
        physical=f'_out{index}';columns.append(output.alias(physical))
        fields[name]={'kind':'scaled','column':physical,'scale':str(scale)} if typ=='number' else {'kind':typ,'column':physical}
    selected=perf_counter()
    table=table.select(columns)
    coalescing=perf_counter()
    keys=[] if schema.identity=='all' else [fields[schema.identity]['column']]
    if not keys:table=table.with_columns(pl.lit('*').alias('_world'));keys=['_world']
    payload=[]
    for name,d in fields.items():
        if name in ('$from','$to',schema.identity):continue
        payload.extend([d['numerator'],d['denominator']] if d['kind']=='fraction' else [d['column']])
    order = (*keys, '_t') if tuple(active_sorted_by) == ('_g', '_t') and by == schema.identity == 'all' else ()
    scan=(observer_decode=='bounded_scan' and table.height>0
          and all(0<=b<2**63 for b in bounds) and all(0<s<2**63 for s in scales)
          and not any(d.get('kind')=='fraction' for d in fields.values()))
    if not coalesce_output:
        pass
    elif scan:
        # The exact Int128 expressions and output codec stay unchanged. A
        # positional boundary scan avoids per-key windows, grouping and two
        # redundant sorts. Unproven input order is checked (or sorted once).
        from .coalesce import coalesce
        table=coalesce(table,keys,payload,from_column='_t',to_column='_to',known_sorted_by=order)
    else:
        table=coalesce_exact(table,keys,payload,fields,from_column='_t',to_column='_to',known_sorted_by=order)
    if '_world' in table.columns:table=table.drop('_world')
    if profile is not None:
        profile.update(expression_build_seconds=filtering-started+selected-selecting,
            predicate_filter_seconds=selecting-filtering,output_columns_seconds=coalescing-selected,
            coalesce_seconds=perf_counter()-coalescing,total_seconds=perf_counter()-started,
            input_rows=active.height,output_rows=table.height,arithmetic='int128',
            coalesce_mode='split_invariant_consumer' if not coalesce_output else 'adjacent_scan' if scan else 'legacy')
    return table,{'records':{'fields':fields,'rows':table.height,'temporal':True,'state_width':0,'has_state':False,'encoding':'intervals'}}


def split_invariant_consumer(compilation,summary,actions):
    """Whether the actions that consume the finalized relation of `summary`
    give the same result for any split of its intervals.

    A fold (`period_aggregate`) placed directly on the relation lifts every
    row to duration-weighted moments, value extrema or support bounds
    (`AggregateContract.lift` with the row's duration as weight) and combines
    them by sum, min and max: two adjacent rows of equal payload contribute
    what their union contributes. Any step between the relation and the fold,
    and every other consumer (a relation result, a rank, a row count), keeps
    the coalesced form."""
    if not actions or actions[0].rule!='LIFT' or actions[0].at!=summary.end:return False
    return compilation.query.ops[actions[0].at].kind=='fold'


def _full_decoder(compilation,summary):
    """An identity projection of registered full coordinates, local to execution.

    The wire summary and compiler certificate remain full. Additive fields and
    ordered atoms keep the contract's coordinate order and combine laws.
    """
    from .algebra import AGGREGATES,STATE_COMPONENTS
    from .analysis import ObservationProgram
    from .symbolic import Projection,normalize
    op=compilation.query.ops[summary.at]
    if summary.representation!='full' or summary.end!=summary.at+1:
        return None
    if op.aggregate not in ('count','count_all','sum','mean','min','max','stats'):
        return None
    contract=AGGREGATES[op.aggregate].contract
    components=[STATE_COMPONENTS[f] for f in contract.fields]
    names=tuple(c.moment for c in components if c.merge=='add')
    atoms=tuple(c.moment for c in components if c.merge in ('min','max'))
    projection=Projection(names,tuple(tuple(F(i==j) for j in range(len(names))) for i in range(len(names))),
                          atoms,(),presence=False)
    if projection.merge_laws!=summary.merge_laws(compilation.query):return None
    outputs=dict(contract.outputs)
    outputs=tuple((name,normalize(outputs.get(name,field(name))))
                  for name in sorted(compilation.analysis.live[summary.end]))
    predicates=(Expr('positive',(field(contract.observed_mass),)),) if op.domain=='observed' and op.by!='all' else ()
    program=ObservationProgram(outputs,predicates,projection,op.aggregate,
                               'scalar' if op.by=='all' else 'existing')
    return replace(summary,observation=program)


def try_complete(compilation,node,store,references,*,trace,batch_rows=None,require_streaming=False,
                 observer_decode='legacy',profile_runtime=False,partial_checks=True):
    if not node.children:return None
    summary=node.children[0].interface.summary
    consumer=next(((i,a) for i,a in enumerate(node.actions) if a.rule!='MERGE'),None)
    if (summary is None or summary.functional
        or compilation.query.ops[summary.at].kind!='at' or consumer is None
        or consumer[1].rule!='FINALIZE' or consumer[1].summary!=summary):return None
    full=summary.observation is None
    if full:
        # Explicit streaming requests retain their existing admission boundary.
        if batch_rows is not None or require_streaming:return None
        summary=_full_decoder(compilation,summary)
        if summary is None:return None
    if not isinstance(summary.observation,FiniteMeanProgram):
        try:
            for _,e in summary.observation.outputs:_decodable_output(e,summary.observation.projection)
            for e in getattr(summary.observation,'predicates',()):_observer_expr(e,summary.observation.projection)
        except (Unavailable,UnsupportedSymbolic):return None
    _,needs=contextual_infer(compilation.query,compilation.layout)
    if missing_axes(node.cells,summary_axes(summary,needs),compilation.layout):return None
    if len(references)!=len(node.children):raise NotAdmitted('COMPLETION_SET','Missing native partial contributor')
    began=perf_counter()
    try:
        # Whole-object is the default at every input size. A caller opts into
        # row groups explicitly; unsupported wire/suffix shapes keep exact paths.
        if batch_rows is not None:
            from .stream_merge import complete
            try:
                streamed=complete(compilation,node,store,references,summary,trace,batch_rows=batch_rows)
            except (Unavailable,UnsupportedSymbolic) as error:
                trace['native_partial_stream_fallback_reason']=str(error)
                streamed=None
            if streamed is not None:return streamed
            if require_streaming:
                raise NotAdmitted('MERGE_MEMORY', 'Selected streaming merge cannot execute this wire/continuation')
        pairs=store.read_tables(references)
        trace['native_partial_read_seconds']=perf_counter()-began
        active,scales,time_scale,bounds=merge_tables(compilation,node,summary,pairs,trace,checks=partial_checks)
        trace['native_partial_invariant_checks']=partial_checks
        decode_profile={} if profile_runtime or observer_decode!='legacy' else None
        # The suffix's first consumer decides whether the relation needs its coalesced form.
        split_free=split_invariant_consumer(compilation,summary,node.actions[consumer[0]+1:])
        decoded_at=perf_counter();table,header=decode_observer(compilation,summary,active,scales,time_scale,bounds,
            observer_decode=observer_decode,profile=decode_profile,coalesce_output=not split_free)
        if decode_profile is not None:trace['observer_decode_profile']=decode_profile
        trace.update(native_partial_decode_seconds=perf_counter()-decoded_at,native_partial_decoded_rows=table.height,
                     native_partial_decode_coalesced=not split_free)
        witnesses={}
        if full:
            from .codec import header_witnesses
            from .kernels import compact,merge_witnesses,query_id
            witnesses=merge_witnesses([Message(h['owner'],decode(h['cells']),h['query_id'],h['snapshot'],
                decode(h['interface']),[],header_witnesses(h)) for _,h in pairs])
        suffix=replace(node,children=(),actions=node.actions[consumer[0]+1:])
        trace['native_partial_actual']='integer_merge_and_observer_finalize'
        if not suffix.actions:
            # The finalized relation is the node's result; keep it columnar
            # (exact fractions included) instead of re-entering a leaf kernel.
            from .ready_merge import ColumnarReady
            result=ColumnarReady(table,header['records'],witnesses)
        else:
            if full:
                from .exact_columns import scaled_fractions
                table,description=scaled_fractions(table,header['records'])
                header={**header,'records':description}
            suffix_trace={}
            result=try_leaf(compilation,suffix,table,header,initial_prefix=summary.end,columnar_ready=True,
                            trace=suffix_trace,witnesses=witnesses)
            trace['native_partial_suffix_trace']=suffix_trace
            if result is None:
                trace['native_partial_suffix_general_exact']=True
                result=execute_node(compilation,suffix,
                    initial=(Interface(summary.end,deferred=tuple(sorted(witnesses))),decode_records(table,header['records'])),
                    initial_witnesses=witnesses)
        if full:
            trace['native_partial_actual']='registered_full_state_merge_and_finalize'
            # Preserve the previous public message codec and canonical order.
            return Message(node.node,node.cells,query_id(compilation.query),compilation.layout.snapshot,
                           node.interface,compact(result.records),result.witnesses)
        return result
    except (Unavailable,UnsupportedSymbolic) as error:
        trace['native_partial_fallback_reason']=str(error)
        return None


def _decodable_output(e,projection):
    """The completion admission mirrors decode_observer: an output lowers to a
    native column, or it is a (guarded) ratio that decode_observer encodes as
    exact per-row fractions."""
    try:
        _observer_expr(e,projection);return
    except Unavailable:
        pass
    while e.op=='guard':
        _observer_expr(e.args[0],projection);e=e.args[1]
    if e.op!='ratio':raise Unavailable('Output is neither native nor a guarded ratio')


def try_merge_partial(compilation,node,store,references,*,trace,partial_checks=True):
    """Columnar MERGE-PARTIAL for an intermediate reducer: combine the children's
    partial traces into the same partial interface, without finalizing, and
    leave the merged state as an interval-encoded state table."""
    if not node.children or not node.actions or any(a.rule!='MERGE' for a in node.actions):return None
    child=node.children[0].interface
    summary=child.summary
    if (summary is None or summary.observation is None or summary.functional
        or compilation.query.ops[summary.at].kind!='at' or node.interface.summary!=summary
        or any(c.interface!=child for c in node.children)):return None
    if len(references)!=len(node.children):raise NotAdmitted('COMPLETION_SET','Missing native partial contributor')
    from .codec import header_witnesses
    from .kernels import merge_witnesses
    from .projected_events import state_table
    from .ready_merge import ColumnarReady
    began=perf_counter()
    try:
        pairs=store.read_tables(references)
        active,scales,time_scale,bounds=merge_tables(compilation,node,summary,pairs,trace,checks=partial_checks)
        trace['native_partial_invariant_checks']=partial_checks
    except (Unavailable,UnsupportedSymbolic) as error:
        trace['native_partial_merge_fallback_reason']=str(error)
        return None
    skeletons=[Message(h['owner'],decode(h['cells']),h['query_id'],h['snapshot'],decode(h['interface']),[],header_witnesses(h)) for _,h in pairs]
    witnesses=merge_witnesses(skeletons)
    width=len(summary.observation.projection.fields)
    table,description=state_table(active.drop('_coverage'),scales,width,time_scale,compilation.query.ops[summary.at].by)
    trace.update(native_partial_actual='integer_merge_partial',native_partial_merge_output_rows=table.height,
                 native_partial_merge_total_seconds=perf_counter()-began)
    return ColumnarReady(table,description,witnesses)
