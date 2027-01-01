"""M2 quantities for the existing, certified read-once time exchange.

Logical source aliases never become physical reads. Producers retain the
unsliced carrier, split buffers and boundary carries; time reducers receive
their restricted states. The same M2 kernel constants price those quantities.
"""
from copy import deepcopy
from dataclasses import replace
from math import isfinite,lcm


def _resize_payload(node,field,old,new):
    payload=node.get('certified_kernel_payload_bytes')
    if payload is not None:
        value=payload.get(field)
        payload[field]=(0 if new==0 else None if value is None or new is None else
                        value*new/old if old else 0 if not new else None)


def derive_exchange_quantities(candidate,*,measured_widths=None):
    from .serde import decode
    from .time_exchange import derive
    from .planner import Tree,_compile_trees
    from .structural_memory import derive_quantities
    from .runtime_common import leaf_nodes
    contract=candidate.execution['exchange_time']
    original=decode(contract['source_layout'])
    base=replace(candidate.compilation,layout=original)
    proofs=derive(base,contract['sources'],contract['parts'],candidate.plan)
    if len(proofs)!=1:
        raise ValueError('Exchange quantities require one certified physical derivation')
    comp,root,sources,producers,routes,_=proofs[0]
    if (comp.layout!=candidate.compilation.layout or sources!=candidate.sources
            or routes!=candidate.execution['exchange_routes']):
        raise ValueError('Exchange quantities differ from immutable candidate routing')
    virtual=derive_quantities(replace(candidate,execution={}),measured_widths=measured_widths)
    nodes=deepcopy(virtual['nodes']);physical={};aliases={n.node:n for n in leaf_nodes(root)}
    for name,producer in producers.items():
        prefix=_compile_trees(base.query,original,base.analysis,
            (Tree(name,producer.cells,sources=producer.sources),),producer.interface,witness_rounds=False)
        prefix.read_bundle_sizes=base.read_bundle_sizes
        checked=next((p for p in prefix.plans if p.fingerprint==producer.fingerprint),None)
        if checked is None:
            raise ValueError('Exchange producer has no matching prefix certificate')
        quantity=derive_quantities(replace(candidate,compilation=prefix,plan=checked,
            sources=contract['sources'],execution={}),measured_widths=measured_widths)['nodes'][name]
        quantity=deepcopy(quantity)
        op=base.query.ops[producer.interface.summary.at]
        groups=1 if op.by=='all' else sum(s.get('groups',0) for s in quantity['source_bounds'])
        groups=max(1,groups)
        total=0;unknown=False
        for alias in (a for a,p in routes.items() if p==name):
            before=nodes[alias]['sent_rows'];whole=quantity['sent_rows']
            # Interval carriers can be encoded as signed changes. Two changes
            # per interval plus both clip boundaries cover either wire form.
            rows=None if before is None or whole is None else 2*min(before,whole)+2*groups
            nodes[alias]['sent_rows']=rows
            _resize_payload(nodes[alias],'encode',before,rows)
            unknown|=rows is None
            total+=rows or 0
        before=quantity['sent_rows']
        quantity.update(role='leaf',final_output_rows=0,final_resident_timeline_rows=0,
            sent_rows=None if unknown or before is None else 2*before+total,
            exchange_transmitted_rows_upper=None if unknown else total,
            exchange_retained_rows_upper=None if before is None else 2*before,
            exchange_boundary_rows=2*groups*sum(p==name for p in routes.values()),
            exchange_split_basis='retained whole carrier + encoded copy + all restricted carriers including clip boundaries')
        _resize_payload(quantity,'encode',before,quantity['sent_rows'])
        if not any(a.rule in ('FINALIZE','COMPLETE','APPLY','TRANSITION') for a in producer.actions):
            # Compiling a producer prefix as a standalone root introduces a
            # final-output cleanup term. Its actual role emits partial state;
            # retained/split state is already included in Q2 above.
            _resize_payload(quantity,'timeline_cleanup',quantity['completion_timeline_rows'],0)
            quantity.update(completion_input_rows=0,completion_timeline_rows=0)
        # Existing transport has explicit exact integer accumulator guards.
        # Count domains are known; a certified numeric domain supplies the
        # same bound for other aggregates after the width-contract extension.
        numeric=quantity.get('certified_numeric_domain')
        row_upper=max((s.get('rows') or 0 for s in quantity['source_bounds']),default=0)
        bits=(max(1,row_upper.bit_length()) if quantity['count_value'] else
              numeric.get('numerator_bits') if numeric else None)
        denominator=1 if quantity['count_value'] else numeric.get('common_denominator') if numeric else None
        if denominator is not None and bits is not None:
            # Encoding uses one common integer scale. Reduced rational
            # numerators can grow when lifted to that scale.
            bits+=max(0,(int(denominator)-1).bit_length())
        count=quantity['sent_rows']
        safe=(denominator is not None and int(denominator)>0 and bits is not None
              and count is not None and bits+max(1,int(count).bit_length())<126)
        source_scales=[1 if s.get('time_unit')=='microseconds' else 1_000_000 for s in contract['sources'].values()]
        scale=lcm(*source_scales,*(t.denominator for t in comp.layout.cuts))
        safe=safe and all(abs(t*scale)<2**63 for t in comp.layout.cuts)
        if not safe:
            reason='time_exchange_exact_accumulator_domain_unquantified'
            quantity['reasons']=sorted(set(quantity['reasons']+[reason]))
            quantity['wire_reasons']=sorted(set(quantity['wire_reasons']+[reason]))
            quantity['status']='unbounded'
        physical[name]=quantity

    def visit(node):
        if node.node in aliases:
            result=nodes[node.node]
            result['wire_reasons']=sorted(set(result['wire_reasons']+physical[routes[node.node]]['wire_reasons']))
            return result
        children=[visit(c) for c in node.children]
        result=nodes[node.node];before=result['received_rows']
        received=None if any(c['sent_rows'] is None for c in children) else sum(c['sent_rows'] for c in children)
        result['received_rows']=received
        _resize_payload(result,'merge',before,received)
        if result['completion_input_rows']:
            result['completion_input_rows']=received
            old=result['completion_timeline_rows']
            result['completion_timeline_rows']=max(old,received) if old is not None and received is not None else None
            _resize_payload(result,'timeline_cleanup',old,result['completion_timeline_rows'])
        result['reasons']=sorted(set(result['reasons']+[r for c in children for r in c['wire_reasons']]))
        result['status']='unbounded' if result['reasons'] else 'bounded'
        physical[node.node]=result
        return result
    visit(root)
    return {**virtual,'nodes':physical,'exchange_contract':'existing certified half-open step-state restriction',
        'physical_input_tasks':len(producers),'virtual_aliases':len(routes),
        'transport_bound':'whole/slice carrier upper counts, two boundary changes per group per slice; no uniform density'}


def admit_exchange(candidate,*,memory_limit_bytes,measured_widths=None,fused=None,derivation_cache=None,_quantities=None):
    from .structural_memory import physical_envelope,declared_width_contracts
    from .latency import stages
    key=('axis_exchange',id(candidate.compilation),candidate.plan.fingerprint,id(candidate.sources),
         id(candidate.profile),repr(measured_widths))
    if _quantities is not None:
        # Tier-only repricing preserves the already certified physical DAG.
        quantities=_quantities
    elif derivation_cache is not None and key in derivation_cache:
        quantities=derivation_cache[key][-1]
    else:
        quantities=derive_exchange_quantities(candidate,measured_widths=measured_widths)
        if derivation_cache is not None:
            derivation_cache[key]=(candidate.compilation,candidate.sources,candidate.profile,quantities)
    original=candidate.estimate;tiers=original['node_memory_mb']
    levels=stages(candidate.compilation,candidate.plan,routes=candidate.execution['exchange_routes'])
    fused=getattr(candidate.model,'fused_root',True) if fused is None else fused
    chains={}
    for level,names in enumerate(levels):
        for name in names:
            chains[name]=[(name,)]
            if fused and level and len(names)==1:
                chains[name]+=[(*chain,name) for n in levels[level-1] if tiers[n]==tiers[name] for chain in chains[n]]
    result=[]
    for old in original['invocations']:
        name=old['node_id']
        variants=[physical_envelope(quantities,names) for names in chains[name]]
        detail=max(variants,key=lambda d:d['diagnostic_bytes'] if d['diagnostic_bytes'] is not None else float('inf'))
        unknown=[v for v in variants if v['status']=='unbounded']
        if unknown:
            detail={**detail,'status':'unbounded','predicted_bytes':None,
                    'reasons':sorted(set(r for v in unknown for r in v['reasons']))}
        bounded=detail['status']=='bounded'
        value=detail['predicted_bytes'] if bounded else old.get('predicted_memory_bytes')
        required=value if bounded else old.get('required_memory_bytes',value)
        known=all(isinstance(v,(int,float)) and not isinstance(v,bool) and isfinite(v) and v>=0 for v in (value,required))
        fits=known and required<=tiers[name]*1024**2 and value<=memory_limit_bytes
        if not bounded:fits=fits and old.get('fits_tier') is not False
        result.append({**old,'baseline_memory_bytes':old.get('baseline_memory_bytes',old['predicted_memory_bytes']),
            'predicted_memory_bytes':value,'required_memory_bytes':required,'fits_tier':bool(fits),
            'admission_basis':'structural_rows_empirical_bytes' if bounded else 'measured_model_fallback',
            'structural_admission':detail})
    peak=max(result,key=lambda n:n['predicted_memory_bytes'])
    adaptive={}
    if original.get('axis_adaptive'):
        completion=[n for n in result if quantities['nodes'][n['node_id']]['role']!='leaf']
        bounded=all(n['structural_admission']['status']=='bounded' for n in completion)
        adaptive={'axis_adaptive':{**original['axis_adaptive'],
            'completion_fits':bounded and all(n['fits_tier'] for n in completion),
            'all_tasks_structural_fit':all(n['fits_tier'] and n['structural_admission']['status']=='bounded' for n in result),
            'completion_peak_bytes':max((n['structural_admission']['predicted_bytes'] for n in completion),default=0) if bounded else None}}
    # The producers' declared value widths bind the graph's width contracts (readers check them).
    declared=declared_width_contracts(quantities)
    return replace(candidate,estimate={**original,'invocations':result,'admission_mode':'structural',
        **({'declared_width_contracts':dict(sorted(declared.items()))} if declared else {}),
        'structural_quantities':quantities,'fits_memory':all(n['fits_tier'] for n in result),
        'structural_fits_memory':all(n['fits_tier'] and n['structural_admission']['status']=='bounded' for n in result),
        'peak_node_memory_bytes':peak['predicted_memory_bytes'],'peak_node':peak['node_id'],
        'ranking_resource_vector_basis':'unchanged baseline model; admission-only comparison',**adaptive})
