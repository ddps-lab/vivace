"""Choose a read-once completion grid from M2 reducer envelopes."""
from dataclasses import replace


def key_range_layout(sources):
    """Make caller-supplied immutable range cuts a native ownership candidate.

    Every original object must have the same cuts. Cross-file history owners
    use each object's footer index, read from its storage descriptor (no
    certificate sidecar); no hash or join contract is inferred.
    """
    from hashlib import sha256
    from .native_objects import key_range_manifest,validate_sources
    from .key_ranges import key_source_identity,index_from_descriptor
    from .original_scd2 import raw_key_columns
    from .storage_pricing import _reference,read_footprint,has_read_descriptor,_load_read_descriptor
    from .runtime_common import json_bytes
    from .serde import encode
    originals={};footers={};geometry=None;prepared=[]
    def footer_bound(obj,descriptor):
        # The descriptor is bound to this object; carry its footer identity.
        recorded=descriptor['object']
        return {**obj,**{k:recorded[k] for k in ('etag','footer_sha256') if recorded.get(k) and k not in obj}}
    for source in sources.values():
        objects=[]
        for obj in [*source.get('carry_sources',()),source]:
            if not has_read_descriptor(obj) or not obj.get('key_range_manifest'):
                return None
            if any(obj.get(k) is not None for k in ('key_range','row_group_range','pk_bucket_partition','co_partition','physical_hash_bucket')):
                return None
            _,descriptor=_load_read_descriptor({**source,**obj})
            _,manifest=_reference(obj['key_range_manifest'])
            current=(manifest['key_columns'],manifest['cuts'])
            if geometry is not None and geometry!=current:return None
            geometry=current
            identity=key_source_identity(obj)
            originals[identity]={**source,**obj}
            footers[identity]=index_from_descriptor(descriptor,key_columns=raw_key_columns({**source,**obj}),
                key_types=descriptor['keys'].get('physical_types'))
            objects.append(footer_bound(obj,descriptor))
        bound_source=dict(objects[-1])
        if objects[:-1]:bound_source['carry_sources']=objects[:-1]
        prepared.append(bound_source)
    if not originals or not geometry[1]:return None
    spec,bound=key_range_manifest(prepared,footers,geometry[1],columns=geometry[0])
    for source in bound.values():
        for obj in [*source.get('carry_sources',()),source]:
            original=originals[key_source_identity(obj)]
            for field in ('storage_descriptor','key_range_manifest','range_statistics'):
                if field in original:obj[field]=original[field]
            priced=read_footprint(obj)
            obj['rows_before_admission']=priced['owned_rows']
    spec=replace(spec,snapshot=sha256(json_bytes({'sources':bound,
        'layout':encode(replace(spec,snapshot='reference-v1'))})).hexdigest())
    validate_sources(spec,bound)
    return spec,bound


def augment_layouts(query,layouts,profiles=None):
    result=list(layouts);updated=dict(profiles) if profiles is not None else None
    if query.inputs:return result,updated
    for name,spec,sources in layouts:
        if (getattr(spec,'key_range_ownership',None) is not None or spec.contribution_partition
                or spec.co_partition is not None or spec.native_bucket_partition is not None
                or spec.native_hash_partition is not None):
            continue
        if not all(s.get('storage_descriptor') and s.get('key_range_manifest') for s in sources.values()):
            continue
        alternative=key_range_layout(sources)
        if alternative is None:continue
        ranged,bound=alternative
        label=name+'/key_ranges/'+str(len(ranged.keys))
        result.append((label,ranged,bound))
        if updated is not None:updated[label]=profiles[name]
    return result,updated


def exchange_candidates(compilation,sources,profile,model,label,*,parts=(2,4,8,16,32,64)):
    from .time_exchange import candidates
    from .axis_memory import admit_exchange
    from .native_planning import _tier_assignment
    if not model.memory_tiers_mb or model.exchange_coefficients is None:
        return []
    result=[];audit=[];cache={};previous=None
    for count in parts:
        current=candidates(compilation,sources,profile,model,count,label)
        if not current:
            break
        fitting=False;peaks=[]
        for candidate in current:
            checked=admit_exchange(candidate,memory_limit_bytes=model.memory_limit_bytes,derivation_cache=cache)
            # Promote only with the supplied tiers and the same M2 bytes. The
            # next pass recomputes singleton fusion after the tier map changes.
            for step in range(len(model.memory_tiers_mb)+1):
                assignment={}
                for node in checked.estimate['invocations']:
                    detail=node['structural_admission']
                    required=detail['predicted_bytes'] if detail['status']=='bounded' else node['required_memory_bytes']
                    tier=next((t for t in model.memory_tiers_mb if required<=t*1024**2),max(model.memory_tiers_mb))
                    assignment[node['node_id']]=max(tier,node['memory_mb']) if step else tier
                if assignment==checked.estimate['node_memory_mb']:
                    break
                checked=admit_exchange(_tier_assignment(checked,assignment),
                    memory_limit_bytes=model.memory_limit_bytes,derivation_cache=cache)
            quantities=checked.estimate['structural_quantities']['nodes']
            completion=[n for n in checked.estimate['invocations'] if quantities[n['node_id']]['role']!='leaf']
            complete=all(n['fits_tier'] and n['structural_admission']['status']=='bounded' for n in completion)
            bounded=all(n['structural_admission']['status']=='bounded' for n in completion)
            peak=max((n['structural_admission']['predicted_bytes'] or 0 for n in completion),default=0) if bounded else None
            peaks.append(peak)
            fitting|=complete
            detail=dict(parts=count,completion_fits=complete,
                all_tasks_structural_fit=checked.estimate['structural_fits_memory'],
                completion_peak_bytes=peak,selection_rule='first generated time grid whose certified M2 completion envelopes fit supplied tiers',
                source_fit='key owner count controls leaf input; time fragments control completion',
                candidate_limit=max(parts),audit_prefix=[*audit])
            result.append(replace(checked,estimate={**checked.estimate,'axis_adaptive':detail}))
        numeric=[p for p in peaks if p is not None]
        best=min(numeric) if numeric else None
        audit.append(dict(parts=count,completion_fits=fitting,minimum_completion_bytes=best))
        if fitting:
            break
        # A whole-range upper without time metadata cannot establish progress
        # by assuming uniform change density. Retain the failed alternatives.
        if (not any(s.get('range_statistics') for s in sources.values())
                and not profile.get('physical_statistics')
                and previous is not None and best is not None and best>=previous):
            for c in result:
                c.estimate['axis_adaptive']['search_stop']='completion upper did not shrink; tighter immutable time statistics required'
            break
        previous=best
    return result
