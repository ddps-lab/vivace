"""Coefficient-free resource admission, independently within each input layout."""
from collections import defaultdict
from math import isfinite

DIMENSIONS=('source_read_bytes','task_count','exchange_rows','exchange_bytes',
            'witness_rounds','peak_node_memory_bytes')


def prefilter(pairs):
    """Retain every equal-vector candidate and annotate strict domination.

    Sorting distinct vectors lexicographically means a later vector cannot
    dominate an earlier survivor. Physical input layouts stay independent,
    matching the runtime's single-layout execution boundary.
    """
    pairs=list(pairs);groups=defaultdict(list);retained=set();by_layout={}
    for candidate,row in pairs:
        vector=row.get('resource_vector')
        if vector is None or len(vector)!=6 or any(not isinstance(x,(int,float)) or not isfinite(x) or x<0 for x in vector):
            raise ValueError('Resource prefilter requires six finite nonnegative dimensions')
        groups[candidate.ownership.split('/')[0]].append((candidate,row))
    for layout,group in groups.items():
        representatives={}
        for candidate,row in group:
            representatives.setdefault(tuple(row['resource_vector']),candidate.plan.fingerprint)
        frontier=[];dominated={}
        for vector in sorted(representatives):
            parent=next((v for v in frontier if all(a<=b for a,b in zip(v,vector))),None)
            if parent is None:frontier.append(vector)
            else:dominated[vector]=representatives[parent]
        survivors=set(frontier)
        for _,row in group:
            vector=tuple(row['resource_vector']);keep=vector in survivors
            row['resource_prefilter_survivor']=keep
            if keep:retained.add(id(row))
            else:row['resource_prefilter_dominated_by']=dominated[vector]
        by_layout[layout]=dict(before=len(group),after=sum(id(r) in retained for _,r in group),
                               surviving_vectors=len(frontier))
    filtered=[pair for pair in pairs if id(pair[1]) in retained]
    removed_min=None
    if pairs:
        anchor=min(pairs,key=lambda pair:(pair[1]['predicted_seconds'],pair[1]['predicted_total_usd'],
                   pair[0].plan.fingerprint,pair[0].ownership,pair[1]['candidate_index']))
        if id(anchor[1]) not in retained:
            after=min(r['predicted_seconds'] for _,r in filtered)
            removed_min=dict(plan=anchor[0].plan.fingerprint,ownership=anchor[0].ownership,
                predicted_seconds=anchor[1]['predicted_seconds'],postfilter_min_seconds=after,
                delta_p_seconds=after-anchor[1]['predicted_seconds'])
    return filtered,dict(enabled=True,scope='strict resource Pareto within each base input layout',
        dimensions=list(DIMENSIONS),before=len(pairs),after=len(filtered),by_layout=by_layout,
        prefilter_removed_predicted_min=removed_min)
