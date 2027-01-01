"""Discard redundant read placements when an admitted single-node plan wins.

The premise is pure READ leaves without row reduction, the same immutable
bindings/coverage, and a single consumer able to execute the whole query at
its current capacity. Numeric guards retain useful parallel I/O and tier
tradeoffs. This is a model-based placement rule, never semantic admission.
"""


def read_only_inputs(candidate):
    plan = candidate.plan
    if not plan.children or candidate.estimate.get('witness_rounds'):
        return None
    if (getattr(candidate, 'execution', None) or {}).get('exchange_routes'):
        return None  # routed exchange leaves are producer outputs, not READ placements
    nodes = {n['node']: n for n in candidate.estimate['invocations']}
    sources = []
    def visit(node):
        if node.interface.prefix != 0 or node.interface.summary is not None:
            return False
        if node.children:
            return all(a.rule == 'MERGE' for a in node.actions) and all(visit(c) for c in node.children)
        n = nodes[node.node]
        if (not n.get('read_only_leaf') or n['predicted_rows'] < n['source_input_rows']):
            return False
        sources.extend(node.sources)
        return True
    return tuple(sorted(sources)) if all(visit(c) for c in plan.children) else None


def prune(feasible):
    enabled = [(c,r) for c,r in feasible if getattr(getattr(c, 'model', None), 'exchange_coefficients', None) is not None]
    if not enabled:
        return feasible, None
    singles = [(c,r) for c,r in enabled if not c.plan.children and r['task_count'] == 1]
    survivors, removed, eligible = [], [], 0
    for candidate, report in feasible:
        inputs = (read_only_inputs(candidate)
                  if getattr(getattr(candidate, 'model', None), 'exchange_coefficients', None) is not None else None)
        if inputs is None:
            survivors.append((candidate,report))
            continue
        eligible += 1
        consumer_tier = report['node_memory_mb'][candidate.plan.node]
        winners = []
        for single, other in singles:
            if (single.compilation.query != candidate.compilation.query
                    or single.compilation.layout != candidate.compilation.layout
                    or single.sources != candidate.sources
                    or tuple(sorted(single.plan.sources)) != inputs
                    or single.plan.cells != candidate.plan.cells
                    or single.plan.interface != candidate.plan.interface):
                continue
            node = other['invocations'][0]
            if (node['memory_mb'] > consumer_tier or node['required_memory_bytes'] > consumer_tier * 1024**2
                    or any(a > b for a,b in zip(other['resource_vector'][:5], report['resource_vector'][:5]))
                    or other['exchange_bytes'] >= report['exchange_bytes']
                    or other['predicted_seconds'] > report['predicted_seconds']
                    or other['predicted_total_usd'] > report['predicted_total_usd']):
                continue
            winners.append((single,other))
        if not winners:
            survivors.append((candidate,report))
            continue
        single, other = min(winners, key=lambda pair: (pair[1]['predicted_seconds'],pair[1]['predicted_total_usd'],pair[1]['candidate_index']))
        report.update(placement_dominated_by=single.plan.fingerprint,
            placement_dominated_candidate_index=other['candidate_index'],
            placement_dominance='pure READ leaves with no predicted row reduction; same inputs fit the consumer tier; no latency/cost increase',
            placement_memory_capacity_mb=consumer_tier)
        removed.append(report['candidate_index'])
    return survivors, dict(rule='read_only_placement', feasible_candidates=len(feasible),
        eligible_candidates=eligible, removed_candidates=len(removed), removed_candidate_indices=removed,
        surviving_candidates=len(survivors),
        resource_dimensions=['source_read_bytes','task_count','exchange_rows','exchange_bytes','witness_rounds'],
        memory_guard='single node fits the existing consumer tier; estimated peaks remain visible',
        parallelism_guard='predicted latency and total Lambda USD do not increase')
