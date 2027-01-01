"""One resource filter and ranking path for admitted execution candidates.

Structural-only compatibility calls are explicitly unestimated. Execution
entrypoints supply estimates; an unknown peak never passes resource admission.
"""
from dataclasses import dataclass, field, replace
from math import isfinite
from .selection_order import objective_key,latency_fallback_key

DEFAULT_MEMORY_BYTES = 5120 * 1024**2
DEFAULT_OBJECTIVE_TAU = 1.2
# Among plans within the cost bound, choose the smallest estimated latency.
BOUNDED_OBJECTIVE = 'latency_within_cost_factor'
DEFAULT_COST_BOUND_FACTOR = 1.5


def task_count_of(row):
    """Physical tasks of an estimate row: its task_count, else its invocations."""
    count = row.get('task_count')
    return count if isinstance(count, int) else len(row.get('invocations', ())) or float('inf')


def objective_window(pairs, metric, tau, *, resource_tiebreak):
    """Rank inside each layout's prediction window without pruning feasibility.

    Every admitted objective minimum remains an anchor, including a minimum
    whose resource vector is dominated inside the window. Resource Pareto is
    a soft ranking key only. Across input layouts, compare the layout winners
    by the objective, matching single-layout runtime selection.
    """
    from collections import defaultdict
    from .resource_prefilter import DIMENSIONS

    groups = defaultdict(list)
    for candidate, row in pairs:
        row['resource_prefilter_survivor'] = True
        layout = candidate.ownership.split('/')[0] if resource_tiebreak else 'all'
        groups[layout].append((candidate, row))
    winners, layouts = [], {}
    for layout, group in groups.items():
        anchor = min(group, key=lambda pair: objective_key(pair[1], metric))
        minimum = anchor[1][metric]
        radius = tau if resource_tiebreak else 1.
        window = [pair for pair in group if pair[1][metric] <= radius * minimum]
        frontier = {r['candidate_index'] for _, r in window}
        dominated_by = {}
        if resource_tiebreak:
            # Rank the six-dimensional vectors directly. The legacy prefilter
            # also computes latency/cost diagnostics, which would require
            # estimates unrelated to the requested objective.
            representatives = {}
            for _, row in window:
                vector = row.get('resource_vector')
                if vector is None or len(vector) != 6 or any(
                        not isinstance(x, (int, float)) or not isfinite(x) or x < 0 for x in vector):
                    raise ValueError('Resource ranking requires six finite nonnegative dimensions')
                representatives.setdefault(tuple(vector), row['plan_id'])
            vectors, dominated = [], {}
            for vector in sorted(representatives):
                parent = next((v for v in vectors if all(a <= b for a, b in zip(v, vector))), None)
                if parent is None:
                    vectors.append(vector)
                else:
                    dominated[vector] = representatives[parent]
            survivors = set(vectors)
            frontier = {r['candidate_index'] for _, r in window if tuple(r['resource_vector']) in survivors}
            dominated_by = {r['candidate_index']: dominated[tuple(r['resource_vector'])]
                            for _, r in window if tuple(r['resource_vector']) in dominated}
        for _, row in group:
            inside = row[metric] <= radius * minimum
            row['within_objective_window'] = inside
            row['resource_window_rank'] = (0 if row['candidate_index'] in frontier else 1) if inside else None
            if row['candidate_index'] in dominated_by:
                row['resource_window_dominated_by'] = dominated_by[row['candidate_index']]
        winner = min(window, key=lambda pair: (pair[1]['resource_window_rank'],
                                                objective_key(pair[1], metric)))
        winners.append(winner)
        layouts[layout] = dict(minimum_prediction=minimum, limit=radius * minimum,
            minimum_candidate_index=anchor[1]['candidate_index'], minimum_plan_id=anchor[1]['plan_id'],
            feasible_candidates=len(group), window_candidates=len(window), frontier_candidates=len(frontier),
            selected_candidate_index=winner[1]['candidate_index'])
    anchor = min(pairs, key=lambda pair: objective_key(pair[1], metric)) if pairs else None
    selected = min(winners, key=lambda pair: objective_key(pair[1], metric)) if winners else None
    window_report = dict(metric=metric, tau=tau, applied_tau=tau if resource_tiebreak else 1.,
        minimum_prediction=anchor[1][metric] if anchor else None,
        minimum_candidate_index=anchor[1]['candidate_index'] if anchor else None,
        minimum_plan_id=anchor[1]['plan_id'] if anchor else None,
        feasible_candidates=len(pairs), by_layout=layouts,
        minimum_preserved=True, scope='objective window per input layout, then objective across layout winners')
    resource_report = dict(enabled=False, ranking_enabled=resource_tiebreak,
        scope='resource Pareto ranks only within objective windows; all feasible candidates retained',
        before=len(pairs), after=len(pairs), dimensions=list(DIMENSIONS),
        prefilter_removed_predicted_min=None)
    return selected, window_report, resource_report


class NoFeasiblePlan(ValueError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


@dataclass
class Candidate:
    ownership: str
    compilation: object
    sources: dict
    plan: object
    estimate: dict | None
    profile: dict | None = field(default=None, repr=False, compare=False)
    model: object | None = field(default=None, repr=False, compare=False)
    leaf_overrides: dict | None = field(default=None, repr=False, compare=False)
    time_fallbacks: object | None = field(default=None, repr=False, compare=False)
    execution: dict = field(default_factory=dict)
    fallback_of: str | None = None


def memory_fallbacks(candidate):
    """Build physical alternatives only from a supplied planning context."""
    if candidate.profile is None or candidate.model is None or candidate.compilation is None:
        return
    if (candidate.execution.get('exchange_time') or candidate.execution.get('key_exchange')
            or candidate.execution.get('exchange_key')):
        return  # its explicit exchanges already form the physical alternatives
    from .cost import estimate

    if candidate.profile.get('ordered_change_streams'):
        batch_rows = candidate.model.merge_batch_rows
        priced = estimate(candidate.compilation, candidate.plan, candidate.profile, candidate.model,
                          leaf_overrides=candidate.leaf_overrides, batch_rows=batch_rows)
        if (candidate.estimate or {}).get('axis_fixed_cost'):
            from .axis_cost import add_fixed_cost
            priced = add_fixed_cost(priced, candidate.compilation, candidate.plan, candidate.model)
        merge = {n['node']: {'batch_rows': batch_rows, 'require_streaming': True}
                 for n in priced['invocations'] if n.get('input_memory_mode') == 'ordered_change_batches'
                 and 'witness_gate' not in n}
        if merge:
            yield replace(candidate, ownership=candidate.ownership + '/streaming',
                          estimate={**candidate.estimate, **priced,
                                    'ownership': candidate.ownership + '/streaming'},
                          execution={'worker_chain': True, 'merge': merge},
                          fallback_of=candidate.plan.fingerprint, time_fallbacks=None)
    if candidate.time_fallbacks is not None:
        for alternative in candidate.time_fallbacks():
            yield replace(alternative, execution={'worker_chain': True},
                          fallback_of=candidate.plan.fingerprint, time_fallbacks=None)


def peak_memory(estimate):
    """Include side rounds and internal source-bundle nodes in the peak audit."""
    nodes = []
    def visit(items):
        for node in items:
            if 'predicted_memory_bytes' in node:
                nodes.append((node.get('node', node.get('task', '?')), node['predicted_memory_bytes']))
            visit(node.get('internal_invocations', ()))
    visit(estimate.get('invocations', estimate.get('tasks', ())))
    for key in ('peak_node_memory_bytes', 'predicted_memory_bytes'):
        if key in estimate:
            nodes.append((estimate.get('peak_node', 'plan'), estimate[key]))
    if not nodes:
        return None, None
    if any(not isinstance(v, (int, float)) or not isfinite(v) or v < 0 for _, v in nodes):
        return 'unknown', float('inf')
    return max(nodes, key=lambda x: x[1])


def select_candidates(candidates, *, objective='latency', memory_limit_bytes=DEFAULT_MEMORY_BYTES,
                      max_seconds=None, allow_unestimated=False, pareto=False,
                      latency_bound_factor=None, latency_bound_seconds=None,
                      tau=None, resource_prefilter=True,
                      admission_mode='model', structural_options=None, cost_bound_factor=None):
    if admission_mode not in ('model', 'structural'):
        raise ValueError('Admission mode must be model or structural')
    if admission_mode == 'structural':
        structural_options = dict(structural_options or {})
        structural_options.setdefault('derivation_cache', {})
    metrics = {'latency': 'predicted_seconds', 'compute': 'predicted_compute_gb_seconds',
               'cost': 'predicted_total_usd'}
    if objective not in {*metrics, 'structural', 'pareto', BOUNDED_OBJECTIVE}:
        raise ValueError('Use structural, latency, compute, cost, pareto, or latency_within_cost_factor '
                         'as the selection objective')
    if cost_bound_factor is not None and objective != BOUNDED_OBJECTIVE:
        raise ValueError('Cost bounds apply to the latency_within_cost_factor objective')
    cost_factor = DEFAULT_COST_BOUND_FACTOR if cost_bound_factor is None else cost_bound_factor
    if (isinstance(cost_factor, bool) or not isinstance(cost_factor, (int, float)) or not isfinite(cost_factor)
            or cost_factor < 1):
        raise ValueError('The cost bound factor must be finite and at least one')
    tau = DEFAULT_OBJECTIVE_TAU if tau is None else tau
    if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not isfinite(tau) or tau < 1:
        raise ValueError('tau must be finite and at least one')
    bounded = latency_bound_factor is not None or latency_bound_seconds is not None
    if bounded and objective != 'cost':
        raise ValueError('Latency bounds apply to the cost objective')
    for bound in (latency_bound_factor, latency_bound_seconds):
        if bound is not None and (not isinstance(bound, (int, float)) or not isfinite(bound) or bound <= 0):
            raise ValueError('Latency bounds must be positive and finite')
    if not isinstance(memory_limit_bytes, (int, float)) or not isfinite(memory_limit_bytes) or memory_limit_bytes <= 0:
        raise ValueError('Positive finite memory limit required')
    if allow_unestimated and objective != 'structural':
        raise ValueError('Unestimated compatibility selection is structural only')
    candidates = list(candidates)
    request_floor_pool = any(getattr(c,'execution',{}).get('key_exchange') for c in candidates)
    seen = set()
    feasible, reports = [], []
    for candidate in candidates:
        if admission_mode == 'structural':
            if getattr(candidate,'execution',{}).get('key_exchange'):
                from .key_exchange_planning import admit as admit_candidate
            elif candidate.estimate and candidate.estimate.get('axis_adaptive') and candidate.execution.get('exchange_time'):
                from .axis_memory import admit_exchange as admit_candidate
            else:
                from .structural_memory import admit_candidate
            candidate = admit_candidate(candidate, memory_limit_bytes=memory_limit_bytes,
                                        **(structural_options or {}))
        if request_floor_pool:
            from .key_exchange_planning import with_request_floor
            candidate = with_request_floor(candidate)
        estimate = candidate.estimate or {}
        node, peak = peak_memory(estimate)
        reasons = []
        unestimated = candidate.estimate is None and allow_unestimated
        if peak is None and not unestimated:
            reasons.append('unknown_memory')
        elif peak is not None and peak > memory_limit_bytes:
            reasons.append('memory_limit_exceeded')
        if estimate.get('fits_memory') is False:
            reasons.append('memory_model_rejected')
        if max_seconds is not None and estimate.get('predicted_seconds', float('inf')) > max_seconds:
            reasons.append('deadline_exceeded')
        required = (('predicted_seconds', 'predicted_total_usd') if bounded or objective in ('pareto', BOUNDED_OBJECTIVE)
                    else (metrics[objective],) if objective != 'structural' else ())
        if not reasons and any(k not in estimate or not isfinite(estimate[k]) or estimate[k] < 0 for k in required):
            raise ValueError('The selected objective requires an explicit candidate estimate')
        report = {**estimate, 'plan_id': candidate.plan.fingerprint, 'peak_node': node,
                  'candidate_index': len(reports),
                  'peak_node_memory_bytes': peak, 'memory_limit_bytes': memory_limit_bytes,
                  'resource_checked': not unestimated, 'rejection_reasons': reasons,
                  'fits_memory': not reasons if not unestimated else None}
        reports.append(report)
        execution = getattr(candidate, 'execution', {})
        if execution:
            report['execution'] = execution
            report['fallback_of'] = candidate.fallback_of
        # Unknown statistics never authorize a fallback. Generated variants
        # are bounded to one expansion and retain the original rejection.
        if (peak is not None and isfinite(peak) and peak > memory_limit_bytes
                and not getattr(candidate, 'fallback_of', None)
                and getattr(candidate, 'profile', None) is not None):
            for alternative in memory_fallbacks(candidate):
                key = (alternative.ownership, alternative.compilation.layout.snapshot,
                       alternative.plan.fingerprint, repr(alternative.execution))
                if key not in seen:
                    seen.add(key)
                    candidates.append(alternative)
        if not reasons:
            feasible.append((candidate, report))
    from .placement_dominance import prune
    feasible, placement_report = prune(feasible)
    pareto_report = None
    # Structural/compute compatibility keeps its existing resource rule.
    # Latency and cost retain their full feasible pool and rank below.
    resource_pareto = pareto and resource_prefilter and not bounded and objective in ('structural', 'compute')
    if resource_pareto:
        vectors = [r.get('resource_vector') for _, r in feasible]
        if any(v is None or len(v) != 6 or any(not isfinite(x) or x < 0 for x in v) for v in vectors):
            raise ValueError('Pareto selection requires six finite nonnegative resource dimensions')
        survivors = []
        for i, pair in enumerate(feasible):
            dominator = next((j for j, v in enumerate(vectors)
                if all(a <= b for a, b in zip(v, vectors[i])) and any(a < b for a, b in zip(v, vectors[i]))), None)
            pair[1]['pareto_survivor'] = dominator is None
            if dominator is None:
                survivors.append(pair)
            else:
                pair[1]['dominated_by'] = feasible[dominator][0].plan.fingerprint
        pareto_report = {'feasible_candidates': len(feasible), 'surviving_candidates': len(survivors),
            'surviving_vectors': len({tuple(r['resource_vector']) for _, r in survivors}),
            'decided_without_coefficients': len(survivors) == 1,
            'dimensions': ['source_read_bytes', 'task_count', 'exchange_rows', 'exchange_bytes',
                           'witness_rounds', 'peak_node_memory_bytes']}
        feasible = survivors
    bound_report, frontier_report = None, None
    if bounded:
        best = min((r['predicted_seconds'] for _, r in feasible), default=None)
        caps = ([best * latency_bound_factor] if best is not None and latency_bound_factor is not None else [])
        if latency_bound_seconds is not None:
            caps.append(latency_bound_seconds)
        cap = min(caps) if caps else None
        within = [(c, r) for c, r in feasible if r['predicted_seconds'] <= cap]
        for _, r in feasible:
            r['within_latency_bound'] = r['predicted_seconds'] <= cap
        fallback = bool(feasible) and not within
        bound_report = dict(factor=latency_bound_factor, absolute_seconds=latency_bound_seconds,
            effective_seconds=cap, minimum_feasible_seconds=best, feasible_candidates=len(feasible),
            removed_candidates=len(feasible)-len(within), fallback_to_minimum_latency=fallback,
            combination='minimum of supplied absolute and relative caps',
            reference_pool='all memory/placement feasible candidates; no resource pruning',
            cost_guarantee=False,
            conservative_prediction_seconds=None)
        if fallback:
            feasible = [min(feasible,key=lambda p:latency_fallback_key(p[1]))]
        else:
            feasible = within
    if objective == 'pareto':
        frontier = []
        for _, r in feasible:
            x = (r['predicted_seconds'], r['predicted_total_usd'])
            dominated = any(s['predicted_seconds'] <= x[0] and s['predicted_total_usd'] <= x[1]
                and (s['predicted_seconds'] < x[0] or s['predicted_total_usd'] < x[1]) for _, s in feasible)
            r['numeric_pareto_survivor'] = not dominated
            if not dominated:
                frontier.append(r)
        frontier.sort(key=lambda r: (r['predicted_seconds'], r['predicted_total_usd'], r['candidate_index']))
        frontier_report = dict(dimensions=['predicted_seconds', 'predicted_total_usd'],
            feasible_candidates=len(feasible), surviving_candidates=len(frontier),
            candidate_indices=[r['candidate_index'] for r in frontier],
            equal_vectors='retain all plan and tier alternatives',
            representative='minimum latency, then minimum cost; entire set is the result')
        feasible = [(c, r) for c, r in feasible if r['numeric_pareto_survivor']]
    window_report = prefilter_report = cost_bound_report = None
    selected = None
    ranking_enabled = pareto and resource_prefilter and objective in ('latency', 'cost')
    if objective in ('latency', 'cost'):
        selected, window_report, prefilter_report = objective_window(
            feasible, metrics[objective], tau, resource_tiebreak=ranking_enabled)
    elif objective == BOUNDED_OBJECTIVE:
        cheapest = min((r['predicted_total_usd'] for _, r in feasible), default=None)
        cap = None if cheapest is None else cheapest * cost_factor
        within = [(c, r) for c, r in feasible if r['predicted_total_usd'] <= cap]
        for _, r in feasible:
            r['within_cost_bound'] = r['predicted_total_usd'] <= cap
        selected = min(within, key=lambda p: (p[1]['predicted_seconds'], task_count_of(p[1]),
                                              p[1]['predicted_total_usd'], *objective_key(p[1], 'predicted_seconds')[1:])
                       ) if within else None
        cost_bound_report = dict(factor=cost_factor, minimum_feasible_usd=cheapest, effective_usd=cap,
            feasible_candidates=len(feasible), within_bound=len(within),
            selected_candidate_index=selected[1]['candidate_index'] if selected else None,
            selected_plan_id=selected[0].plan.fingerprint if selected else None,
            rule='memory/placement feasible -> cost <= factor x minimum cost -> minimum latency; '
                 'ties: fewer tasks, lower cost')
    elif feasible:
        if objective == 'structural':
            selected = max(feasible, key=lambda pair: (
                bool(pair[0].plan.compression), pair[0].plan.schedule_score,
                pair[0].plan.state_coarseness, pair[0].plan.fingerprint))
        elif objective == 'pareto':
            selected = min(feasible, key=lambda p: (p[1]['predicted_seconds'], p[1]['predicted_total_usd'],
                                                    p[0].plan.fingerprint))
        else:
            selected = min(feasible,key=lambda pair:objective_key(pair[1],metrics[objective]))
    if bound_report is not None:
        bound_report['selected_candidate_index'] = selected[1]['candidate_index'] if selected else None
        bound_report['selected_plan_id'] = selected[0].plan.fingerprint if selected else None
    return (selected[0] if selected else None), {
        **({'admission_mode':admission_mode} if admission_mode == 'structural' else {}),
        'objective': objective, 'memory_limit_bytes': memory_limit_bytes,
        'selected': selected[1] if selected else None, 'candidates': reports,
        **({'prefilter_rule': 'objective_tau_window_resource_pareto' if ranking_enabled else 'objective_argmin',
            'tau': tau, 'objective_window': window_report, 'resource_prefilter': prefilter_report}
           if window_report is not None else {}),
        **({'pareto': pareto_report} if resource_pareto else {}),
        **({'latency_bound': bound_report} if bounded else {}),
        **({'cost_bound': cost_bound_report} if cost_bound_report is not None else {}),
        **({'numeric_pareto': frontier_report} if frontier_report is not None else {}),
        **({'placement_dominance': placement_report} if placement_report is not None else {}),
        **({'resource_pareto_bypassed': True} if pareto and not resource_pareto and not ranking_enabled else {}),
    }


def preferred(plans, *, estimates=None, memory_limit_bytes=DEFAULT_MEMORY_BYTES):
    candidates = [Candidate('structural', None, {}, p, None if estimates is None else estimates[p.fingerprint]) for p in plans]
    chosen, _ = select_candidates(candidates, objective='structural', memory_limit_bytes=memory_limit_bytes,
                                  allow_unestimated=estimates is None)
    if chosen is None:
        raise ValueError('No admitted plan fits the supplied memory model')
    return chosen.plan
