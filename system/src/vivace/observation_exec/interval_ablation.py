"""Explicit counterfactual estimates and independent completion/union checks.

These functions are used only by opt-in plan-only studies. Estimated source
copies never replace a candidate's immutable execution bindings. Semantic
certificates always check the original ownership requirements.
"""
from copy import deepcopy
from dataclasses import replace
from math import ceil


def object_key(source):
    return source['sha256'] + '|' + source.get('s3_uri', source.get('local_path', ''))


def point_sources(sources, profile):
    """Return estimate-only descriptors, retaining the original source graph.

    Counts/bytes are supplied by the catalog's original-history metadata and
    physical tile duration. Alternative forms retain their real compatibility
    and ordering declarations; their numeric sizes become counterfactual.
    """
    assumptions = profile.get('point_data_objects')
    if not assumptions:
        return sources, profile

    def convert(original):
        source = deepcopy(original)
        estimate = assumptions.get(object_key(original))
        if estimate is None:
            raise ValueError('Point-data estimate missing immutable object: ' + object_key(original))
        rows, size = ceil(estimate['rows']), ceil(estimate['bytes'])
        source.update(rows_before_admission=rows, bytes=size, _point_data_estimate=True,
                      _point_original_source=original)
        if 'form_equivalence' in source:
            source['form_equivalence']['interval_rows'] = rows
        if source.get('co_partition'):
            source['co_partition']['verified_rows'] = rows
        if source.get('forms'):
            source['forms'] = {name: convert(value) for name, value in original['forms'].items()}
        if source.get('prepared_events'):
            old = original['prepared_events']
            event_estimate = assumptions.get(object_key(old), estimate)
            event_rows = ceil(event_estimate['rows'])
            event = source['prepared_events']
            event.update(rows=event_rows, bytes=ceil(event_estimate['bytes']), _point_data_estimate=True,
                         decoded_bytes=ceil(old['decoded_bytes'] * event_rows / max(1, old['rows'])))
            for key in ('interval_rows', 'source_interval_rows'):
                if key in event:
                    event[key] = rows
        if source.get('join_inputs'):
            source['join_inputs'] = {name: convert(value) for name, value in original['join_inputs'].items()}
        # Each virtual point tile is charged once by its declared estimate.
        # Historical carry-in objects are part of the interval assumption.
        source.pop('carry_sources', None)
        return source

    estimated = {name: convert(source) for name, source in sources.items()}
    discarded = {'physical_statistics', 'source_metadata_bounds', 'source_endpoint_counts',
        'monthly_overlap_rows', 'object_rows', 'source_nodes', 'native_source_descriptors',
        'source_descriptors', 'invocation_statistics', 'invocation_memory_floors',
        'interface_row_limits', 'interface_byte_limits'}
    adjusted = {k: v for k, v in profile.items() if k not in discarded}
    records = sum(s['rows_before_admission'] for s in estimated.values())
    adjusted.update(records=records, keys=min(profile['keys'], records), endpoints=2*records+2,
        object_rows={s['sha256']: s['rows_before_admission'] for s in estimated.values()},
        profile_origin='counterfactual uniform point counts/bytes; no interval replication or carry-in',
        point_data_applied=True)
    return estimated, adjusted


def semantic_certificate(compilation, plan):
    """Replay the original local completion and disjoint-output obligations.

    A failed obligation is an unproved transformation under the existing
    contract. Local fixtures separately establish mismatches or rejections.
    This certificate does not certify numerical resource estimates.
    """
    from .planner import (contextual_infer, missing_axes, summary_axes, join_obstacle,
                          merge_consumed, disjoint_outputs)
    query, spec = compilation.query, compilation.layout
    schemas, needs = contextual_infer(query, spec)
    violations, checked = [], 0

    def failure(node, action, code, missing=(), reason=None):
        violations.append(dict(node=node.node, rule=action.rule, at=action.at,
            operator=query.ops[action.at].kind if action.at < len(query.ops) else None,
            code=code, missing_axes=sorted(missing), reason=reason))

    def visit(node):
        nonlocal checked
        for child in node.children:
            visit(child)
        if node.children:
            interface = node.children[0].interface
            if any(c.interface != interface for c in node.children):
                failure(node, node.actions[0], 'INTERFACE_MISMATCH', reason='Children expose different interfaces')
            consumed = merge_consumed(query, interface, schemas, needs, [c.cells for c in node.children], spec)
            checked += 1
            if not disjoint_outputs(node.children, consumed):
                failure(node, node.actions[0], 'CARRIER_UNION_OVERLAP', consumed,
                    'Ready outputs overlap after consumed axes are projected out; union cannot merge their contributions')
        for action in node.actions:
            if action.rule == 'COMPLETE':
                checked += 1
                missing = missing_axes(node.cells, needs[action.at], spec)
                if missing:
                    failure(node, action, 'INCOMPLETE_OPERATOR', missing,
                            'Original operator completion scope is missing')
                op = query.ops[action.at]
                if op.kind == 'aligned_join':
                    current = replace(node, interface=replace(node.interface, prefix=action.at))
                    obstacle = join_obstacle(current, op, spec, query, needs[action.at])
                    if obstacle:
                        failure(node, action, 'JOIN_OWNERSHIP', reason=obstacle)
            elif action.rule == 'FINALIZE':
                checked += 1
                missing = missing_axes(node.cells, summary_axes(action.summary, needs), spec)
                if missing:
                    failure(node, action, 'PREMATURE_FINALIZE', missing,
                            'Original summary completion scope is missing')
            elif action.rule == 'LIFT' and query.ops[action.at].kind == 'aligned_join':
                checked += 1
                current = replace(node, interface=replace(node.interface, prefix=action.at))
                obstacle = join_obstacle(current, query.ops[action.at], spec, query, needs[action.at])
                if obstacle:
                    failure(node, action, 'JOIN_OWNERSHIP', reason=obstacle)
    visit(plan)
    return dict(status='NOT_CERTIFIED' if violations else 'certified',
        plan_id=plan.fingerprint, checks=checked, violations=violations,
        original_completion_axes=[sorted(n) for n in needs],
        ignored_completion=compilation.analysis.ignore_completion,
        scope='original contextual completion and carrier-union obligations; resource estimates excluded')
