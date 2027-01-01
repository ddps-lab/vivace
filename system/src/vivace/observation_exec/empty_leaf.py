"""Certified leaf identities, evaluated without reading original input rows.

Only the empty relation and states derived from its public time domain enter
this kernel. Registered lift/finalize laws preserve global zero/NULL results,
functional support and projected coordinates. External joins and transition
boundaries retain their ordinary validation path.
"""
from dataclasses import replace

from .algebra import NotAdmitted, Record
from .kernels import (Message, apply_gate, compact, finish, gate_witnesses, lift,
                      lookup_reference, query_id, validate_ready)
from .planner import Interface, contextual_infer, missing_axes, summary_axes


def complete_empty(compilation, node, *, prefix, witnesses, partial_frames=None):
    from .fast import Unavailable

    query, layout = compilation.query, compilation.layout
    schemas, needs = contextual_infer(query, layout)
    witnesses = dict(witnesses)
    interface = Interface(prefix, deferred=tuple(sorted(witnesses)))
    records = []
    times = sorted({t for _, t in node.cells}) or range(len(layout.cuts) - 1)
    domain = [(layout.cuts[t], layout.cuts[t + 1]) for t in times]

    def ready(at):
        if interface.summary or interface.prefix != at:
            raise NotAdmitted('PARTIAL_CONSUMER', 'Empty continuation needs a ready input')

    for action in node.actions:
        if action.rule == 'READ':
            continue
        if action.rule == 'TRANSITION':
            raise Unavailable('empty_transition_requires_boundary_validation')
        op = query.ops[action.at]
        if action.rule in ('DEFER', 'WITNESS'):
            ready(action.at)
            if op.kind != 'gate':
                raise NotAdmitted('PARTIAL_CONSUMER', 'Empty witness action needs a gate')
            if action.rule == 'DEFER':
                witnesses[action.at] = witnesses.get(action.at, frozenset()) | gate_witnesses(op, records)
                interface = Interface(action.at + 1, deferred=interface.deferred + (action.at,))
            else:
                from .side_witness import published
                records = apply_gate(op, records, published(compilation, action.at))
                interface = Interface(action.at + 1, deferred=interface.deferred)
        elif action.rule == 'APPLY':
            if action.at not in interface.deferred or op.kind != 'gate':
                raise NotAdmitted('PARTIAL_CONSUMER', 'No deferred gate to apply')
            if missing_axes(node.cells, needs[action.at], layout):
                raise NotAdmitted('INCOMPLETE_SCOPE', 'Gate period/contribution scope is incomplete')
            records = apply_gate(op, records, witnesses.pop(action.at, frozenset()))
            interface = replace(interface, deferred=tuple(d for d in interface.deferred if d != action.at))
        elif action.rule == 'POINTWISE':
            ready(action.at)
            needed = compilation.analysis.live[action.at + 1]
            if op.kind == 'select':
                records = [r for r in records if op.expression.eval(r.data) is True]
            elif op.kind == 'map' and 'value' in needed:
                records = [Record(r.start, r.end, {**r.data, 'value': op.expression.eval(r.data)}) for r in records]
            elif op.kind == 'extend':
                records = [Record(r.start, r.end, {**r.data, **{
                    name: expression.eval(r.data) for name, expression in op.assignments if name in needed}})
                    for r in records]
            elif op.kind not in ('map', 'project'):
                raise Unavailable('empty_unsupported_pointwise_' + op.kind)
            interface = Interface(action.at + 1, deferred=interface.deferred)
        elif action.rule == 'COMPLETE':
            if interface != Interface(action.at) or op.kind not in ('gate', 'lookup', 'aligned_join'):
                raise NotAdmitted('PARTIAL_CONSUMER', 'Empty completion input must be ready')
            if missing_axes(node.cells, needs[action.at], layout):
                raise NotAdmitted('INCOMPLETE_SCOPE', 'Empty completion needs complete ownership')
            if op.kind == 'aligned_join':
                raise Unavailable('empty_join_requires_operand_validation')
            records = (lookup_reference(records, op) if op.kind == 'lookup'
                       else apply_gate(op, records, gate_witnesses(op, records)))
            interface = Interface(action.at + 1, deferred=interface.deferred)
        elif action.rule == 'LIFT':
            ready(action.at)
            if action.summary not in compilation.analysis.summaries[action.at]:
                raise NotAdmitted('UNCERTIFIED_STATE', 'Empty summary differs from query analysis')
            if op.kind == 'aligned_join':
                raise Unavailable('empty_join_requires_operand_validation')
            if op.kind not in ('at', 'fold', 'reduce', 'rank'):
                raise Unavailable('empty_unsupported_lift_' + op.kind)
            records = lift(query, action.summary, records, schemas, domain)
            interface = Interface(action.summary.end, action.summary, deferred=interface.deferred)
        elif action.rule == 'FINALIZE':
            if interface.summary != action.summary:
                raise NotAdmitted('INTERFACE', 'Wrong empty finalizer')
            if missing_axes(node.cells, summary_axes(action.summary, needs), layout):
                raise NotAdmitted('INCOMPLETE_SCOPE', 'Empty finalization needs complete ownership')
            records = finish(query, action.summary, records, schemas)
            interface = Interface(action.summary.end, deferred=interface.deferred)
        else:
            raise Unavailable('empty_unsupported_action_' + action.rule)
        if interface.summary is None:
            needed = compilation.analysis.live[interface.prefix]
            records = [Record(r.start, r.end, {k: r.data[k] for k in needed}) for r in records]

    if interface != node.interface:
        raise NotAdmitted('INTERFACE', 'Empty output type differs from the plan')
    records = compact(records)
    if interface.summary is None:
        validate_ready(records, schemas[interface.prefix], compilation.analysis.live[interface.prefix])
    if partial_frames is not None and (records or interface.summary is None):
        # A batch collector owns the partial-state frames. An empty grouped
        # partial adds no frame; a global identity must use its frame encoder.
        raise Unavailable('empty_batch_requires_identity_frames')
    return Message(node.node, node.cells, query_id(query), layout.snapshot, interface, records, witnesses)
