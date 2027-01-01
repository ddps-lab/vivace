"""Execution-only recipes for an already selected, trusted planner candidate.

These retain its exact plan, source binding, tiers and runtime options. They
omit pricing ledgers, profiles and alternative plans. Restoring performs query
analysis but never enumerates plans or changes a memory admission decision.
"""
from hashlib import sha256

from vivace.observation_exec.algebra import NotAdmitted

FORMAT = 'vivace_execution_recipe_v1'


def create(candidate, *, defer_row_groups=True):
    from vivace.observation_exec.row_group_binding import compact_candidate
    from vivace.observation_exec.graph_transport import encode_graph, DICTIONARY_V2
    from vivace.observation_exec.serde import encode
    if candidate.compilation.witness_sets:
        raise NotAdmitted('RECIPE', 'Materialized witness sets need a separate execution recipe')
    binding = None
    if defer_row_groups:
        candidate, binding = compact_candidate(candidate)
    comp = candidate.compilation
    doc = dict(recipe_format=FORMAT, ownership=candidate.ownership,
               query=encode(comp.query), layout=encode(comp.layout), plan=encode(candidate.plan),
               plan_id=candidate.plan.fingerprint,
               sources=candidate.sources, execution=candidate.execution,
               estimate={key: candidate.estimate[key] for key in ('node_memory_mb', 'task_dispatch',
                                                                  'declared_width_contracts')
                         if key in candidate.estimate}, observer_mode=comp.analysis.observer_mode,
               witness_rounds=comp.witness_rounds, read_bundle_sizes=list(comp.read_bundle_sizes),
               window=encode((comp.layout.cuts[0], comp.layout.cuts[-1])),
               row_group_binding=binding)
    return encode_graph(doc, DICTIONARY_V2)[0]


def document(body, *, expected_sha256=None):
    from vivace.observation_exec.graph_transport import decode_graph
    if expected_sha256 is not None and sha256(body).hexdigest() != expected_sha256:
        raise NotAdmitted('RECIPE', 'Execution recipe content digest mismatch')
    doc, _ = decode_graph(body)
    if doc.get('recipe_format') != FORMAT:
        raise NotAdmitted('RECIPE', 'Unknown execution recipe format')
    return doc


def restore(body, *, expected_sha256=None):
    from vivace.observation_exec.analysis import analyze
    from vivace.observation_exec.native_planning import NativeCandidate
    from vivace.observation_exec.planner import Compilation
    from vivace.observation_exec.serde import decode, encode
    doc = document(body, expected_sha256=expected_sha256)
    query, layout = decode(doc['query']), decode(doc['layout'])
    plan = decode(doc['plan'])
    if plan.fingerprint != doc['plan_id'] or doc['window'] != encode((layout.cuts[0], layout.cuts[-1])):
        raise NotAdmitted('RECIPE', 'Plan identity or window differs from the saved selection')
    comp = Compilation(query, layout, [plan], [], analyze(query, observer_mode=doc['observer_mode']),
                       witness_rounds=doc['witness_rounds'], read_bundle_sizes=tuple(doc['read_bundle_sizes']))
    return NativeCandidate(doc['ownership'], comp, doc['sources'], plan, doc['estimate'],
                           execution=doc['execution'])
