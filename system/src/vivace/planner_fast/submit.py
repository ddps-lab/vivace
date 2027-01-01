"""The graph a client submits, built from the selected candidate in the process that selected it.

`planner_v5.compile_cache.compile_recipe` takes the recipe bytes of a selection: it restores the
candidate from them, builds the runtime graph, encodes it as a template, writes the template to
its disk cache, decodes it again and certifies it.  A process that has just selected a plan
holds the candidate already (`entry.plan(...).candidate`), so `graph_of` builds the graph from
it: no recipe is created or restored on this path and nothing is written.  The recipe stays an
output for audits (`entry.Result.recipe`).

The graph is the one `compile_recipe` returns for the recipe of the same candidate: the same
builder (`runtime.runtime_graph` on the candidate with its row groups in the compact binding, the form
`recipe.create` writes and `compile_recipe` restores), written as JSON and read once so that its values
have the wire types.  The template of the cache is another encoding of the same graph, and its certification
derives the binding of a graph that this process has just derived; neither is made here.  With `template=True` the
metrics have the template's size and SHA-256 (`template_sha256`, the `sha256` field in the header of the cache file
`compile_recipe` writes for the same selection; tests/test_planner_fast_submit.py and build/submit_path.py compare them).
"""
import json
from hashlib import sha256
from time import perf_counter, time


def one_document_estimate(graph, enough=float('inf')):
    """About how many bytes an ordinary graph takes as one document: the nodes of a stage and the tiles of a layout
    differ in their names and cells only, so one of each stands for all; the second source adds to the first what
    every further one adds (graph_transport shares repeated values).  No more is counted once it is above `enough`
    (a producer of a time exchange lists its slices: one node of an h16 plan is 350 KB)."""
    from vivace.observation_exec import graph_transport as wire
    from vivace.observation_exec.runtime_common import json_bytes
    total = 0
    for nodes in sorted(graph['stages'].values(), key=len, reverse=True):
        total += len(json_bytes(nodes[len(nodes) // 2])) * len(nodes)
        if total > enough:
            return total
    sources = list(graph.get('sources') or ())
    if sources:
        middle = [sources[len(sources) // 3], sources[2 * len(sources) // 3]]
        size = lambda names: len(wire.encode_graph({'sources': {n: graph['sources'][n] for n in names}}, wire.DICTIONARY_V2)[0])
        one = size(middle[:1])
        total += one + (size(middle) - one) * (len(sources) - 1) if middle[0] != middle[1] else one
    return total


def template_bytes(graph):
    """`compile_cache._template_bytes`, which makes one form of the graph only.

    An ordinary graph is kept as task documents when its one-document form is above a size.  Making that form to weigh
    it took up to 0.15 s of a graph that was then split, so its size is estimated here (within a fifth on the graphs of
    the benchmark).  Workers read both forms; near the size either one serves.
    """
    from vivace.observation_exec import graph_parts as parts, graph_transport as wire
    from vivace.planner_v5 import compile_cache as cc
    if not (parts.eligible(graph) and parts.ordinary(graph) and len(graph.get('node_stage') or ()) >= 16):
        return cc._template_bytes(graph)
    if one_document_estimate(graph, wire.ORDINARY_PARTS_MIN_BYTES) > wire.ORDINARY_PARTS_MIN_BYTES:
        return parts.encode_envelope(*parts.split(graph))
    return wire.encode_graph(graph, wire.DICTIONARY_V2)[0]


def wire_graph(graph):
    """The graph as its reader has it: `compile_cache._decode(template_bytes(graph))` without that encoding.

    An exchange graph and a large ordinary one are a core with one document per task (graph_parts), any other is one
    document.
    """
    from vivace.observation_exec import graph_parts as parts, graph_transport as wire
    from vivace.observation_exec.runtime_common import json_bytes
    from vivace.planner_v5 import compile_cache as cc
    if parts.eligible(graph) and (not parts.ordinary(graph) or (
            len(graph.get('node_stage') or ()) >= 16
            and one_document_estimate(graph, wire.ORDINARY_PARTS_MIN_BYTES) > wire.ORDINARY_PARTS_MIN_BYTES)):
        core, documents = parts.split(graph, check=False)
        divided = parts.SplitGraph(json.loads(json_bytes(core)))
        divided.parts = {task: json_bytes(document) for task, document in documents.items()}
        return divided
    return cc.CompiledGraph(json.loads(json_bytes(graph)))


def graph_of(candidate, profile, *, pin, versions, job_id, runtime_mode='async_dag_remote', template=False):
    """The submission graph of `candidate` with its build metrics as `graph.compile_submission`."""
    from vivace.observation_exec.algebra import NotAdmitted
    from vivace.observation_exec.runtime_options import planner_identity
    from vivace.planner_v5 import compile_cache as cc, runtime
    if not isinstance(pin, dict) or pin.get('planner_identity') != planner_identity():
        raise NotAdmitted('COMPILE_PIN', 'Recipe compiler differs from the target runtime pin')
    if not isinstance(job_id, str) or not job_id.startswith('obs-') or '/' in job_id:
        raise NotAdmitted('JOB_ID', 'A fresh observation job id is required')
    metrics = dict(compile_cache_hit=False, compile_cache_reason='direct', compile_cache_builder_calls=1,
                   compile_restore_seconds=0., compile_cache_write_seconds=0., row_group_binding=None)
    # This is a client-side decision and is deliberately outside the task
    # template. Preserve the billing mode for the submitting process.
    metrics['client_submit'] = bool((getattr(candidate, 'execution', None) or {}).get('client_submit'))
    began = perf_counter()
    # recipe.create binds the row groups of the sources in the compact form (row_group_binding.compact_candidate)
    # before it writes the candidate; `defer_row_groups=True` does the same to the candidate in memory
    from . import exchange_graph
    with exchange_graph.known(candidate):
        graph, _ = runtime.runtime_graph(candidate, profile, versions=versions, job_id=cc.TEMPLATE_JOB,
                                         runtime_mode=runtime_mode, defer_row_groups=True, submission=metrics)
    from .layouts import REPLACED
    if REPLACED in ((graph.get('layout') or {}).get('snapshot'),
                    ((graph.get('exchange_time') or {}).get('source_layout') or {}).get('snapshot')):
        raise NotAdmitted('NATIVE_SNAPSHOT', 'The graph holds a layout without its snapshot digest')
    graph['submitted_at_epoch_s'] = 0
    metrics['compile_graph_seconds'] = perf_counter() - began
    if template:
        body = template_bytes(graph)
        metrics.update(template_bytes=len(body), template_sha256=sha256(body).hexdigest())
    began = perf_counter()
    graph = wire_graph(graph)
    metrics['compile_wire_seconds'] = perf_counter() - began
    graph['job_id'], graph['submitted_at_epoch_s'] = job_id, time()
    graph.compile_submission = metrics
    return graph
