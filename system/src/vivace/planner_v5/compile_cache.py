"""SHA-verified client disk cache of immutable graph templates; no network IO.

Key: execution recipe SHA, query window, pin SHA, compiler identity and runtime
profile/version arguments. A hit executes no candidate restore or graph builder.
Job id and submission time are rebound after decoding a fresh template. Cached
files contain no job state, output references, commits or prior task results.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter, time

from vivace.observation_exec.algebra import NotAdmitted
from vivace.observation_exec.runtime_common import json_bytes

FORMAT = 'vivace_compile_cache_v1'
TEMPLATE_JOB = 'obs-compile-template'


class CompiledGraph(dict):
    """Client-only submission metrics are attributes, never graph binding fields."""


def compiler_identity():
    from vivace.observation_exec.runtime_options import planner_identity
    h = sha256(planner_identity().encode())
    for path in sorted(Path(__file__).parent.glob('*.py')):
        h.update(path.name.encode()); h.update(path.read_bytes())
    return h.hexdigest()


def _template_bytes(graph):
    """The bytes a compiled graph is kept and sent as: the envelope of its task documents (graph_parts) for an
    exchange graph and for an ordinary graph whose one-document encoding is above ORDINARY_PARTS_MIN_BYTES, the
    one-document encoding (graph_transport) otherwise.

    The one-document encoding is made only where its bytes or its length are used: an exchange graph (eligible and
    not ordinary) is kept as an envelope whatever that length is, so it is not encoded as one document first."""
    from vivace.observation_exec import graph_parts as parts, graph_transport as wire
    if parts.eligible(graph) and not parts.ordinary(graph):
        return parts.encode_envelope(*parts.split(graph))
    body, _ = wire.encode_graph(graph, wire.DICTIONARY_V2)
    if parts.eligible(graph) and len(body) > wire.ORDINARY_PARTS_MIN_BYTES:
        return parts.encode_envelope(*parts.split(graph))
    return body


def _decode(body):
    from vivace.observation_exec import graph_parts, graph_transport
    if graph_parts.is_envelope(body):
        return graph_parts.decode_envelope(body)
    return CompiledGraph(graph_transport.decode_graph(body)[0])


def _certify(graph):
    if graph.get('kind') in ('runtime_key_exchange_v1', 'runtime_broadcast_exchange_v1'):
        from vivace.observation_exec.key_exchange_graph import certify_submission
        return certify_submission(graph)
    from vivace.observation_exec.plain_binding import certify
    return certify(graph)


def compile_recipe(body, profile, *, pin, versions, job_id, cache_dir, window=None,
                   runtime_mode='async_dag_remote', footer_cache=None):
    """Return a graph accepted by submission_payload, carrying receipt metrics.

    `pin` is the complete decoded deployment pin (or a clearly labelled offline
    target pin). A different deployed planner identity is rejected. `window`
    uses serde's encoded layout endpoints; a recipe is scoped to that window.
    """
    from . import recipe, runtime
    from vivace.observation_exec.runtime_options import planner_identity
    if not isinstance(pin, dict) or pin.get('planner_identity') != planner_identity():
        raise NotAdmitted('COMPILE_PIN', 'Recipe compiler differs from the target runtime pin')
    if not isinstance(job_id, str) or not job_id.startswith('obs-') or '/' in job_id:
        raise NotAdmitted('JOB_ID', 'A fresh observation job id is required')
    # Reading the lean document only obtains the window; no plan deserialization.
    began = perf_counter()
    doc = recipe.document(body)
    if window is None:
        window = doc['window']
    if window != doc['window']:
        raise NotAdmitted('COMPILE_WINDOW', 'Recipe belongs to a different query window')
    identity = dict(format=FORMAT, recipe_sha256=sha256(body).hexdigest(), window=window,
                    pin_sha256=sha256(json_bytes(pin)).hexdigest(), compiler=compiler_identity(),
                    environment_sha256=sha256(json_bytes(dict(profile=profile, versions=versions,
                                                              runtime_mode=runtime_mode))).hexdigest())
    key = sha256(json_bytes(identity)).hexdigest()
    metrics = dict(compile_cache_key=key, compile_cache_hit=False, compile_cache_reason='absent',
                   compile_cache_recipe_sha256=identity['recipe_sha256'],
                   compile_cache_pin_sha256=identity['pin_sha256'], compile_cache_builder_calls=0,
                   row_group_binding=doc.get('row_group_binding'),
                   compile_restore_seconds=0., compile_graph_seconds=0., compile_cache_write_seconds=0.,
                   compile_cache_prepare_seconds=perf_counter()-began)
    path = Path(cache_dir) / (key + '.cache')
    began = perf_counter()
    cached = None
    try:
        header, candidate = path.read_bytes().split(b'\n', 1)
        header = json.loads(header)
        if (header.get('identity') == identity and header.get('bytes') == len(candidate)
                and header.get('sha256') == sha256(candidate).hexdigest()):
            cached = candidate
            metrics.update(compile_cache_hit=True, compile_cache_reason='verified')
        else:
            metrics['compile_cache_reason'] = 'invalid_content'
    except FileNotFoundError:
        pass
    except (ValueError, TypeError):
        metrics['compile_cache_reason'] = 'invalid_content'
    metrics['compile_cache_read_seconds'] = perf_counter() - began
    if cached is None:
        began = perf_counter(); selected = recipe.restore(body)
        metrics['compile_restore_seconds'] = perf_counter() - began
        began = perf_counter()
        graph, _ = runtime.runtime_graph(selected, profile, versions=versions, job_id=TEMPLATE_JOB,
                                         runtime_mode=runtime_mode, defer_row_groups=False, submission=metrics)
        graph['submitted_at_epoch_s'] = 0
        metrics.update(compile_graph_seconds=perf_counter()-began, compile_cache_builder_calls=1)
        began = perf_counter(); cached = _template_bytes(graph)
        metrics['compile_cache_encode_seconds'] = perf_counter()-began
        path.parent.mkdir(parents=True, exist_ok=True)
        header = json_bytes(dict(identity=identity, bytes=len(cached), sha256=sha256(cached).hexdigest()))
        began = perf_counter()
        name = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=key+'.', delete=False) as file:
                name = file.name; file.write(header+b'\n'+cached)
                file.flush(); os.fsync(file.fileno())
            os.replace(name, path)
        finally:
            if name and os.path.exists(name):
                os.unlink(name)
        metrics['compile_cache_write_seconds'] = perf_counter()-began
    began = perf_counter(); graph = _decode(cached)
    metrics['compile_cache_decode_seconds'] = perf_counter()-began
    if graph.get('job_id') != TEMPLATE_JOB or graph.get('submitted_at_epoch_s') != 0:
        raise NotAdmitted('COMPILE_CACHE', 'Cache contains job state instead of a graph template')
    began = perf_counter(); _certify(graph)
    metrics['compile_cache_verify_seconds'] = perf_counter()-began
    if footer_cache is not None:
        # Footer-index cache counters of this client session (the graph build itself reads no footer:
        # recipes carry footer bindings).
        metrics.update(footer_cache.metrics())
    graph['job_id'], graph['submitted_at_epoch_s'] = job_id, time()
    graph.compile_submission = metrics
    return graph
