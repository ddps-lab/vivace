"""Encode execution options in the graph and bind them to the planner identity. A worker checks task
identity, input payload and planner binding against the approved job before executing a task."""
from .algebra import NotAdmitted

EXCHANGE_KINDS = ('runtime_key_exchange_v1', 'runtime_broadcast_exchange_v1')


def configure(graph, *, graph_validation=None, profile_runtime=False, dispatch_workers=16,
              observer_decode='bounded_scan', dispatch_pacing='on', dispatch_capacity=None,
              payload_validation=None, control_validation=None):
    if (graph_validation not in (None, 'rederive', 'identity') or type(profile_runtime) is not bool
            or payload_validation not in (None, 'rederive', 'identity')
            or control_validation not in (None, 'rederive', 'binding')):
        raise NotAdmitted('RUNTIME_OPTIONS', 'Invalid validation or profiling option')
    plain = graph.get('kind') not in EXCHANGE_KINDS
    if graph_validation == 'identity':
        graph['graph_validation'] = graph_validation
    elif graph_validation == 'rederive':
        graph.pop('graph_validation', None)
    if payload_validation == 'identity':
        graph['payload_validation'] = payload_validation
    elif payload_validation == 'rederive':
        graph.pop('payload_validation', None)
    if control_validation == 'binding' and not plain:
        graph['planner_identity'] = planner_identity()
    elif control_validation == 'rederive':
        graph.pop('planner_identity', None)
        if plain:
            graph.pop('binding', None)
    if profile_runtime:
        graph['profile_runtime'] = True
    from .dispatch_pacing import MAXIMUM_DISPATCH_WIDTH
    if type(dispatch_workers) is not int or not 1 <= dispatch_workers <= MAXIMUM_DISPATCH_WIDTH:
        raise NotAdmitted('RUNTIME_OPTIONS', f'Dispatch width must be an integer in [1, {MAXIMUM_DISPATCH_WIDTH}]')
    if dispatch_workers != 16:
        graph['dispatch_workers'] = dispatch_workers
    if observer_decode not in ('legacy','bounded_scan'):
        raise NotAdmitted('RUNTIME_OPTIONS','Unknown observer decode option')
    if observer_decode != 'legacy':
        graph['observer_decode'] = observer_decode
    else:
        # Re-configuring an existing graph with the explicit opt-out restores
        # the legacy meaning (an absent field).
        graph.pop('observer_decode', None)
    from .dispatch_pacing import configure as pacing
    graph = pacing(graph, dispatch_pacing, dispatch_capacity)
    if plain and (control_validation == 'binding' or control_validation is None and 'planner_identity' in graph):
        # An ordinary graph's binding digests its final fields (plain_binding).
        from .plain_binding import bind
        bind(graph)
    return graph


def with_validation(graph, mode):
    """Set an exchange graph's validation mode, keeping every other option field.

    The exchange graph builders end with configure(); re-applying it with the
    stored options and the new mode yields the graph the builder would have
    produced with that mode, so the control certification rederives it exactly.
    Plain graphs never certify per task and keep their single validation path.
    """
    if graph.get('kind') not in ('runtime_key_exchange_v1', 'runtime_broadcast_exchange_v1'):
        raise NotAdmitted('RUNTIME_OPTIONS', 'Graph validation modes apply to exchange graphs')
    if mode not in ('rederive', 'identity'):
        raise NotAdmitted('RUNTIME_OPTIONS', 'Invalid graph validation option')
    stored = rederive(graph)
    graph.pop('graph_validation', None)
    return configure(graph, **{**stored, 'graph_validation': mode})


def options(graph):
    """Option fields present in a graph (absent fields keep their legacy meaning)."""
    return {name: graph[name] for name in ('graph_validation', 'profile_runtime', 'dispatch_workers','observer_decode',
                                           'dispatch_pacing', 'payload_validation', 'planner_identity')
            if name in graph}


def rederive(graph):
    """Explicit arguments that rebuild a stored graph's option fields exactly."""
    from .dispatch_pacing import rederive as pacing
    return dict(graph_validation=graph.get('graph_validation', 'rederive'),
                payload_validation=graph.get('payload_validation', 'rederive'),
                control_validation='binding' if 'planner_identity' in graph else 'rederive',
                profile_runtime=graph.get('profile_runtime', False),
                dispatch_workers=graph.get('dispatch_workers', 16),
                observer_decode=graph.get('observer_decode', 'legacy'), **pacing(graph))


# Per-process record of the last graph a rederive certification passed for:
# (verified reference identity, the decoded graph object read_worker_graph
# returned for it). See certify_task.
_certified = {}


def certification_memo_enabled():
    """Check whether the process may reuse a previous certification of the same graph."""
    import os
    return os.environ.get('VIVACE_CERTIFY_MEMO', 'on') != 'off'


class collector_paused:
    """Pause the cyclic garbage collector around a graph derivation.

    A derivation allocates about a million short-lived acyclic objects; with a
    large decoded graph resident, every full collection it triggers re-traverses
    that graph (about half of a 3.4 s local R6 certification). Reference
    counting still frees the temporaries. The previous collector state returns
    on exit, also after an exception.
    """
    def __enter__(self):
        import gc
        self.enabled = gc.isenabled()
        gc.disable()
        return self

    def __exit__(self, *exc):
        import gc
        if self.enabled:
            gc.enable()
        return False


def _rederive_once(graph, reference, store, rederive):
    """Run the full rederive at most once per verified graph identity and process.

    read_worker_graph verifies the stored bytes against `reference` (key,
    SHA-256, length) before this runs and hands every task of the same
    reference the same decoded graph object. The certification is a pure
    function of those bytes, so a later task of the same graph in the same
    process repeats the identical check; it reuses the earlier result instead.
    A different reference, a fresh decode or a new process certifies again.
    The derivation runs with the cyclic collector paused (collector_paused).
    """
    from .runtime_common import store_uri
    key = (store_uri(store, reference['key']), reference['sha256'], int(reference['bytes']))
    memo = certification_memo_enabled()
    if memo and _certified.get('key') == key and _certified.get('graph') is graph:
        return True
    with collector_paused():
        rederive(graph)
    _certified.clear()
    if memo:
        _certified.update(key=key, graph=graph)
    return False


def validation_options(profile):
    """The three validation arguments a runtime pin profile chooses for exchange graphs.

    `profile` is wave_pricing.load_runtime_profile's result. A profile from an
    older loader without the payload/control keys keeps their legacy meaning.
    """
    options = dict(graph_validation=profile.get('graph_validation', 'rederive'),
                   payload_validation=profile.get('payload_validation', 'rederive'),
                   control_validation=profile.get('control_validation', 'rederive'))
    # Ordinary graphs keep their reducers' checks unless the profile names a
    # mode for them; a profile without the key builds the graphs it always did.
    if 'ordinary_payload_validation' in profile:
        options['ordinary_payload_validation'] = profile['ordinary_payload_validation']
    return options


def reroute_payload(graph):
    """Whether a key reducer re-routes every received row (absent field: legacy, yes)."""
    return graph.get('payload_validation', 'rederive') == 'rederive'


_planner_identity = None


def planner_identity():
    """Content digest of the planner and runtime modules that build and run a graph.

    One SHA-256 over the sorted (file name, file SHA-256) pairs of this
    package's top-level modules. The Lambda builder copies these sources so
    the client and worker can verify that they share an implementation.
    Computed once per process.
    """
    global _planner_identity
    if _planner_identity is None:
        from hashlib import sha256
        from pathlib import Path
        digest = sha256()
        for path in sorted(Path(__file__).parent.glob('*.py')):
            digest.update(path.name.encode() + b'\0' + sha256(path.read_bytes()).digest())
        _planner_identity = 'observation_exec-sha256:' + digest.hexdigest()
    return _planner_identity


def certify_task(graph, message, store, jobs, rederive):
    """Bind a verified document to the immutable, control-created job record.

    The SHA covers the stored bytes, including compression. ObjectStore and
    read_worker_graph verify these bytes before this function runs. The job
    table and queue are trusted control-plane resources, as for normal tasks.
    Every task records the validation mode, its duration and whether a
    rederive reused this process's earlier certification of the same bytes.
    """
    from time import perf_counter
    from .runtime_common import store_uri
    began = perf_counter()
    mode = graph.get('graph_validation', 'rederive')
    cached = False
    if mode == 'identity':
        reference = message.graph_ref
        approved = message.approved_graph_sha256
        if message.job_id != graph['job_id'] or message.stage_id not in graph['stages']:
            raise NotAdmitted('JOB_IDENTITY', 'Task differs from its certified graph')
        suffix = next((s for s in ('.gz', '.xz', '.zz') if reference['key'].endswith(s)), '')
        expected_key = f"jobs/{message.job_id}/graph.{approved}.json{suffix}"
        if (not approved or approved != reference['sha256'] or reference['key'] != expected_key):
            raise NotAdmitted('KEY_EXCHANGE_CERTIFICATE', 'Task lacks its approved graph identity')
        # A consistent read also rejects a new document and a forged matching
        # message SHA for the same job. create_job is insert-only.
        job = jobs.get_job(job_id=message.job_id)
        if job is None or job.get('plan_manifest_uri') != store_uri(store, reference['key']):
            raise NotAdmitted('KEY_EXCHANGE_CERTIFICATE', 'Graph differs from the submitted job identity')
    elif mode == 'rederive' and message.approved_graph_sha256 is None:
        cached = _rederive_once(graph, message.graph_ref, store, rederive)
    else:
        raise NotAdmitted('KEY_EXCHANGE_CERTIFICATE', 'Graph validation mode differs from its approval')
    return dict(graph_validation_mode=mode, graph_certification_seconds=perf_counter()-began,
                graph_certification_cached=cached,
                **({'approved_graph_sha256': message.approved_graph_sha256} if mode == 'identity' else {}))
