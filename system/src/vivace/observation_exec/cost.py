"""Estimate resource use for plans from the interval operators and their inputs.

The study supplies its calibrated time and memory coefficients through the
planner profile. The Lambda REPORT field reflects peak use over the lifetime
of the environment. Per-task RSS is recorded separately."""

from dataclasses import dataclass
from math import isfinite, log2
from .algebra import infer
from .wave_pricing import PACING_GAP_S, THROTTLE_RETRY_S


def interface_statistics_key(query, interface):
    from hashlib import sha256
    from .serde import encode
    from .runtime_common import json_bytes
    return sha256(json_bytes([encode(query), encode(interface)])).hexdigest()


def invocation_statistics_key(query, node):
    """Physical work signature, independent of task name and ownership geometry."""
    from hashlib import sha256
    from .serde import encode
    from .runtime_common import json_bytes
    return sha256(json_bytes([encode(query), encode(node.interface), encode(node.actions),
        sorted({repr(c.interface) for c in node.children}), bool(node.children)])).hexdigest()


def join_input_rows(source):
    rows = [s.get('rows_before_admission') for s in source.get('join_inputs', {}).values()]
    if any(not isinstance(n, (int, float)) or not isfinite(n) or n < 0 for n in rows):
        raise ValueError('Native join planning requires a nonnegative row count for every co-located input')
    return sum(rows)


def derived_join_stages(query, node):
    """Materialized joins reachable from this node's co-located inputs.

    NativeInputs caches raw and derived relations together. Charge a derived
    join once even when several consumers share it; unrelated declarations
    and reducers that only merge completed partials have no input workspace.
    """
    declared = {inp.name: inp for inp in query.inputs}
    seen = set()

    def visit(name):
        if name in seen or name not in declared:
            return 0
        seen.add(name)
        inp = declared[name]
        return visit(inp.source) + sum(
            1 + visit(op.columns[0]) for op in inp.ops if op.kind == 'aligned_join'
        )

    return sum(visit(query.ops[a.at].columns[0]) for a in node.actions
               if a.rule in {'LIFT', 'COMPLETE'} and query.ops[a.at].kind == 'aligned_join')


@dataclass(frozen=True)
class CostModel:
    invocation_seconds: float = 0.12
    object_request_seconds: float = 0.0005
    object_bytes_per_second: float = 100_000_000
    source_row_seconds: float = 0.0000001
    merge_row_seconds: float = 0.000025
    scalar_row_seconds: float = 0.00001
    # Small cold leaf REPORT 289 MB minus 26.48 MiB predicted data = 262.52;
    # round the runtime floor up to a 16 MiB boundary. This is a calibration
    # fit to these cells, not validation or a bound on warm retained memory.
    base_memory_bytes: int = 272 * 1024**2
    memory_limit_bytes: int = 5120 * 1024**2
    concurrency: int = 4
    join_row_memory_bytes: int = 128
    derived_join_row_memory_bytes: int = 128
    compute_gb_second_usd: float = 0.0000133334
    invocation_usd: float = 0.0000002
    merge_batch_rows: int = 65536
    stream_buffer_copies: int = 6
    merge_buffer_copies: int = 7
    stream_merge_latency_factor: float = 4.372 / 1.765
    # Opt-in: the default retains the historical fixed-memory estimates.
    memory_tiers_mb: tuple[int, ...] | None = None
    memory_safety_factor: float = 1.25
    cpu_scaling_alpha: float = 1.0
    cpu_scaling_evidence: str = 'assumption: alpha=1; no controlled same-plan, same-runtime cross-tier fit'
    # Opt-in global model: scan/clip, gate/at, fold, join probe, reduce/rank.
    # Together with bandwidth/request latency these are seven fitted constants.
    kernel_seconds: tuple[float, ...] | None = None
    # Optional global CPU setup per physical task, at the 5120-MB reference.
    # Serial refinements share one charge; tier repricing is idempotent.
    task_cpu_seconds: float | None = None
    # Opt-in submit/status-wait pricing; historical task-only callers stay stable.
    control_memory_tiers_mb: tuple[int, ...] | None = None
    control_submit_seconds: float = 0.2
    # Opt-in global memory fit: input/output buffer multipliers, source
    # workspace multiplier, bytes per aligned-join probe row, and optional
    # native schema/loaded-row copy multiplier. Buffer
    # multipliers retain at least one copy of the original three-copy estimate.
    # Headroom then applies to data/workspace, leaving the runtime floor fixed.
    memory_coefficients: tuple[float, ...] | None = None
    # Opt-in global exchange fit: seconds/logical byte, encode/row, then
    # restore/row for ready, full-state and columnar carriers. None preserves
    # the historical fixed model and its resource-selection behavior.
    exchange_coefficients: tuple[float, ...] | None = None
    # Optional global native source-open/decode seconds per object, remote
    # readiness seconds per stage, and a fixed client readiness residual.
    # In the stage-wave model, stage readiness also prices tier-scaled
    # dispatch work; transport and fused successors determine that work.
    # Stage/client overhead adds wall time and control wait, never task billing.
    latency_coefficients: tuple[float, ...] | None = None
    # Optional structure-only stage schedule plus one global exchange-graph
    # preparation coefficient (seconds per logical alias at 5120 MB).
    # Platform ramp values are documented in latency.py, not fitted here.
    stage_wave_coefficients: tuple[float, ...] | None = None
    task_dispatch: str = 'auto'
    auto_invoke_limit: int = 30
    fused_root: bool = True
    dispatch_overlap: bool = False
    source_object_cpu: bool = False
    bundle_output_row_seconds: float | None = None
    stage_readiness_seconds: float | None = None
    # Canonical JSON keeps the frozen model hashable and pins all provenance.
    # None is the unchanged pooled path. Files are read once by load_model().
    mechanism_json: str | None = None
    mechanism_temperature: str = 'warm'
    # Cardinalities only; immutable input metadata, zero fitted constants.
    carrier_bounds: str = 'legacy'
    # Opt-in for the range/broadcast exchange ledger. Legacy pools are frozen.
    parallel_exchange_io: bool = False
    exchange_read_parallelism: int = 8
    key_exchange_read_parallelism: int = 16
    exchange_write_parallelism: int = 16
    broadcast_index_row_bytes: int = 32
    # The deployment profile determines how to price waves beyond the available concurrency.
    dispatch_pacing: str | None = None
    dispatch_reserved: tuple | None = None
    dispatch_pacing_capacity: tuple | None = None
    dispatch_control_slots: int = 1
    dispatch_control_memory_mb: int | None = None
    wave_gap_seconds: float = PACING_GAP_S
    throttle_retry_seconds: float = THROTTLE_RETRY_S
    # Account for a slot held by the dispatcher on each affected tier.
    dispatch_held_slots: bool = False
    # Opt-in observer-completion memory envelope (observer_memory.py) for the
    # runtime's decode path, 'legacy' or 'bounded_scan'. None keeps the
    # measured legacy memory model unchanged.
    observer_decode: str | None = None

    def __post_init__(self):
        if type(self.parallel_exchange_io) is not bool or any(type(n) is not int or n < 1 for n in
            (self.exchange_read_parallelism, self.key_exchange_read_parallelism,
             self.exchange_write_parallelism, self.broadcast_index_row_bytes)):
            raise ValueError('Positive object concurrency/index bytes and Boolean opt-in required')
        if self.carrier_bounds not in ('legacy', 'metadata'):
            raise ValueError('Carrier bounds must be legacy or metadata')
        if self.mechanism_json is not None:
            from .mechanism_model import constants
            constants(self.mechanism_json)
            if (self.kernel_seconds is None or self.exchange_coefficients is None
                    or self.latency_coefficients is None or self.memory_tiers_mb is None
                    or len(self.control_memory_tiers_mb or ()) != 1
                    or self.mechanism_temperature not in ('cold', 'warm')):
                raise ValueError('Mechanism pricing requires a complete work ledger and one control placement')
        if type(self.source_object_cpu) is not bool or (self.source_object_cpu and self.latency_coefficients is None):
            raise ValueError('Source-object CPU pricing requires the latency model')
        for value in (self.bundle_output_row_seconds,self.stage_readiness_seconds):
            if value is not None and (not isfinite(value) or value<0 or self.kernel_seconds is None or self.memory_tiers_mb is None):
                raise ValueError('Finite nonnegative physical CPU/readiness coefficients require the global tier model')
        if self.stage_readiness_seconds is not None and self.latency_coefficients is None:
            raise ValueError('Stage readiness requires the latency model')
        if self.task_cpu_seconds is not None and (
                self.kernel_seconds is None or self.memory_tiers_mb is None
                or not isfinite(self.task_cpu_seconds) or self.task_cpu_seconds < 0):
            raise ValueError('Finite nonnegative task CPU seconds require the global tier model')
        if self.task_dispatch not in ('auto','invoke','sqs'):
            raise ValueError('Unknown forecast task dispatch')
        if type(self.auto_invoke_limit) is not int or self.auto_invoke_limit<0:
            raise ValueError('Nonnegative auto invoke stage limit required')
        if type(self.fused_root) is not bool:
            raise ValueError('Fused-root forecast flag must be Boolean')
        if type(self.dispatch_overlap) is not bool:
            raise ValueError('Dispatch-overlap forecast flag must be Boolean')
        if self.dispatch_overlap and self.stage_wave_coefficients is None:
            raise ValueError('Dispatch overlap requires the stage wave model')
        if self.stage_wave_coefficients is not None:
            cs=self.stage_wave_coefficients
            if (self.latency_coefficients is None or len(cs)!=1
                    or any(not isfinite(c) or c<0 for c in cs)):
                raise ValueError('One finite nonnegative stage wave coefficient requires the latency model')
            object.__setattr__(self,'stage_wave_coefficients',tuple(cs))
        if self.latency_coefficients is not None:
            cs = self.latency_coefficients
            if (self.kernel_seconds is None or self.memory_tiers_mb is None or len(cs) != 3
                    or any(not isfinite(c) or c < 0 for c in cs)):
                raise ValueError('Three finite nonnegative latency coefficients require the global tier model')
            object.__setattr__(self, 'latency_coefficients', tuple(cs))
        if self.exchange_coefficients is not None:
            cs = self.exchange_coefficients
            if (self.kernel_seconds is None or len(cs) != 5
                    or any(not isfinite(c) or c < 0 for c in cs)):
                raise ValueError('Five finite nonnegative exchange coefficients require the global kernel model')
            object.__setattr__(self, 'exchange_coefficients', tuple(cs))
        if self.memory_coefficients is not None:
            cs = self.memory_coefficients
            if len(cs) not in (4, 5) or any(not isfinite(c) or c < 0 for c in cs) or min(cs[:2]) < 1/3:
                raise ValueError('Four or five finite memory coefficients, buffer multipliers at least one third, required')
            object.__setattr__(self, 'memory_coefficients', tuple(cs))
        if self.control_memory_tiers_mb is not None:
            if (not self.control_memory_tiers_mb
                    or any(type(t) is not int or t <= 0 for t in self.control_memory_tiers_mb)
                    or not isfinite(self.control_submit_seconds) or self.control_submit_seconds < 0):
                raise ValueError('Positive control tiers and finite nonnegative submit time required')
            object.__setattr__(self, 'control_memory_tiers_mb', tuple(sorted(set(self.control_memory_tiers_mb))))
        if self.kernel_seconds is not None:
            if len(self.kernel_seconds) != 5 or any(not isfinite(c) or c < 0 for c in self.kernel_seconds):
                raise ValueError('Five finite nonnegative global kernel coefficients required')
            object.__setattr__(self, 'kernel_seconds', tuple(self.kernel_seconds))
            if (not self.object_bytes_per_second > 0 or not isfinite(self.object_request_seconds)
                    or self.object_request_seconds < 0):
                raise ValueError('Positive bandwidth and nonnegative request latency required')
        if self.memory_tiers_mb is not None:
            if (not self.memory_tiers_mb or any(type(t) is not int or t <= 0 for t in self.memory_tiers_mb)
                    or max(self.memory_tiers_mb) * 1024**2 > self.memory_limit_bytes):
                raise ValueError('Positive deployed tiers within the configured memory limit required')
            object.__setattr__(self, 'memory_tiers_mb', tuple(sorted(set(self.memory_tiers_mb))))
            if not isfinite(self.memory_safety_factor) or self.memory_safety_factor < 1:
                raise ValueError('Memory safety factor must be finite and at least one')
            if not isfinite(self.cpu_scaling_alpha) or self.cpu_scaling_alpha < 0:
                raise ValueError('CPU scaling alpha must be finite and nonnegative')
            if self.concurrency < 1:
                raise ValueError('Positive model concurrency required')
        if self.dispatch_pacing is not None:
            if self.dispatch_pacing not in ('on', 'off') or not self.dispatch_reserved:
                raise ValueError('Per-pin wave pricing needs pacing on/off and recorded reservations')
            pairs = tuple(sorted((int(t), int(v)) for t, v in self.dispatch_reserved))
            if len({t for t, _ in pairs}) != len(pairs) or any(t <= 0 or v < 1 for t, v in pairs):
                raise ValueError('One positive reservation per positive memory tier required')
            object.__setattr__(self, 'dispatch_reserved', pairs)
        elif self.dispatch_reserved is not None:
            raise ValueError('Recorded reservations require a dispatch pacing mode')
        if self.dispatch_pacing_capacity is not None:
            from .wave_pricing import task_slots
            pairs = tuple(sorted((int(t), v) for t, v in self.dispatch_pacing_capacity))
            reserved = dict(self.dispatch_reserved or ())
            if len({t for t, _ in pairs}) != len(pairs) or not {t for t, _ in pairs} <= set(reserved):
                raise ValueError('One pacing capacity per recorded tier reservation required')
            task_slots(reserved, control_reserved_slots=0, dispatch_pacing_capacity=dict(pairs))
            object.__setattr__(self, 'dispatch_pacing_capacity', pairs)
        if type(self.dispatch_control_slots) is not int or self.dispatch_control_slots < 0:
            raise ValueError('Nonnegative integer control slots required')
        if self.dispatch_control_memory_mb is not None and (
                type(self.dispatch_control_memory_mb) is not int or self.dispatch_control_memory_mb <= 0):
            raise ValueError('Positive control memory tier required')
        for value in (self.wave_gap_seconds, self.throttle_retry_seconds):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError('Finite nonnegative wave gap and throttle retry seconds required')
        if type(self.dispatch_held_slots) is not bool:
            raise ValueError('Boolean dispatcher slot pricing option required')
        if self.dispatch_held_slots and self.dispatch_pacing is None:
            raise ValueError('Dispatcher slot pricing requires a runtime pin')
        if self.observer_decode not in (None, 'legacy', 'bounded_scan'):
            raise ValueError('Observer decode must be legacy or bounded_scan')


def price_tier(node, model):
    """Smallest deployed tier holding the peak plus headroom; CPU reference 5120 MB.

    Fixed invocation and object-transfer time is tier independent. An infeasible
    node is priced at the largest tier for inspection and explicitly rejected.
    """
    if model.memory_tiers_mb is None:
        return node
    if model.task_cpu_seconds is not None:
        previous = node.get('task_cpu_reference_seconds')
        if previous is None:
            # A bundle's internal plans are one serial physical invocation.
            previous = sum(n.get('task_cpu_reference_seconds', 0)
                           for n in node.get('internal_invocations', ()))
        delta = model.task_cpu_seconds - previous
        node = {**node,
                'predicted_cpu_seconds': node['predicted_cpu_seconds'] + delta,
                'predicted_seconds': node['predicted_seconds'] + delta,
                'task_cpu_reference_seconds': model.task_cpu_seconds}
    if model.source_object_cpu:
        amount=node.get('source_object_seconds',0.)
        previous=node.get('source_object_reference_cpu_seconds')
        if previous is None:
            # Serial refinements already include the children's source CPU,
            # while the bundle constructor adds its source-object wall term.
            internal=sum(n.get('source_object_reference_cpu_seconds',0.) for n in node.get('internal_invocations',()))
            cpu_delta=amount-internal;time_delta=-internal
        else:
            cpu_delta=amount-previous;time_delta=cpu_delta
        node={**node,'predicted_cpu_seconds':node['predicted_cpu_seconds']+cpu_delta,
              'predicted_seconds':node['predicted_seconds']+time_delta,
              'source_object_reference_cpu_seconds':amount}
    if model.bundle_output_row_seconds is not None:
        amount=(node['predicted_rows']*model.bundle_output_row_seconds if node.get('native_internal_plan') else 0.)
        delta=amount-node.get('bundle_output_reference_cpu_seconds',0.)
        node={**node,'predicted_cpu_seconds':node['predicted_cpu_seconds']+delta,
              'predicted_seconds':node['predicted_seconds']+delta,
              'bundle_output_reference_cpu_seconds':amount}
    base = node['predicted_memory_bytes']
    envelope = None
    observer = node.get('observer_completion')
    if observer is not None:
        # The calibrated envelope is an observed maximum: no extra data safety
        # factor. Repricing restores the unenveloped measured-model value.
        from .observer_memory import envelope as observer_envelope
        previous_base, previous = observer.get('base_memory_bytes'), observer.get('envelope_bytes')
        # Restore the measured-model value only while the node still carries
        # this function's last result; any later admission value is the base.
        if previous_base is not None and base == (previous_base if previous is None else max(previous_base, previous)):
            base = previous_base
        envelope = observer_envelope(observer, decode=model.observer_decode, floor_bytes=model.base_memory_bytes)
        node = {**node, 'predicted_memory_bytes': base if envelope is None else max(base, envelope),
                'observer_completion': {**observer, 'base_memory_bytes': base, 'decode': model.observer_decode,
                                        'envelope_bytes': envelope}}
    fixed = min(model.base_memory_bytes, base) if model.memory_coefficients else 0
    needed = fixed + (base - fixed) * model.memory_safety_factor
    if envelope is not None:
        needed = max(needed, envelope)
    fit = next((t for t in model.memory_tiers_mb if needed <= t * 1024**2), None)
    tier = fit or max(model.memory_tiers_mb)
    cpu = node['predicted_cpu_seconds']
    io = node['predicted_seconds'] - cpu
    scaled = cpu * (5120 / tier) ** model.cpu_scaling_alpha
    return {**node, 'node_id': node['node'], 'memory_mb': tier, 'fits_tier': fit is not None,
            'required_memory_bytes': needed, 'predicted_io_seconds': io,
            **({'memory_headroom_scope': 'data/workspace only; fixed runtime floor excluded'}
               if model.memory_coefficients else {}),
            'reference_cpu_seconds': cpu, 'predicted_cpu_seconds': scaled,
            'predicted_seconds': io + scaled}


def add_control_cost(result, model):
    """Add one submit and one status-wait call to a task-only estimate."""
    if result.get('model_terms',{}).get('enabled'):
        # Tier reassignment and the old axis wrapper may recompute their base
        # totals. Reapply the opt-in boundary once from the unchanged ledger.
        from .mechanism_model import apply_model_terms
        from .model_terms import ModelTerms
        terms=result['model_terms']
        return apply_model_terms(result,model,enabled=True,inputs=terms['inputs'],
                                 parameters=ModelTerms(**terms['parameters']))
    if model.mechanism_json is not None and result.get('model_kind') == 'mechanism':
        from .mechanism_model import add_control
        return add_control(result, model)
    if model.control_memory_tiers_mb is None:
        return result
    seconds = result['predicted_seconds']
    controls = [dict(memory_mb=t, predicted_compute_gb_seconds=(model.control_submit_seconds + seconds) * t / 1024,
                     predicted_usd=(model.control_submit_seconds + seconds) * t / 1024 * model.compute_gb_second_usd
                     + 2 * model.invocation_usd) for t in model.control_memory_tiers_mb]
    control = min(controls, key=lambda c: (c['predicted_usd'], c['memory_mb']))
    result.update(predicted_task_usd=result['predicted_total_usd'],
                  predicted_control_usd=control['predicted_usd'],
                  predicted_control_gb_seconds=control['predicted_compute_gb_seconds'],
                  control_memory_mb=control['memory_mb'], control_candidates=controls,
                  control_submit_seconds=model.control_submit_seconds,
                  predicted_total_compute_gb_seconds=result['predicted_compute_gb_seconds'] + control['predicted_compute_gb_seconds'],
                  cost_scope='Lambda task + submit/status-wait compute/request; excludes storage/barrier charges')
    result['predicted_total_usd'] += control['predicted_usd']
    return result


def estimate(compilation, plan, profile, model=CostModel(), *, leaf_overrides=None, rounds=True, batch_rows=None,
             leaf_estimator=None, output_exchange=False, local_exchange=False,
             model_terms=False, model_term_inputs=None, model_term_parameters=None):
    """`rounds` prices the witness plans a WITNESS plan waits for (earlier,
    sequential rounds); a caller pricing a part of one plan leaves it off.
    `profile["witness_fraction"]`, when known, is the share of rows whose
    identity passes a gate; otherwise the membership is priced as keeping all.
    `batch_rows` is an explicit execution assumption for this plan. Without it,
    compatible wire statistics still price the whole-object default."""
    if type(model_terms) is not bool:raise ValueError('Boolean model-terms opt-in required')
    if batch_rows is not None and (type(batch_rows) is not int or batch_rows < 1):
        raise ValueError('Positive Parquet batch size required')
    schemas, _ = infer(compilation.query)
    query = compilation.query
    spec = compilation.layout
    universe_size = max(1, len(spec.universe))
    points = profile["endpoints"]
    groups = profile["groups"]
    keys = profile["keys"]
    records = profile["records"]
    bounds = None
    if model.carrier_bounds == 'metadata':
        from .carrier_bounds import Bounds
        bounds = Bounds(compilation, profile)
    invocations = []
    earlier, side_bytes, side_rows = [], {}, {}
    from .exchange_cost import price_exchange, decoder_kind, DECODER_KINDS
    if rounds:
        from .side_witness import side_plans

        for at, (side, witness_plan) in side_plans(compilation, plan).items():
            priced = estimate(side, witness_plan, profile, model, leaf_estimator=leaf_estimator,
                              output_exchange=True, local_exchange=local_exchange)
            earlier.append((at, priced))
            side_bytes[at] = next(
                i["predicted_bytes"] for i in priced["invocations"]
                if i["node"] == witness_plan.node and 'witness_gate' not in i
            )
            side_rows[at] = next(i['predicted_rows'] + i.get('support_items', 0)
                for i in priced['invocations'] if i['node'] == witness_plan.node and 'witness_gate' not in i)

    def visit(node):
        from .transitions import local_transition
        transition_action = local_transition(node)
        override = (leaf_overrides or {}).get(node.node)
        if override is None and leaf_estimator is not None and not node.children and len(node.sources) > 1 and not transition_action:
            override = leaf_estimator(compilation, node, profile, model)
        if override is not None:
            override = dict(override)
            if (model.exchange_coefficients is not None and not local_exchange
                    and not override.get('exchange_materialized_input')):
                outgoing = node is not plan or output_exchange
                reads = [a.at for a in node.actions if a.rule == 'WITNESS']
                witness_bytes = sum(side_bytes.get(at, 0) for at in reads)
                witness_rows = sum(side_rows.get(at, 0) for at in reads)
                # A serial bundle consumes a published witness once. Its
                # internal leaves receive that verified set in process.
                if witness_bytes:
                    cpu = override.get('reference_cpu_seconds', override['predicted_cpu_seconds'])
                    seconds = cpu + override.get('predicted_io_seconds', 0)
                    override.update(predicted_cpu_seconds=cpu,
                        predicted_seconds=seconds + witness_bytes / model.object_bytes_per_second
                            + len(reads) * model.object_request_seconds,
                        predicted_memory_bytes=override['predicted_memory_bytes'] + witness_bytes,
                        io_bytes=override['io_bytes'] + witness_bytes,
                        io_gets=override['io_gets'] + len(reads))
                    # Remove stale tier pricing before adding the exchange.
                    override.pop('predicted_io_seconds', None)
                    override.pop('reference_cpu_seconds', None)
                override = price_exchange(override, model,
                    read_bytes=witness_bytes, decoded_rows=(0, 0, witness_rows),
                    witness_read_bytes=witness_bytes,
                    write_bytes=override['predicted_bytes'] if outgoing else 0,
                    serialized_rows=override['predicted_rows'] + override.get('support_items', 0) if outgoing else 0)
                override.update(read_only_leaf=node.interface.prefix == 0
                    and all(a.rule == 'READ' for a in node.actions),
                    source_input_rows=override.get('source_input_rows', override['operator_input_rows']))
            invocations.append(override)
            return {
                "rows": override["predicted_rows"], "bytes": override["predicted_bytes"],
                "critical": override["predicted_seconds"],
                "support_items": override.get("support_items", 0),
            }
        children = [visit(c) for c in node.children]
        fraction = len(node.cells) / universe_size
        time_fraction = len({t for k, t in node.cells}) / max(1, len(spec.cuts) - 1)
        key_fraction = len({k for k, t in node.cells}) / max(1, len(spec.keys))
        local_keys = max(
            1, keys if spec.contribution_partition else keys * key_fraction
        )
        local_points = max(1, (points - 1) * time_fraction)
        cpu = 0.0
        incoming = sum(c["bytes"] for c in children)
        exchange_incoming = incoming
        support_items = sum(c.get("support_items", 0) for c in children)
        rows = sum(c["rows"] for c in children) if children else records * fraction
        source_profile = profile.get("source_nodes", {}).get(node.node, {})
        if model.kernel_seconds is not None and not children and len(node.sources) == 1:
            # A read_all leaf can name the same physical object as t0k0.
            # Metadata belongs to that object, independent of plan-node naming.
            source_profile = profile.get('source_nodes', {}).get(node.sources[0], source_profile)
        if not children and len(node.sources) == 1:
            source = profile.get('source_descriptors', {}).get(node.sources[0])
            if source:
                from .input_form_planning import source_profile as physical_profile
                source_profile = physical_profile(compilation, node, source, profile, source_profile)
        if transition_action and not children and len(node.sources) > 1:
            parts = [profile.get('source_nodes', {}).get(s, {}) for s in node.sources]
            source_profile = {k: sum(p.get(k, 0) for p in parts) for k in (
                'records', 'scan_records', 'source_bytes', 'source_gets', 'resident_rows', 'resident_input_bytes')}
            source_profile.update(keys=local_keys, endpoints=sum(p.get('endpoints', 2*p.get('records', 0)) for p in parts))
        if children and profile.get('source_descriptors'):
            from .input_form_planning import join_profile
            source_profile = {**source_profile, **join_profile(compilation, node, profile)}
        shapes = bounds.prefixes(node) if bounds is not None else None
        if shapes and shapes[0] is not None and not children:
            shape = shapes[0]
            source_profile = {**source_profile, 'records': shape.rows,
                'keys': shape.keys, 'endpoints': shape.endpoints,
                'resident_rows': min(source_profile.get('resident_rows', shape.rows), shape.rows)}
        if bounds is not None and any(a.rule in ('LIFT', 'COMPLETE')
                and query.ops[a.at].kind == 'aligned_join' for a in node.actions):
            dependencies = [bounds.source(node, inp.name) for inp in query.inputs if not inp.source]
            if dependencies and all(s is not None for s in dependencies):
                source_profile = {**source_profile, 'join_input_rows': sum(s.rows for s in dependencies)}
        local_points = source_profile.get('endpoints', local_points)
        local_keys = source_profile.get('keys', local_keys)
        if not children:
            rows = source_profile.get("records", rows)
        source_rows = rows if not children else 0
        kernel_rows = [0., 0., 0., 0., 0.]
        if model.kernel_seconds is not None:
            local_keys = min(local_keys, max(1, rows))
            kernel_rows[0 if not children else 4] += (source_profile.get('scan_records', rows)
                                                     if not children else rows + support_items)
        cpu_input_rows = rows + support_items if children else source_profile.get('scan_records', rows)
        if children:
            cpu += (rows + support_items) * model.merge_row_seconds
        else:
            cpu += source_profile.get("scan_records", rows) * model.source_row_seconds
            incoming = source_profile.get(
                "source_bytes", profile.get("source_bytes", records * 48) * fraction
            )
        lifted = bool(children)
        reads = [a.at for a in node.actions if a.rule == "WITNESS"]
        # A WITNESS node also reads each published witness set.
        witness_bytes = sum(side_bytes.get(at, 0) for at in reads)
        incoming += witness_bytes
        exchange_incoming += witness_bytes
        metadata = None
        if (model.memory_coefficients and profile.get('physical_statistics')
                and (children or not source_profile.get('layout_form'))):
            from .metadata_bounds import (node_statistics, grouped_endpoint_bound, selected_rows,
                                          group_bound, preserves_group_domain, projected_key_rows)
            metadata = node_statistics(compilation,node,profile)
        if metadata and children:
            partial = node.children[0].interface.summary
            if (partial and not partial.functional and query.ops[partial.at].kind == 'at'
                    and not any(o.kind in ('aligned_join','map') for o in query.ops[:partial.at])):
                by = query.ops[partial.at].by
                if by == 'all' or by == 'group' and preserves_group_domain(query.ops[:partial.at]):
                    rows = min(rows,grouped_endpoint_bound(metadata,by))
        carrier_active_upper = None
        if shapes and children and node.children[0].interface.summary:
            interface = node.children[0].interface
            cap = bounds.interface(shapes[interface.prefix], interface.summary, query, shapes)
            if cap is not None:
                rows = min(rows, cap)
                if query.ops[interface.summary.at].kind == 'at' and not interface.summary.functional:
                    carrier_active_upper = cap
        observer_work = None
        if children and model.memory_tiers_mb is not None:
            from .observer_memory import completes_at_observer
            if completes_at_observer(query, node):
                names = {c.node for c in node.children}
                observer_work = dict(active_rows=rows, at=node.children[0].interface.summary.at,
                    predecessor_peak_bytes=max((n['predicted_memory_bytes'] for n in invocations
                                                if n['node'] in names), default=0),
                    # Only a fused root continues in its last source's
                    # invocation (latency.price_stages fuses a single-task
                    # successor); exchange consumers start at the floor.
                    fused_predecessor=bool(model.fused_root and node is plan),
                    basis='merged change rows entering the observer decode; retained predecessor RSS')
        join_probe_rows = 0.0
        # Native admission/clipping and a pointwise prefix run before binding
        # rows for the continuation. Physical scan bytes/rows stay in I/O and
        # source-memory accounting. Only the continuation's CPU basis narrows.
        native_prefix_rows = rows
        native_prefix_open = not children
        transition_terms = []
        transition_cpu = transition_memory = transition_bytes = transition_gets = 0
        for action in node.actions:
            if (model.memory_coefficients and action.at < len(query.ops)
                    and query.ops[action.at].kind == 'aligned_join' and action.rule in {'LIFT', 'COMPLETE'}):
                join_probe_rows += rows
            if model.kernel_seconds is not None and action.at < len(query.ops):
                kind = query.ops[action.at].kind
                cpu_rows = (min(rows,native_prefix_rows) if model.latency_coefficients is not None
                            and native_prefix_open else rows)
                if action.rule in {'LIFT', 'COMPLETE', 'APPLY', 'POINTWISE', 'WITNESS'}:
                    family = (3 if kind == 'aligned_join' else 2 if kind == 'fold'
                              else 4 if kind in {'reduce', 'rank'} else 1)
                    kernel_rows[family] += cpu_rows
                elif action.rule == 'FINALIZE':
                    kernel_rows[4] += rows
            if metadata and action.at < len(query.ops):
                op = query.ops[action.at]
                if (op.kind == 'select' and action.rule in ('POINTWISE','COMPLETE','APPLY')
                        and all(o.kind in ('select','project','gate') for o in query.ops[:action.at])):
                    rows = min(rows,selected_rows(metadata,op.expression))
            if action.rule == 'TRANSITION':
                from .metadata_bounds import transition_bound
                term = transition_bound(compilation, node, profile, action.at)
                n = rows
                # Reuse explicit scan/scalar coefficients as an uncalibrated
                # transition proxy; sort comparisons and previous scans remain
                # visible independently of legacy kernel calibration.
                scan_coefficient = model.kernel_seconds[0] if model.kernel_seconds else model.source_row_seconds
                compare_coefficient = model.scalar_row_seconds
                comparisons = n * max(1, log2(max(2, n)))
                extra_cpu = term['previous_scan_rows'] * scan_coefficient + comparisons * compare_coefficient
                extra_memory = (term['previous_scan_rows'] * 64 * 3
                                + n * (32 + 16 * len(query.ops[action.at].fields))
                                + 3 * term['left_limit_payload_bytes_estimate'])
                transition_cpu += extra_cpu
                transition_memory += extra_memory
                transition_bytes += term['previous_read_bytes']
                transition_gets += term['previous_gets']
                transition_terms.append({**term, 'position': action.at, 'input_rows_upper': n,
                    'sort_comparisons_proxy': comparisons, 'cpu_seconds_proxy': extra_cpu,
                    'workspace_bytes_estimate': extra_memory, 'cpu_model': 'scan_plus_n_log_n_scalar_proxy'})
                if model.carrier_bounds == 'metadata' and term['event_rows_upper'] is not None:
                    rows = min(rows, term['event_rows_upper'])
                lifted = True
            elif action.rule == "WITNESS":
                rows = rows * profile.get("witness_fraction", 1)
            elif action.rule == "LIFT":
                lifted = True
                op = query.ops[action.at]
                before_rows = rows
                if op.kind == "rank":
                    rows = min(
                        rows,
                        op.k
                        * (
                            local_points if schemas[action.at].kind == "timeline" else 1
                        ),
                    )
                else:
                    ng = (
                        local_keys
                        if op.by == "key"
                        else (groups if op.by == "group" else 1)
                    )
                    if metadata and op.by == 'group' and preserves_group_domain(query.ops[:action.at]):
                        ng = min(ng,group_bound(metadata))
                    rows = ng * (
                        local_points
                        if op.kind == "at" and not action.summary.functional
                        else 1
                    )
                    if (model.memory_coefficients and op.kind == 'at' and not action.summary.functional
                            and not any(o.kind == 'aligned_join' for o in query.ops[:action.at])):
                        # Sparse per-group sweeps emit at most two changes per
                        # input interval plus an initial state per group. A
                        # Cartesian group x global-endpoint product is looser.
                        rows = min(rows, 2 * before_rows + ng)
                    if (metadata and op.kind == 'at' and not action.summary.functional
                            and not any(o.kind in ('aligned_join','map') for o in query.ops[:action.at])
                            and (op.by == 'all' or op.by == 'group' and preserves_group_domain(query.ops[:action.at]))):
                        rows = min(rows,grouped_endpoint_bound(metadata,op.by))
                cpu += rows * 0.000003 * len(action.summary.fields(query))
            elif action.rule in ("FINALIZE", "POINTWISE"):
                if (model.exchange_coefficients is not None and children and action.rule == 'FINALIZE'
                        and query.ops[action.at].kind == 'fold'):
                    by = query.ops[action.at].by
                    rows = min(rows, local_keys if by == 'key' else groups if by == 'group' else 1)
                if lifted:
                    cpu += rows * model.scalar_row_seconds
                if action.summary and action.summary.observation:
                    cpu += rows * model.scalar_row_seconds
            if shapes and action.at < len(query.ops):
                cap = None
                if action.rule == 'LIFT':
                    cap = bounds.interface(shapes[action.summary.end], action.summary, query, shapes)
                elif action.rule == 'FINALIZE':
                    result_shape = shapes[action.summary.end]
                    cap = result_shape.rows if result_shape is not None else None
                elif action.rule in ('POINTWISE', 'COMPLETE', 'TRANSITION'):
                    result_shape = shapes[action.at+1]
                    cap = result_shape.rows if result_shape is not None else None
                if cap is not None:
                    # Intersection/ranking can split intervals and increase
                    # rows. The legacy pass-through/min(input,k*E) is not a
                    # valid cap for these shapes.
                    expands = query.ops[action.at].kind in ('aligned_join', 'rank', 'at', 'fold', 'reduce')
                    rows = cap if expands else min(rows, cap)
            if native_prefix_open:
                supported = action.rule in ('READ','POINTWISE','WITNESS')
                if model.latency_coefficients is not None and action.rule=='POINTWISE':
                    op=query.ops[action.at]
                    if op.kind=='select':
                        from .kernel_cardinality import native_select_supported
                        source=profile.get('native_source_descriptors',{}).get(node.sources[0]) if len(node.sources)==1 else None
                        supported=native_select_supported(source,op.expression)
                    elif op.kind!='project':
                        supported=False
                if supported:
                    native_prefix_rows = min(native_prefix_rows,rows)
                    if action.rule=='WITNESS' and model.latency_coefficients is not None:
                        from .kernel_cardinality import witness_input_rows
                        bound=witness_input_rows(compilation,node,profile,action.at)
                        if bound is not None:native_prefix_rows=min(native_prefix_rows,bound)
                else:
                    native_prefix_open = False
        if model.latency_coefficients is not None and not children:
            kernel_rows[0] = min(kernel_rows[0], native_prefix_rows)
        summary = node.interface.summary
        if shapes:
            cap = bounds.interface(shapes[node.interface.prefix], summary, query, shapes)
            if cap is not None:
                rows = min(rows, cap)
        if metadata and summary is not None and not summary.functional:
            from .metadata_bounds import count_carrier_rows
            membership_rows = count_carrier_rows(metadata,query,summary.at)
            if membership_rows is not None:
                rows = min(rows,membership_rows)
        if metadata and summary is None and schemas[node.interface.prefix].kind == 'timeline':
            canonical_rows = projected_key_rows(metadata,query,node.interface.prefix)
            if canonical_rows is not None:
                rows = min(rows,canonical_rows)
        if model.memory_tiers_mb is not None and children and summary and query.ops[summary.at].kind == 'fold':
            # Merging period partials keeps one state per estimated group.
            # Input buffers above still contain every child contribution.
            by = query.ops[summary.at].by
            rows = min(rows, local_keys if by == 'key' else groups if by == 'group' else 1)
        rows = profile.get('node_output_rows', {}).get(node.node, rows)
        statistics = profile.get('invocation_statistics') if model.kernel_seconds is None else None
        memory_floors = profile.get('invocation_memory_floors') if model.kernel_seconds is None else None
        signature = invocation_statistics_key(query, node) if statistics or memory_floors else None
        observation = statistics.get(signature) if statistics else None
        if observation:
            if not children and observation.get('use_output_row_observation', True):
                exact_rows = observation.get('source_output_rows', {}).get(source_profile.get('observation_source'))
                rows = exact_rows if exact_rows is not None else cpu_input_rows * observation['output_rows_per_input_row']
            cpu = cpu_input_rows * observation['cpu_seconds_per_input_row']
        cpu_fallback = (profile.get('source_row_seconds_fallback')
                        if model.kernel_seconds is None and not children and not observation else None)
        if cpu_fallback is not None:
            cpu = max(cpu, cpu_input_rows * cpu_fallback)
        if model.kernel_seconds is None and children and profile.get('interface_row_limits'):
            # A supplied distinct-state cardinality can bound a merged state.
            # This never reduces input-buffer accounting or grants admission.
            limit = profile.get('interface_row_limits', {}).get(interface_statistics_key(query, node.interface))
            if limit is not None:
                rows = min(rows, limit)
        incoming_support_items = support_items
        support_items = 0
        if summary and query.ops[summary.at].kind != "rank":
            fields = summary.fields(query)
            width = sum(
                1 if f.startswith("seen_") or f in ("present", "p") else 8
                for f in fields
            )
        else:
            width = 8 * len(schemas[node.interface.prefix].fields)
        temporal = schemas[node.interface.prefix].kind == "timeline"
        output = 512 + rows * (width + (16 if temporal else 8))
        if summary and summary.functional and summary.functional.support == "windows":
            # The support union may still be a full timeline. Do not price its
            # serialized window set as a constant-size string coordinate.
            support_items = rows * profile.get(
                "functional_support_segments_per_group", local_points
            )
            if model.memory_coefficients and not any(o.kind == 'aligned_join' for o in query.ops[:node.interface.prefix]):
                support_items = min(support_items, incoming_support_items if children and incoming_support_items
                                    else 2 * (source_rows if not children else cpu_input_rows) + rows)
            if shapes and shapes[summary.at] is not None:
                support = shapes[summary.at]
                support_items = min(rows*(support.endpoints+2), 2*support.rows+rows)
            output += support_items * 32
        has_snapshot = any(
            query.ops[a.at].kind == "at" and not a.summary.functional
            for a in node.actions
            if a.rule == "LIFT"
        )
        resident_input = source_profile.get('resident_input_bytes', incoming)
        if model.exchange_coefficients is not None and not children and 'resident_input_bytes' in source_profile:
            resident_input += witness_bytes
        input_memory = resident_input * (model.merge_buffer_copies if children else 3)
        input_summary = node.children[0].interface.summary if node.children else None
        consumer = next((a for a in node.actions if a.rule != 'MERGE'), None)
        stream = bool(batch_rows is not None and profile.get('ordered_change_streams')
                      and groups == 1 and input_summary
                      and input_summary.observation and not input_summary.observation.projection.atoms
                      and input_summary.end == len(query.ops)
                      and not any(c.interface.deferred for c in node.children)
                      and consumer and consumer.rule == 'FINALIZE' and consumer.summary == input_summary)
        if stream:
            width = len(input_summary.observation.projection.fields)
            # Exact input order/wire shape is a supplied physical contract.
            # Output remains separately resident even when inputs stream.
            resident_batch_rows = sum(min(c['rows'], batch_rows) for c in children)
            input_memory = min(input_memory, resident_batch_rows * (8 + 16 * (width + 1)) * model.stream_buffer_copies)
        source_workspace = source_profile.get('resident_rows', source_rows) * (320 if has_snapshot else 160)
        resident = model.base_memory_bytes + input_memory + output * 3 + source_workspace
        # Co-located facts/derived inputs are read by a join node in addition
        # to the primary child messages. Missing fact statistics remain an
        # unknown peak, so resource selection cannot admit them as zero cost.
        joins = any(query.ops[a.at].kind == 'aligned_join' for a in node.actions
                    if a.rule in {'LIFT', 'COMPLETE'})
        join_rows = (source_profile.get('join_input_rows', profile.get('join_input_rows', float('inf')) * fraction)
                     if joins else 0)
        derived_stages = derived_join_stages(query, node) if joins else 0
        # Same-cell REPORT fit: simple bins use 128 bytes/raw input row;
        # each reachable materialized input join adds another 128. Raw row
        # cardinality is an explicit proxy for each derived workspace, whose
        # distribution is unknown. This distinguishes cached category joins
        # from direct fact bins without plan/dataset-specific exceptions.
        join_memory = join_rows * (model.join_row_memory_bytes
                                   + derived_stages * model.derived_join_row_memory_bytes)
        memory_features = {}
        source_load = {}
        if model.memory_coefficients and len(model.memory_coefficients) == 5 and not children and len(node.sources) == 1:
            source = profile.get('native_source_descriptors', {}).get(node.sources[0])
            if source is not None:
                from .source_memory import footprint
                source_load = footprint(compilation, node, source, source_profile)
        source_load_memory = 0
        source_event_state_memory = 0
        if source_load.get('source_workspace_rows') is not None:
            # B comes from the same reader/consumer contract used by execution.
            # For a linear event kernel 320*B is the existing 160*(2B) term.
            source_workspace = source_load['source_workspace_rows'] * (320 if has_snapshot else 160)
        event_state_rows = source_load.get('source_event_state_rows_upper')
        event_state_buffers = (3 * event_state_rows * source_load['source_event_state_row_bytes']
                               if event_state_rows is not None else 0)
        if model.memory_coefficients:
            a, b, c, d = model.memory_coefficients[:4]
            memory_features = dict(input_buffers=input_memory, output_buffers=output * 3,
                source_workspace=source_workspace, join_build_bytes=join_memory,
                join_probe_rows=join_probe_rows, source_load_bytes=source_load.get('source_load_bytes', 0))
            if event_state_rows is not None:
                memory_features['source_event_state_buffers'] = event_state_buffers
            if len(model.memory_coefficients) == 5:
                source_load_memory = source_load.get('source_load_bytes', 0) * model.memory_coefficients[4]
            input_memory *= a
            source_workspace *= c
            source_event_state_memory = event_state_buffers * b
            join_memory += join_probe_rows * d
            resident = model.base_memory_bytes + input_memory + output * 3 * b + source_workspace
        resident += join_memory + source_load_memory + source_event_state_memory
        memory_floor = (memory_floors or {}).get(signature)
        memory_floor_source = 'matched physical work' if memory_floor is not None else None
        if (model.kernel_seconds is None and memory_floor is None and not children
                and profile.get('source_memory_floor_bytes') is not None):
            memory_floor = profile['source_memory_floor_bytes']
            memory_floor_source = 'supplied source-query proxy for unmatched work'
        floor_padding = max(0, (memory_floor or 0) - resident)
        resident += floor_padding
        join_read_bytes = (source_profile.get('join_input_bytes', profile.get('join_input_bytes', 0) * fraction)
                           if joins and model.memory_tiers_mb is not None else 0)
        join_gets = (source_profile.get('join_input_gets', profile.get('join_input_gets', 0) * fraction)
                     if joins and model.memory_tiers_mb is not None else 0)
        seconds = (
            model.invocation_seconds
            + cpu
            + (incoming + output + join_read_bytes) / model.object_bytes_per_second
            + model.object_request_seconds
            * (
                2 * (len(children) if children else len(node.sources or (node.node,)))
                + 2 * len(reads)
                + 4
                + join_gets
            )
        )
        global_features = {}
        if model.kernel_seconds is not None:
            # Scan the co-located join objects as well as probing their bins.
            kernel_rows[0] += join_rows
            cpu = sum(n * c for n, c in zip(kernel_rows, model.kernel_seconds))
            io_bytes = incoming + output + join_read_bytes
            source_gets = source_profile.get('source_gets', len(node.sources or (node.node,))) if not children else 0
            source_objects = source_gets
            source_span = None
            if not children and len(node.sources) == 1:
                source = profile.get('native_source_descriptors', {}).get(node.sources[0])
                if source is not None:
                    from .storage_pricing import source_io_profile
                    from .input_form_planning import selected_binding
                    source_span = source_io_profile(selected_binding(compilation,source,node),
                        columns=source_load.get('source_loaded_columns'))
                    if source_span is not None:
                        source_gets = source_span['gets']
                        source_objects = source_span['objects']
            io_gets = (len(children) if children else source_gets) + len(reads) + join_gets
            seconds = cpu + io_bytes / model.object_bytes_per_second + io_gets * model.object_request_seconds
            if source_span is not None:
                from .model_physical import PHYSICAL
                old_source_bytes = source_profile.get('source_bytes',incoming-witness_bytes)
                seconds += (PHYSICAL.t_req*source_span['waves'] + PHYSICAL.beta*source_span['critical_bytes']
                            - old_source_bytes/model.object_bytes_per_second - source_gets*model.object_request_seconds)
                io_bytes += source_span['request_bytes']-old_source_bytes
            source_object_seconds = ((source_objects + join_gets)*model.latency_coefficients[0]
                                     if model.latency_coefficients is not None else 0)
            seconds += source_object_seconds
            global_features = {'kernel_rows': kernel_rows, 'io_bytes': io_bytes, 'io_gets': io_gets,
                'source_read_bytes': (source_profile.get('source_bytes',
                    incoming - (witness_bytes if model.exchange_coefficients is not None else 0))
                    if not children else 0) + join_read_bytes,
                'source_gets': source_gets + join_gets,
                **({'source_span_profile':source_span,'source_objects':source_objects,
                    'source_io_seconds':PHYSICAL.t_req*source_span['waves']+PHYSICAL.beta*source_span['critical_bytes']}
                   if source_span is not None else {}),
                'operator_input_rows': source_rows if not children else cpu_input_rows,
                **({'source_object_seconds':source_object_seconds,
                    'native_kernel_input_rows':native_prefix_rows if not children else 0}
                   if model.latency_coefficients is not None else {})}
            if source_span is not None:
                global_features['source_read_bytes'] = source_span['request_bytes']+join_read_bytes
        if transition_terms:
            cpu += transition_cpu
            resident += transition_memory
            seconds += (transition_cpu + transition_bytes / model.object_bytes_per_second
                        + transition_gets * model.object_request_seconds)
            if model.latency_coefficients is not None:
                seconds += transition_gets * model.latency_coefficients[0]
            if global_features:
                global_features['io_bytes'] += transition_bytes
                global_features['io_gets'] += transition_gets
                global_features['source_read_bytes'] += transition_bytes
                global_features['source_gets'] += transition_gets
        if stream and model.kernel_seconds is None:
            # Local Wiki whole/streaming calibration; keep the slower path
            # priced explicitly when it is needed for memory feasibility.
            seconds *= model.stream_merge_latency_factor
            cpu *= model.stream_merge_latency_factor
        priced_node = price_tier({
                "node": node.node,
                "predicted_rows": rows,
                "predicted_bytes": output,
                "predicted_seconds": seconds,
                "predicted_memory_bytes": resident,
                "predicted_cpu_seconds": cpu,
                "support_items": support_items,
                **({'transition_terms': transition_terms} if transition_terms else {}),
                **({'carrier_bounds_mode': 'metadata',
                    'carrier_bound_supported': shapes is not None and shapes[0] is not None}
                   if bounds is not None else {}),
                **({'carrier_active_rows_upper': carrier_active_upper}
                   if carrier_active_upper is not None else {}),
                **({'predicted_primary_source_bytes': source_profile.get('source_bytes', incoming),
                    'input_layout_form': source_profile.get('layout_form', 'interval')}
                   if not children and profile.get('source_descriptors') else {}),
                **({'selected_input_form': source_profile['selected_form'],
                    'physical_source_sha256': source_profile['physical_source_sha256']}
                   if 'selected_form' in source_profile else {}),
                **({'selected_join_forms': source_profile['selected_join_forms']}
                   if source_profile.get('selected_join_forms') else {}),
                "memory_components": {
                    "runtime": model.base_memory_bytes,
                    "input_buffers": input_memory,
                    "output_buffers": output * 3 * (model.memory_coefficients[1] if model.memory_coefficients else 1),
                    "source_workspace": source_workspace,
                    "join_workspace": join_memory,
                    **({'transition_workspace': transition_memory} if transition_terms else {}),
                    **({'source_materialization': source_load_memory} if source_load else {}),
                    **({'source_event_state_buffers': source_event_state_memory} if event_state_rows is not None else {}),
                    **({'observed_process_floor_padding': floor_padding} if floor_padding else {}),
                },
                "input_memory_mode": 'ordered_change_batches' if stream else 'resident_inputs',
                **({'observer_completion': observer_work} if observer_work is not None else {}),
                "derived_join_stages": derived_stages,
                **({'memory_features': memory_features} if memory_features else {}),
                **source_load,
                **global_features,
                **({'cpu_cardinality_source': observation.get('provenance', 'supplied physical-work statistics')}
                   if observation else {}),
                **({'cpu_cardinality_source': 'supplied source-query CPU fallback for unmatched work'}
                   if cpu_fallback is not None else {}),
                **({'memory_floor_source': memory_floor_source} if memory_floor_source else {}),
                **({'predicted_join_read_bytes': join_read_bytes, 'predicted_join_gets': join_gets}
                   if model.memory_tiers_mb is not None else {}),
            }, model)
        if model.exchange_coefficients is not None:
            outgoing = not local_exchange and (node is not plan or output_exchange)
            decoded = [0., 0., 0.]
            if not local_exchange:
                decoded[DECODER_KINDS.index(decoder_kind(node, compilation=compilation))] = sum(c['rows'] + c.get('support_items', 0) for c in children)
                decoded[2] += sum(side_rows.get(at, 0) for at in reads)
            priced_node = price_exchange(priced_node, model,
                read_bytes=exchange_incoming if not local_exchange else 0,
                write_bytes=output if outgoing else 0,
                serialized_rows=rows + support_items if outgoing else 0, decoded_rows=decoded,
                witness_read_bytes=witness_bytes if not local_exchange else 0)
            priced_node.update(carrier_row_bytes=width + (16 if temporal else 8),
                read_only_leaf=not children and node.interface.prefix == 0
                    and all(a.rule == 'READ' for a in node.actions),
                source_input_rows=source_rows)
        invocations.append(priced_node)
        seconds = priced_node['predicted_seconds']
        critical = max((c["critical"] for c in children), default=0) + seconds
        return {
            "rows": rows,
            "bytes": output,
            "critical": critical,
            "support_items": support_items,
        }

    root = visit(plan)
    seconds = max(
        root["critical"],
        sum(n["predicted_seconds"] for n in invocations) / model.concurrency,
    )
    # Earlier rounds finish before this plan starts; their tasks come first.
    invocations = [
        {**n, "witness_gate": at,
         **({'node_id': f"witness{at}/" + n.get('node_id', n['node'])} if model.memory_tiers_mb else {})}
        for at, priced in earlier for n in priced["invocations"]
    ] + invocations
    seconds += sum(priced["predicted_seconds"] for _, priced in earlier)
    peak = max(invocations, key=lambda n: n['predicted_memory_bytes'])
    compute = sum(n['predicted_seconds'] for n in invocations) * model.memory_limit_bytes / 1024**3
    tiered = model.memory_tiers_mb is not None
    if tiered:
        compute = sum(n['predicted_seconds'] * n['memory_mb'] / 1024 for n in invocations)
    result = {
        "plan_id": plan.fingerprint,
        "predicted_seconds": seconds,
        "fits_memory": all(
            n.get('fits_tier', True) and n["predicted_memory_bytes"] <= model.memory_limit_bytes for n in invocations
        ),
        "invocations": invocations,
        "peak_node_memory_bytes": peak['predicted_memory_bytes'],
        "peak_node": peak['node'],
        "memory_limit_bytes": model.memory_limit_bytes,
        "predicted_compute_gb_seconds": compute,
        "predicted_total_usd": compute * model.compute_gb_second_usd + len(invocations) * model.invocation_usd,
        "cost_scope": "configured Lambda compute/request coefficients; excludes storage/barrier/control charges",
        **({'predicted_primary_source_read_bytes': sum(n.get('predicted_primary_source_bytes', 0) for n in invocations)}
           if profile.get('source_descriptors') else {}),
        "assumptions": "supplied cardinality estimates and byte counts; fixed calibration; memory fit and latency are predictions",
        **({'node_memory_mb': {n['node_id']: n['memory_mb'] for n in invocations},
            'memory_tiers_mb': list(model.memory_tiers_mb), 'memory_safety_factor': model.memory_safety_factor,
            'cpu_reference_memory_mb': 5120, 'cpu_scaling_alpha': model.cpu_scaling_alpha,
            'cpu_scaling_evidence': model.cpu_scaling_evidence,
            'latency_formula': 'fixed I/O + reference CPU * (5120/tier)^alpha; critical path/concurrency bound'} if tiered else {}),
    }
    if model.kernel_seconds is not None:
        exchanged = [n for n in invocations if n.get('witness_gate') is not None or n['node'] != plan.node]
        result.update(source_read_bytes=sum(n['source_read_bytes'] for n in invocations),
                      source_gets=sum(n['source_gets'] for n in invocations),
                      exchange_rows=sum(n['predicted_rows'] + n.get('support_items', 0) for n in exchanged),
                      exchange_bytes=sum(n['predicted_bytes'] for n in exchanged),
                      witness_rounds=sum(1 + p.get('witness_rounds', 0) for _, p in earlier),
                      task_count=len(invocations))
        if model.exchange_coefficients is not None:
            result.update(exchange_bytes=sum(n['exchange_read_bytes'] for n in invocations),
                exchange_write_bytes=sum(n['exchange_write_bytes'] for n in invocations),
                exchange_rows=sum(sum(n['exchange_decoded_rows']) for n in invocations),
                exchange_witness_read_bytes=sum(n['exchange_witness_read_bytes'] for n in invocations),
                exchange_scope='logical carrier bytes per consumer edge, including every witness read; writes reported separately',
                exchange_decoder_kinds=list(DECODER_KINDS))
        result['resource_vector'] = [result[k] for k in ('source_read_bytes', 'task_count',
            'exchange_rows', 'exchange_bytes', 'witness_rounds', 'peak_node_memory_bytes')]
    if not local_exchange:
        from .latency import add_latency_cost
        result = add_latency_cost(result, compilation, plan, model)
    result=add_control_cost(result, model)
    if model_terms:
        from .mechanism_model import apply_model_terms
        return apply_model_terms(result,model,enabled=True,inputs=model_term_inputs,parameters=model_term_parameters)
    return result


def price_model_term_nodes(result,model,inputs,parameters,*,correction=None):
    """Price endpoint work and range request waves over a frozen node ledger.

    Retain the original worker columns for tier/memory repricing and publish
    the new timing ledger separately. No observed worker time or query label
    participates in the calculation.
    """
    from .model_terms import nonnegative
    from .latency import dispatch_work
    nodes={n.get('node_id',n['node']):n for n in result['invocations']}
    if model.kernel_seconds is None:raise ValueError('Opt-in terms require the physical kernel work ledger')
    from dataclasses import replace
    _,stage_details=dispatch_work(inputs['groups'],nodes,
        replace(model,fused_root=inputs.get('fused_root',True)),inputs['dispatch'])
    fused={group[0] for group,detail in zip(inputs['groups'],stage_details) if detail['fused'] and inputs.get('fused_root',True)}
    continuation=inputs.get('pricing_features',{}).get('root_continuation',{}) if correction is not None else {}
    if continuation.get('guaranteed_in_place'):
        fused.add(continuation['root'])
    mechanism=None
    if model.mechanism_json:
        from .mechanism_model import constants
        mechanism=constants(model.mechanism_json)
    priced={}
    for name,node in nodes.items():
        work=inputs['node_work'].get(name,{})
        original=nonnegative(node['predicted_seconds'],'base worker seconds')
        memory=node['memory_mb']
        billing={}
        if name==continuation.get('root') and continuation.get('guaranteed_in_place'):
            memory=min(continuation['possible_physical_tiers'])
            billing=dict(billing_memory_mb=max(continuation['possible_physical_tiers']),
                requested_memory_mb=node['memory_mb'])
            original+=node.get('predicted_cpu_seconds',0)*((node['memory_mb']/memory)**model.cpu_scaling_alpha-1)
        scale=(5120/memory)**model.cpu_scaling_alpha
        gate_s=model.kernel_seconds[1]
        request_s=model.object_request_seconds
        if mechanism:
            tier=str(node['memory_mb']);parts=node['mechanism_parts']
            original-=sum(parts.get(k,0) for k in ('task_fixed_s','invocation_frontend_s'))
            scale=1/mechanism['m2']['gate_at']['cpu_share'][tier]
            gate_s=mechanism['m2']['gate_at']['reference_row_s']
            request_s=mechanism['m3'][tier]['get_range']['latency_s']
        old_at=new_at=endpoint=0.;aggregate=work.get('aggregate')
        if aggregate is not None:
            if aggregate not in parameters.endpoint:raise ValueError('Unknown endpoint kernel family')
            count=nonnegative(work['input_rows'],'planned kernel input rows')
            endpoints=nonnegative(work['endpoint_rows'],'planned endpoints')
            coeff=parameters.endpoint[aggregate]
            # Select/map work shares the old gate/at family. Reassign the at
            # input pass only; leave other prefix work in its original block.
            old_at=min(count,node['kernel_rows'][1])*gate_s*scale
            endpoint=endpoints*coeff['endpoint_s_per_row']*scale
            new_at=count*coeff['input_s_per_row']*scale+endpoint
        objects=nonnegative(work.get('source_objects',node.get('source_gets',0)),'source objects')
        requests=nonnegative(work.get('source_http_gets',objects),'source HTTP requests')
        waves=nonnegative(work.get('source_request_waves',objects),'source request waves')
        baseline=nonnegative(work.get('source_baseline_request_waves',objects),'prepriced source request waves')
        if requests<objects or waves<objects or waves>requests:raise ValueError('Inconsistent source request geometry')
        if baseline<objects or baseline>requests:raise ValueError('Inconsistent prepriced source request geometry')
        request_delta=(waves-baseline)*request_s
        worker=nonnegative(original-old_at+new_at+request_delta,'repriced worker seconds')
        extra={}
        if correction is not None:
            from math import ceil
            from .model_terms_correction import PricingCorrection,correction_seconds
            if not isinstance(correction,PricingCorrection):raise ValueError('Typed pricing correction required')
            extra=correction_seconds(node,result,inputs,correction,scale=scale,fused=name in fused)
            # Ordinary columnar reducers call read_tables/read_messages with
            # eight workers, fetching one header and payload per reference.
            # Legacy raw/physical ledgers already carry their request waves.
            if not node.get('object_io') and not node.get('source_gets',0):
                refs=node.get('io_gets',0)
                extra['ordinary_read_wave_delta_seconds']=(2*ceil(refs/model.exchange_read_parallelism)-refs)*model.object_request_seconds
            worker+=sum(v for k,v in extra.items() if k.endswith('_seconds'))
        graph_load=0. if name in fused else inputs['graph_json_bytes']*parameters.graph_load_per_byte_s
        tail=0. if name in fused else parameters.task_boundary_s
        handler=worker+graph_load+parameters.handoff_s
        priced[name]=dict(node_id=name,memory_mb=memory,base_worker_seconds=original,**extra,**billing,
            worker_seconds=handler,kernel_worker_seconds=worker,slot_seconds=handler+tail,
            graph_load_seconds=graph_load,handoff_seconds=parameters.handoff_s,post_handler_seconds=tail,
            endpoint_seconds=endpoint,old_at_seconds=old_at,new_at_seconds=new_at,
            endpoint_input_rows=work.get('input_rows',0),endpoint_rows=work.get('endpoint_rows',0),
            endpoint_aggregate=aggregate,range_request_extra_seconds=request_delta,
            source_http_gets=requests,source_request_waves=waves,source_objects=objects,
            source_baseline_request_waves=baseline,
            geometry_complete=work.get('geometry_complete',False),fused=name in fused,
            cpu_scale=scale)
    return priced


def select(compilation, profile, model=CostModel(), *, objective='latency', plans=None):
    from .selection import Candidate, select_candidates, NoFeasiblePlan
    candidates = [Candidate('layout', compilation, {}, p, estimate(compilation, p, profile, model),
                            profile=profile, model=model)
                  for p in (compilation.plans if plans is None else plans)]
    chosen, report = select_candidates(candidates, objective=objective, memory_limit_bytes=model.memory_limit_bytes)
    if chosen is None:
        raise NoFeasiblePlan(
            "No generated plan fits the supplied memory model; change ownership or memory capacity", report
        )
    return chosen.plan, report


def input_profile(compilation, *, rows=None, sources=None, inputs=None):
    """Conservative metadata defaults; callers may supply calibrated statistics.

    Exact small reference rows expose keys/groups/endpoints. Native metadata
    lacks those distributions, so defaults are visible upper estimates, not a
    sampled distribution or a promise that execution will fit the prediction.
    """
    if rows is not None:
        return {'records': len(rows), 'keys': len({r.key for r in rows}),
                'groups': len({r.group for r in rows}),
                'endpoints': len({t for r in rows for t in (r.start, r.end)}),
                'join_input_rows': sum(len(v) for v in (inputs or {}).values()),
                'profile_origin': 'exact reference input cardinalities'}
    from .input_form_planning import has_form_metadata
    nodes = {}
    for name, source in (sources or {}).items():
        objects = [*source.get('carry_sources', ()), source]
        count = source.get('rows_before_admission')
        if count is None or any('bytes' not in obj for obj in objects):
            raise ValueError('Native execution needs an explicit profile or row/byte source metadata')
        nodes[name] = {'records': count, 'source_bytes': sum(obj['bytes'] for obj in objects),
                       'join_input_rows': join_input_rows(source)}
    records = sum(n['records'] for n in nodes.values())
    return {'records': records, 'keys': compilation.layout.entity_count or records,
            'groups': records, 'endpoints': 2 * records + 2, 'source_nodes': nodes,
            'source_bytes': sum(n['source_bytes'] for n in nodes.values()),
            **({'source_descriptors': sources} if any(has_form_metadata(s) for s in (sources or {}).values()) else {}),
            'join_input_rows': sum(n['join_input_rows'] for n in nodes.values()),
            'profile_origin': 'conservative native metadata; supply group/key/endpoint estimates to tighten'}
