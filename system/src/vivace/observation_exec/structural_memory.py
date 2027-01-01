"""Estimate worker memory from row bounds and empirical per-row memory costs."""
from dataclasses import replace
from math import isfinite

from .carrier_bounds import Shape, aggregate_shape, group_count, source_shape, union
from .input_form_planning import selected_binding
from .source_memory import footprint, structural_input

MIB = 1024**2
RUNTIME_BYTES = 272 * MIB
# Measured workspace in bytes per row for the four operations in Section 5.1.
KERNEL_BYTES = dict(read_decode=128, merge=390, timeline_cleanup=281, encode=150)
# Input buffers are accounted for separately.
# The row limit is enforced by the reader. These byte coefficients remain
# empirical; deriving a row limit does not confer a strict allocator RSS grade.
CHUNK_WORKSPACE_BYTES = dict(select=256, map=256, extend=256, project=256,
                            at=512, fold=384, gate=320, rank=8256, reduce=448,
                            coalesce=384)


def chunk_memory_contract(memory_mb, operator_kinds, *, max_chunk_rows=None):
    """Reserve runtime/I/O/state space before choosing a bounded input batch.

    Account for the at kernel's two endpoint rows and their merge/cleanup.
    Half the remaining envelope is reserved for state; the state cap leaves
    space for old state, incoming run and merged state to coexist. A requested
    row target may only lower the tier-derived bound.
    """
    from .algebra import NotAdmitted
    from .streaming_io import PEAK_BUFFER_BYTES
    if type(memory_mb) is not int or memory_mb <= 0:
        raise NotAdmitted('CHUNK_OPTIONS', 'Positive integer memory_mb required')
    if max_chunk_rows is not None and (type(max_chunk_rows) is not int or max_chunk_rows < 1):
        raise NotAdmitted('CHUNK_OPTIONS', 'Positive max_chunk_rows required')
    kinds = list(operator_kinds)
    if any(kind not in CHUNK_WORKSPACE_BYTES for kind in kinds):
        raise NotAdmitted('CHUNK_OPTIONS', 'Missing chunk workspace coefficient')
    coefficient = KERNEL_BYTES['read_decode'] + sum(CHUNK_WORKSPACE_BYTES[k] for k in kinds)
    if 'at' in kinds:
        coefficient += 2 * (KERNEL_BYTES['merge'] + KERNEL_BYTES['timeline_cleanup'])
    else:
        coefficient += KERNEL_BYTES['merge'] + KERNEL_BYTES['timeline_cleanup']
    coefficient += KERNEL_BYTES['encode']
    # Integer arithmetic makes the 1.25 safety factor reproducible.
    available = memory_mb * MIB * 4 // 5 - RUNTIME_BYTES - PEAK_BUFFER_BYTES
    input_budget = available // 2
    derived_rows = input_budget // coefficient
    if derived_rows < 1:
        raise NotAdmitted('CHUNK_ROWS', 'Tier has no room for an input chunk after runtime/I/O reserves')
    return dict(max_chunk_rows=min(derived_rows, max_chunk_rows or 131072),
                tier_chunk_rows=derived_rows, memory_mb=memory_mb,
                input_bytes_per_row=coefficient, input_budget_bytes=input_budget,
                max_state_bytes=(available - input_budget) // 3,
                runtime_bytes=RUNTIME_BYTES, io_reserve_bytes=PEAK_BUFFER_BYTES,
                basis='enforced_batch_rows_with_empirical_M2_workspace_bytes')
M1 = 'supplement/planning.tex'
FORMULAS = {
    'select': ('N', 'planner.py:_compile_trees/POINTWISE'),
    'map': ('N; value width requires a separate contract', 'planner.py:_compile_trees/POINTWISE'),
    'extend': ('N; value width requires a separate contract', 'planner.py:_compile_trees/POINTWISE'),
    'project': ('N', 'planner.py:_compile_trees/POINTWISE'),
    'at': ('min(2*N+G, grouped endpoints+2*G)', 'carrier_bounds.py:aggregate_shape; kernels.py:merge_partial'),
    'fold': ('G states; support windows <= 2*N+G separately', 'carrier_bounds.py:aggregate_shape; fold_merge.py:try_fold_merge'),
    'reduce': ('G states', 'carrier_bounds.py:aggregate_shape; algebra.py:AGGREGATES'),
    'gate': ('N deferred rows + <=G witness identities', 'planner.py:_compile_trees/DEFER; kernels.py:merge_witnesses'),
    'rank': ('k for values; k*(E+2) for timelines', 'kernels.py:rank_rows; carrier_bounds.py:Bounds.prefixes'),
    'transition': ('<=N events; previous payload and scan counted separately', 'transitions.py:raw_left_limits; metadata_bounds.py:transition_bound'),
    'aligned_join': ('min(L*R,L*A_R+R*A_L), only with immutable max_active', 'co_partition.py:certified_joins; carrier_bounds.py:join_shape'),
    'lookup': ('unbounded: no quantified reference/result contract', 'algebra.py:infer; planner.py:_compile_trees'),
}


def _sum(values):
    values = list(values)
    return None if any(v is None for v in values) else sum(values)


def _scoped(plan, scope):
    """Name witness nodes without importing the execution adapter."""
    return replace(plan, node=scope + plan.node, children=tuple(_scoped(c, scope) for c in plan.children))


class _Derivation:
    def __init__(self, candidate, measured_widths, side_inputs=None, source_shapes=None):
        self.candidate = candidate
        self.comp = candidate.compilation
        self.query = self.comp.query
        profile = candidate.profile or {}
        self.statistics = profile.get('carrier_statistics') or profile.get('physical_statistics', {})
        self.width_registry = profile.get('storage_descriptors', {})
        self.measured_widths = measured_widths
        self.side_inputs = side_inputs or {}
        from vivace.planner_v5.value_histogram import SourceBounds
        self.value_bounds = SourceBounds(profile.get('value_histograms'))
        self.predicate_evidence = {}
        self.source_shapes = source_shapes if source_shapes is not None else {}
        self.scopes, self.footers, self.nodes = {}, {}, {}
        self.scope_evidence = {}
        self.tiles = {t.name:t for t in self.comp.layout.tiles}
        self.owned_tiles = {}

    def owned(self, node):
        if node.node not in self.owned_tiles:
            names = node.sources or tuple(dict.fromkeys(t.name for child in node.children for t in self.owned(child)))
            self.owned_tiles[node.node] = tuple(self.tiles[n] for n in names)
        return self.owned_tiles[node.node]

    def binding(self, name, node):
        source = self.candidate.sources.get(name)
        return selected_binding(self.comp, source, node) if source is not None else None

    def footer(self, source, node, *, primary=True, object_descriptor=None, predicate_pruning=True):
        if source is None:
            return dict(input_rows=None, status='unbounded', reasons=['missing_source_binding'])
        columns = None
        if primary:
            from .leaf_batching import execution_source
            source = execution_source(self.comp, node, source)
            # Reuse only the reader projection, never the old row/byte proxy.
            columns = footprint(self.comp, node, {**source, 'rows_before_admission':0}, {}).get('source_loaded_columns')
        if source.get('prepared_events'):
            from .layout_events import read_form
            physical, _ = read_form(self.comp, node, source)
            if physical is not source:
                source, columns = physical, None
        from .native_range import selected_keys
        if source.get('schema_adapter') and (self.width_registry or source.get('storage_descriptor')):
            from .original_scd2 import physical_columns
            columns = physical_columns(source, columns or [])
        result = structural_input(source, columns=columns,
            keys=selected_keys(self.query) if primary and predicate_pruning else None,
            measured_widths=self.measured_widths, object_descriptor=object_descriptor)
        result = _certify_input_widths(result, source, object_descriptor or source, self.width_registry)
        if primary:
            from .leaf_batching import partial_contract
            contract = partial_contract(self.comp, node, source, result['input_rows'])
            result.update(batch_contract=contract, resident_rows_upper=contract['resident_rows'])
        return result

    def source_bound(self, source):
        """Reuse immutable raw shapes across nodes, predicates and memory tiers."""
        from .metadata_bounds import statistics_key
        key = (statistics_key(source), source.get('start'), source.get('end'),
               bool(source.get('carry_sources')), bool(source.get('row_group_range')), source.get('format'))
        if key not in self.source_shapes:
            self.source_shapes[key] = source_shape(source, self.statistics)
        return key, self.source_shapes[key]

    def scope(self, node, name=None):
        cache_key = (node.node, name)
        if cache_key in self.scopes:
            return self.scopes[cache_key]
        shapes, evidence = [], []
        for tile in self.owned(node):
            source = self.binding(tile.name, node if not node.children else None)
            if name is not None and source is not None:
                source = source.get('join_inputs', {}).get(name)
            if source is None:
                shapes.append(None)
                evidence.append(dict(binding=tile.name,operand=name or 'primary',basis='missing_binding'))
                continue
            if source.get('format') not in ('native_icp','native_scd2') or source.get('prepared_events'):
                shapes.append(None)
                evidence.append(dict(binding=tile.name,operand=name or 'primary',
                                     basis='unquantified_input_form',object_sha256=source.get('sha256')))
                continue
            key, shape = self.source_bound(source)
            basis = 'immutable_object_statistics'
            if shape is None:
                n = _sum([self.footer(source, node, primary=name is None)['input_rows'],
                          *(self.footer(source,node,primary=name is None,object_descriptor=previous)['input_rows']
                            for previous in source.get('carry_sources',()))])
                shape = None if n is None else Shape(n, 2*n, n, n, 2*n)
                basis = 'selected_footer_rows_conservative_logical_bound'
            shapes.append(shape)
            evidence.append(dict(binding=tile.name,operand=name or 'primary',basis=basis,
                object_sha256=source.get('sha256'),statistics_key=key[0],start=source.get('start'),end=source.get('end'),
                rows=shape.rows if shape else None,endpoints=shape.endpoints if shape else None,
                groups=shape.groups if shape else None,max_active=dict(shape.active) if shape else {}))
        result = union(shapes)
        self.scopes[cache_key] = result
        self.scope_evidence[cache_key] = evidence
        return result

    def selected_shape(self, node, shape, expression, position, excluded, projected):
        """Intersect declared value-bin rows with each binding's existing scope bound."""
        terms, applied = [], []
        evidence = self.scope_evidence[(node.node, None)]
        for tile, old in zip(self.owned(node), evidence):
            source = self.binding(tile.name, node if not node.children else None)
            bound = self.value_bounds.rows(source, expression, excluded, projected)
            previous = old.get('rows')
            if bound is not None:
                # Apply the object-wide value cap before summing carry objects.
                # A key range/window can have a tighter existing per-object cap.
                parts = []
                for obj in [source, *source.get('carry_sources', ())]:
                    effective = {**source, **obj}
                    effective.pop('carry_sources', None)
                    value_rows = self.value_bounds.rows(effective, expression, excluded, projected)
                    _, object_shape = self.source_bound(effective)
                    footer_rows = self.footer(source, node,
                        object_descriptor=obj if obj is not source else None)['input_rows']
                    caps = [value_rows, footer_rows, object_shape.rows if object_shape else None]
                    parts.append(min(n for n in caps if n is not None))
                bound = min(bound, sum(parts))
                bound = min(previous, bound) if previous is not None else bound
                applied.append(dict(binding=tile.name, rows_upper=bound,
                    object_sha256=source['sha256'],
                    carry_object_sha256=[s['sha256'] for s in source.get('carry_sources', ())]))
            terms.append(previous if bound is None else bound)
        total = _sum(terms)
        if not applied or total is None:
            return shape
        rows = min(shape.rows, total)
        self.predicate_evidence.setdefault(node.node, []).append(dict(
            position=position, input_rows_upper=shape.rows, output_rows_upper=rows,
            rule='min(existing_scope, sum(min(binding_scope, declared_value_bins)))',
            objects=applied))
        return replace(shape, rows=rows, endpoints=min(shape.endpoints, 2*rows),
                       keys=min(shape.keys, rows), groups=min(shape.groups, rows),
                       group_endpoints=min(shape.group_endpoints, 2*rows),
                       active=tuple((key, min(value, rows)) for key, value in shape.active),
                       starts=min(shape.starts, rows) if shape.starts is not None else None)

    def prefixes(self, node):
        shape = self.scope(node)
        result, reasons = [shape], []
        excluded, projected, source_rows = set(), None, True
        for at, op in enumerate(self.query.ops):
            if shape is None and op.kind in ('fold','reduce') and op.by == 'all':
                # One scalar state remains a one-row carrier even when its
                # producer's matching volume or numeric width is unknown.
                shape = Shape(1,0,1,1,0,temporal=False)
                source_rows = False
                result.append(shape)
                continue
            if shape is not None:
                if op.kind == 'select' and source_rows:
                    shape = self.selected_shape(node, shape, op.expression, at, excluded, projected)
                elif op.kind == 'map':
                    excluded.add('value')
                    # Mapping changes value equality; its old matching-key
                    # active count no longer bounds the mapped distribution.
                    shape = replace(shape,active=tuple((k,v) for k,v in shape.active if k!='value'))
                elif op.kind == 'extend':
                    assigned = {name for name,_ in op.assignments}
                    excluded.update(assigned)
                    shape = replace(shape,active=tuple((k,v) for k,v in shape.active if k not in assigned))
                elif op.kind == 'project':
                    projected = set(op.columns) if projected is None else projected & set(op.columns)
                elif op.kind in ('select', 'gate'):
                    pass
                elif op.kind in ('at', 'fold', 'reduce'):
                    shape = aggregate_shape(shape, op)
                elif op.kind == 'rank':
                    ep = shape.endpoints+2 if shape.temporal else 0
                    n = op.k * (ep if shape.temporal else 1)
                    shape = replace(shape, rows=n, endpoints=ep, group_endpoints=2*n,
                                    active=(), endpoint_cap=None)
                elif op.kind == 'transition':
                    shape = replace(shape, temporal=False, endpoints=0, active=(), endpoint_cap=None)
                elif op.kind == 'aligned_join':
                    from .carrier_bounds import join_shape
                    inp = next((i for i in self.query.inputs if i.name == op.columns[0]), None)
                    right = self.scope(node, op.columns[0])
                    if (op.aggregate or inp is None or inp.ops or inp.source or inp.kind != 'timeline'
                            or right is None or op.columns[1] not in dict(shape.active)
                            or op.columns[2] not in dict(right.active)
                            or any(type(v) is not int or v < 0 for v in (
                                dict(shape.active).get(op.columns[1]), dict(right.active).get(op.columns[2])))):
                        shape = None
                        reasons.append(f'operator:{at}:join_without_quantified_matching_contract')
                    else:
                        shape = join_shape(shape, right, *op.columns[1:4])
                else:
                    shape = None
                    reasons.append(f'operator:{at}:{op.kind}_without_numeric_bound')
            if op.kind not in ('select', 'project', 'map', 'extend', 'gate'):
                source_rows = False  # Aggregates/joins/lookup/transition change row or field lineage.
            result.append(shape)
        return result, reasons

    def visit(self, node, root=False):
        children = [self.visit(c) for c in node.children]
        shapes, operator_reasons = self.prefixes(node)
        widths = _certified_prefix_widths(self, node, shapes)
        def known_width(position):
            return widths is not None and widths[position] is not None
        inputs = []
        if not node.children:
            from .transitions import local_transition
            from .transition_readers import boundary_names
            transition = local_transition(node)
            for name in node.sources:
                source = self.binding(name, node)
                item = self.footer(source, node, predicate_pruning=not transition)
                inputs.append(dict(item, binding=name, operand='primary'))
                for previous in (source or {}).get('carry_sources', ()):
                    inputs.append(dict(self.footer(source, node, object_descriptor=previous,
                                                   predicate_pruning=not transition),
                                       binding=name, operand='carry'))
            for name in boundary_names(self.comp, node):
                tile = self.tiles[name]
                previous_node = replace(node,cells=tile.cells,sources=(name,),actions=())
                source = self.binding(name, previous_node)
                inputs.append(dict(self.footer(source,previous_node,predicate_pruning=False),
                                   binding=name,operand='transition_previous'))
                for previous in (source or {}).get('carry_sources',()):
                    inputs.append(dict(self.footer(source,previous_node,object_descriptor=previous,
                                                   predicate_pruning=False),
                                       binding=name,operand='transition_previous_carry'))
        join_names = {self.query.ops[a.at].columns[0] for a in node.actions
                      if a.rule in ('LIFT','COMPLETE') and self.query.ops[a.at].kind == 'aligned_join'}
        for name in join_names:
            for tile in self.owned(node):
                source = self.binding(tile.name, node)
                right = (source or {}).get('join_inputs', {}).get(name)
                inputs.append(dict(self.footer(right, node, primary=False),
                                   binding=tile.name, operand=name))
                for previous in (right or {}).get('carry_sources',()):
                    inputs.append(dict(self.footer(right,node,primary=False,object_descriptor=previous),
                                       binding=tile.name,operand=name+':carry'))
        received_witnesses = [self.side_inputs.get(a.at) for a in node.actions if a.rule == 'WITNESS']
        received = _sum([*(c['sent_rows'] for c in children),
                         *(w['output_rows'] if w else None for w in received_witnesses)])
        summary = node.interface.summary
        output_shape = shapes[node.interface.prefix]
        if summary:
            output_shape = shapes[summary.at+1]
        rows = output_shape.rows if output_shape else None
        support = 0
        if summary and summary.functional:
            before = shapes[summary.at]
            rows = group_count(before, self.query.ops[summary.at].by) if before else None
            if summary.functional.support == 'windows':
                support = None if before is None or rows is None else 2*before.rows+rows
        witnesses = _sum(group_count(shapes[i], self.query.ops[i].by) if shapes[i] else None
                         for i in node.interface.deferred)
        sent = _sum((rows, support, witnesses))
        completion, completion_outputs = 0, []
        initial = node.children[0].interface if node.children else None
        current = shapes[initial.prefix if initial else 0]
        if initial and initial.summary and not initial.summary.functional:
            current = shapes[initial.summary.at+1]
        for action in node.actions:
            after = current
            if action.rule == 'LIFT':
                after = shapes[action.summary.end if action.summary.functional else action.at+1]
            elif action.rule == 'FINALIZE':
                after = shapes[action.summary.end]
            elif action.rule in ('POINTWISE','COMPLETE','DEFER','WITNESS','TRANSITION'):
                after = shapes[action.at+1]
            if action.rule in ('FINALIZE','COMPLETE','APPLY','TRANSITION') and (current is None or current.temporal):
                before_rows = current.rows if current else None
                if action.rule == 'TRANSITION':
                    before_rows = _sum([before_rows, *(i['input_rows'] for i in inputs
                                                       if i['operand'].startswith('transition_previous'))])
                completion = received if children else before_rows
                completion_outputs.append(before_rows)
                if after is None or after.temporal:
                    completion_outputs.append(after.rows if after else None)
            current = after
        reasons = [r for i in inputs for r in i['reasons']]
        executed = {a.at for a in node.actions if a.rule in ('LIFT','COMPLETE')}
        reasons += [r for r in operator_reasons if int(r.split(':')[1]) in executed]
        reasons += [r for w in received_witnesses if w for r in w['wire_reasons']]
        wire_reasons = [r for c in children for r in c['wire_reasons']]
        if not children:
            wire_reasons = [r for i in inputs for r in i['reasons'] if 'width' in r]
        # Counts over finite rows fit int64 here. Other exact arithmetic needs
        # an explicit intermediate bit-width contract (M1's b parameter).
        count_value = bool(children) and all(c['count_value'] for c in children)
        for action in node.actions:
            if action.rule not in ('LIFT','COMPLETE','POINTWISE'):
                continue
            op = self.query.ops[action.at]
            if op.kind in ('at','fold','reduce'):
                safe_count = op.kind != 'fold' and op.aggregate in ('count','count_all')
                count_value = safe_count or count_value and op.aggregate in ('min','max')
                if safe_count and op.by == 'all':
                    wire_reasons = []
                if not count_value or shapes[action.at] is None or shapes[action.at].rows >= 2**63:
                    if not known_width(action.at+1):
                        wire_reasons.append('exact_numeric_intermediate_width_unbounded')
            elif op.kind in ('map','extend'):
                if not known_width(action.at+1):
                    wire_reasons.append('mapped_value_width_unbounded')
                count_value = False
        reasons += [r for c in children for r in c['wire_reasons']] + wire_reasons
        if rows is None:
            reasons += operator_reasons or ['input_form_or_output_row_bound_unquantified']
        if summary and summary.functional:
            wire_reasons.append('functional_numeric_coordinate_width_unbounded')
            reasons.append('functional_numeric_coordinate_width_unbounded')
        if any(w is None for w in received_witnesses):
            reasons.append('side_witness_tasks_require_separate_binding')
        if any(a.rule == 'TRANSITION' for a in node.actions):
            reasons.append('transition_payload_kernel_width_unquantified')
        final_timeline = rows if root and output_shape and output_shape.temporal else 0
        cleanup = [completion, *completion_outputs, final_timeline]
        row_terms = dict(input_rows=_sum(i['input_rows'] for i in inputs), received_rows=received,
            output_rows=rows, support_rows=support, witness_rows=witnesses, sent_rows=sent,
            completion_input_rows=completion,
            completion_timeline_rows=None if any(v is None for v in cleanup) else max(cleanup),
            final_output_rows=rows if root else 0,
            final_resident_timeline_rows=final_timeline)
        # Keep logical N for output bounds. Only the actual reader/consumer
        # contract can replace a materialized input by resident batch B.
        contracts = [i.get('batch_contract', {}) for i in inputs]
        partials = [c for c in contracts if c.get('partial_position') is not None]
        # stream_windows.execute deletes each decoded slice after consume() and
        # closes every object before PartialAccumulator.finish() completes the
        # node; only an enforced bounded reader gives that release order.
        released = bool(contracts) and all(c.get('batch_enforced') and c.get('partial_position') is not None
                                           for c in contracts)
        resident = _sum(i.get('resident_rows_upper', i['input_rows']) for i in inputs)
        execution_rows = dict(read_decode=resident)
        batch_position = min((c['partial_position'] for c in partials), default=None)
        batch_kernel = max((c['kernel_rows'] for c in partials), default=None)
        event_terms = []
        from .leaf_batching import LINEAR_EVENT_AGGREGATES, event_state_row_bytes
        for action in node.actions:
            if action.rule != 'LIFT' or action.summary.functional:
                continue
            op = self.query.ops[action.at]
            if op.kind != 'at' or op.aggregate not in LINEAR_EVENT_AGGREGATES:
                continue
            before = shapes[action.at]
            n = before.rows if before else None
            b = (batch_kernel if n is None else min(n, batch_kernel)) if action.at == batch_position else n
            # Source shape uses immutable endpoint histograms when available,
            # otherwise the selected footer's two-events-per-row bound.
            endpoint = None if before is None else (before.endpoints if op.by == 'all' else before.group_endpoints)
            e = None if n is None or endpoint is None else min(2*n, endpoint)+(2 if op.by == 'all' else 0)
            event_terms.append(dict(position=action.at, input_rows_upper=n, kernel_rows_upper=b,
                raw_event_rows_upper=None if b is None else 2*b, retained_event_rows_upper=e,
                retained_event_row_bytes=event_state_row_bytes(self.comp,action),
                final_output_rows_upper=rows))
        if event_terms:
            execution_rows['merge'] = _sum([received, *(t['raw_event_rows_upper'] for t in event_terms),
                                            *(t['retained_event_rows_upper'] for t in event_terms)])
        completion_term = None
        if children and not event_terms and not inputs:
            from . import partial_completion_memory as completion_memory
            item, declined = completion_memory.shape(self.comp, node)
            if item is not None:
                sent_rows = [c['sent_rows'] for c in children]
                completion_term = completion_memory.phases(
                    item, received_rows=received,
                    largest_child_rows=None if any(v is None for v in sent_rows) else max(sent_rows),
                    count_coordinates=all(c['count_value'] for c in children))
                if completion_term is not None:
                    completion_term = {**item, **completion_term}
        result = dict(node=node.node, role='root' if root else 'reducer' if children else 'leaf',
            **row_terms, inputs=inputs, children=[c.node for c in node.children],
            execution_kernel_rows=execution_rows, event_terms=event_terms,
            **({'input_released_before_completion': True} if event_terms and released else {}),
            **({'partial_completion': completion_term} if completion_term else {}),
            wire_reasons=sorted(set(wire_reasons)), count_value=count_value,
            actions=[dict(rule=a.rule,position=a.at) for a in node.actions],
            source_bounds=[r for (owner,_),values in self.scope_evidence.items() if owner==node.node for r in values],
            status='unbounded' if reasons else 'bounded', reasons=sorted(set(reasons)),
            formulas=[dict(position=i, operator=op.kind, formula=FORMULAS[op.kind][0],
                           source=M1, certificate=FORMULAS[op.kind][1],
                           input_rows_upper=shapes[i].rows if shapes[i] else None,
                           **({'workspace_input_rows_upper':batch_kernel}
                              if batch_position is not None and i <= batch_position else {}),
                           aggregate=op.aggregate,
                           rows_upper=shapes[i+1].rows if shapes[i+1] else None,
                           row_bound_status='bounded' if shapes[i+1] else 'unbounded')
                      for i, op in enumerate(self.query.ops[:node.interface.prefix])])
        if widths is not None:
            position = summary.at+1 if summary else node.interface.prefix
            wire = widths[position]
            if summary and summary.functional:
                wire = None  # Functional coordinates retain their separate obligation.
            payload = wire['encoded_row_bytes_upper'] if wire else None
            if payload is not None and (support or witnesses):
                payload = max(payload,widths[0]['encoded_row_bytes_upper'])
            incoming = [c.get('certified_wire_row_bytes') for c in children]
            incoming += [w.get('certified_wire_row_bytes') if w else None for w in received_witnesses]
            incoming_width = max(incoming,default=0) if all(w is not None for w in incoming) else None
            current_position = node.children[0].interface.prefix if node.children else 0
            if initial and initial.summary and not initial.summary.functional:
                current_position = initial.summary.at+1
            completion_positions = []
            for action in node.actions:
                after_position = current_position
                if action.rule == 'LIFT':
                    after_position = action.summary.end if action.summary.functional else action.at+1
                elif action.rule == 'FINALIZE':
                    after_position = action.summary.end
                elif action.rule in ('POINTWISE','COMPLETE','DEFER','WITNESS','TRANSITION'):
                    after_position = action.at+1
                if action.rule in ('FINALIZE','COMPLETE','APPLY','TRANSITION'):
                    completion_positions.extend((current_position,after_position))
                current_position = after_position
            if final_timeline:
                completion_positions.append(position)
            prefix_width = [widths[i]['encoded_row_bytes_upper'] if widths[i] else None for i in completion_positions]
            cleanup_width = max(prefix_width,default=0) if all(w is not None for w in prefix_width) else None
            multiply = lambda rows,width: 0 if rows == 0 else None if rows is None or width is None else rows*width
            def input_bytes(item):
                value = multiply(item.get('resident_rows_upper', item['input_rows']),item.get('row_width_bytes'))
                return None if value is None else value+item.get('certified_bitmap_rounding_bytes',0)
            input_payload = _sum(input_bytes(i) for i in inputs)
            payloads = dict(read_decode=input_payload, merge=multiply(received,incoming_width),
                            encode=multiply(sent,payload), timeline_cleanup=multiply(row_terms['completion_timeline_rows'],cleanup_width))
            result.update(width_source='certified_width', certified_wire_row_bytes=payload,
                          certified_numeric_domain=wire['numeric'] if wire else None,
                          certified_kernel_payload_bytes=payloads)
            if any(v is None for v in payloads.values()):
                result['status']='unbounded'
                result['reasons']=sorted(set(result['reasons']+['certified_payload_propagation_unbounded']))
        if node.node in self.predicate_evidence:
            result['predicate_row_bounds'] = self.predicate_evidence[node.node]
        self.nodes[node.node] = result
        return result


def derive_quantities(candidate, *, measured_widths=None, _source_shapes=None):
    """Return per-node structural rows; final resident output is separate.

    Missing footers, widths and numeric contracts remain explicit. Optional
    measured string widths never change a structural status to bounded.
    """
    if candidate.execution.get('exchange_time'):
        return dict(status='unbounded', reasons=['time_exchange_transport_contract_unquantified'], nodes={})
    if candidate.execution.get('exchange_key'):
        # Admitted by its metadata bounds (bucket_exchange.admit).
        return dict(status='unbounded', reasons=['time_to_key_bound_admission'], nodes={})
    if candidate.compilation is None:
        return dict(status='unbounded', reasons=['missing_compilation'], nodes={})
    if (candidate.compilation.analysis.ignore_completion
            or candidate.plan.fingerprint not in {p.fingerprint for p in candidate.compilation.plans}):
        return dict(status='unbounded', reasons=['missing_completion_certificate'], nodes={})
    from .side_witness import round_plans
    from .planner import refine_source_bundle
    nodes = {}
    source_shapes = {} if _source_shapes is None else _source_shapes
    for scope, comp, plan, side_roots in reversed(list(round_plans(candidate.compilation, candidate.plan))):
        plan = _scoped(plan, scope) if scope else plan
        derivation = _Derivation(replace(candidate, compilation=comp), measured_widths,
                                 {int(i):nodes.get(name) for i,name in side_roots.items()}, source_shapes)
        derivation.visit(plan, root=not scope)
        stack = [plan]
        while stack:
            node = stack.pop(); stack.extend(node.children)
            if (node.children or len(node.sources) <= 1
                    or any(candidate.sources.get(s,{}).get('format') not in ('native_icp','native_scd2')
                           for s in node.sources)):
                continue
            internal = refine_source_bundle(comp, node)
            inside = _Derivation(replace(candidate, compilation=comp), measured_widths,
                                 derivation.side_inputs, source_shapes)
            inside.visit(internal, root=not scope and node.node == plan.node)
            old = derivation.nodes[node.node]
            # serial_worker_chain stores each completed output in a local file.
            # Only the current stage's tables and payloads are resident; its
            # reducer still charges every child it actually decodes together.
            from .source_memory import bundle_memory_lifetime
            lifetime = bundle_memory_lifetime(comp, node)
            combined = ((serial_bundle_envelope if lifetime == 'serial_columnar_local_spill' else physical_envelope)
                        ({'nodes':inside.nodes}, list(inside.nodes)))
            derivation.nodes[node.node] = {**old, 'internal_nodes':inside.nodes,
                'internal_kernel_rows':combined['rows_by_kernel'],
                'native_bundle_execution':'serial_columnar_local_spill',
                'bundle_memory_lifetime':lifetime,
                'internal_memory_peak_nodes':combined.get('peak_nodes',combined['nodes']),
                'status':combined['status'], 'reasons':combined['reasons']}
            if 'certified_kernel_payload_bytes' in combined:
                derivation.nodes[node.node]['certified_kernel_payload_bytes'] = combined['certified_kernel_payload_bytes']
            if combined.get('columnar_completion_bytes'):
                # The bundle's internal reducer completes columnar partials.
                derivation.nodes[node.node]['internal_columnar_completion_bytes'] = combined['columnar_completion_bytes']
        nodes.update(derivation.nodes)
    return dict(nodes=nodes, runtime_bytes=RUNTIME_BYTES,
                byte_constants=dict(KERNEL_BYTES), byte_basis='empirical_M3_kernel_coefficients',
                allocator_rss_bound='unknown; opaque workspace and I/O concurrency are empirical',
                final_output_contract='materialized_resident_object')


def serial_bundle_envelope(quantities, names):
    """Peak internal stage of the vectorized native bundle's local spill path.

Keep each stage's complete decode/merge/cleanup/encode payload. Intermediate
files are durable references between calls; the final materialized carrier
is already charged by the internal root. Unknown stages remain unbounded.
"""
    envelopes = [physical_envelope(quantities, [name]) for name in names]
    peak = max(envelopes, key=lambda e:e['diagnostic_bytes'] if e['diagnostic_bytes'] is not None else float('inf'))
    reasons = sorted({reason for envelope in envelopes for reason in envelope['reasons']})
    diagnostic = None if any(e['diagnostic_bytes'] is None for e in envelopes) else peak['diagnostic_bytes']
    return {**peak, 'nodes':list(names), 'peak_nodes':peak['nodes'],
            'status':'unbounded' if reasons else 'bounded', 'reasons':reasons,
            'diagnostic_bytes':diagnostic, 'predicted_bytes':None if reasons else diagnostic,
            'lifetime_rule':'max_serial_local_spill_stage'}


def workspace_envelope(quantities, names, constants, *, retain_fused=True):
    """Empirical input workspace; serial stages may retain allocator arenas.

    Constants are global bytes/input row keyed by operator kind. Join workspace
    also charges the certified candidate/output bound. Missing contracts stay
    unknown. Archived quantities use the preceding prefix's conservative rows.
    """
    for kind, value in constants.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
            raise ValueError('Workspace constants must be finite nonnegative bytes per row')
    stages, reasons = [], []
    for name in dict.fromkeys(names):
        node = quantities['nodes'].get(name)
        if node is None:
            reasons.append('workspace_missing_node'); continue
        if node.get('internal_nodes'):
            if node.get('bundle_memory_lifetime') == 'serial_columnar_local_spill':
                nested = workspace_envelope({'nodes':node['internal_nodes']}, node['internal_nodes'],
                                            constants, retain_fused=False)
                reasons.extend(nested['reasons'])
                stages.append(dict(node=name,terms=[],bytes=nested['diagnostic_bytes'],
                                   internal_stages=nested['stages'],lifetime_rule='max_serial_local_spill_stage'))
                continue
            nested = workspace_envelope({'nodes':node['internal_nodes']}, node['internal_nodes'],
                                        constants, retain_fused=retain_fused)
            reasons.extend(nested['reasons']); stages.extend(nested['stages']); continue
        formulas = {f['position']:f for f in node.get('formulas', [])}
        executed = {a['position'] for a in node.get('actions', [])
                    if a['rule'] in ('POINTWISE','LIFT','COMPLETE','TRANSITION','DEFER','WITNESS')}
        terms = []
        for position in sorted(executed):
            f = formulas.get(position)
            if f is None:
                reasons.append('workspace_missing_operator_contract'); continue
            kind = f['operator']
            if kind not in constants:
                reasons.append('workspace_missing_constant:'+kind); continue
            rows = f.get('workspace_input_rows_upper', f.get('input_rows_upper', formulas.get(position-1, {}).get('rows_upper',
                         node['received_rows'] if node.get('children') else node['input_rows'])))
            if kind == 'aligned_join':
                right_rows = _sum(i['input_rows'] for i in node.get('inputs', [])
                                  if i.get('operand') not in ('primary','carry')
                                  and not i.get('operand', '').startswith('transition_previous'))
                rows = _sum([rows, right_rows, f.get('rows_upper')])
            if rows is None:
                reasons.append('workspace_unknown_input_rows:'+kind); continue
            terms.append(dict(operator=kind, position=position, input_rows=rows,
                              bytes=rows*constants[kind]))
        cleanup = node.get('completion_timeline_rows')
        if 'coalesce' in constants:
            if cleanup is None:
                reasons.append('workspace_unknown_coalesce_rows')
            elif cleanup:
                terms.append(dict(operator='coalesce', position=None, input_rows=cleanup,
                                  bytes=cleanup*constants['coalesce']))
        stages.append(dict(node=name, terms=terms, bytes=max((t['bytes'] for t in terms), default=0)))
    total = (sum(s['bytes'] for s in stages) if retain_fused else
             max((s['bytes'] for s in stages), default=0))
    return dict(bytes=None if reasons else total, diagnostic_bytes=total,
                stages=stages, reasons=sorted(set(reasons)),
                lifetime_rule='sum_stage_workspace_allocator_retention' if retain_fused else 'max_stage_workspace',
                basis='empirical_global_input_row_coefficients; allocator RSS guarantee unknown')


def _physical_live_groups(names, graph):
    """Possible retained chains, separated only by verified pacing commits.

    A REPORT does not identify which paced task closed the stage. Keep every
    possible closing task with the fused suffix, then take their maximum.
    Missing/inconsistent graph evidence keeps the conservative retained sum.
    """
    from .algebra import NotAdmitted
    from .dispatch_pacing import plan
    retained = [names]
    if len(names) < 2 or not isinstance(graph.get('dispatch_pacing'), dict):
        return retained
    if graph.get('dispatch', 'invoke') != 'invoke':
        return retained
    try:
        stages = sorted(graph['stages'])
        locations = {n['node']: i for i, s in enumerate(stages) for n in graph['stages'][s]}
        selected = sorted({locations[n] for n in names})
        first = selected[0]
        serial = [n for n in names if locations[n] == first]
        if len(serial) < 2 or selected != list(range(first, selected[-1]+1)):
            return retained
        tier = graph['node_memory_mb'][serial[0]]
        if any(graph['node_memory_mb'][n] != tier for n in serial):
            return retained
        paced = plan(graph, stages[first]).get(int(tier))
        if not paced or type(paced[1]) is not int or paced[1] < 1 or not set(serial) <= set(paced[0]):
            return retained
        suffix = []
        for level in selected[1:]:
            nodes = graph['stages'][stages[level]]
            if len(nodes) != 1 or nodes[0]['node'] not in names:
                return retained
            name = nodes[0]['node']
            next_tier = graph['node_memory_mb'][name]
            root_continuation = (graph.get('root_continuation') is True and
                                 level == len(stages)-1 and name == graph.get('root') and
                                 next_tier <= tier)
            fused = graph.get('fused_root', True) and not graph.get('root_continuation') and next_tier == tier
            if not (root_continuation or fused):
                return retained
            suffix.append(name)
        return [tuple([n, *suffix]) for n in serial]
    except (KeyError, TypeError, ValueError, NotAdmitted):
        return retained


def physical_envelope(quantities, names, *, workspace_constants=None, retain_fused_workspace=True,
                      graph=None):
    """One runtime floor plus the maximum live working set in an invocation.

    Graph-confirmed pacing commits release each preceding task before claiming
    its successor. Fused stages retain their earlier task envelopes. Without
    graph evidence, callers keep the established conservative retained sum.
    Row/payload/workspace fields describe the peak chain, not per-term maxima;
    unknown contracts in any chain remain unbounded. Allocator RSS is empirical.
    """
    names = tuple(dict.fromkeys(names))
    options = dict(workspace_constants=workspace_constants, retain_fused_workspace=retain_fused_workspace)
    if graph is None:
        return _retained_envelope(quantities, names, **options)
    groups = _physical_live_groups(names, graph)
    envelopes = [_retained_envelope(quantities, group, **options) for group in groups]
    peak = max(envelopes, key=lambda e: e['diagnostic_bytes'] if e['diagnostic_bytes'] is not None else -1)
    reasons = sorted({r for e in envelopes for r in e['reasons']})
    diagnostic = None if any(e['diagnostic_bytes'] is None for e in envelopes) else peak['diagnostic_bytes']
    return {**peak, 'nodes': list(names), 'peak_nodes': peak['nodes'],
            'live_groups': [list(group) for group in groups],
            'lifetime_rule': 'max_paced_task_or_fused_chain' if len(groups) > 1 else 'retained_sum',
            'status': 'unbounded' if reasons else 'bounded', 'reasons': reasons,
            'diagnostic_bytes': diagnostic, 'predicted_bytes': None if reasons else diagnostic}


def _retained_envelope(quantities, names, *, workspace_constants=None, retain_fused_workspace=True):
    """Sum live task envelopes in one retained chain, charging runtime once.

    This conservative fused envelope retains every earlier task's quantities.
    Optional input workspaces add an empirical term with explicit lifetimes.
    A measured row-only diagnostic is available even with unknown widths.
    """
    names = tuple(dict.fromkeys(names))
    nodes = [quantities['nodes'].get(name) for name in names]
    if not nodes or any(n is None for n in nodes):
        return dict(status='unbounded', reasons=['missing_physical_task_binding'],
                    nodes=list(names), predicted_bytes=None, diagnostic_bytes=None)
    reasons = sorted(set(r for n in nodes for r in n['reasons']))
    phases = [_node_kernel_phase(n) for n in nodes]
    terms = {k:_sum(p['rows'][k] for p in phases) for k in KERNEL_BYTES}
    columnar = sum(p.get('structural_bytes',0) for p in phases)
    if any(v is None for v in terms.values()):
        reasons.append('unknown_row_quantity')
        value = None
    else:
        value = RUNTIME_BYTES + sum(terms[k]*KERNEL_BYTES[k] for k in terms) + columnar
    extra = {}
    if any('certified_kernel_payload_bytes' in n for n in nodes):
        payloads = {k:_sum(p['payloads'].get(k,0) for p in phases) for k in terms}
        extra = dict(certified_kernel_payload_bytes=payloads, width_source='certified_width',
                     payload_basis='maximum certified encoded/scalar payload added to empirical kernel workspace')
        if any(v is None for v in payloads.values()):
            reasons.append('certified_payload_propagation_unbounded')
        elif value is not None:
            value += sum(payloads.values())
    if workspace_constants is not None:
        workspace = workspace_envelope(quantities, names, workspace_constants, retain_fused=retain_fused_workspace)
        extra['workspace'] = workspace
        reasons.extend(workspace['reasons'])
        if value is not None:
            value += workspace['diagnostic_bytes']
    if columnar:
        extra['columnar_completion_bytes'] = columnar
    return dict(**extra, status='unbounded' if reasons else 'bounded', reasons=sorted(set(reasons)),
        nodes=list(names), rows_by_kernel=terms, runtime_bytes=RUNTIME_BYTES,
        event_phases=[p for p in phases if p['phase'] not in ('retained','columnar_partial_completion')],
        **({'columnar_completion_phases':[p for p in phases if p['phase'] == 'columnar_partial_completion']}
           if columnar else {}),
        byte_constants=dict(KERNEL_BYTES), diagnostic_bytes=value,
        predicted_bytes=None if reasons else value,
        byte_basis=('empirical_M3_kernel_coefficients + certified maximum payload; unknown terms remain explicit'
                    if 'certified_kernel_payload_bytes' in extra else 'empirical_M3_kernel_coefficients; row-only diagnostic when unbounded')
                    + (' + columnar partial-completion frames' if columnar else '')
                    + (' + empirical input workspace with explicit stage lifetimes' if workspace_constants is not None else ''),
        final_output_rows=_sum(n['final_output_rows'] for n in nodes),
        final_resident_timeline_rows=_sum(n['final_resident_timeline_rows'] for n in nodes))


def _node_kernel_phase(node):
    """An event batch finishes before its result is encoded/restricted.

The summed delta array E survives completion. The raw 2B event hash workspace
has already been released when the final carrier and exchange slices exist.
Use the same byte constants on each live row vector, then retain the larger
phase. This avoids adding the peak batch workspace to all later wire copies.
An enforced bounded reader has also released its last decoded batch then.
"""
    fields=dict(read_decode='input_rows',merge='received_rows',
                timeline_cleanup='completion_timeline_rows',encode='sent_rows')
    rows={k:node.get('internal_kernel_rows',{}).get(k,
             node.get('execution_kernel_rows',{}).get(k,node[f])) for k,f in fields.items()}
    payload=dict(node.get('certified_kernel_payload_bytes',{}))
    events=node.get('event_terms') or ()
    completion=node.get('partial_completion')
    if completion and not events and not node.get('internal_kernel_rows'):
        # partial_columnar.try_complete holds the received rows as columnar
        # frames (partial_completion_memory); only the sent rows keep the
        # empirical encode coefficient.
        return dict(node=node.get('node'),phase='columnar_partial_completion',
            rows={**rows,'merge':0,'timeline_cleanup':0},
            payloads={**payload,**{k:0 for k in ('merge','timeline_cleanup') if k in payload}},
            structural_bytes=completion['peak_bytes'],structural_peak_phase=completion['peak_phase'],
            lifetime_rule='columnar_partial_completion_peak_phase')
    base=dict(node=node.get('node'),phase='retained',rows=rows,payloads=payload,
              **({'structural_bytes':node['internal_columnar_completion_bytes']}
                 if node.get('internal_kernel_rows') and node.get('internal_columnar_completion_bytes') else {}))
    if not events or node.get('internal_kernel_rows'):
        return base
    retained=_sum(None if e['retained_event_rows_upper'] is None else
                  e['retained_event_rows_upper']*e['retained_event_row_bytes'] for e in events)
    shared={**payload,'merge':_sum((payload.get('merge',0),retained))}
    batches=dict(node=node['node'],phase='event_batches',
        rows={**rows,'timeline_cleanup':0,'encode':0},
        payloads={**shared,'timeline_cleanup':0,'encode':0},event_state_payload_bytes=retained)
    released={'read_decode':0} if node.get('input_released_before_completion') else {}
    completion=dict(node=node['node'],phase='event_result',
        rows={**rows,'merge':node['received_rows'],**released},
        payloads={**shared,**({'read_decode':0} if released and 'read_decode' in shared else {})},
        event_state_payload_bytes=retained)
    def size(phase):
        row_bytes=_sum(None if v is None else v*KERNEL_BYTES[k] for k,v in phase['rows'].items())
        payload_bytes=_sum(phase['payloads'].values())
        return None if row_bytes is None else row_bytes+(payload_bytes or 0)
    for phase in (batches,completion):phase['working_bytes']=size(phase)
    peak=max((batches,completion),key=lambda p:p['working_bytes'] if p['working_bytes'] is not None else float('inf'))
    return {**peak,'alternatives':[batches,completion],
            'lifetime_rule':'max_event_batch_or_result; retained_delta_array_in_both'
                            +('; decoded_batch_released_before_result' if released else '')}


def declared_width_contracts(quantities):
    """Return the declared column widths used for memory admission."""
    return {item['declared_width_contract']['dataset']: item['declared_width_contract']['sha256']
            for q in (quantities or {}).get('nodes', {}).values() for item in (q or {}).get('inputs') or ()
            if isinstance(item, dict) and item.get('declared_width_contract')}


def admit_candidate(candidate, *, memory_limit_bytes, measured_widths=None, fused=None, derivation_cache=None,
                    workspace_constants=None, retain_fused_workspace=True):
    """Replace only opt-in admission. Unknown contracts retain model evidence.

    A cache may be shared within one immutable candidate pool. It keeps its
    source/compilation/statistics references alive; callers must start a new
    cache after changing any input metadata or physical source object.
    """
    if (isinstance(memory_limit_bytes,bool) or not isinstance(memory_limit_bytes,(int,float))
            or not isfinite(memory_limit_bytes) or memory_limit_bytes <= 0):
        raise ValueError('Positive finite memory limit required')
    if (candidate.execution or {}).get('exchange_key'):
        # A time-to-key exchange is admitted by its metadata row bounds.
        from .bucket_exchange import admit
        return admit(candidate, memory_limit_bytes=memory_limit_bytes)
    original = candidate.estimate or {}
    statistics = ((candidate.profile or {}).get('carrier_statistics')
                  or (candidate.profile or {}).get('physical_statistics'))
    key = (id(candidate.compilation), candidate.plan.fingerprint, id(candidate.sources), id(statistics),
           repr(measured_widths), repr(candidate.execution), id((candidate.profile or {}).get('storage_descriptors')),
           id((candidate.profile or {}).get('value_histograms')))
    if derivation_cache is not None and key in derivation_cache:
        quantities = derivation_cache[key][-1]
    else:
        shapes = (derivation_cache.setdefault(('source_shapes',id(statistics)), (statistics,{}))[1]
                  if derivation_cache is not None else None)
        quantities = derive_quantities(candidate, measured_widths=measured_widths, _source_shapes=shapes)
        if derivation_cache is not None:
            derivation_cache[key] = (candidate.compilation, candidate.sources, statistics,
                                     (candidate.profile or {}).get('value_histograms'), quantities)
    if not original.get('invocations') or candidate.compilation is None:
        return replace(candidate, estimate={**original, 'admission_mode':'structural',
            'structural_quantities':quantities, 'structural_fits_memory':False,
            'fits_memory':bool(original) and original.get('fits_memory',False),
            'admission_basis':'measured_model_fallback',
            'structural_admission':dict(status='unbounded',
                reasons=quantities.get('reasons',[])+['missing_physical_invocation_forecasts'])})
    # The async scheduler fuses a singleton next stage with its closing task
    # only at the same tier. Charge the worst possible closing predecessor.
    stages = {}
    from .side_witness import round_plans
    offset = 0
    for scope, _, plan, _ in reversed(list(round_plans(candidate.compilation, candidate.plan))):
        local = {}
        def visit(n):
            level = 1+max((visit(c) for c in n.children), default=-1)
            local.setdefault(offset+level,[]).append(n.node)
            return level
        offset += visit(_scoped(plan,scope) if scope else plan)+1
        stages.update(local)
    tiers = original.get('node_memory_mb', {})
    fused = getattr(candidate.model, 'fused_root', True) if fused is None else fused
    chains = {}
    for level, names in sorted(stages.items()):
        for name in names:
            chains[name] = [(name,)]
            if fused and level and len(names) == 1:
                chains[name] += [(*chain,name) for n in stages[level-1] if tiers.get(n) == tiers.get(name)
                                for chain in chains[n]]
    result = []
    for old in original.get('invocations', ()):
        name = old.get('node_id', old.get('node'))
        variants = [physical_envelope(quantities, names, workspace_constants=workspace_constants,
                    retain_fused_workspace=retain_fused_workspace) for names in chains.get(name,[(name,)])]
        unknown = [v for v in variants if v['status'] == 'unbounded']
        detail = max(variants, key=lambda d:d['diagnostic_bytes'] or float('inf'))
        if unknown:
            detail = {**detail, 'status':'unbounded', 'predicted_bytes':None,
                      'reasons':sorted(set(r for v in unknown for r in v['reasons']))}
        if name not in quantities['nodes']:
            detail = {**detail, 'status':'unbounded', 'predicted_bytes':None,
                      'reasons':sorted(set(detail['reasons']+['unbound_physical_task']))}
        bounded = detail['status'] == 'bounded'
        value = detail['predicted_bytes'] if bounded else old.get('predicted_memory_bytes')
        required = value if bounded else old.get('required_memory_bytes', value)
        known = all(isinstance(v, (int,float)) and not isinstance(v,bool) and isfinite(v)
                    and v >= 0 for v in (value, required))
        tier = tiers.get(name, old.get('memory_mb'))
        fits = known and tier is not None and required <= tier*MIB and value <= memory_limit_bytes
        if not bounded:
            fits = fits and old.get('fits_tier') is not False
        updated = {**old, 'baseline_memory_bytes':old.get('predicted_memory_bytes'),
            'predicted_memory_bytes':value, 'required_memory_bytes':required, 'fits_tier':bool(fits),
            'admission_basis':'structural_rows_empirical_bytes' if bounded else 'measured_model_fallback',
            'structural_admission':detail}
        if bounded and old.get('internal_invocations'):
            def contained(n):
                return {**n,'baseline_memory_bytes':n.get('predicted_memory_bytes'),
                    'predicted_memory_bytes':value,'required_memory_bytes':required,'fits_tier':bool(fits),
                    'memory_scope':'containing_physical_task_envelope',
                    **({'internal_invocations':[contained(c) for c in n['internal_invocations']]}
                       if n.get('internal_invocations') else {})}
            updated['internal_invocations']=[contained(n) for n in old['internal_invocations']]
        result.append(updated)
    known = bool(result) and all(isinstance(n['predicted_memory_bytes'],(int,float))
                and isfinite(n['predicted_memory_bytes']) for n in result)
    peak = max(result, key=lambda n:n['predicted_memory_bytes']) if known else None
    declared = declared_width_contracts(quantities)
    estimate = {**original, 'invocations':result, 'admission_mode':'structural',
        'ranking_resource_vector_basis':'unchanged baseline model; admission-only comparison',
        **({'declared_width_contracts': declared} if declared else {}),
        'structural_quantities':quantities, 'fits_memory':known and all(n['fits_tier'] for n in result),
        'peak_node_memory_bytes':peak['predicted_memory_bytes'] if peak else None,
        'peak_node':peak.get('node_id',peak.get('node')) if peak else None,
        'structural_fits_memory':bool(result) and all(n['structural_admission']['status']=='bounded'
                                                       and n['fits_tier'] for n in result)}
    return replace(candidate, estimate=estimate)


# Width contracts are opt-in, immutable-object evidence. Empirical kernel
# workspace constants remain separately labelled; this is not an RSS proof.
def _storage_width_contract(obj, registry=None):
    # A source descriptor may carry only footer/layout evidence. An additional
    # immutable-object scan supplies widths without changing that source binding.
    primary = obj.get('storage_descriptor')
    registered = (registry or {}).get(obj.get('sha256'))
    for reference in (primary, registered):
        if reference is None:
            continue
        contract = _width_contract_from_reference(obj, reference)
        if contract is not None:
            return contract
    return None


def _width_contract_from_reference(obj, reference):
    from pathlib import Path
    from .storage_descriptors import load_descriptor, validate_width_contract
    if reference is None:
        return None
    if isinstance(reference, (str, Path)):
        descriptor = _load_storage_widths(str(reference), Path(reference).stat().st_mtime_ns,
                                         Path(reference).stat().st_size)
    elif isinstance(reference, dict) and 'path' in reference:
        from hashlib import sha256
        raw = Path(reference['path']).read_bytes()
        if sha256(raw).hexdigest() != reference.get('sha256'):
            raise ValueError('Storage descriptor reference digest mismatch')
        descriptor = load_descriptor(reference['path'])
    else:
        descriptor = reference
    contract = descriptor.get('width_contract')
    if contract is None:
        return None
    expected = {k:obj[k] for k in ('sha256','bytes') if k in obj}
    # Native sources remain immutable by their existing reader contract. Match
    # the local footer as well, without an admission-time full data scan.
    path = Path(obj.get('local_path',''))
    if path.is_file():
        import pyarrow.parquet as pq
        from .key_ranges import footer_digest
        with path.open('rb') as file:
            expected.update(footer_sha256=footer_digest(file), bytes=path.stat().st_size)
            with pq.ParquetFile(file) as parquet:
                expected['rows'] = parquet.metadata.num_rows
    validate_width_contract(contract, descriptor['object'], digest=descriptor['width_contract_sha256'])
    validate_width_contract(contract, expected)
    return contract


from functools import lru_cache as _width_cache


@_width_cache(maxsize=2048)
def _load_storage_widths(path, modified, size):
    from .storage_descriptors import load_descriptor
    return load_descriptor(path)


def _certify_input_widths(result, source, obj, registry):
    """Resolve variable-width columns from the scan contract or the declared widths in the input
    metadata."""
    if result.get('input_rows') is None:
        return result
    contract = _storage_width_contract(obj, registry)
    fields = result.get('fields', {})
    resolved = set()
    if contract is not None:
        for name, field in fields.items():
            column = contract['columns'].get(name)
            if column is None or column['type'] != field['type']:
                continue
            width = column.get('decoded_row_bytes_upper')
            if width is not None:
                field.update(certified_width_bytes=width, width_source='certified_width')
                resolved.add(name)
    declared, footer = _declared_or_footer_widths(result, source, fields, resolved)
    if contract is None and not (declared or footer):
        return result
    resolved |= set(declared) | set(footer)
    reasons = [r for r in result['reasons'] if not (
        r.startswith(('variable_width:','unsupported_width:')) and r.split(':',1)[1] in resolved)]
    widths = [f.get('certified_width_bytes', f.get('fixed_width_bytes')) for f in fields.values()]
    result.update(status='unbounded' if reasons else 'bounded', reasons=reasons,
        row_width_bytes=None if reasons or any(w is None for w in widths) else sum(widths))
    if contract is not None:
        result.update(width_source='certified_width',
            certified_bitmap_rounding_bytes=len(fields) if result['input_rows'] else 0,
            width_scan_sha256=contract['object_sha256'], width_scan_at=contract['scanned_at'])
    if declared or footer:
        from .width_contracts import contract as declared_contract, DECLARED, FOOTER
        result.update(width_sources={**{n: DECLARED for n in declared}, **{n: FOOTER for n in footer}},
                      **({'declared_width_contract': {k: v for k, v in declared_contract(source.get('dataset')).items()
                                                       if k in ('dataset', 'sha256')}} if declared else {}))
        if contract is None:
            result['width_source'] = '+'.join(sorted({DECLARED if declared else '', FOOTER if footer else ''} - {''}))
    return result


def _declared_or_footer_widths(result, source, fields, resolved):
    """({column: declared bytes}, {column: footer bytes}) for the still variable-width columns."""
    from .width_contracts import admission_widths, decoded_width, DECLARED, FOOTER
    pending = [r.split(':', 1)[1] for r in result.get('reasons', ()) if r.startswith('variable_width:')]
    pending = [n for n in pending if n not in resolved and n in fields]
    if not pending:
        return {}, {}
    declared_all = admission_widths(source.get('dataset'))
    from .original_scd2 import raw_key_columns
    try:
        keys = set(raw_key_columns(source))
    except (KeyError, TypeError, ValueError):
        keys = set(source.get('pk_columns') or ())
    declared, footer = {}, {}
    for name in pending:
        field = fields[name]
        if name in declared_all:
            declared[name] = declared_all[name]
            field.update(certified_width_bytes=decoded_width(declared_all[name]), width_source=DECLARED,
                         declared_max_bytes=declared_all[name])
        elif name in keys and field.get('footer_value_bytes_upper') is not None:
            footer[name] = field['footer_value_bytes_upper']
            field.update(certified_width_bytes=decoded_width(field['footer_value_bytes_upper']), width_source=FOOTER)
    return declared, footer


def _number_domain(numerator_bits, denominator_bits=1, common_denominator=None):
    return dict(numerator_bits=max(1,numerator_bits), denominator_bits=max(1,denominator_bits),
                common_denominator=common_denominator)


def _domain_union(domains):
    from math import lcm
    if not domains or any(d is None for d in domains):
        return None
    common = 1
    for d in domains:
        if d['common_denominator'] is None:
            common = None
            break
        common = lcm(common,d['common_denominator'])
    return _number_domain(max(d['numerator_bits'] for d in domains),
                          max(d['denominator_bits'] for d in domains),common)


def _expression_domain(expression, domain):
    from fractions import Fraction
    if expression is None:
        return None
    if expression.op == 'field':
        return domain
    if expression.op == 'lit':
        value = expression.args[0]
        if isinstance(value, (int,Fraction)) and not isinstance(value,bool):
            value = Fraction(value)
            return _number_domain(abs(value.numerator).bit_length(),value.denominator.bit_length(),value.denominator)
        return None
    args = [_expression_domain(a,domain) for a in expression.args]
    if any(a is None for a in args):
        return None
    if expression.op in ('le','lt','ge','gt','eq','ne','and','or','not') and args:
        # Finite numeric operands bound the exact boolean result to 0 or 1.
        return _number_domain(1,1,1)
    if expression.op in ('neg','abs'):
        return args[0]
    if len(args) != 2:
        return None
    a,b = args
    if expression.op in ('add','sub'):
        common = None
        if a['common_denominator'] is not None and b['common_denominator'] is not None:
            from math import lcm
            common = lcm(a['common_denominator'],b['common_denominator'])
        return _number_domain(max(a['numerator_bits']+b['denominator_bits'],b['numerator_bits']+a['denominator_bits'])+1,
                              a['denominator_bits']+b['denominator_bits'],common)
    if expression.op == 'mul':
        common = (a['common_denominator']*b['common_denominator']
                  if a['common_denominator'] is not None and b['common_denominator'] is not None else None)
        return _number_domain(a['numerator_bits']+b['numerator_bits'],a['denominator_bits']+b['denominator_bits'],common)
    if expression.op == 'div':
        return _number_domain(a['numerator_bits']+b['denominator_bits'],a['denominator_bits']+b['numerator_bits'])
    return None


def _aggregate_domain(domain, aggregate, n, *, duration=None):
    if domain is None or n is None:
        return None
    growth = max(1,n).bit_length()
    if aggregate in ('min','max'):
        return domain
    if aggregate in ('count','count_all'):
        domain = _number_domain(1,1,1)
    elif aggregate not in ('sum','mean','stats'):
        return None
    if duration is not None:
        domain = _number_domain(domain['numerator_bits']+duration['numerator_bits'],
            domain['denominator_bits']+duration['denominator_bits'],
            domain['common_denominator']*duration['common_denominator'] if domain['common_denominator'] is not None else None)
    common = domain['common_denominator']
    if common is not None:
        # Each numerator can be rescaled by at most the common divisor.
        summed = _number_domain(domain['numerator_bits']+common.bit_length()+growth,common.bit_length(),common)
    else:
        # Products of at most N denominators always bound arbitrary rationals.
        summed = _number_domain(domain['numerator_bits']+max(0,n-1)*domain['denominator_bits']+growth,
                                max(1,n)*domain['denominator_bits'])
    if aggregate in ('mean','stats'):
        # A weighted mean divides by a positive total duration/count. Its
        # reciprocal width is bounded even without a common output divisor.
        weight = duration or _number_domain(1,1,1)
        summed = _number_domain(summed['numerator_bits']+weight['denominator_bits'],
                                summed['denominator_bits']+weight['numerator_bits']+growth)
        if aggregate == 'stats':
            summed = _domain_union([domain,summed])
    return summed


def _certified_prefix_widths(derivation, node, shapes, *, operand=None):
    """Propagate finite numeric domains; unknown operators remain unknown.

    Maxima apply to every row in an immutable object, including carry objects.
    Raw SCD2 widths never transfer to a different ICP SHA by dataset name.
    """
    from datetime import timedelta
    from .native import to_utc
    domains, texts, times = [], [], []
    slots = 1
    for tile in derivation.owned(node):
        source = derivation.binding(tile.name,node if not node.children else None)
        if operand is not None and source is not None:
            source = source.get('join_inputs',{}).get(operand)
        if source is None or source.get('prepared_events'):
            return None
        for obj in (source,*source.get('carry_sources',())):
            contract = _storage_width_contract(obj,derivation.width_registry)
            if contract is None:
                return None
            projected = footprint(derivation.comp, node, {**source,'rows_before_admission':0}, {}).get('source_loaded_columns',[])
            if source.get('schema_adapter'):
                from .original_scd2 import physical_columns
                projected = physical_columns(source,projected)
            wanted = set(projected) if operand is None else set(contract['columns'])
            value_column = contract['columns'].get(source.get('value_column'))
            if not source.get('schema_adapter') and (value_column is None or not value_column.get('exact')):
                return None
            numeric, text = [], 0
            for name,column in contract['columns'].items():
                if name not in wanted:
                    continue
                if name in ('From','To','sys_start','sys_end'):
                    continue
                if column.get('max_payload_bytes') is not None:
                    pass  # Logical aliases and JSON identity are charged below.
                elif 'exact' in column:
                    exact = column['exact']
                    if not exact['bounded']:
                        return None
                    d = _number_domain(exact['numerator_bits'],exact['denominator_bits'],int(exact['denominator_divisor']))
                    numeric.append(d)
                    # Numeric PK/group string casts are charged by each alias below.
                elif column.get('children'):
                    return None
                else:
                    pass
            def text_limit(name):
                column = contract['columns'].get(name)
                if column is None:
                    return None
                if column.get('max_utf8_bytes') is not None:
                    return column['max_utf8_bytes']
                if column.get('exact'):
                    e = column['exact']
                    return e['numerator_digits']+e['denominator_digits']+32
                if column['type'] == 'bool':
                    return 5
                return None
            # The same physical column may be key, group, and several extra
            # outputs. Bound each logical alias independently, including JSON
            # escaping of control bytes, rather than counting the column once.
            live = derivation.comp.analysis.live[0] if operand is None else {'key','group',*source.get('extra_columns',{})}
            if 'key' in live:
                names = list(source.get('pk_columns',()))
                lengths = [text_limit(name) for name in names]
                if any(n is None for n in lengths) and source.get('schema_adapter'):
                    from .original_scd2 import raw_key_columns
                    raw_names = raw_key_columns(source)
                    raw_lengths = [text_limit(name) for name in raw_names]
                    if any(n is None for n in raw_lengths):
                        return None
                    names,lengths = ['key'],[sum(raw_lengths)+len(raw_names)+32]
                if not names or any(n is None for n in lengths):
                    return None
                text += 18+sum(6*len(name.encode())+6*n+16 for name,n in zip(names,lengths))
            if 'group' in live:
                if 'group_literal_value' in source:
                    length = len(str(source['group_literal_value']).encode())
                elif source.get('schema_adapter'):
                    length = 3  # Original SCD2 adapter emits group='all'.
                else:
                    length = text_limit(source.get('group_column'))
                if length is None:
                    return None
                text += length+16
            for name in live-{'key','group','value'}:
                physical = source.get('extra_columns',{}).get(name,name)
                column = contract['columns'].get(physical)
                if column is None:
                    return None
                declared = dict(derivation.query.input_types).get(name) if operand is None else None
                if declared == 'number' and not column.get('exact'):
                    return None
                if column.get('exact') and declared != 'string':
                    continue
                length = text_limit(physical)
                if length is None:
                    return None
                text += length+16
            if not numeric:
                return None
            slots = max(slots,len(numeric))
            domain = _domain_union(numeric)
            if source.get('schema_adapter'):
                # The raw TPC-BiH adapter divides cents by 100. Use the wider
                # domain for every numeric field; no relation-specific shortcut.
                domain = _number_domain(domain['numerator_bits'],domain['denominator_bits']+7,
                                        domain['common_denominator']*100)
            domains.append(domain)
            texts.append(text+32)
        try:
            a,b = to_utc(source['start']),to_utc(source['end'])
            epoch = to_utc(source.get('epoch',source['start']))
            us = max(abs((a-epoch)//timedelta(microseconds=1)),abs((b-epoch)//timedelta(microseconds=1)),
                     abs((b-a)//timedelta(microseconds=1)))
            scale = 1 if source.get('time_unit') == 'microseconds' else 1000000
            times.append(_number_domain(us.bit_length(),scale.bit_length(),scale))
        except (KeyError,ValueError):
            return None
    domain,time = _domain_union(domains),_domain_union(times)
    if domain is None or time is None:
        return None
    text = max(texts,default=0)
    def item(d):
        if d is None:
            return None
        # An envelope covering both fraction-string columns and fixed integer
        # encoding. Parser/hash/sort/I/O workspace is still empirical M3 cost.
        digits = lambda bits:(bits*30103+99999)//100000+1
        scalar = max(16,digits(d['numerator_bits'])+digits(d['denominator_bits'])+34)
        time_bytes = 2*(digits(time['numerator_bits'])+digits(time['denominator_bits'])+34)
        return dict(source='certified_width',numeric=d,numeric_slots=slots,string_bytes_upper=text,
                    encoded_row_bytes_upper=text+slots*scalar+time_bytes+64)
    result=[item(domain)]
    if operand is not None:
        return result
    nonnumeric = {'key','group'} | {name for name,kind in derivation.query.input_types if kind != 'number'}
    for i,op in enumerate(derivation.query.ops):
        if domain is not None:
            n = shapes[i].rows if shapes[i] else None
            if op.kind in ('at','fold','reduce'):
                from .algebra import AGGREGATES
                slots = max(1,len(AGGREGATES[op.aggregate].fields))
                if op.by == 'all':
                    text = 32  # Aggregation removes source identities/extra fields.
                domain = _aggregate_domain(domain,op.aggregate,n,duration=time if op.kind=='fold' else None)
                if domain is not None and n is not None:
                    domain = _domain_union([domain,_number_domain(max(1,n).bit_length(),1,1)])
            elif op.kind=='map':
                domain = None if op.expression.fields() & nonnumeric else _expression_domain(op.expression,domain)
            elif op.kind=='extend':
                values=[None if e.fields() & nonnumeric else _expression_domain(e,domain) for _,e in op.assignments]
                domain = _domain_union([domain,*values])
                slots += len(op.assignments)
                text += sum(6*len(name.encode())+8 for name,_ in op.assignments)
            elif op.kind=='rank':
                domain = _domain_union([domain,_number_domain(max(1,op.k).bit_length(),1,1)])
                slots += 1
            elif op.kind == 'aligned_join':
                inp = next((v for v in derivation.query.inputs if v.name==op.columns[0]),None)
                right = (_certified_prefix_widths(derivation,node,shapes,operand=op.columns[0])
                         if not op.aggregate and inp is not None and inp.kind=='timeline'
                         and not inp.ops and not inp.source and shapes[i+1] is not None else None)
                if right is None or right[0] is None:
                    domain = None
                else:
                    r = right[0]
                    assigned = [_expression_domain(e,r['numeric']) for _,e in op.assignments]
                    domain = _domain_union([domain,r['numeric'],*assigned])
                    text = 6*(text+max(1,len(op.assignments))*r['string_bytes_upper'])+64
                    text += sum(6*len(name.encode())+8 for name,_ in op.assignments)
                    slots += r['numeric_slots']+len(op.assignments)
            elif op.kind not in ('select','project','gate'):
                # Matching and reference/result contracts are independent of
                # file width. Attach/bin/lookup/transition stay explicit.
                domain = None
        result.append(item(domain))
    return result
