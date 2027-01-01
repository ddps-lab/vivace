"""Structural memory admission (`structural_memory`) on stage arrays.

`node_quantities` is the array form of `_Derivation.visit` for one stage: row terms
(input, received, output, sent, completion), certified payload widths and the
envelope of one invocation.  File-level contracts (reader projection, input row
width, the numeric domain and string bytes of a decoded row) are read from the engine
once per stage on the family's representative node; everything that scales with a
node (row bounds, the bits a count or sum grows by, time bits) is an array.

A node whose contract is not certified (no width contract, a transition, an exact sum
without a known width, an unknown incoming width) is `unbounded`: the engine then keeps
the enumeration estimate's memory for it (`admit_candidate`, measured-model fallback).
`node_quantities` returns that as a per-node flag next to the row terms, which stay
known and feed the parents, the union workspace floor and the ready-union parts.

The memory model charges the merge of accumulated batch partials before
a task publishes or completes its fold. An uncertified node also pays for
this workspace in the enumeration estimate used by the admission check.

Covered operators: select, project, gate, fold, reduce, at, rank, transition.
Functional summaries, witness inputs and joins raise `Unsupported`.
"""
from dataclasses import dataclass
from math import lcm
from types import SimpleNamespace

import numpy as np

from .engine import engine
from .model_enum import Unsupported
from .shape_arrays import ShapeArr, prefix_shapes, group_count


@dataclass
class StageQuantity:
    input_rows: np.ndarray        # rows of the row groups the reader keeps
    resident_rows: np.ndarray     # execution_kernel_rows['read_decode']
    received: np.ndarray
    output: np.ndarray
    sent: np.ndarray
    completion: np.ndarray        # completion_timeline_rows
    wire: np.ndarray | None       # certified_wire_row_bytes (None: the stage has no certified wire width)
    payload: np.ndarray           # sum of the certified kernel payload bytes
    envelope: np.ndarray          # bytes of one invocation of the node alone (valid where bounded)
    final_output_rows: np.ndarray
    extra: dict
    unbounded: np.ndarray = None  # per node: the structural contract is not certified
    wire_reasons: bool = False    # the stage's outgoing width is not certified (parents inherit it)
    count_value: bool = False
    has_payload: bool = True      # a width contract exists (payload bytes are part of the envelope)
    unknown: bool = False         # the stage's output rows have no bound (an operator without a row shape);
                                  # its row terms are NaN and the parents inherit it


def bit_length(n):
    """int.bit_length of max(1, n) for arrays of nonnegative integers below 2**53."""
    return np.frexp(np.maximum(1., np.asarray(n, dtype=np.float64)))[1].astype(np.float64)


def _digits(bits):
    return np.floor_divide(bits * 30103 + 99999, 100000) + 1


class _Widths(list):
    """Row widths per operator position, with the numeric domain each width was computed from (`domains`)."""
    domains = ()


class Domain:
    """structural_memory numeric domain with array bit counts and one common denominator."""

    def __init__(self, numerator, denominator, common):
        self.numerator = np.maximum(1., numerator)
        self.denominator = np.maximum(1., denominator)
        self.common = common

    @staticmethod
    def union(domains):
        common = 1
        for d in domains:
            if d.common is None:
                common = None
                break
            common = lcm(common, d.common)
        numerator, denominator = domains[0].numerator, domains[0].denominator
        for d in domains[1:]:
            numerator = np.maximum(numerator, d.numerator)
            denominator = np.maximum(denominator, d.denominator)
        return Domain(numerator, denominator, common)


def aggregate_domain(domain, aggregate, n, duration=None):
    """structural_memory._aggregate_domain."""
    growth = bit_length(n)
    if aggregate in ('min', 'max'):
        return domain
    if aggregate in ('count', 'count_all'):
        domain = Domain(1., 1., 1)
    elif aggregate not in ('sum', 'mean', 'stats'):
        return None
    if duration is not None:
        domain = Domain(domain.numerator + duration.numerator, domain.denominator + duration.denominator,
                        domain.common * duration.common if domain.common is not None else None)
    common = domain.common
    if common is not None:
        summed = Domain(domain.numerator + common.bit_length() + growth, float(common.bit_length()), common)
    else:
        summed = Domain(domain.numerator + np.maximum(0., n - 1) * domain.denominator + growth,
                        np.maximum(1., n) * domain.denominator, None)
    if aggregate in ('mean', 'stats'):
        weight = duration or Domain(1., 1., 1)
        summed = Domain(summed.numerator + weight.denominator, summed.denominator + weight.numerator + growth, None)
        if aggregate == 'stats':
            summed = Domain.union([domain, summed])
    return summed


def expression_domain(expression, domain):
    """structural_memory._expression_domain: the numeric domain of a scalar expression over `domain`."""
    from fractions import Fraction
    if expression is None or domain is None:
        return None
    if expression.op == 'field':
        return domain
    if expression.op == 'lit':
        value = expression.args[0]
        if isinstance(value, (int, Fraction)) and not isinstance(value, bool):
            value = Fraction(value)
            return Domain(float(abs(value.numerator).bit_length()), float(value.denominator.bit_length()),
                          value.denominator)
        return None
    args = [expression_domain(a, domain) for a in expression.args]
    if any(a is None for a in args):
        return None
    if expression.op in ('neg', 'abs'):
        return args[0]
    if len(args) != 2:
        return None
    a, b = args
    both = a.common is not None and b.common is not None
    if expression.op in ('add', 'sub'):
        return Domain(np.maximum(a.numerator + b.denominator, b.numerator + a.denominator) + 1,
                      a.denominator + b.denominator, lcm(a.common, b.common) if both else None)
    if expression.op == 'mul':
        return Domain(a.numerator + b.numerator, a.denominator + b.denominator, a.common * b.common if both else None)
    if expression.op == 'div':
        return Domain(a.numerator + b.denominator, a.denominator + b.numerator, None)
    return None


class WidthRule:
    """Decoded-row contract of one stage on one file, probed on the representative node.

    The fields may be arrays (one entry per node) when the nodes of a stage read
    different files: `WidthRule.union` combines the contracts of the tiles under each
    node as `_certified_prefix_widths` does (largest bit counts, string bytes and slot
    count; one common denominator).
    """

    def __init__(self, derivation=None, node=None, query=None):
        if derivation is None:
            return
        e = engine()
        sm = e.structural_memory
        probe = sm._certified_prefix_widths(derivation, node, [None] * (len(query.ops) + 1))
        self.known = probe is not None and probe[0] is not None
        if not self.known:
            # no width contract for the decoded row: every width of the stage is unknown
            return
        first = probe[0]
        numeric = first['numeric']
        self.numerator_bits = numeric['numerator_bits']
        self.denominator_bits = numeric['denominator_bits']
        self.common = numeric['common_denominator']
        self.slots = first['numeric_slots']
        self.text = first['string_bytes_upper']

    @staticmethod
    def union(contracts, order, starts):
        """The contract of each node from the per-tile contracts (`order`: tiles in read order)."""
        out = WidthRule()
        known = [c.known for c in contracts]
        if not all(known):
            if any(known):
                raise Unsupported('a stage over objects with and without a width contract')
            out.known = False
            return out
        commons = {c.common for c in contracts}
        if len(commons) != 1:
            raise Unsupported('objects of one stage with different common denominators')
        out.known = True
        out.common = commons.pop()
        gather = lambda name: np.maximum.reduceat(
            np.array([getattr(c, name) for c in contracts], dtype=np.float64)[order], starts)
        out.numerator_bits = gather('numerator_bits')
        out.denominator_bits = gather('denominator_bits')
        out.slots = gather('slots')
        out.text = gather('text')
        return out

    def widths(self, query, shapes, time_bits, time_scale):
        """encoded_row_bytes_upper before every operator and after the last one (None when unknown)."""
        if not self.known:
            return None
        e = engine()
        aggregates = e.algebra.AGGREGATES
        time = Domain(time_bits, float(time_scale.bit_length()), time_scale)
        time_bytes = 2 * (_digits(time.numerator) + _digits(time.denominator) + 34)
        domain = Domain(np.asarray(self.numerator_bits, dtype=np.float64),
                        np.asarray(self.denominator_bits, dtype=np.float64), self.common)
        slots, text = self.slots, self.text
        nonnumeric = {'key', 'group'} | {name for name, kind in query.input_types if kind != 'number'}

        def item(d):
            if d is None:
                return None
            scalar = np.maximum(16, _digits(d.numerator) + _digits(d.denominator) + 34)
            return text + slots * scalar + time_bytes + 64
        result = _Widths([item(domain)])
        result.domains = [domain]
        for i, op in enumerate(query.ops):
            if domain is not None:
                n = shapes[i].rows if shapes[i] is not None else None
                if op.kind in ('at', 'fold', 'reduce'):
                    slots = max(1, len(aggregates[op.aggregate].fields))
                    if op.by == 'all':
                        text = 32
                    domain = None if n is None else aggregate_domain(domain, op.aggregate, n,
                                                                    duration=time if op.kind == 'fold' else None)
                    if domain is not None:
                        domain = Domain.union([domain, Domain(bit_length(n), 1., 1)])
                elif op.kind == 'rank':
                    domain = Domain.union([domain, Domain(float(max(1, op.k).bit_length()), 1., 1)])
                    slots += 1
                elif op.kind == 'map':
                    domain = (None if op.expression.fields() & nonnumeric
                              else expression_domain(op.expression, domain))
                elif op.kind == 'extend':
                    values = [None if value.fields() & nonnumeric else expression_domain(value, domain)
                              for _, value in op.assignments]
                    domain = None if any(v is None for v in values) else Domain.union([domain, *values])
                    slots = slots + len(op.assignments)
                    text = text + sum(6 * len(name.encode()) + 8 for name, _ in op.assignments)
                elif op.kind == 'aligned_join':
                    raise Unsupported('operator width outside this slice: ' + op.kind)
                elif op.kind not in ('select', 'project', 'gate'):
                    domain = None      # transition, attach, bin, lookup: the width stays an explicit obligation
            result.append(item(domain))
            result.domains.append(domain)
        return result


def completed_partial(actions, ops, position):
    """The operator position of a fold partial that a node reading in batches completes itself, or None.

    `position` is the operator of the batches' partial (leaf_batching.first_partial).  The node completes it when the
    LIFT of that operator is followed in the same node by its FINALIZE: the reader then keeps the batches' partial
    rows (stream_partials.PartialAccumulator: one moment frame per batch) and merges and completes them once, at the
    end.  A node whose chain ends at the LIFT sends those rows, and they are its sent rows.
    """
    if position is None:
        return None
    for action, following in zip(actions, actions[1:]):
        if (action.rule == 'LIFT' and action.at == position and not action.summary.functional
                and ops[action.at].kind == 'fold' and following.rule == 'FINALIZE' and following.summary == action.summary):
            return action.at
    return None


class StructRule:
    """Stage-level structural decisions (taken from the engine on the representative node)."""

    def __init__(self, ctx, derivation, cost_rule, node, source, query, cache, *, per_tile=False, reader=None):
        e = engine()
        ops = query.ops
        self.node = node
        self.per_tile = per_tile
        self.interface = node.interface
        self.summary = node.interface.summary
        self.actions = node.actions
        if self.summary and self.summary.functional:
            raise Unsupported('functional summaries are outside the structural slice')
        self.events = [a for a in node.actions if a.rule == 'LIFT' and not a.summary.functional
                       and ops[a.at].kind == 'at' and ops[a.at].aggregate in e.leaf_batching.LINEAR_EVENT_AGGREGATES]
        self.event_bytes = {a.at: e.leaf_batching.event_state_row_bytes(derivation.comp, a) for a in self.events}
        self.partial_position = getattr(cost_rule, 'partial_position', None)
        self.event_limit = getattr(cost_rule, 'event_limit', 2097152)
        self.partial_at = getattr(cost_rule, 'partial_at', False)
        self.completed_partial = None if self.events else completed_partial(node.actions, ops, self.partial_position)
        # an at-observer partial completed from columnar child frames (partial_completion_memory)
        self.completion = None
        if node.children and not self.events:
            item, _ = e.partial_completion_memory.shape(derivation.comp, node)
            if item is not None:
                self.completion = item
        self.transition = any(a.rule == 'TRANSITION' for a in node.actions)
        self.reads = not node.children
        self.multi = len(node.sources) > 1
        self.input_reasons, self.input_width_reasons = False, False
        self.position = self.summary.at + 1 if self.summary else node.interface.prefix
        self.child_interface = node.children[0].interface if node.children else None
        self.row_width = None
        self.selected = getattr(cost_rule, 'selected', False)
        self.single = getattr(cost_rule, 'single', False)
        self.window_batches = getattr(cost_rule, 'window_batches', False)
        self.time_pruning = False
        if source is not None:
            execution = e.leaf_batching.execution_source(derivation.comp, node, source)
            self.time_pruning = execution.get('read_mode') == 'certified_ranges'
        if per_tile:
            # the nodes of this stage read different objects: contracts are probed per object (tile_contract)
            self.width = None
            return
        # The decoded-row contract depends on the file and the node's projection only.
        tile = derivation.owned(node)[0].name
        binding = derivation.binding(tile, node if not node.children else None)
        columns = getattr(cost_rule, 'columns', None)
        if columns is None:
            from .model_enum import reader_probe
            columns = (reader or reader_probe)(derivation.comp, node, binding)[0]
        token = (binding.get('sha256'), binding.get('bytes'), (binding.get('storage_descriptor') or {}).get('sha256'),
                 columns, self.transition)
        if ('width', token) not in cache:
            cache[('width', token)] = WidthRule(derivation, node, query)
        self.width = cache[('width', token)]
        if source is not None:
            if ('footer', token) not in cache:
                cache[('footer', token)] = footer_facts(derivation.footer(source, node,
                                                                          predicate_pruning=not self.transition))
            footer = cache[('footer', token)]
            self.input_reasons = bool(footer['reasons'])
            self.input_width_reasons = any('width' in r for r in footer['reasons'])
            self.row_width = footer['row_width_bytes']
            self.rounding = len(footer['fields']) if footer['rounding'] else 0
            self.fields = footer['fields']
            self.declared_contract = footer['declared_width_contract']


def footer_facts(found):
    """What the planner keeps of `_Derivation.footer` (the window-independent part)."""
    return dict(reasons=list(found.get('reasons', ())), row_width_bytes=found.get('row_width_bytes'),
                fields=found.get('fields', {}), rounding='certified_bitmap_rounding_bytes' in found,
                declared_width_contract=found.get('declared_width_contract'))


EVERY_INSTANT = ('1970-01-01T00:00:00+00:00', '2200-01-01T00:00:00+00:00')
RANGE_FIELDS = ('key_range', 'key_range_manifest', 'key_range_owner', 'range_statistics')


def _registered_widths(derivation, source, obj, columns, catalog):
    """Resolve the current reader's widths against query-independent file metadata.

    Only use widths valid over the whole object. A bound from the compressed
    chunks of the retained row groups still requires the range-aware path.
    """
    if (catalog is None or not columns or source.get('schema_adapter') or source.get('prepared_events')
            or source.get('forms')):
        return None
    record = obj or source
    facts = catalog.column_facts(record)
    if facts is None:
        return None
    physical, variable = facts
    if not all(name in physical for name in columns):
        return None
    fields = {name: dict(physical[name]) for name in columns}
    if any(item['fixed_width_bytes'] is None and k not in variable for k, item in fields.items()):
        return None
    reasons = ['variable_width:' + name for name in columns if name in variable]
    width = None if reasons else sum(f['fixed_width_bytes'] for f in fields.values())
    # The caller handles empty inputs separately. A nonzero count selects
    # the same rounding and validity rules as a populated footer probe.
    prototype = dict(input_rows=1, fields=fields, reasons=reasons, row_width_bytes=width)
    e = engine()
    result = e.structural_memory._certify_input_widths(prototype, source, record, derivation.width_registry)
    if result['reasons'] or any(f.get('width_source') == e.width_contracts.FOOTER for f in fields.values()):
        return None
    return footer_facts(result)


def probe_footer(derivation, node, source, obj, transition, *, columns=None, catalog=None):
    """Footer facts of a non-empty input of one object (`obj`: a carry object of `source`, or None).

    An input without rows has no variable-width payload: the engine then leaves the declared
    and footer-bound widths of its string columns unresolved (source_memory._structural_input,
    structural_memory._certify_input_widths).  The facts kept per object are those of an input
    with rows, so when the probed range and window hold none, the whole object is probed over
    every instant; `empty_fields` gives the fields of an input without rows.
    """
    registered = _registered_widths(derivation, source, obj, columns, catalog)
    if registered is not None:
        return registered
    options = dict(predicate_pruning=not transition)
    found = derivation.footer(source, node, **(dict(options, object_descriptor=obj) if obj is not None else options))
    if found.get('input_rows') == 0:
        whole = lambda record: {k: v for k, v in record.items() if k not in RANGE_FIELDS}
        wide = dict(whole(source), start=EVERY_INSTANT[0], end=EVERY_INSTANT[1])
        found = derivation.footer(wide, node, **(dict(options, object_descriptor=whole(obj))
                                                 if obj is not None else options))
    return footer_facts(found)


def empty_fields(fields):
    """The fields of an input without rows: declared and footer-bound string widths are not resolved."""
    wc = engine().width_contracts
    unresolved = (wc.DECLARED, wc.FOOTER)
    return {name: ({k: v for k, v in field.items()
                    if k not in ('certified_width_bytes', 'width_source', 'declared_max_bytes')}
                   if field.get('width_source') in unresolved else field)
            for name, field in fields.items()}


def tile_contract(derivation, rule, tile, source, query, cache, token, *, reader=None, catalog=None):
    """(WidthRule, footer facts or None) of one object under a stage's node (probed once per object).

    `token` identifies the object and its width registry entry; the node's projection and
    the stage's transition flag complete the cache key.  The footer facts are the
    reader's decoded row bytes, the per-column widths and whether any contract is missing.
    """
    from dataclasses import replace
    from .model_enum import probe_source
    e = engine()
    node = replace(rule.node, node='probe/' + tile.name, cells=tile.cells, sources=(tile.name,), children=())
    from .model_enum import reader_probe
    columns = (reader or reader_probe)(derivation.comp, node, source)[0]
    key = (token, columns, rule.transition)
    if ('width', key) not in cache:
        cache[('width', key)] = WidthRule(derivation, node, query)
    footer = None
    if rule.reads:
        if ('footer', key) not in cache:
            cache[('footer', key)] = probe_footer(derivation, node, source, None, rule.transition,
                                                 columns=columns, catalog=catalog)
        footer = cache[('footer', key)]
    return cache[('width', key)], footer


def object_footer(derivation, rule, tile, source, obj, cache, token, *, reader=None, catalog=None):
    """Footer facts of one carry object of a tile under a stage's node (`_Derivation.footer` with
    `object_descriptor`): the decoded row bytes and per-column widths of that object under the
    tile's column bindings.  `token` identifies the object and its width registry entry."""
    from dataclasses import replace
    from .model_enum import reader_probe
    node = replace(rule.node, node='probe/' + tile.name, cells=tile.cells, sources=(tile.name,), children=())
    columns = (reader or reader_probe)(derivation.comp, node, source)[0]
    key = ('carry_footer', (token, columns, rule.transition))
    if key not in cache:
        cache[key] = probe_footer(derivation, node, source, obj, rule.transition, columns=columns, catalog=catalog)
    return cache[key]


def structural_derivation(comp, sources, profile):
    """A `_Derivation` on the representative layout for stage-level probes."""
    sm = engine().structural_memory
    return sm._Derivation(SimpleNamespace(compilation=comp, profile=profile, sources=sources), None)


def capped_union(shape, starts, window, caps, groups=None):
    """`carrier_bounds.union` with the per-window endpoint caps of the whole object.

    `shape` holds the tile shapes in read order, `starts` the first tile of each node,
    `window` the window index of each tile and `caps` (endpoints, grouped endpoints)
    per window, or None when the profile declares no whole-object statistics.
    """
    add = lambda v: np.add.reduceat(v, starts)
    if caps is None:
        endpoints, grouped = add(shape.endpoints), add(shape.group_endpoints)
    else:
        nodes = len(starts)
        owner = np.repeat(np.arange(nodes), np.diff(np.concatenate((starts, [len(window)]))))
        width = len(caps[0])
        flat = owner * width + window
        ep = np.bincount(flat, weights=shape.endpoints, minlength=nodes * width).reshape(nodes, width)
        gep = np.bincount(flat, weights=shape.group_endpoints, minlength=nodes * width).reshape(nodes, width)
        endpoints = np.minimum(ep, caps[0][None, :]).sum(axis=1)
        grouped = np.minimum(gep, caps[1][None, :]).sum(axis=1)
    # `groups`: distinct declared group values under each node, when every tile declares them
    return ShapeArr(add(shape.rows), endpoints, add(shape.keys), add(shape.groups) if groups is None else groups,
                    grouped, shape.temporal, add(shape.starts))


def window_reader_rows(rows_in, starts, handed_on):
    """Rows a window reader holds, per node: those of its largest object and those it can hand on, at most the rows it reads.

    `rows_in` are the rows read per object in read order, `starts` the first object of each node and `handed_on` the
    rows the node's chain can hand on (node_quantities: a leaf that reads with stream_windows.execute and no partial).
    """
    return np.minimum(np.add.reduceat(rows_in, starts), np.maximum.reduceat(rows_in, starts) + handed_on)


def node_quantities(rule, query, shape, *, time_bits, time_scale, is_root, runtime_bytes, kernel_bytes,
                    leaf=None, children=None, starts=None, memo=None, width=None, override=None):
    """`_Derivation.visit` for one stage.

    `leaf` (source-reading nodes): dict(input_rows, batch_rows, starts) with the kept
    rows per tile in read order and the first tile of each node; `row_width`,
    `rounding` and `input_reasons` there replace the rule's when the tiles are
    different objects.  `children`: the children's StageQuantity with `starts` the
    first child of each node.  `width` is the nodes' width contract (default: the rule's).

    `override` replaces row terms after the derivation, as axis_memory does for the tasks
    of a time exchange: `sent` (a producer keeps its whole state and every slice),
    `no_completion` (a producer prefix emits a partial state) and `received` (a reducer
    receives the transmitted slices; a completion then covers at least those rows).
    Payload bytes follow the replaced rows at their certified widths.
    """
    ops = query.ops
    width = rule.width if width is None else width
    # `memo` belongs to this node shape: operator shapes once, widths once per width contract
    memo = {} if memo is None else memo
    if 'shapes' not in memo:
        memo['shapes'] = prefix_shapes(shape, query, structural=True, selected=memo.get('selected'))
    shapes = memo['shapes']
    token = ('widths', id(width))
    if token not in memo:
        memo[token] = (width, width.widths(query, shapes, time_bits, time_scale))
    widths = memo[token][1]
    known_width = lambda position: widths is not None and widths[position] is not None
    zero = np.zeros_like(shape.rows)
    never = np.zeros(shape.rows.shape, dtype=bool)
    if leaf is not None:
        rows_in = leaf['input_rows']
        if rule.selected:
            resident_tile = rows_in if rule.single else np.minimum(rows_in, leaf['batch_rows'])
        else:
            resident_tile = rows_in
        input_rows = np.add.reduceat(rows_in, leaf['starts'])
        resident = np.add.reduceat(resident_tile, leaf['starts'])
        row_width = leaf['row_width'] if 'row_width' in leaf else rule.row_width
        rounding = leaf['rounding'] if 'rounding' in leaf else float(rule.rounding)
        if row_width is None:
            read_payload, read_unknown = zero, resident > 0
        else:
            payload_tile = np.where(resident_tile == 0, 0., resident_tile * row_width) + np.where(
                rows_in == 0, 0., rounding)
            read_payload, read_unknown = np.add.reduceat(payload_tile, leaf['starts']), never
        received = zero
        incoming_width, merge_unknown = zero, never
        input_reasons = leaf.get('input_reasons', (rule.input_reasons, rule.input_width_reasons))
        wire_reasons = input_reasons[1]
        count_value = False
        stage_unbounded = input_reasons[0]
    else:
        input_rows = resident = read_payload = zero
        read_unknown = never
        received = np.add.reduceat(children.sent, starts)
        if children.wire is None:
            incoming_width, merge_unknown = zero, received > 0
        else:
            incoming_width, merge_unknown = np.maximum.reduceat(children.wire, starts), never
        wire_reasons = children.wire_reasons
        count_value = children.count_value
        stage_unbounded = children.wire_reasons
    for action in rule.actions:
        if action.rule not in ('LIFT', 'COMPLETE', 'POINTWISE'):
            continue
        op = ops[action.at]
        if op.kind in ('at', 'fold', 'reduce'):
            safe_count = op.kind != 'fold' and op.aggregate in ('count', 'count_all')
            count_value = safe_count or (count_value and op.aggregate in ('min', 'max'))
            if safe_count and op.by == 'all':
                wire_reasons = False
            if (not count_value or shapes[action.at] is None) and not known_width(action.at + 1):
                wire_reasons = True
        elif op.kind in ('map', 'extend'):
            if not known_width(action.at + 1):
                wire_reasons = True
            count_value = False
    stage_unbounded = stage_unbounded or wire_reasons or rule.transition
    output_shape = shapes[rule.summary.at + 1] if rule.summary else shapes[rule.interface.prefix]
    if output_shape is None or (children is not None and children.unknown):
        # An operator without a row shape (a reference lookup) on the way to this stage's output, here or
        # below: the engine has no row terms for the node and keeps the enumeration estimate's memory
        # (structural_memory: status 'unbounded').  What the node reads or receives stays known.
        nothing = zero + np.nan
        return StageQuantity(input_rows=input_rows, resident_rows=resident, received=received, output=nothing,
                             sent=nothing, completion=nothing, wire=None, payload=zero, envelope=zero + np.inf,
                             final_output_rows=nothing, extra=dict(shapes=shapes, widths=widths),
                             unbounded=~never, wire_reasons=True, count_value=False, has_payload=False,
                             unknown=True)
    rows = output_shape.rows + zero
    sent = rows
    final_timeline = rows if is_root and output_shape.temporal else zero
    if leaf is not None and rule.window_batches:
        # The reader of a row-local chain that returns key windows decodes its objects one after another and keeps,
        # of an object it has finished, the windows of the rows that passed (stream_windows.execute: one object per
        # turn of its loop, `parts`).  It holds the rows of one object and the rows the chain can hand on, never
        # more than the rows it reads; the object is its largest.  (The decoded batches of an object are released
        # as they are consumed, but the measured peaks of this reader grow with the rows of the object, about 64
        # bytes a row on the monthly AWS files: a batch in place of the object is below those peaks.)  The payload
        # is counted at the widest row of the node's objects.
        held = window_reader_rows(rows_in, leaf['starts'], rows)
        if row_width is not None:
            widest = np.maximum.reduceat(np.broadcast_to(np.asarray(row_width, dtype=np.float64), rows_in.shape), leaf['starts'])
            read_payload = np.where(held == 0, 0., held * widest) + np.add.reduceat(
                np.where(rows_in == 0, 0., rounding) + np.zeros(rows_in.shape), leaf['starts'])
        resident = held
    if rule.transition:
        # The transition reader concatenates all source tables in a bundle before
        # comparing adjacent intervals. Its peak must cover every decoded tile.
        transition = dict(shapes=shapes, widths=widths)
        if leaf is not None:
            objects = np.diff(np.append(leaf['starts'], len(rows_in)))
            peak = runtime_bytes + read_payload + resident * kernel_bytes['read_decode']
            transition['decoded_inputs'] = np.where(objects > 1, peak, 0.)
        # the envelope of a transition node is never certified; only its row terms are used
        return StageQuantity(input_rows=input_rows, resident_rows=resident, received=received, output=rows,
                             sent=sent, completion=zero, wire=None, payload=zero, envelope=zero + np.inf,
                             final_output_rows=rows if is_root else zero, extra=transition,
                             unbounded=~never, wire_reasons=wire_reasons, count_value=count_value,
                             has_payload=widths is not None)
    initial = rule.child_interface
    position = initial.prefix if initial else 0
    if initial and initial.summary and not initial.summary.functional:
        position = initial.summary.at + 1
    current = shapes[position]
    completion, outputs, positions = zero, [], []
    for action in rule.actions:
        after_position = position
        if action.rule == 'LIFT':
            after_position = action.summary.end if action.summary.functional else action.at + 1
        elif action.rule == 'FINALIZE':
            after_position = action.summary.end
        elif action.rule in ('POINTWISE', 'COMPLETE', 'DEFER', 'WITNESS', 'TRANSITION'):
            after_position = action.at + 1
        after = shapes[after_position]
        if action.rule in ('FINALIZE', 'COMPLETE', 'APPLY'):
            positions.extend((position, after_position))
            if current is None or current.temporal:
                if current is None:
                    raise Unsupported('completion over an unknown shape')
                completion = received if leaf is None else current.rows + zero
                outputs.append(current.rows + zero)
                if after is None:
                    raise Unsupported('completion into an unknown shape')
                if after.temporal:
                    outputs.append(after.rows + zero)
        position, current = after_position, after
    cleanup = completion
    for value in outputs:
        cleanup = np.maximum(cleanup, value)
    cleanup = np.maximum(cleanup, final_timeline)
    k = kernel_bytes
    extra = dict(shapes=shapes, widths=widths, read_payload=read_payload)
    # Event batches of a linear at-lift (structural_memory event_terms): raw events of one batch,
    # the retained delta rows, and whether the decoded batch is released before the result.
    events = None
    if rule.events:
        raw = retained = retained_bytes = zero
        for action in rule.events:
            op = ops[action.at]
            before = shapes[action.at]
            if before is None:
                raise Unsupported('event batch over an unknown shape')
            n = before.rows + zero
            batch = n
            if leaf is not None and rule.selected and rule.partial_position == action.at:
                kernel = rows_in if rule.single else np.minimum(rows_in, leaf['batch_rows'])
                if rule.single and rule.partial_at:
                    kernel = np.minimum(rows_in, rule.event_limit)
                batch = np.minimum(n, np.maximum.reduceat(kernel, leaf['starts']))
            endpoint = before.endpoints if op.by == 'all' else before.group_endpoints
            kept = np.minimum(2 * n, endpoint) + (2 if op.by == 'all' else 0)
            raw = raw + 2 * batch
            retained = retained + kept
            retained_bytes = retained_bytes + kept * rule.event_bytes[action.at]
        events = dict(merge=received + raw + retained, retained_bytes=retained_bytes,
                      released=leaf is not None and rule.selected and not rule.single)
        extra['events'] = events
    # Columnar completion of an at-observer partial (partial_completion_memory.phases): the received
    # rows are held as columnar frames, so the merge and cleanup coefficients do not apply.
    columnar = None
    if children is not None and rule.completion is not None:
        columnar = _completion_bytes(rule.completion, received, np.maximum.reduceat(children.sent, starts),
                                     children.count_value)
        extra['columnar'] = columnar

    # A batch-reading fold merges its accumulated frames before it either
    # sends the partial or completes it. Output encoding is charged separately.
    held = held_bytes = zero
    pos = getattr(rule, 'partial_position', None)
    if (leaf is not None and rule.selected and not rule.single and pos is not None
            and ops[pos].kind == 'fold' and shapes[pos + 1] is not None):
        groups = shapes[pos + 1].rows
        batches = np.add.reduceat(np.ceil(rows_in / np.maximum(1, leaf['batch_rows'])), leaf['starts'])
        if ops[pos].by == 'key':
            # Rows are ordered by key within each object. A key can span
            # consecutive batches and can occur again in every object.
            if leaf.get('keys_cap') is not None:
                groups = np.minimum(groups, leaf['keys_cap'])
            objects = np.diff(np.append(leaf['starts'], len(rows_in)))
            held = groups * objects + np.maximum(0., batches - objects)
        else:
            # When the grouping column differs from the ordering key the
            # same group can contribute one partial in every batch.
            held = groups * batches
        held = np.minimum(input_rows, held)
        per_row = k['merge']
        if getattr(rule, 'completed_partial', None) is not None:
            per_row += k['timeline_cleanup']
        held_bytes = held * per_row
    extra.update(held_partial_rows=held, held_partial_bytes=held_bytes)

    resized = never
    if override:
        if 'received' in override:
            new = override['received'] + zero
            resized = resized | ((received == 0) & (new > 0))
            cleanup = np.where(completion > 0, np.maximum(cleanup, new), cleanup)
            received = new
        if 'sent' in override:
            new = override['sent'] + zero
            resized = resized | ((sent == 0) & (new > 0))
            sent = new
        if override.get('no_completion'):
            cleanup = zero
    extra['completion_input'] = completion

    def envelope_of(read, merge, clean, encode, *, contract=True):
        """Bytes of one invocation from the four payload terms (structural_memory._node_kernel_phase).

        An event node is the larger of two phases (the last batch with its raw events, or the
        result with the batch released); the retained delta rows are payload in both.  Payload
        bytes count only under a width contract (`contract`), but the phase is chosen with them.
        """
        if events is not None:
            shared = merge + events['retained_bytes']
            batch_rows = resident * k['read_decode'] + events['merge'] * k['merge']
            batch_payload = read + shared
            if events['released']:
                # The input payload and fixed event slots are known even
                # when the output width is unavailable.
                extra['event_batch'] = (runtime_bytes + events['merge'] * k['merge'] + events['retained_bytes'],
                                        resident * k['read_decode'] + read_payload)
            kept = zero if events['released'] else resident
            result_rows = (kept * k['read_decode'] + received * k['merge'] + cleanup * k['timeline_cleanup']
                           + sent * k['encode'])
            result_payload = (zero if events['released'] else read) + shared + clean + encode
            first = batch_rows + batch_payload >= result_rows + result_payload
            rows_part = np.where(first, batch_rows, result_rows)
            payload_part = np.where(first, batch_payload, result_payload)
            return runtime_bytes + rows_part + (payload_part if contract else 0.)
        if columnar is not None:
            return runtime_bytes + resident * k['read_decode'] + sent * k['encode'] + read + encode + columnar
        return runtime_bytes + (resident * k['read_decode'] + received * k['merge'] + cleanup * k['timeline_cleanup']
                                + sent * k['encode']) + held_bytes + read + merge + clean + encode
    if widths is None:
        # no width contract: the engine keeps the row terms only (no certified payload)
        return StageQuantity(input_rows=input_rows, resident_rows=resident, received=received, output=rows,
                             sent=sent, completion=cleanup, wire=None, payload=zero,
                             envelope=envelope_of(zero, zero, zero, zero, contract=False),
                             final_output_rows=rows if is_root else zero,
                             extra=extra, unbounded=never | stage_unbounded, wire_reasons=wire_reasons,
                             count_value=count_value, has_payload=False)
    wire = widths[rule.position]
    multiply = lambda count, width: np.where(count == 0, 0., count * width)
    if wire is None:
        encode_payload, encode_unknown = zero, sent > 0
    else:
        wire = wire + zero
        encode_payload, encode_unknown = multiply(sent, wire), never
    cleanup_width, cleanup_known = zero, True
    for i in positions:
        if widths[i] is None:
            cleanup_known = False
            break
        cleanup_width = np.maximum(cleanup_width, widths[i])
    if cleanup_known and is_root and output_shape.temporal:
        # the final timeline's width counts only when the root emits rows
        if wire is None:
            cleanup_known = not bool((final_timeline > 0).any())
        else:
            cleanup_width = np.where(final_timeline > 0, np.maximum(cleanup_width, wire), cleanup_width)
    if cleanup_known:
        cleanup_payload, cleanup_unknown = multiply(cleanup, cleanup_width), never
    else:
        cleanup_payload, cleanup_unknown = zero, cleanup > 0
    merge_payload = multiply(received, incoming_width)
    payload = read_payload + merge_payload + encode_payload + cleanup_payload
    # a payload resized from zero rows has no certified width to scale (axis_memory._resize_payload)
    unbounded = stage_unbounded | read_unknown | merge_unknown | encode_unknown | cleanup_unknown | resized
    extra.update(merge_payload=merge_payload, encode_payload=encode_payload, cleanup_payload=cleanup_payload)
    if wire is not None:
        # certified_numeric_domain: the numeric domain of the certified wire width
        extra['numeric'] = widths.domains[rule.position]
    return StageQuantity(input_rows=input_rows, resident_rows=resident, received=received, output=rows, sent=sent,
                         completion=cleanup, wire=wire, payload=payload,
                         envelope=envelope_of(read_payload, merge_payload, cleanup_payload, encode_payload),
                         final_output_rows=rows if is_root else zero, extra=extra, unbounded=unbounded,
                         wire_reasons=wire_reasons, count_value=count_value, has_payload=True)


def _completion_bytes(item, received, largest_child, count_coordinates):
    """Peak live bytes of partial_completion_memory.phases for arrays of received rows."""
    pcm = engine().partial_completion_memory
    b = pcm.widths(item, count_coordinates=count_coordinates)
    r, n = received, largest_child
    wire = r * b['wire']
    phases = (wire + r * b['parts'] + n * b['child'],
              wire + r * b['parts'] + r * b['frames'],
              wire + 3 * r * b['frames'] + r * pcm.IDX,
              wire + 2 * r * b['frames'] + r * (item['width'] * pcm.INT128 + pcm.INT64 + pcm.INT64),
              wire + r * (b['frames'] + pcm.INT64) + r * b['active'],
              wire + r * (b['active'] + b['decoded'] + b['scan']),
              wire + r * (b['active'] + b['coalesced'] + b['suffix']))
    peak = phases[0]
    for value in phases[1:]:
        peak = np.maximum(peak, value)
    return peak
