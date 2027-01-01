"""Original-file range exchange contracts, routing and explicit footer-bound plans."""
from dataclasses import dataclass

import polars as pl

from .algebra import NotAdmitted
from .key_ranges import KeyRangeOwnership


@dataclass(frozen=True)
class RangeCoPartition:
    """Join-field colocation using the RHS's certified native key cuts."""
    fields: tuple[tuple[str, str], ...]
    ownership: KeyRangeOwnership

    def validate(self, keys, inputs):
        self.ownership.validate(keys)
        names = [name for name, _ in self.fields]
        if (type(self.fields) is not tuple or len(names) != len(set(names))
                or set(names) != {'history', *inputs} or len(inputs) != 1
                or any(not isinstance(f, str) or not f or f.startswith(('$', '__'))
                       for _, f in self.fields)
                or len(self.ownership.key_columns) != 1
                or self.ownership.key_encoding != 'tpcbih_scd2_v1'):
            raise NotAdmitted('KEY_EXCHANGE', 'One original integer-key RHS is required')

    def unit_of(self, values, relation='history'):
        field = dict(self.fields).get(relation)
        if field not in values:
            raise NotAdmitted('KEY_EXCHANGE', 'Missing immutable join field')
        return self.ownership.unit_of(values[field])

    def certify_object(self, manifest, reference, footer, *, producer, binding):
        """Bind an opt-in producer object's content and authenticated offsets."""
        from .key_exchange_objects import validate_publication
        return validate_publication(self, manifest, reference, footer, producer=producer, binding=binding)


KEY_PREFIX, KEY_SUFFIX = '{"key":"', '"}'


def canonical_key(column):
    """Recognize the canonical integer key encoding. Return the original text and Int128 key only
    when conversion preserves its exact representation. Other encodings use the general decoder."""
    if column.dtype != pl.String or column.null_count():
        return None
    text = column.str.strip_prefix(KEY_PREFIX).str.strip_suffix(KEY_SUFFIX)
    if (text.str.len_bytes() != column.str.len_bytes() - (len(KEY_PREFIX) + len(KEY_SUFFIX))).any():
        return None
    if (text.str.starts_with('+') | text.str.starts_with('-0')
            | (text.str.starts_with('0') & (text.str.len_bytes() > 1))).any():
        return None
    native = text.cast(pl.Int64, strict=False)
    if native.null_count():
        native = text.cast(pl.Int128, strict=False)
        if native.null_count():
            return None
    return text, native


def range_indices(table, description, contract, relation='history'):
    """Binary-search the exact native cuts, with equality owned by the right range."""
    field = dict(contract.fields).get(relation)
    desc = description.get('fields', {}).get(field, {})
    try:
        fast = canonical_key(table[desc['column']]) if desc.get('kind') == 'string' else None
        if desc.get('kind') == 'native_integer_key':
            from .compact_join import FORMAT
            native = table[desc['column']]
            if (description.get('format') != FORMAT or description.get('relation') != relation
                    or native.dtype != pl.Int64 or native.null_count()):
                raise NotAdmitted('KEY_EXCHANGE', 'Invalid native routing key')
        elif fast is not None:
            native = fast[1]
        else:
            if desc.get('kind') == 'json_struct':
                text = table[desc['column']].struct.field('key')
            elif desc.get('kind') == 'string':
                text = table[desc['column']].str.json_decode(pl.Struct({'key': pl.String})).struct.field('key')
            elif desc.get('kind') == 'literal' and isinstance(desc.get('value'), str):
                text = pl.Series('key', [desc['value']] * table.height).cast(pl.String).str.json_decode(
                    pl.Struct({'key': pl.String})).struct.field('key')
            else:
                raise NotAdmitted('KEY_EXCHANGE', 'Routing needs the certified original key encoding')
            native = text.cast(pl.Int128, strict=True)
            if native.null_count() or (native.cast(pl.String) != text).any():
                raise NotAdmitted('KEY_EXCHANGE', 'Noncanonical or null native join key')
        values = [cut[0] for cut in contract.ownership.cuts]
        # Int64 search when the keys and every cut fit, else Int128.
        if native.dtype != pl.Int64 or any(type(v) is not int or not -2 ** 63 <= v < 2 ** 63 for v in values):
            native = native.cast(pl.Int128)
        cuts = pl.Series('cuts', values, dtype=native.dtype)
        return cuts.search_sorted(native, side='right')
    except (pl.exceptions.PolarsError, KeyError) as error:
        raise NotAdmitted('KEY_EXCHANGE', 'Routing key differs from its certified integer domain') from error


def split_ranges(table, description, contract):
    """One typed payload per certified range, including empty payloads.

    One grouping pass replaces a full-table filter per range. Rows keep their
    input order within each range and an absent range gets the empty frame of
    the same schema, so every payload equals the per-range filter's frame.
    """
    units = contract.ownership.units
    if not table.height:
        return {u: (table, {**description, 'rows': 0}) for u in units}
    index = range_indices(table, description, contract)
    column = '__vivace_range_unit'
    if column in table.columns:
        raise NotAdmitted('KEY_EXCHANGE', 'Reserved routing column in an exchange payload')
    groups = table.with_columns(index.alias(column)).partition_by(
        column, as_dict=True, maintain_order=True, include_key=False)
    empty = table.clear()
    result = {}
    for number, unit in enumerate(units):
        frame = groups.get((number,), empty)
        result[unit] = frame, {**description, 'rows': frame.height}
    return result


def validate_range_table(table, description, contract, unit, relation='history'):
    if unit not in contract.ownership.units:
        raise NotAdmitted('KEY_EXCHANGE', 'Unknown range owner')
    if table.height and (range_indices(table, description, contract, relation)
                         != contract.ownership.units.index(unit)).any():
        raise NotAdmitted('KEY_EXCHANGE', 'Payload contains keys belonging to another range')


def range_groups(footer, width):
    """Return row-group lookup and byte-count functions for ranges [lo, hi).

    Compare integer bounds in arrays shared by all ranges of a footer.
    """
    import numpy as np
    from .key_ranges import footer_groups
    groups = footer['row_groups']
    sizes = np.array([[g[k] for k in ('rows', 'compressed_bytes', 'uncompressed_bytes')] for g in groups],
                     dtype=np.int64).reshape(len(groups), 3)
    totals = lambda selected: tuple(sizes[selected].sum(axis=0).tolist())
    small = lambda v: type(v) is int and -2 ** 62 < v < 2 ** 62
    filled = [g for g in groups if g['rows']]
    if not filled or not all(small(g['key_min']) and small(g['key_max']) for g in filled):
        return (lambda lo, hi: footer_groups(footer, lo, hi, width)), totals
    low = np.array([g['key_min'] if g['rows'] else 0 for g in groups], dtype=np.int64)
    high = np.array([g['key_max'] if g['rows'] else 0 for g in groups], dtype=np.int64)

    def held(lo, hi):
        if not all(edge is None or small(edge[0]) for edge in (lo, hi)):
            return footer_groups(footer, lo, hi, width)
        keep = sizes[:, 0] > 0
        if lo is not None:
            keep = keep & (high >= lo[0])
        if hi is not None:
            keep = keep & ((low < hi[0]) if width == 1 else (low <= hi[0]))
        return np.flatnonzero(keep).tolist()
    return held, totals


def validate_manifest(source, footer, manifest):
    """Bind exhaustive half-open ranges to the original object's footer index.

    Row groups, decode upper counts and byte estimates are recomputed from the
    footer bounds (key_ranges.group_overlaps). Per-range row counts are planner
    metadata: each must lie within its decode upper count and together they
    must cover the object's rows. The runtime routes by the cuts alone.
    """
    from .key_ranges import INDEX_KIND, validate_footer
    from .original_scd2 import raw_key_columns
    validate_footer(footer, source, raw_key_columns(source))
    if footer['kind'] != INDEX_KIND:
        raise NotAdmitted('KEY_EXCHANGE_FOOTER', 'Range exchange needs the full footer index of each original')
    recorded = manifest.get('object', {})
    if (manifest.get('kind') != 'native_key_range_manifest_v1'
            or manifest.get('coverage') != 'exhaustive_disjoint_native_tuple_half_open'
            or manifest.get('key_columns') != footer['key_columns']
            or recorded.get('bytes') != source.get('bytes')
            or any(k in recorded and recorded[k] != source.get(k) for k in ('sha256', 'footer_sha256'))
            or manifest.get('rows') != footer['rows']):
        raise NotAdmitted('KEY_EXCHANGE_FOOTER', 'Original range manifest differs from its footer index')
    cuts, ranges = manifest.get('cuts'), manifest.get('ranges')
    if not isinstance(cuts, list) or not isinstance(ranges, list) or len(ranges) != len(cuts)+1:
        raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Ranges must cover every cut')
    edges = [None, *cuts, None]
    width = len(footer['key_columns'])
    held, totals = range_groups(footer, width)
    for index, entry in enumerate(ranges):
        if (entry.get('key_range') != dict(columns=footer['key_columns'], lo=edges[index], hi=edges[index+1])
                or type(entry.get('rows')) is not int or entry['rows'] < 0):
            raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Range boundaries or row counts differ')
        selected = held(*edges[index:index+2])
        rows, compressed, uncompressed = totals(selected)
        if (entry.get('row_groups') != selected
                or entry.get('decoded_row_upper') != rows
                or entry.get('compressed_bytes_estimate') != compressed
                or entry.get('uncompressed_bytes_estimate') != uncompressed
                or entry['rows'] > entry['decoded_row_upper']):
            raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Range decode coverage differs from the footer index')
    if sum(e['rows'] for e in ranges) != footer['rows']:
        raise NotAdmitted('KEY_EXCHANGE_COVERAGE', 'Range row counts do not cover the original')


def producer_query(query):
    """Push only left-only conjuncts through one inner temporal intersection."""
    from .algebra import Expr, Op, Query, expr, lit
    if (len(query.inputs) != 1 or query.inputs[0].source or not query.ops
            or query.ops[0].kind != 'aligned_join' or query.ops[0].aggregate
            or query.ops[0].columns[0] != query.inputs[0].name
            or query.ops[0].columns[2:4] != ('key', 'key')
            or any(op.kind == 'aligned_join' for op in query.ops[1:])):
        raise NotAdmitted('KEY_EXCHANGE', 'One raw inner timeline join preserving left identity is required')
    imported = {alias for alias, _ in query.ops[0].assignments}

    def references(value):
        if not isinstance(value, Expr):
            return set()
        return {value.args[0]} if value.op == 'field' else set().union(*(references(a) for a in value.args))

    def conjuncts(value):
        if value.op == 'and':
            return [part for a in value.args for part in conjuncts(a)]
        return [value]

    pushed = []
    for op in query.ops[1:]:
        if op.kind != 'select':
            break
        pushed.extend(term for term in conjuncts(op.expression) if not references(term) & imported)
    predicate = lit(True)
    for term in pushed:
        predicate = expr('and', predicate, term)
    return Query((Op('select', expression=predicate),), input_types=query.input_types)


def physical_options(value=None):
    """Explicit physical refinements; an all-default request has no wire field."""
    defaults = dict(storage='partition_objects', join='hash', row_group_rows=131072,
                    chunk_rows=65536, merge_fan_in=8)
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) - (set(defaults)|{'producer_sort'}):
        raise NotAdmitted('KEY_EXCHANGE_OPTIONS', 'Unknown physical exchange option')
    options = {**defaults, **value}
    if (options['storage'] not in ('partition_objects', 'producer_row_groups')
            or options['join'] not in ('hash', 'chunked_sort_merge')
            or any(type(options[k]) is not int or not 1 <= options[k] <= 131072
                   for k in ('row_group_rows', 'chunk_rows'))
            or type(options['merge_fan_in']) is not int or not 2 <= options['merge_fan_in'] <= 16):
        raise NotAdmitted('KEY_EXCHANGE_OPTIONS', 'Invalid storage, join or bounded batch option')
    if ('producer_sort' in options and (type(options['producer_sort']) is not bool
            or options['producer_sort'] and options['join']!='chunked_sort_merge')):
        raise NotAdmitted('KEY_EXCHANGE_OPTIONS','Producer sorting requires the chunked merge join')
    if not options.get('producer_sort'):options.pop('producer_sort',None)
    return options if options['storage'] != 'partition_objects' or options['join'] != 'hash' else {}


DERIVED = '_exchange_derived'       # the attribute under which a planner leaves a Derived with the root plan


class Derived:
    """What a planner has derived of one exchange contract, for `derive` in the same process.

    Selecting a join plan takes the ranges of both originals, their checks against the footer indexes, and the plan
    searches of the key layout, the sliced layout and the producers' prefix; building the graph of the plan took them all
    again, up to a quarter of the time a join was prepared in. They are used only for the very objects they were made of.
    """

    def __init__(self, contract, **made):
        self.contract = contract        # (left source, footer, manifest, right source, footer, manifest, affinity)
        self.__dict__.update(made)

    def serves(self, query, contract, time_parts):
        return (self.query == query and self.time_parts == time_parts and len(contract) == len(self.contract)
                and all(a is b for a, b in zip(contract, self.contract)))


def derive(query, left_source, left_footer, left_manifest,
           right_source, right_footer, right_manifest, affinity, *, time_parts=1, exchange_options=None,
           time_exchange_objects='partition_objects', known=None):
    """Build an explicit physical proof, independent of automatic candidate pricing.

    Both originals are bound through their footer indexes. Any strictly
    increasing native cuts are admitted: routing bisects the same cuts that
    assign footer row groups, and every reader filters by its exact range.
    `known`: a `Derived` of this contract; its parts are the ones made here.
    """
    from dataclasses import replace
    from hashlib import sha256
    from .algebra import HISTORY, input_schemas
    from .analysis import analyze
    from .co_partition import validate_identity_affinity
    from .key_ranges import key_source_identity, json_digest
    from .native_objects import key_range_manifest
    from .planner import compile_query, layout, Interface, Tree, trees, _compile_trees
    from .runtime_common import json_bytes
    from .runtime_common import leaf_nodes
    from .serde import encode
    from .time_tiling import window_cuts

    prefix_query = producer_query(query)
    if time_exchange_objects not in ('partition_objects','single') or (
            time_exchange_objects=='single' and time_parts<=1):
        raise NotAdmitted('TIME_EXCHANGE_OPTIONS','Single objects require time-partition reducers')
    options = physical_options(exchange_options)
    if options.get('join') == 'chunked_sort_merge':
        from .broadcast_join import filtering_contract
        filtering_contract(query)
    if any(source.get('carry_sources') for source in (left_source, right_source)):
        raise NotAdmitted('KEY_EXCHANGE', 'Cross-object identity affinity needs its own complete-history proof')
    if input_schemas(query)[query.inputs[0].name].kind != 'timeline':
        raise NotAdmitted('KEY_EXCHANGE', 'The right original must be a timeline')
    if known is not None and not known.serves(query, (left_source, left_footer, left_manifest, right_source, right_footer,
                                                      right_manifest, affinity), time_parts):
        known = None
    field = query.ops[0].columns[1]
    if known is None:
        for source, footer, manifest in ((left_source, left_footer, left_manifest),
                                         (right_source, right_footer, right_manifest)):
            validate_manifest(source, footer, manifest)
        validate_identity_affinity(affinity, left_source, left_footer, field)
        left_layout, left_sources = key_range_manifest([left_source],
            {key_source_identity(left_source): left_footer}, left_manifest['cuts'])
        right_layout, right_sources = key_range_manifest([right_source],
            {key_source_identity(right_source): right_footer}, right_manifest['cuts'])
        if left_layout.cuts != right_layout.cuts or left_source['epoch'] != right_source['epoch']:
            raise NotAdmitted('KEY_EXCHANGE', 'Both originals require one exact query window and epoch')
        raw = dict(query=encode(query), left_source=left_source, left_footer=left_footer,
            left_manifest=left_manifest, right_source=right_source, right_footer=right_footer,
            right_manifest=right_manifest, affinity=affinity, time_parts=time_parts)
        digest = sha256(json_bytes(raw)).hexdigest()
    else:
        left_layout, left_sources = known.left_layout, known.left_sources
        right_layout, right_sources = known.right_layout, known.right_sources
        raw, digest = dict(known.raw), known.digest
    # Storage/kernel refinements preserve the logical snapshot and all result
    # interfaces; the physical certificate below authenticates these options.
    if options:
        raw['exchange_options'] = options
    if time_exchange_objects=='single':
        raw['time_exchange_objects']='single'
    colocated = RangeCoPartition(((HISTORY, field), (query.inputs[0].name, 'key')),
                                 right_layout.key_range_ownership)
    spec = replace(layout(colocated.ownership.units, left_layout.cuts, 'K', len(colocated.ownership.units)),
                   inputs=(query.inputs[0].name,), co_partition=colocated, snapshot=digest)
    spec.validate()
    if type(time_parts) is not int or time_parts < 1:
        raise NotAdmitted('KEY_EXCHANGE', 'A positive explicit time subdivision is required')
    # Use the direct layout for the key stage. Time subdivision needs only its analysis and layout.
    if known is not None and known.spec == spec:
        key_comp = known.key_comp
    else:
        known, key_comp = None, compile_query(query, spec, witness_rounds=False, tree_names=('direct',))
    at_positions =[i for i, op in enumerate(query.ops) if op.kind == 'at']
    if at_positions and (len(at_positions) != 1 or any(op.kind not in
            ('aligned_join', 'select', 'extend', 'project', 'map') for op in query.ops[:at_positions[0]])):
        raise NotAdmitted('KEY_EXCHANGE', 'Only an intersection and pointwise prefix can precede time exchange')
    if not at_positions and time_parts != 1:
        raise NotAdmitted('KEY_EXCHANGE', 'Key-to-global completion has no time subdivision')
    comp = key_comp
    if known is not None:
        comp = replace(key_comp, layout=known.layout, plans=[known.root])
    elif time_parts > 1:
        refined = layout(spec.keys, window_cuts(spec, time_parts, microseconds=True), 'TK', len(spec.keys))
        refined = replace(refined, inputs=spec.inputs, co_partition=colocated,
                          snapshot=sha256(json_bytes(dict(parent=digest, cuts=encode(refined.cuts)))).hexdigest())
        comp = _compile_trees(query, refined, key_comp.analysis,
            (next(t for t in trees(refined) if t.name == 'time_first'),),
            Interface(len(query.ops)), witness_rounds=False)

    def eligible(root):
        leaves = list(leaf_nodes(root))
        if not root.children or len({n.interface for n in leaves}) != 1:
            return False
        summary = leaves[0].interface.summary
        if summary is None or summary.representation != 'observation' or summary.functional:
            return False
        if at_positions:
            return summary.at == at_positions[0] and summary.end == summary.at+1
        return summary.end == len(query.ops) and query.ops[summary.at].kind == 'reduce'

    plans = [p for p in comp.plans if p.node == ('time_first' if time_parts > 1 else 'direct') and eligible(p)]
    if not plans:
        raise NotAdmitted('KEY_EXCHANGE', 'No certified key-complete observation interface')
    root = max(plans, key=lambda p: (p.schedule_score, p.fingerprint)) if known is None else known.root
    routes, time_nodes, time_outputs, node_wire = {}, {}, {}, {}
    if known is not None and time_parts == 1:
        key_nodes = {n.node: n for n in root.children}
    elif time_parts == 1:
        keys = {child.node: replace(child, node='key/'+child.node) for child in root.children}
        root = replace(root, children=tuple(keys[c.node] for c in root.children))
        key_nodes = {n.node: n for n in keys.values()}
    else:
        aliases = list(leaf_nodes(root))
        state = aliases[0].interface
        key_nodes = {}
        # Key nodes share the serialized refined layout.
        layout_wire = encode(comp.layout)
        # Serialize each target leaf once by its node ID.
        from .serde import encode_replacing
        programs = {}
        node_wire = {}
        targets_by_unit = {}
        for n in aliases:
            key = id(n.interface), id(n.actions)
            if key not in programs:
                programs[key] = {"interface": encode(n.interface), "actions": encode(n.actions)}
            node_wire[id(n)] = encode_replacing(n, programs[key])
            units = {k for k, _ in n.cells}
            if len(units) == 1:
                targets_by_unit.setdefault(next(iter(units)), []).append(n)
        # The producers run the same query over the same layout. Validate the
        # layout and infer its requirements once, retaining plans per owner.
        forest = tuple(Tree('key/'+tile.name, tile.cells, sources=(tile.name,)) for tile in spec.tiles)
        candidates = _compile_trees(query, spec, key_comp.analysis, forest, state, witness_rounds=False)
        plans_by_owner = {}
        for candidate in candidates.plans:
            plans_by_owner.setdefault(candidate.node, []).append(candidate)
        for tree in forest:
            choices = plans_by_owner.get(tree.name)
            if not choices:
                raise NotAdmitted('KEY_EXCHANGE', 'Whole-window key completion cannot produce the slice interface')
            node = max(choices, key=lambda p: (p.schedule_score, p.fingerprint))
            key_nodes[node.node] = node
            unit = next(iter(tree.cells))[0]
            targets = targets_by_unit.get(unit, [])
            routes.update({n.node: node.node for n in targets})
            time_outputs[node.node] = dict(layout=layout_wire, source_snapshot=spec.snapshot,
                                           targets=[node_wire[id(n)] for n in targets])
            if time_exchange_objects=='single':
                time_outputs[node.node]['time_exchange_objects']='single'
        time_nodes = {n.node: n for n in root.children}
    prefix_comp = known.prefix_comp if known is not None else compile_query(
        prefix_query, left_layout, witness_rounds=False, tree_names=('direct',))
    prefix = next(p for p in prefix_comp.plans if p.node == 'direct')
    producers = {f'read/{c.node}': replace(c, node=f'read/{c.node}') for c in prefix.children}
    right_by_unit = {next(iter(t.cells))[0]: right_sources[t.name] for t in right_layout.tiles}
    certificate = dict(kind='runtime_key_range_exchange_v1', route='native_integer_bisect_right',
        cuts=right_manifest['cuts'], right_footer_sha256=json_digest(right_footer),
        right_manifest_sha256=sha256(json_bytes(right_manifest)).hexdigest(),
        affinity_sha256=sha256(json_bytes(affinity)).hexdigest(),
        coverage=dict(producers=sorted(producers), partitions=list(spec.keys),
                      objects=len(producers)*len(spec.keys), disjoint_complete=True),
        completion='key_then_time_then_global' if at_positions else 'key_then_global',
        boundary_state=(dict(rule='half_open_step_state_carry_v1', time_cuts=encode(comp.layout.cuts),
                             interface=encode(next(iter(key_nodes.values())).interface)) if at_positions else None),
        source_snapshot=digest)
    if not options:
        from .compact_join import derive as compact_rule
        rule = compact_rule(query, key_comp.analysis, left_source, right_source, affinity)
        if rule:
            certificate['compact_join'] = rule
    if options:
        certificate['physical_options'] = options
        if options['storage'] == 'producer_row_groups':
            certificate['coverage']['objects'] = len(producers)
            certificate['object_layout'] = dict(kind='producer_parquet_row_groups_v1',
                manifests='authenticated_footer_byte_ranges', partition_entries=len(producers)*len(spec.keys),
                object_digest='committed_sha256', offset_digest='sha256_canonical_span_manifest',
                data_digest='sha256_per_selected_span')
    if time_exchange_objects=='single':
        certificate['time_exchange_objects']=dict(storage='producer_row_groups',
            producer_count=len(key_nodes),partition_count=time_parts,span_digest='sha256')
    return dict(raw=raw, compilation=comp, root=root, producer_compilation=prefix_comp,
        key_compilation=key_comp, producers=producers, key_nodes=key_nodes, left_sources=left_sources,
        right_sources=right_by_unit, certificate=certificate, routes=routes, time_nodes=time_nodes,
        time_outputs=time_outputs, node_wire=node_wire)
