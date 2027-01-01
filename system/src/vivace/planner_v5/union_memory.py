"""Declared-column workspace floor for a materialized raw-ready union.

Unknown numeric suffix widths remain unknown. A known input column still
occupies its declared width while ready_merge sorts the union. This module
uses the cached structural row bounds and typed source fields; it reads no
source objects, observations, or receipt-specific adjustment.
"""
from dataclasses import replace
from math import isfinite
import json

# Physical buffers in ready_merge/read_bundle/coalesce, not fitted constants:
# the decoded children, the contiguous sort input, and the sorted result.
FRAME_COPIES = 3
INDEX_BYTES = 4
VALIDITY_BYTES = 0.125
VIEW_BYTES = 16
INT128_BYTES = 16


def shape(compilation, node):
    from vivace.observation_exec.algebra import infer
    if not node.children or not node.actions or node.actions[0].rule != 'MERGE':
        return None
    interface = node.children[0].interface
    if interface.summary is not None or any(c.interface != interface for c in node.children):
        return None
    schema = infer(compilation.query)[0][interface.prefix]
    if schema.kind != 'timeline':
        return None
    return dict(prefix=interface.prefix, identity=schema.identity,
                suffix=any(a.rule != 'MERGE' for a in node.actions))


def _walk(node):
    yield node
    for child in node.children:
        yield from _walk(child)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) and value >= 0


def _text_bytes(field):
    if field is None:
        return None
    kind = field.get('type', '').lower()
    if kind in ('string', 'large_string', 'string_view'):
        width = field.get('certified_width_bytes')
        return max(0, width - VIEW_BYTES - VALIDITY_BYTES) if _number(width) else None
    # A fixed-width integer cast has a decimal representation with at most
    # ceil(bits*log10(2)) digits and a sign. No source value is sampled.
    if kind.startswith(('int', 'uint')) and kind.lstrip('uint').isdigit():
        bits = int(kind.lstrip('uint'))
        return (bits * 30103 + 99999) // 100000 + 1
    if kind in ('bool', 'boolean'):
        return 5
    return None


def _source_widths(source, fields, live, numeric_unchanged, logical_types):
    widths = {'$from': INT128_BYTES + VALIDITY_BYTES, '$to': INT128_BYTES + VALIDITY_BYTES}
    aliases = {'value': source.get('value_column'), 'group': source.get('group_column'),
               **source.get('extra_columns', {})}
    for name in live:
        if name not in numeric_unchanged:
            continue
        if name == 'key':
            keys = source.get('pk_columns', ())
            lengths = [_text_bytes(fields.get(k)) for k in keys]
            if keys and all(n is not None for n in lengths):
                # JSON identity materialization, including quotes, separators,
                # and worst-case six-byte escapes of an input UTF-8 byte.
                payload = 2 + max(0, len(keys)-1) + sum(
                    len(json.dumps(k, ensure_ascii=False).encode()) + 3 + 6*n
                    for k, n in zip(keys, lengths))
                widths[name] = VIEW_BYTES + VALIDITY_BYTES + payload
            continue
        field = fields.get(aliases.get(name, name))
        text = _text_bytes(field)
        if name == 'group' and 'group_literal_value' in source:
            text = len(str(source['group_literal_value']).encode())
        if logical_types.get(name) == 'string' and (name == 'group' or (field and 'string' in field.get('type', '').lower())):
            if text is not None:
                widths[name] = VIEW_BYTES + VALIDITY_BYTES + text
        elif field and name in numeric_unchanged:
            kind = field.get('type', '').lower()
            if kind.startswith(('int', 'uint', 'decimal')):
                widths[name] = INT128_BYTES + VALIDITY_BYTES
            elif kind in ('bool', 'boolean'):
                widths[name] = 2 * VALIDITY_BYTES
    return widths


def declared_columns(candidate, node, quantities, prefix):
    """Intersect known columns over contributing sources; omit unknown columns.

    Time columns use the Int128 normalization of ready_merge. Numeric values
    transformed by an aggregate/map have a separate exact-width obligation.
    Their absence does not erase known time/identity/string columns.
    """
    comp = candidate.compilation
    from vivace.observation_exec.algebra import infer
    logical_types = infer(comp.query)[0][prefix].types
    live = set(comp.analysis.live[prefix])
    unchanged = set(live)
    for op in comp.query.ops[:prefix]:
        if op.kind in ('map', 'at', 'fold', 'reduce', 'rank', 'aligned_join'):
            unchanged.discard('value')
        if op.kind == 'extend':
            unchanged.difference_update(name for name, _ in op.assignments)
    entries = []
    for leaf in _walk(node):
        if leaf.children:
            continue
        q = quantities.get(leaf.node, {})
        seen = set()
        for item in q.get('inputs', ()):
            if item.get('operand') not in ('primary', 'carry'):
                continue
            source = candidate.sources.get(item.get('binding'))
            seen.add(item.get('binding'))
            entries.append(_source_widths(source or {}, item.get('fields', {}), live, unchanged, logical_types))
        for missing in set(leaf.sources) - seen:
            entries.append(_source_widths(candidate.sources.get(missing, {}), {}, live, unchanged, logical_types))
    if not entries:
        return {}, sorted(live | {'$from', '$to'})
    wanted = live | {'$from', '$to'}
    known = {k: max(e[k] for e in entries) for k in wanted if all(k in e for e in entries)}
    return known, sorted(wanted - set(known))


def workspace(candidate, node, quantities):
    form = shape(candidate.compilation, node)
    if form is None:
        return None
    rows = quantities.get(node.node, {}).get('received_rows')
    if not _number(rows):
        return None
    columns, unknown = declared_columns(candidate, node, quantities, form['prefix'])
    if not columns:
        return None
    width = sum(columns.values())
    # Positional scan masks occupy less than the sort index; the largest of
    # sort and scan phases keeps the index allocation in this lower envelope.
    amount = rows * (FRAME_COPIES * width + INDEX_BYTES)
    return dict(rows=rows, columns=columns, unknown_columns=unknown,
                declared_row_bytes=width, frame_copies=FRAME_COPIES, index_bytes=INDEX_BYTES,
                workspace_bytes=amount, scope='known_columns_only',
                numeric_suffix_bound_certified=False, allocator_retention_included=False,
                basis='decoded children + contiguous sort input + sorted output + UInt32 sort index')



def task_workspace(candidate, node, quantities):
    direct = workspace(candidate, node, quantities)
    if direct is not None:
        return direct
    inside = quantities.get(node.node, {}).get('internal_nodes')
    if node.children or not inside:
        return None
    from vivace.observation_exec.planner import refine_source_bundle
    tree = refine_source_bundle(candidate.compilation, node)
    terms = [{**value, 'internal_node': part.node} for part in _walk(tree)
             if (value := workspace(candidate, part, inside)) is not None]
    if not terms:
        return None
    # Serial internal reducers spill their outputs; their peaks are sequential.
    return max(terms, key=lambda value: value['workspace_bytes'])

def apply(candidate):
    """Replace the legacy input-buffer portion by at least the known union width.

    Bounded structural admission is max-combined with the declared frame
    envelope. For an unbounded numeric contract, retain the existing fallback for all remaining
    work and increase its input buffer by the missing declared-column bytes.
    Reapplication restores the stored original values before evaluating the
    floor; REPORT floors remain a separate max-combination.
    """
    estimate = candidate.estimate or {}
    quantities = (estimate.get('structural_quantities') or {}).get('nodes', {})
    if (not quantities or candidate.compilation is None
            or (candidate.execution or {}).get('key_exchange_roles')):
        return candidate
    nodes = {n.node: n for n in _walk(candidate.plan)}
    invocations = []
    changed = False
    for old in estimate.get('invocations', ()):
        name = old.get('node_id', old.get('node'))
        node = nodes.get(name)
        term = task_workspace(candidate, node, quantities) if node is not None else None
        if term is None:
            invocations.append(old)
            continue
        structural = old.get('structural_admission') or {}
        previous = old.get('ready_union_width') or {}
        baseline = previous.get('baseline') or {k: old.get(k) for k in
                    ('predicted_memory_bytes', 'required_memory_bytes', 'fits_tier')}
        predicted, required = baseline['predicted_memory_bytes'], baseline['required_memory_bytes']
        if not _number(predicted) or not _number(required):
            invocations.append(old)
            continue
        features = old.get('memory_features') or {}
        weighted = features.get('input_buffers', 0)
        coefficients = getattr(candidate.model, 'memory_coefficients', None)
        if coefficients:
            weighted *= coefficients[0]
        # Unknown legacy accounting gets no credit; its fallback stays intact.
        weighted = weighted if _number(weighted) else 0
        extra = max(0, term['workspace_bytes'] - weighted)
        safety = getattr(candidate.model, 'memory_safety_factor', 1)
        if structural.get('status') == 'bounded':
            # Compare complete envelopes when the old structural path already
            # includes a known merge workspace, without adding its peak twice.
            base = (estimate.get('structural_quantities') or {}).get('runtime_bytes',
                    getattr(candidate.model, 'base_memory_bytes', 0))
            extra = max(0, base + term['workspace_bytes'] - predicted)
            after, required_after = predicted + extra, max(required, predicted + extra)
            rule = 'max_complete_structural_envelope_and_declared_union_frames'
        else:
            after, required_after = predicted + extra, required + safety * extra
            rule = 'replace_legacy_input_buffers_preserve_remaining_fallback'
        fits = (baseline['fits_tier'] is not False and required_after <= old['memory_mb'] * 1024**2
                and after <= candidate.model.memory_limit_bytes)
        invocations.append({**old, 'predicted_memory_bytes': after, 'required_memory_bytes': required_after,
                            'fits_tier': fits, 'ready_union_width': {**term, 'applied': True,
                            'baseline': baseline, 'combination_rule': rule, 'legacy_input_buffer_credit_bytes': weighted,
                            'additional_workspace_bytes': extra, 'existing_memory_safety_factor': safety}})
        changed = True
    if not changed:
        return candidate
    peak = max(invocations, key=lambda n: n.get('predicted_memory_bytes') or 0)
    return replace(candidate, estimate={**estimate, 'invocations': invocations,
                   'fits_memory': estimate.get('fits_memory', False) and all(n.get('fits_tier') is not False for n in invocations),
                   'structural_fits_memory': estimate.get('structural_fits_memory', False) and all(n.get('fits_tier') is not False for n in invocations),
                   'peak_node_memory_bytes': peak.get('predicted_memory_bytes'),
                   'peak_node': peak.get('node_id', peak.get('node')),
                   'ready_union_width_policy': 'known_columns_replace_legacy_input_buffers_v1'})
