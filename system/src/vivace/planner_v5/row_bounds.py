"""Opt-in declared-metadata row bounds for planner v5 task inputs (policy 'declared_v2').

The v5 latency term multiplies each task's row count R by c_row, and the
client terms multiply the result rows by c_row and the result bytes by beta.
The default policy 'current' keeps work_from_candidate, the terminal prices
and every selection byte-identical. 'declared_v2' replaces every row component
of a task by min(current component, declared upper bound). Each bound below
uses only immutable metadata that the planner already reads (Parquet footer
row-group statistics through storage descriptors, source sidecars, footer
indexes or a footer-verified local copy; the declared join-key sketches,
endpoint histograms and value histograms of planner_v5.source_stats), the plan
structure and no measured row. A missing statistic keeps the current component.

Leaf input (rows the runtime admits, the receipt's native_rows)
    The reader admits a row only if it lies in its key range, meets the window
    [start, end) (From < end and To > start; core.interval) and, for a
    certified range read, belongs to a row group the reader keeps
    (native_range.open_parquet_object: key range, time range, cohort keys).
    Every admitted row is in a row group whose footer bounds allow it, so the
    rows of the allowed row groups bound the admitted rows. Carry objects are
    added with their own identity and key range. A recorded zero input of the
    native estimate (the same footer overlap) is kept as zero instead of falling
    back to the loaded batch rows. Leaves with a transition, a co-located join
    input or a prepared event form keep their current input.

Leaf output (rows it emits)
    The node's operator sequence (structural_quantities formulas) is evaluated
    from the narrowed input with sound per-operator row maps: select, project,
    map, extend and transition never add rows; gate adds at most one witness per
    row; fold/reduce emit at most one state per input row (one for by='all');
    at emits at most 2N+G states; a timeline rank at most k(2N+2); a lookup or
    a join keeps the current bound (an empty input joins nothing). A select in
    the raw-row prefix is also bounded by the declared value histogram of every
    object it reads (value_histogram.predicate_rows; per object at most the
    object's admitted rows). The result is min(current, chain).

Reducer and root
    Input is min(current, sum of the children's narrowed outputs). The output
    of a merge is bounded by the same operator maps from the merged input (an
    at merge by at most 2N+1); a rank, lookup or join keeps the current output.

Range exchange (populations)
    A producer's decoded rows are min(manifest rows, rows of its key range's
    row groups that meet the window); it sends at most those rows and at most
    the window's rows. A key reducer's received rows, right rows and join pairs
    are bounded by the declared join-key sketch of the smallest declared window
    containing the query window (every bucket that meets the key range is
    counted, so cuts off the bucket boundaries stay upper bounds). The state row
    per received row stays the existing pricing assumption with the narrowed
    input. A time reducer receives at most its piece's source endpoint state
    upper (state_bounds.state_row_bounds: declared endpoint histograms, else the
    footer rule).

Client result rows
    A materialized result is bounded by min(structural root output, native root
    output, narrowed root output); a ready_union part by min(its structural
    part rows, native output, narrowed output). Part bytes keep their width and
    chunk rule.

Components that are pricing assumptions in the current policy (one state row
per received row; the uniform time allocation) stay assumptions; the policy
only lowers them with the narrowed inputs or a proven per-piece bound.

Entry points. model.py and terminal_delivery.py are unchanged, so the default
work, prices and selections stay byte-identical. `work_from_candidate` and
`price_candidate` take row_bounds='current' (delegating to model) or
'declared_v2'. `pricing(policy)` routes model.price_candidate, and with it
model.select_v5 / memory_admission.select_v5_1(_1), through the policy for the
duration of a block; `select_v5` is the same selector under one policy.
Source and output bytes, requests, tiers, admission and the duration rule are
unchanged inputs.
"""
from bisect import bisect_right
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from math import ceil, isfinite
from pathlib import Path

from . import source_stats

POLICIES = ('current', 'declared_v2')
DECLARED = 'declared_v2'
SCHEMA = 'vivace_planner_v5_row_bounds_v1'
WIDE = 2 ** 127
NATIVE_FORMATS = ('native_icp', 'native_scd2')


def check_policy(policy):
    if policy not in POLICIES:
        raise ValueError('row_bounds must be one of ' + ', '.join(POLICIES))
    return policy


def _count(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) and value >= 0


def _min(*values):
    present = [v for v in values if _count(v)]
    return min(present) if present else None


# ---------------------------------------------------------------- footer evidence

def _us(value):
    if value is None:
        return None
    return source_stats.epoch_us(value)


def _repository_path(value):
    """A local path as recorded, or the same repository-relative file under this checkout."""
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = source_stats.REPOSITORY / path
    if path.is_file():
        return path
    text = str(value)
    for marker in ('/datasets/', '/inputs/'):
        if marker in text:
            candidate = source_stats.REPOSITORY / (marker.strip('/') + '/' + text.split(marker, 1)[1])
            if candidate.is_file():
                return candidate
    return None


@lru_cache(maxsize=4096)
def _descriptor_groups(path, digest, identity, adapter):
    from vivace.observation_exec.storage_pricing import _validated_descriptor, _read_reference
    stat = Path(path).stat()
    _read_reference(path, digest, stat.st_size, stat.st_mtime_ns)  # digest check
    descriptor = _validated_descriptor(path, digest, identity)
    columns = (descriptor.get('keys') or {}).get('physical_columns') or []
    lead = columns[0] if columns else None
    groups = []
    for g in descriptor['row_groups']:
        bounds = {}
        if lead is not None and g.get('leading_key_min') is not None and g.get('leading_key_max') is not None:
            bounds[lead] = (g['leading_key_min'], g['leading_key_max'])
        # A schema-adapter descriptor does not record whether its endpoint columns
        # hold nulls (an open end); its time range is not used for such a source.
        groups.append(dict(rows=int(g['rows']), time=(_us(g.get('from_min')), _us(g.get('to_max'))),
                           time_known=not adapter, columns=bounds))
    return tuple(groups)


def descriptor_groups(obj, adapter=False):
    ref = obj.get('storage_descriptor')
    if not isinstance(ref, dict) or not isinstance(ref.get('path'), str) or not ref.get('sha256'):
        return None
    path = _repository_path(ref['path'])
    if path is None:
        return None
    identity = tuple((k, obj[k]) for k in ('sha256', 'bytes', 'etag', 'footer_sha256') if k in obj)
    try:
        return list(_descriptor_groups(str(path), ref['sha256'], identity, bool(adapter)))
    except Exception:  # noqa: BLE001 - a descriptor of another object or a stale digest is not evidence
        return None


@lru_cache(maxsize=1024)
def _sidecar(directory, digest, size):
    try:
        return source_stats.load_source_stats(directory, digest, object_bytes=size)
    except (FileNotFoundError, ValueError):
        return None


def sidecar_groups(obj, directory=None, source=None):
    digest = obj.get('sha256')
    if not isinstance(digest, str) or len(digest) != 64:
        return None
    stats = _sidecar(str(Path(directory or source_stats.DEFAULT_DIRECTORY).resolve()), digest, obj.get('bytes'))
    if stats is None:
        return None
    recorded = stats.get('object') or {}
    if obj.get('footer_sha256') and recorded.get('footer_sha256') not in (None, obj['footer_sha256']):
        return None
    lead = (stats.get('key_columns') or [None])[0]
    columns = stats.get('time_columns') or {}
    try:
        expected = source_stats.time_columns_for(source or obj)[:2]
    except ValueError:
        expected = None
    usable_time = expected is not None and (columns.get('start'), columns.get('end')) == tuple(expected)
    groups = []
    for g in stats['row_groups']:
        bounds = {}
        if lead is not None and g.get('key_min') is not None and g.get('key_max') is not None:
            bounds[lead] = (g['key_min'], g['key_max'])
        known = usable_time and ('time_min_start' in g or 'time_max_end' in g)
        groups.append(dict(rows=int(g['rows']), time=(g.get('time_min_start'), g.get('time_max_end')),
                           time_known=known, columns=bounds))
    return groups


@lru_cache(maxsize=512)
def _footer_groups(path, size, modified, footer_sha256, start_column, end_column, unit, columns):
    import pyarrow.parquet as pq
    from vivace.observation_exec.key_ranges import footer_digest
    with open(path, 'rb') as stream:
        if footer_digest(stream) != footer_sha256:
            return None
    times = None
    if start_column is not None:
        try:
            times = source_stats.row_group_time_bounds(path, start_column, end_column, unit=unit, scan_missing=False)
        except (ValueError, TypeError):
            times = None
    parquet = pq.ParquetFile(path)
    try:
        metadata = parquet.metadata
        names = {metadata.schema.column(j).path: j for j in range(metadata.num_columns)}
        groups = []
        for i in range(metadata.num_row_groups):
            group = metadata.row_group(i)
            bounds = {}
            for name in columns:
                j = names.get(name)
                if j is None:
                    continue
                stats = group.column(j).statistics
                if stats is not None and stats.has_min_max:
                    bounds[name] = (stats.min, stats.max)
            groups.append(dict(rows=int(group.num_rows),
                               time=times[i] if times is not None else (None, None),
                               time_known=times is not None, columns=bounds))
        return tuple(groups)
    finally:
        parquet.close()


def footer_groups(obj, source):
    """Row groups of a footer-verified local copy (its footer digest must equal the object's)."""
    if not obj.get('footer_sha256') or obj.get('bytes') is None:
        return None
    path = _repository_path(obj.get('local_path'))
    if path is None:
        return None
    stat = path.stat()
    if stat.st_size != obj['bytes']:
        return None
    try:
        start, end, unit = source_stats.time_columns_for(source)
    except ValueError:
        start = end = unit = None
    columns = tuple(dict.fromkeys(source.get('pk_columns') or ()))
    try:
        groups = _footer_groups(str(path), stat.st_size, stat.st_mtime_ns, obj['footer_sha256'],
                                start, end, unit, columns)
    except Exception:  # noqa: BLE001 - an unreadable footer is not evidence
        return None
    return None if groups is None else list(groups)


def object_groups(obj, source, directory=None):
    """Row groups of one immutable object from every available footer evidence, merged.

    Evidence sources describe the same object; each contributes its bounds and
    a group is allowed only by all of them. Inconsistent row counts discard the
    evidence that disagrees with the first one.
    """
    pieces = [(name, groups) for name, groups in (
        ('storage_descriptor', descriptor_groups(obj, adapter=bool(source.get('schema_adapter')))),
        ('source_sidecar', sidecar_groups(obj, directory, source)),
        ('local_footer', footer_groups(obj, source))) if groups]
    if not pieces:
        return None, ()
    base_name, base = pieces[0]
    merged = [dict(rows=g['rows'], times=[g['time']] if g['time_known'] else [], columns=dict(g['columns']))
              for g in base]
    used = [base_name]
    for name, groups in pieces[1:]:
        if [g['rows'] for g in groups] != [g['rows'] for g in base]:
            continue
        used.append(name)
        for record, g in zip(merged, groups):
            if g['time_known']:
                record['times'].append(g['time'])
            for column, bounds in g['columns'].items():
                record['columns'].setdefault(column, bounds)
    return merged, tuple(used)


def _overlaps(time, start_us, end_us):
    low, high = time
    return (low is None or low < end_us) and (high is None or high > start_us)


def _key_possible(record, key, columns):
    for name in columns:
        bounds = record['columns'].get(name)
        if bounds is None or name not in key:
            continue
        low, high = bounds
        value = key[name]
        if type(value) is not type(low) or type(value) is not type(high):
            try:
                value = type(low)(value)
            except (TypeError, ValueError):
                continue
            if type(value) is not type(high):
                continue
        if value < low or value > high:
            return False
    return True


def allowed_rows(obj, source, *, keys=None, directory=None):
    """(rows of the row groups that can hold an admitted row, evidence) or (None, reason)."""
    groups, evidence = object_groups(obj, source, directory)
    if groups is None:
        return None, 'no_footer_evidence'
    allowed = [i for i, g in enumerate(groups) if g['rows']]
    piece = obj.get('row_group_range')
    if piece is not None:
        if piece.get('total') != len(groups):
            return None, 'row_group_piece_differs'
        allowed = [i for i in allowed if piece['start'] <= i < piece['stop']]
    key_range = obj.get('key_range')
    if key_range is not None:
        lo, hi = key_range.get('lo'), key_range.get('hi')
        width = len(key_range.get('columns') or ()) or 1
        footer = key_range.get('footer')
        if isinstance(footer, dict) and footer.get('row_groups') is not None:
            if len(footer['row_groups']) != len(groups):
                return None, 'key_footer_differs'
            from vivace.observation_exec.key_ranges import footer_groups as key_groups
            permitted = set(key_groups(footer, lo, hi, width))
            allowed = [i for i in allowed if i in permitted]
        else:
            column = (key_range.get('columns') or [None])[0]
            from vivace.observation_exec.key_ranges import group_overlaps
            kept = []
            for i in allowed:
                bounds = groups[i]['columns'].get(column)
                if bounds is None or group_overlaps(groups[i]['rows'], bounds[0], bounds[1], lo, hi, width):
                    kept.append(i)
            allowed = kept
    start_us, end_us = _us(source['start']), _us(source['end'])
    allowed = [i for i in allowed if all(_overlaps(t, start_us, end_us) for t in groups[i]['times'])]
    if keys is not None:
        columns = list(source.get('pk_columns') or ())
        allowed = [i for i in allowed if any(_key_possible(groups[i], key, columns) for key in keys)]
    return sum(groups[i]['rows'] for i in allowed), evidence


def _reader_source(candidate, node, source):
    """The binding and reader the runtime uses for a leaf (input form selection, batch reader)."""
    try:
        from vivace.observation_exec.input_form_planning import selected_binding
        from vivace.observation_exec.leaf_batching import execution_source
        selected = selected_binding(candidate.compilation, source, node)
        return execution_source(candidate.compilation, node, selected)
    except Exception:  # noqa: BLE001 - keep the recorded binding
        return source


def _objects(source):
    """(object identity dict, operand) of every immutable object a source binding reads."""
    out = []
    for carry in source.get('carry_sources', ()) or ():
        out.append((dict(carry), 'carry'))
    out.append((source, 'primary'))
    return out


def _cohort_keys(candidate, source):
    if source.get('read_mode') != 'certified_ranges' or source.get('schema_adapter'):
        return None
    try:
        from vivace.observation_exec.native_range import selected_keys
        return selected_keys(candidate.compilation.query)
    except Exception:  # noqa: BLE001
        return None


def leaf_input_upper(candidate, node, cache):
    """(admitted rows upper, per-object detail) for a leaf's sources, or (None, reason)."""
    key = ('leaf_input', node.node)
    if key in cache:
        return cache[key]
    result = _leaf_input_upper(candidate, node, cache)
    cache[key] = result
    return result


def _leaf_input_upper(candidate, node, cache):
    query = candidate.compilation.query
    if any(op.kind == 'transition' for op in query.ops):
        return None, 'transition_reads_previous_objects'
    if not node.sources:
        return None, 'no_sources'
    total, detail = 0, []
    for name in node.sources:
        source = candidate.sources.get(name)
        if source is None:
            return None, 'missing_source'
        source = _reader_source(candidate, node, source)
        if (source.get('prepared_events') or source.get('join_inputs')
                or source.get('format') not in NATIVE_FORMATS):
            return None, 'unsupported_input_form'
        keys = _cohort_keys(candidate, source)
        for obj, operand in _objects(source):
            identity = (obj.get('sha256'), obj.get('bytes'), obj.get('footer_sha256'),
                        repr(obj.get('key_range', {}).get('lo') if obj.get('key_range') else None),
                        repr(obj.get('key_range', {}).get('hi') if obj.get('key_range') else None),
                        repr(obj.get('row_group_range')), source.get('start'), source.get('end'),
                        repr(sorted(map(repr, keys))) if keys is not None else None)
            memo = cache.setdefault('objects', {})
            if identity not in memo:
                memo[identity] = allowed_rows(obj, source, keys=keys)
            rows, evidence = memo[identity]
            if rows is None:
                return None, evidence
            total += rows
            detail.append(dict(binding=name, operand=operand, rows=rows, evidence=list(evidence),
                               cohort_keys=None if keys is None else len(keys)))
    return total, detail


# ---------------------------------------------------------------- value histograms

def _value_document(obj, directory=None):
    from . import value_histogram
    digest = obj.get('sha256')
    if not isinstance(digest, str) or len(digest) != 64:
        return None
    try:
        return value_histogram.load(digest, directory=directory, object_bytes=obj.get('bytes'),
                                    footer_sha256=obj.get('footer_sha256'))
    except ValueError:
        return None


def histogram_rows(candidate, node, expression, excluded, projected, cache):
    """Sum over the leaf's objects of min(declared value-bin rows, admitted rows upper), or None."""
    from . import value_histogram
    key = ('histogram', node.node, repr(expression), tuple(sorted(excluded)),
           None if projected is None else tuple(sorted(projected)))
    if key in cache:
        return cache[key]
    total = 0
    for name in node.sources:
        source = candidate.sources.get(name)
        if source is None:
            cache[key] = None
            return None
        source = _reader_source(candidate, node, source)
        if (source.get('format') not in NATIVE_FORMATS or source.get('schema_adapter')
                or source.get('prepared_events')):
            cache[key] = None
            return None
        keys = _cohort_keys(candidate, source)
        for obj, _ in _objects(source):
            effective = {**source, **obj} if obj is not source else source
            bindings = {'value': effective.get('value_column'), **(effective.get('extra_columns') or {})}
            bindings = {k: v for k, v in bindings.items()
                        if v and k not in excluded and (projected is None or k in projected)}
            document = _value_document(obj) if bindings else None
            if document is None:
                cache[key] = None
                return None
            n = value_histogram.predicate_rows(document, expression, bindings)
            if n is None:
                cache[key] = None
                return None
            admitted, _ = allowed_rows(obj, source, keys=keys)
            total += n if admitted is None else min(n, admitted)
    cache[key] = total
    return total


# ---------------------------------------------------------------- operator row maps

_SCHEMAS = {}


def _temporal(query, position):
    """Whether operator `position` reads a timeline (algebra.infer); unknown counts as a timeline."""
    key = id(query)
    if key not in _SCHEMAS or _SCHEMAS[key][0] is not query:
        try:
            from vivace.observation_exec.algebra import infer
            schemas = infer(query)[0]
        except Exception:  # noqa: BLE001 - unknown: the timeline form is the larger bound
            schemas = None
        _SCHEMAS[key] = (query, schemas)
    schemas = _SCHEMAS[key][1]
    return True if schemas is None or position >= len(schemas) else schemas[position].kind == 'timeline'


def _step(op, n, old, *, merge=False, temporal=True):
    """Upper rows after one operator from n input rows; None when no sound map exists."""
    kind = op.kind
    if kind in ('select', 'project', 'map', 'extend', 'transition'):
        bound = n
    elif kind == 'gate':
        bound = 2 * n
    elif kind in ('fold', 'reduce'):
        bound = 1 if op.by == 'all' else n
    elif kind == 'at':
        if merge:
            bound = 2 * n + 1
        else:
            bound = 2 * n + (1 if op.by == 'all' else n)
    elif kind == 'rank':
        if merge or op.by != 'all':
            return old
        bound = op.k * (2 * n + 2) if temporal else min(op.k, n)
    elif kind == 'aligned_join':
        bound = 0 if n == 0 else None
    else:
        bound = None
    if bound is None:
        return old
    return bound if old is None else min(old, bound)


def leaf_output_upper(candidate, node, quantity, n, cache):
    """Rows a leaf emits after its operators, from n admitted input rows (None: no sound chain)."""
    if quantity is None or not quantity.get('formulas'):
        return None, 'no_operator_sequence'
    if quantity.get('sent_rows') != quantity.get('output_rows'):
        return None, 'exchange_split_output'
    summary = node.interface.summary
    if summary is not None and summary.at >= node.interface.prefix:
        return None, 'partial_beyond_formula_prefix'  # the emitted partial is not in the formula sequence
    query = candidate.compilation.query
    excluded, projected, source_rows = set(), None, True
    formulas = {f.get('position'): f for f in quantity['formulas']}
    trace = []
    current = n
    for position, op in enumerate(query.ops):
        formula = formulas.get(position)
        if formula is None:
            if op.kind not in ('select', 'project', 'map', 'extend', 'gate'):
                source_rows = False
            if op.kind == 'map':
                excluded.add('value')
            elif op.kind == 'extend':
                excluded.update(name for name, _ in op.assignments)
            elif op.kind == 'project':
                projected = set(op.columns) if projected is None else projected & set(op.columns)
            continue
        old = formula.get('rows_upper')
        if current is None:
            current = old if _count(old) else None
            trace.append((op.kind, current, 'structural'))
        else:
            current = _step(op, current, old if _count(old) else None, temporal=_temporal(query, position))
            if op.kind == 'select' and source_rows and current is not None:
                bound = histogram_rows(candidate, node, op.expression, excluded, projected, cache)
                if bound is not None and bound < current:
                    current = bound
                    trace.append((op.kind, current, 'value_histogram'))
                else:
                    trace.append((op.kind, current, 'row_map'))
            else:
                trace.append((op.kind, current, 'row_map'))
        if op.kind not in ('select', 'project', 'map', 'extend', 'gate'):
            source_rows = False
        if op.kind == 'map':
            excluded.add('value')
        elif op.kind == 'extend':
            excluded.update(name for name, _ in op.assignments)
        elif op.kind == 'project':
            projected = set(op.columns) if projected is None else projected & set(op.columns)
    return current, trace


def merge_output_upper(candidate, node, n):
    """Rows a reducer/root emits after merging n received rows, or None."""
    if n is None:
        return None
    query = candidate.compilation.query
    known = ('MERGE', 'FINALIZE', 'POINTWISE', 'APPLY', 'COMPLETE', 'LIFT')
    if not any(a.rule == 'MERGE' for a in node.actions):
        return None
    first = min(a.at for a in node.actions if a.rule == 'MERGE')
    if any(a.rule not in known for a in node.actions if a.at >= first):
        return None  # a witness or transition read has no row map here
    positions = sorted({a.at for a in node.actions if a.at >= first and a.at < len(query.ops)})
    if not positions:
        return None
    current = n
    for position in positions:
        op = query.ops[position]
        current = _step(op, current, None, merge=position == first, temporal=_temporal(query, position))
        if current is None:
            return None
    return current


# ---------------------------------------------------------------- general plans

def _components(task, n, routed):
    """Current (input, join, output) components of a general-plan task, summed as in work_from_candidate."""
    from .model import kernel_input_rows
    kernel = list(n.get('kernel_rows', (0,) * 5))
    if routed:
        return kernel_input_rows(n), 0., n.get('exchange_serialized_rows', 0)
    if task['role'] == 'leaf':
        return kernel_input_rows(n), (kernel[3] if len(kernel) > 3 else 0), n.get('predicted_rows', 0)
    return sum(n.get('exchange_decoded_rows', ()) or ()), 0., n.get('predicted_rows', 0)


def _recorded_zero_input(n):
    """Zero when the native estimate records zero window rows before any selection (same footer overlap).

    kernel_input_rows treats a zero field as absent and falls back to the loaded
    batch rows. source_input_rows is the window/key-range row count before a
    native select, so a recorded zero there (and no positive input field) is a
    zero upper bound on the admitted rows.
    """
    for field in ('native_kernel_input_rows', 'source_input_rows', 'operator_input_rows'):
        value = n.get(field)
        if isinstance(value, (int, float)) and value > 0:
            return None
    return 0 if n.get('source_input_rows') == 0 else None


def _tile_instants(document, start_us, end_us):
    """(endpoint occurrences, distinct endpoint instants) in the bins meeting [start_us, end_us)."""
    statistics = document['statistics']

    def meets(lo, hi):
        return lo < end_us and hi > start_us
    occurrences = sum(n for table in ('starts', 'ends') for lo, hi, n in statistics[table]
                      if hi != WIDE and meets(lo, hi))
    instants = sum(e for lo, hi, e, _ in statistics['endpoints'] if meets(lo, hi))
    return occurrences, instants


def routed_reducer_upper(candidate, node, cache):
    """Rows a time-exchange reducer receives: step states of every producer inside its tile.

    A producer's at-states inside the tile change only at a start or finite
    end of its own rows inside the tile, plus at most two boundary states.
    Producers that read one object partition its rows, so for k producers of
    one object the states are at most min(endpoint occurrences, k x distinct
    instants) in the declared endpoint-instant bins meeting the tile, plus 2k.
    """
    from . import endpoint_instants
    query = candidate.compilation.query
    groups = {}
    for child in node.children:
        source = candidate.sources.get(child.node)
        if source is None or not child.sources or child.children:
            return None, 'missing_tile_source'
        if source.get('format') not in NATIVE_FORMATS or source.get('prepared_events'):
            return None, 'unsupported_input_form'
        groups.setdefault((source.get('sha256'), source.get('bytes'), source.get('start'), source.get('end')),
                          []).append(child.node)
    if not any(op.kind == 'at' for op in query.ops):
        return None, 'no_step_state'
    total, detail = 0, []
    for (digest, size, start, end), members in groups.items():
        try:
            document = endpoint_instants.load(digest, object_bytes=size) if digest else None
        except ValueError:
            document = None
        if document is None:
            return None, 'no_declared_endpoint_instants'
        occurrences, instants = _tile_instants(document, _us(start), _us(end))
        k = len(members)
        rows = min(occurrences, k * instants) + 2 * k
        total += rows
        detail.append(dict(object_sha256=digest, producers=k, occurrences=occurrences, instants=instants, rows=rows))
    return total, detail


def narrow_general(work, candidate, cache):
    from .model import _plan_levels
    invocations = {n.get('node_id', n['node']): n for n in candidate.estimate['invocations']}
    _, nodes = _plan_levels(candidate.plan)
    quantities = ((candidate.estimate.get('structural_quantities') or {}).get('nodes') or {})
    execution = candidate.execution or {}
    routed = set((execution.get('exchange_routes') or {}).values())
    outputs, records = {}, {}
    order = sorted(work['tasks'], key=lambda name: work['tasks'][name]['stage'])
    for name in order:
        task = work['tasks'][name]
        n = invocations[name]
        node = nodes.get(name)
        cin, cjoin, cout = _components(task, n, name in routed)
        record = dict(current=dict(input=cin, join=cjoin, output=cout, rows=task['rows']), rules=[])
        nin, nout = cin, cout
        if abs(cin + cjoin + cout - task['rows']) > 1e-6 * max(1., task['rows']):
            # Not the summed ledger form (an unknown task layout): keep the current rows.
            record.update(narrowed=dict(rows=task['rows']), reason='components_differ_from_rows')
            outputs[name] = cout
            records[name] = record
            continue
        quantity = quantities.get(name)
        if task['role'] == 'leaf' and name not in routed and node is not None and not node.children:
            zero = _recorded_zero_input(n)
            if zero is not None and zero < nin:
                nin = zero
                record['rules'].append('recorded_zero_input')
            upper, detail = leaf_input_upper(candidate, node, cache)
            if upper is not None and upper < nin:
                nin = upper
                record['rules'].append('footer_row_groups')
            record['footer'] = detail if upper is not None else dict(reason=detail)
            chain, trace = leaf_output_upper(candidate, node, quantity, nin, cache)
            if chain is not None and chain < nout:
                nout = chain
                record['rules'].append('output_row_maps' + ('+value_histogram' if any(
                    t[2] == 'value_histogram' for t in trace) else ''))
            record['chain'] = trace
        elif (task['role'] == 'reducer' and routed and execution.get('exchange_time')
              and not execution.get('exchange_key') and node is not None and node.children):
            upper, detail = routed_reducer_upper(candidate, node, cache)
            if upper is not None and upper < nin:
                nin = upper
                record['rules'].append('tile_endpoint_instants')
            record['tile'] = detail if upper is not None else dict(reason=detail)
            merged = merge_output_upper(candidate, node, nin)
            if merged is not None and merged < nout:
                nout = merged
                record['rules'].append('merge_row_maps')
        elif (task['role'] in ('reducer', 'root') and node is not None and node.children
              and not (routed and task['role'] == 'reducer')):
            children = [c.node for c in node.children]
            if all(c in outputs for c in children):
                received = sum(outputs[c] for c in children)
                if received < nin:
                    nin = received
                    record['rules'].append('children_outputs')
                merged = merge_output_upper(candidate, node, nin)
                if merged is not None and merged < nout:
                    nout = merged
                    record['rules'].append('merge_row_maps')
        outputs[name] = nout
        rows = nin + cjoin + nout
        if rows > task['rows'] + 1e-9:
            rows = task['rows']  # never above the current bound (rounding of fractional ledgers)
        record.update(narrowed=dict(input=nin, join=cjoin, output=nout, rows=rows))
        task['rows'] = float(rows)
        records[name] = record
    return outputs, records


# ---------------------------------------------------------------- client result rows

def client_rows(work, candidate, outputs):
    """Narrowed client result rows: materialized (root output) or ready_union parts per terminal task."""
    estimate = candidate.estimate
    nodes = {n.get('node_id', n['node']): n for n in estimate['invocations']}
    quantities = ((estimate.get('structural_quantities') or {}).get('nodes') or {})
    execution = candidate.execution or {}
    if execution.get('terminal_delivery') == 'ready_union':
        from vivace.observation_exec.terminal_delivery import producers
        from vivace.observation_exec.structural_memory import KERNEL_BYTES
        parts = {}
        for child in producers(candidate.plan):
            name = child.node
            n = nodes[name]
            current = n.get('result_part_rows_upper')
            if current is None:
                return None
            count = _min(current, n.get('predicted_rows'), outputs.get(name))
            q = quantities.get(name, {})
            width = q.get('certified_wire_row_bytes') or KERNEL_BYTES['encode']
            chunk = (execution.get('leaf_execution', {}).get(name, {}) or {}).get('max_chunk_rows')
            chunks = max(1, ceil(count / chunk)) if chunk else 1
            size = count * width + chunks * 4096
            if size > n['result_part_bytes_estimate'] or chunks > n['result_part_objects']:
                count, size, chunks = current, n['result_part_bytes_estimate'], n['result_part_objects']
            parts[name] = dict(rows=count, bytes=size, objects=chunks,
                               gets=(1 + 2 * chunks if chunk else 2), current_rows=current)
        return dict(kind='ready_union', parts=parts,
                    part_rows_upper=sum(p['rows'] for p in parts.values()),
                    part_bytes_estimate=sum(p['bytes'] for p in parts.values()),
                    part_count=sum(p['objects'] for p in parts.values()))
    root = candidate.plan.node
    node = nodes.get(root)
    if node is None:
        return None
    quantity = quantities.get(root, {})
    structural = quantity.get('output_rows')
    current = node.get('predicted_rows', 0) if structural is None else structural
    rows = _min(current, node.get('predicted_rows'), outputs.get(root))
    return dict(kind='materialized', rows=rows, current_rows=current)


# ---------------------------------------------------------------- exchange plans

def _parse_window(label):
    if label == 'all':
        return -WIDE, WIDE
    start, end = label.split('/')
    return source_stats.epoch_us(start), source_stats.epoch_us(end)


def window_sketch(sketches, start_us, end_us, right_sha256):
    """The declared sketch of the smallest window containing [start_us, end_us) with an aligned right side."""
    best = None
    for label, sketch in sketches.items():
        low, high = _parse_window(sketch.get('window', label))
        if low > start_us or high < end_us:
            continue
        right = sketch.get('right') or {}
        if right.get('object_sha256') != right_sha256:
            continue
        span = high - low
        if best is None or span < best[0]:
            best = (span, sketch)
    return None if best is None else best[1]


def range_upper(sketch, cuts, field):
    """Per range of `cuts` the sum of a bucket field over every bucket that can hold keys of the range.

    Bucket b spans [lo_b, lo_{b+1}) (bucket 0 from -inf, the last to +inf);
    range r spans [cut_{r-1}, cut_r). A bucket that straddles a cut is counted
    in every range it meets, so each range's value is an upper bound for any
    cut placement; for cuts on bucket boundaries it is the exact count.
    """
    from bisect import bisect_left
    buckets = sketch['buckets']
    values = [b['rows'] for b in buckets] if field == 'rows' else list(sketch['right'][field])
    lows = [b['lo'] for b in buckets]
    keys = [c[0] if isinstance(c, (list, tuple)) else c for c in cuts]
    size = len(keys) + 1
    out = [0] * size
    for index, value in enumerate(values):
        if not value:
            continue
        first = 0 if index == 0 else bisect_right(keys, lows[index])
        last = size - 1 if index + 1 == len(lows) else bisect_left(keys, lows[index + 1])
        for r in range(first, last + 1):
            out[r] += value
    return out


def manifest_window_rows(source, manifest, directory=None):
    """Per manifest range: rows of its listed row groups that meet the source window, or None."""
    groups, _ = object_groups(source, source, directory)
    if groups is None:
        return None
    start_us, end_us = _us(source['start']), _us(source['end'])
    out = []
    for r in manifest['ranges']:
        indices = r.get('row_groups')
        if indices is None:
            return None
        out.append(sum(groups[i]['rows'] for i in indices
                       if all(_overlaps(t, start_us, end_us) for t in groups[i]['times'])))
    return out


def narrow_exchange(work, candidate, cache, *, stats_directory=None):
    from . import populations
    execution = candidate.execution or {}
    roles = execution.get('key_exchange_roles') or {
        n.get('node_id', n['node']): n['role'] for n in candidate.estimate['invocations']}
    if 'prepare' in roles.values() or execution.get('broadcast_exchange'):
        return {}, dict(reason='broadcast_exchange_keeps_current')
    raw = execution.get('key_exchange') or execution.get('v5_metadata_raw')
    if not raw:
        return {}, dict(reason='no_exchange_manifests')
    base, _ = populations.quantities(candidate, roles, stats_directory=stats_directory)
    left, right = raw['left_manifest'], raw['right_manifest']
    directory = str(Path(stats_directory or source_stats.DEFAULT_DIRECTORY).resolve())
    stats = populations._stats(directory, raw['left_source']['sha256'])
    sketches = stats['join_key_sketches'][raw['affinity']['partition_field']]
    start_us = source_stats.epoch_us(raw['left_source']['start'])
    end_us = source_stats.epoch_us(raw['left_source']['end'])
    sketch = window_sketch(sketches, start_us, end_us, raw['right_source']['sha256'])
    groups = execution.get('key_exchange_groups') or candidate.estimate['physical_stages']
    names = {role: [n for group in groups for n in group if roles[n] == role] for role in set(roles.values())}
    producers, keys, times = names.get('producer', []), names.get('key', []), names.get('time', [])
    from vivace.observation_exec.serde import decode
    timed = any(op.kind == 'at' for op in decode(raw['query']).ops)
    t = len(times) or 1
    record = dict(window_sketch=None if sketch is None else sketch.get('window'),
                  window_rows=None if sketch is None else sketch.get('rows'))
    result = {}
    left_window = manifest_window_rows(raw['left_source'], left, stats_directory)
    sent_total = 0
    for i, name in enumerate(producers):
        cur = base[name]
        decoded = cur['source_rows']
        if left_window is not None:
            decoded = min(decoded, left_window[i])
        sent = min(cur['sent'], decoded)
        if sketch is not None:
            sent = min(sent, sketch['rows'])
        sent_total += sent
        result[name] = dict(rows=decoded + sent, sent=sent, source_rows=decoded)
    right_window = manifest_window_rows(raw['right_source'], right, stats_directory)
    if sketch is not None:
        received_upper = range_upper(sketch, right['cuts'], 'rows')
        right_upper = range_upper(sketch, right['cuts'], 'right_rows')
        join_upper = range_upper(sketch, right['cuts'], 'join_upper')
    shape_key = (directory, raw['left_source']['sha256'], raw['right_source']['sha256'])
    from . import candidates as geometry
    shape = populations._SHAPES.get(shape_key + (geometry.manifest_digest(left), geometry.manifest_digest(right)))
    if shape is None:
        populations.quantities(candidate, roles, stats_directory=stats_directory)
        shape = populations._SHAPES[shape_key + (geometry.manifest_digest(left), geometry.manifest_digest(right))]
    states = []
    for i, name in enumerate(keys):
        cur = base[name]
        decoded = cur['source_rows']
        if right_window is not None:
            decoded = min(decoded, right_window[i])
        received = min(shape['received'][i], sent_total)
        joined = shape['joined_guard'][i]
        if sketch is not None:
            decoded = min(decoded, right_upper[i])
            received = min(received, received_upper[i])
            joined = min(joined, join_upper[i])
        whole = max(1, received) if timed else 1
        sent = whole + 2 * (t - 1)
        states.append(whole)
        result[name] = dict(rows=decoded + received + joined + sent, sent=sent, source_rows=decoded)
    total = sum(states)
    if times:
        received = populations._allocate(total + 2 * len(states) * (t - 1), t)
        pieces = None
        try:
            from .state_bounds import state_row_bounds
            policy = 'declared_histogram'
            try:
                bounds = state_row_bounds(raw, len(keys), stats_directory=stats_directory,
                                          endpoint_statistics='declared_histogram')
            except Exception:  # noqa: BLE001 - no declared endpoint histogram: the footer rule
                policy = 'footer'
                bounds = state_row_bounds(raw, len(keys), endpoint_statistics='footer')
            if len(bounds['state_row_upper']) == len(times):
                pieces = bounds['state_row_upper']
                record['time_piece_bound'] = policy
        except Exception as error:  # noqa: BLE001 - keep the allocation
            record['time_piece_bound'] = 'unavailable:' + type(error).__name__
        for j, (name, n) in enumerate(zip(times, received)):
            if pieces is not None:
                n = min(n, pieces[j])
            result[name] = dict(rows=n + 1, sent=1, source_rows=0)
    for name in names.get('root', []):
        result[name] = dict(rows=(len(times) if times else total) + 1, sent=1, source_rows=0)
    for name in result:
        cur = base[name]
        for field in ('rows', 'sent', 'source_rows'):
            result[name][field] = min(result[name][field], cur[field])
    return result, record


def apply_exchange(work, candidate, cache, *, stats_directory=None):
    """Exchange task rows from the narrowed populations; source and output bytes stay the current inputs."""
    populations_new, record = narrow_exchange(work, candidate, cache, stats_directory=stats_directory)
    records = {}
    for name, task in work['tasks'].items():
        new = populations_new.get(name)
        current = dict(rows=task['rows'])
        if new is None:
            records[name] = dict(current=current, narrowed=dict(rows=task['rows']), rules=[])
            continue
        rows = min(task['rows'], new['rows'])
        records[name] = dict(current=current, narrowed=dict(rows=rows, sent=new['sent'],
                                                            source_rows=new['source_rows']),
                             rules=['exchange_window_metadata'] if rows < task['rows'] else [])
        task['rows'] = float(rows)
    return records, record


# ---------------------------------------------------------------- entry

def narrow(work, candidate, *, stats_directory=None):
    """A copy of `work` with declared-metadata row bounds and the client result rows (policy 'declared_v2')."""
    work = deepcopy(work)
    cache = {}
    kind = work.get('basis', {}).get('kind')
    if kind == 'key_exchange':
        records, summary = apply_exchange(work, candidate, cache, stats_directory=stats_directory)
        client = None
    else:
        outputs, records = narrow_general(work, candidate, cache)
        summary = {}
        client = client_rows(work, candidate, outputs)
    for name, record in records.items():
        work['tasks'][name].setdefault('basis', {})['row_bounds'] = record
    work['row_bounds'] = dict(policy=DECLARED, schema=SCHEMA, **summary,
                              rules=sorted({r for record in records.values() for r in record.get('rules', ())}))
    if client is not None:
        work['row_bounds_client'] = client
    return work


# ---------------------------------------------------------------- pricing entry points

def work_from_candidate(candidate, *, row_bounds='current', cpu_terms='current', stats_directory=None, **options):
    """model.work_from_candidate under a row-bound policy ('current' delegates unchanged)."""
    from . import model
    work = model.work_from_candidate(candidate, **options)
    if check_policy(row_bounds) != 'current':
        work = narrow(work, candidate, stats_directory=stats_directory)
    from .cpu_terms import augment
    return augment(candidate, work, policy=cpu_terms, stats_directory=stats_directory)


def client_overlay(candidate, client):
    """The candidate whose terminal-delivery fields carry the narrowed client result rows.

    terminal_delivery.price reads the ready_union part rows, bytes, objects and
    GETs from the estimate; price_materialized reads the root output rows. The
    overlay replaces only those fields (each already min(current, bound)).
    """
    if not client:
        return candidate
    estimate = dict(candidate.estimate)
    if client.get('kind') == 'ready_union':
        parts = client['parts']
        estimate['invocations'] = [
            {**n, 'result_part_objects': parts[n['node_id']]['objects'],
             'result_part_bytes_estimate': parts[n['node_id']]['bytes'],
             'result_part_gets': parts[n['node_id']]['gets'],
             'result_part_rows_upper': parts[n['node_id']]['rows']} if n.get('node_id') in parts else n
            for n in estimate['invocations']]
        estimate['ready_union'] = {**estimate['ready_union'],
                                   **{k: client[k] for k in ('part_count', 'part_rows_upper', 'part_bytes_estimate')}}
    elif client.get('kind') == 'materialized' and client.get('rows') is not None:
        root = candidate.plan.node
        quantities = deepcopy(estimate.get('structural_quantities') or {})
        node = (quantities.get('nodes') or {}).get(root)
        if node is not None and node.get('output_rows') is not None:
            node['output_rows'] = min(node['output_rows'], client['rows'])
            estimate['structural_quantities'] = quantities
        else:
            estimate['invocations'] = [
                {**n, 'predicted_rows': min(n.get('predicted_rows', 0), client['rows'])}
                if n.get('node_id', n.get('node')) == root else n for n in estimate['invocations']]
    return replace(candidate, estimate=estimate)


def price_candidate(candidate, constants, *, row_bounds='current', accounting=None, slots=None, prices=None,
                    request_profiles=True, continued=False, population_policy='metadata', _narrow=True,
                    cpu_terms='current', stats_directory=None):
    """model.price_candidate under a row-bound policy ('current' delegates unchanged).

    'declared_v2' follows model.price_candidate step for step with the narrowed
    work and the client overlay (`_narrow=False` replays the same path without
    narrowing; tests compare it with model.price_candidate).
    """
    from . import model, terminal_delivery
    from .cpu_terms import augment, check_policy as check_cpu_policy
    declared = check_policy(row_bounds) != 'current'
    enabled = check_cpu_policy(cpu_terms) != 'current'
    if not declared and not enabled:
        price = model.price_candidate
        while getattr(price, '_row_bounds_policy', None) is not None:
            price = price.__wrapped__  # never re-enter a policy block's own price
        return price(candidate, constants, accounting=accounting, slots=slots, prices=prices,
                     request_profiles=request_profiles, continued=continued, population_policy=population_policy)
    work = model.work_from_candidate(candidate, request_profiles=request_profiles, population_policy=population_policy)
    if declared and _narrow:
        work = narrow(work, candidate, stats_directory=stats_directory)
    work = augment(candidate, work, policy=cpu_terms, stats_directory=stats_directory)
    if continued:
        root = candidate.execution['key_exchange_groups'][-1][0]
        work['tasks'][root] = {**work['tasks'][root], 'fusion': 'continuation'}
    overlay = client_overlay(candidate, work.get('row_bounds_client'))
    cost_model = getattr(candidate, 'model', None)
    base = dict(gb_second=getattr(cost_model, 'compute_gb_second_usd', model.GB_SECOND_USD) or model.GB_SECOND_USD,
                invocation=getattr(cost_model, 'invocation_usd', model.INVOCATION_USD) or model.INVOCATION_USD)
    if (candidate.execution or {}).get('terminal_delivery') == 'ready_union':
        result = terminal_delivery.price(work, overlay, constants, accounting=accounting, slots=slots,
                                         prices={**base, **(prices or {})})
    else:
        result = model.predict(work, constants, accounting=accounting, slots=slots, prices={**base, **(prices or {})})
        if candidate.estimate.get('price_client_result'):
            result = terminal_delivery.price_materialized(result, overlay, constants, prices)
    result.update(join=work['basis'].get('join'), kind=work['basis'].get('kind'),
                  stage_widths=[len(s) for s in work['stages']],
                  request_bases=sorted({t['basis'].get('requests') for t in work['tasks'].values()}),
                  population_basis=work['basis'].get('population', {'policy': 'general_metadata_ledger'}))
    if declared and _narrow:
        result.update(row_bounds=work.get('row_bounds'),
                      task_rows={name: t['rows'] for name, t in work['tasks'].items()})
    if enabled:
        result['cpu_terms'] = work['cpu_terms']
    return result


@contextmanager
def pricing(policy, *, cpu_terms='current', stats_directory=None):
    """Price every candidate through `policy` inside the block (selection entry points included).

    'current' changes nothing. 'declared_v2' replaces model.price_candidate,
    which model.select_v5 looks up at call time, by the policy's price with a
    per-block memo keyed by candidate identity, constants and options.
    """
    from . import model
    from .cpu_terms import check_policy as check_cpu_policy
    enabled = check_cpu_policy(cpu_terms) != 'current'
    if check_policy(policy) == 'current' and not enabled:
        yield dict(policy=policy, priced=0)
        return
    previous = model.price_candidate
    memo, audit = {}, dict(policy=policy, priced=0, hits=0)
    if enabled:
        audit['cpu_terms'] = cpu_terms

    def priced(candidate, constants, **options):
        key = (id(candidate), tuple(sorted((k, repr(v)) for k, v in vars(constants).items()))
               if hasattr(constants, '__dict__') else repr(constants), repr(sorted(options.items(), key=str)))
        if key in memo and memo[key][0] is candidate:
            audit['hits'] += 1
            return memo[key][1]
        value = price_candidate(candidate, constants, row_bounds=policy, cpu_terms=cpu_terms,
                                stats_directory=stats_directory, **options)
        memo[key] = (candidate, value)
        audit['priced'] += 1
        return value
    priced.__wrapped__, priced._row_bounds_policy = previous, policy
    model.price_candidate = priced
    try:
        yield audit
    finally:
        model.price_candidate = previous
        memo.clear()


def select_v5(candidates, constants, *, row_bounds='current', cpu_terms='current', stats_directory=None, **options):
    """model.select_v5 with every price under `row_bounds`; the report records a non-default policy."""
    from . import model
    with pricing(row_bounds, cpu_terms=cpu_terms, stats_directory=stats_directory) as audit:
        chosen, report, rows = model.select_v5(candidates, constants, **options)
    if row_bounds != 'current':
        report = {**report, 'row_bounds': row_bounds, 'row_bounds_prices': dict(audit)}
    if cpu_terms != 'current':
        report = {**report, 'cpu_terms': cpu_terms}
    return chosen, report, rows
