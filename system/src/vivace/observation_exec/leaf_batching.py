"""The native leaf's batch contract, shared by execution and memory planning.

Implicit count/sum event leaves use the certified reader even when an older
source descriptor has no read_mode field. The immutable descriptor is kept;
only the execution copy selects that reader. Other consumers keep their
established full-frame or explicitly requested partial path.
"""
from .algebra import NotAdmitted

DEFAULT_BATCH_ROWS = 524288
LINEAR_EVENT_AGGREGATES = frozenset({'count', 'count_all', 'sum'})


def linear_event_lift(compilation, node):
    """The source's first additive timeline operator, before any completion."""
    if getattr(compilation.query, 'inputs', ()):
        return None
    for action in node.actions:
        if action.rule == 'LIFT':
            op = compilation.query.ops[action.at]
            return (action if op.kind == 'at' and getattr(op, 'aggregate', None) in LINEAR_EVENT_AGGREGATES
                    and not action.summary.functional else None)
        if action.rule not in ('READ', 'POINTWISE', 'WITNESS'):
            return None
    return None


def event_state_row_bytes(compilation, action):
    """Fixed array slots: time int64, group view, Int128 delta coordinates.

Variable group backing data and allocator/hash workspace retain their existing
empirical/declared-width treatment. This is not a new fitted coefficient.
"""
    observation = action.summary.observation
    if observation is not None:
        projection = observation.projection
        coordinates = len(projection.basis) + 1 + ('n' in projection.supports)
    else:
        from .algebra import AGGREGATES
        coordinates = len(AGGREGATES[compilation.query.ops[action.at].aggregate].fields) + 1
    return 8 + 16 + 16 * coordinates


def batch_rows(source):
    value = source.get('batch_rows', DEFAULT_BATCH_ROWS)
    if type(value) is not int or value < 1:
        raise NotAdmitted('NATIVE_BATCH', 'batch_rows must be a positive integer')
    return value


def first_partial(compilation, node, source):
    """The first distributive partial and the reader that can enforce B."""
    if source.get('prepared_events') or getattr(compilation.query, 'inputs', ()):
        return None  # Co-located joins use their separate input reader.
    explicit = source.get('read_mode') == 'certified_ranges'
    implicit = (source.get('read_mode') is None and not source.get('prepared_events')
                and source.get('format') in ('native_icp', 'native_scd2'))
    if not (explicit or implicit):
        return None
    for index, action in enumerate(node.actions):
        if action.rule == 'LIFT':
            op = compilation.query.ops[action.at]
            if action.summary.functional or op.kind not in ('at', 'fold'):
                return None
            if explicit or (op.kind == 'at' and getattr(op, 'aggregate', None) in LINEAR_EVENT_AGGREGATES):
                return index, action
            return None
        if action.rule not in ('READ', 'POINTWISE', 'WITNESS'):
            return None
    return None


def execution_source(compilation, node, source):
    """Select the runtime reader without changing the source snapshot."""
    selected = first_partial(compilation, node, source)
    if selected is None:
        return source
    batch_rows(source)
    return source if source.get('read_mode') == 'certified_ranges' else {**source, 'read_mode': 'certified_ranges'}


def partial_contract(compilation, node, source, rows):
    """Resident source rows and rows consumed in one partial kernel call.

The legacy whole_single_batch switch can retain a full source frame. A forced
range reader still enforces its Arrow batch cap. Missing row counts remain
unknown for a full-frame path; an enforced batch has its own finite cap.
"""
    selected = first_partial(compilation, node, source)
    if selected is None:
        return dict(batch_enforced=False, batch_rows=None, resident_rows=rows,
                    kernel_rows=rows, partial_position=None, raw_event_rows=0)
    _, action = selected
    op = compilation.query.ops[action.at]
    size = batch_rows(source)
    single = bool(source.get('whole_single_batch')) and source.get('reader_mode') != 'ranges'
    resident = rows if single else size if rows is None else min(rows, size)
    consumed = resident
    if single and op.kind == 'at':
        event_limit = source.get('whole_event_batch_rows', 2097152)
        if type(event_limit) is not int or event_limit < 1:
            raise NotAdmitted('NATIVE_BATCH', 'whole_event_batch_rows must be a positive integer')
        consumed = event_limit if rows is None else min(rows, event_limit)
    return dict(batch_enforced=not single, batch_rows=size, resident_rows=resident,
                kernel_rows=consumed, partial_position=action.at,
                raw_event_rows=None if consumed is None else 2*consumed if op.kind == 'at' else 0)
