"""Array form of `carrier_bounds.Shape` and of the operator maps applied to it.

One `ShapeArr` holds the logical shape (rows, endpoints, keys, groups, grouped
endpoints, interior starts) of every node of a stage.  `prefix_shapes` is the array
form of `carrier_bounds.Bounds.prefixes` and of the row part of
`structural_memory._Derivation.prefixes`: the shape after every operator of the query.
"""
from dataclasses import dataclass, replace

import numpy as np


@dataclass
class ShapeArr:
    rows: np.ndarray
    endpoints: np.ndarray
    keys: np.ndarray
    groups: np.ndarray
    group_endpoints: np.ndarray
    temporal: bool = True
    starts: np.ndarray | None = None
    active: bool = False            # whether an active-count certificate survives (never used when False)


def group_count(shape, by):
    if by == 'all':
        return np.ones_like(shape.rows)
    if by == 'key':
        return shape.keys
    if by == 'group':
        return shape.groups
    return None


def aggregate_shape(shape, op):
    ng = group_count(shape, op.by)
    if ng is None:
        return None
    zero = np.zeros_like(shape.rows)
    if op.kind in ('fold', 'reduce'):
        return ShapeArr(ng, zero, ng, ng, zero, temporal=False)
    if op.kind == 'at':
        ep = shape.endpoints + 2
        cap = ep if op.by == 'all' else shape.group_endpoints + 2 * ng if op.by == 'group' else ng * ep
        n = np.minimum(cap, 2 * shape.rows + ng)
        return ShapeArr(n, ep, ng, ng, n + ng, temporal=True)
    return None


def prefix_shapes(shape, query, *, structural=False, selected=None):
    """Shapes before every operator and after the last one (None from the first unknown operator).

    `structural=False` follows carrier_bounds.Bounds.prefixes (the enumeration estimate),
    `structural=True` the row maps of structural_memory._Derivation.prefixes.  Joins,
    transitions and lookups are outside this slice and end the known prefix.

    `selected` (structural only) maps the position of a select over source rows to
    (rows, applied) per node: the declared value-bin rows the predicate can keep, summed
    over the node's bindings, and whether any binding declares them
    (structural_memory._Derivation.selected_shape).
    """
    result = [shape]
    source_rows = True
    for at, op in enumerate(query.ops):
        if shape is None and structural and op.kind in ('fold', 'reduce') and op.by == 'all':
            raise NotImplementedError('scalar state after an unknown shape')
        if shape is not None:
            if op.kind == 'select' and structural and source_rows and selected and at in selected:
                cap, applied = selected[at]
                rows = np.where(applied, np.minimum(shape.rows, cap), shape.rows)
                keep = lambda old, new: np.where(applied, np.minimum(old, new), old)
                shape = replace(shape, rows=rows, endpoints=keep(shape.endpoints, 2 * rows),
                                keys=keep(shape.keys, rows), groups=keep(shape.groups, rows),
                                group_endpoints=keep(shape.group_endpoints, 2 * rows),
                                starts=None if shape.starts is None else keep(shape.starts, rows))
            elif op.kind in ('select', 'project', 'gate', 'map', 'extend'):
                pass
            elif op.kind in ('at', 'fold', 'reduce'):
                shape = aggregate_shape(shape, op)
            elif op.kind == 'transition':
                # no alignment statistics: every interval row may be an event
                zero = np.zeros_like(shape.rows)
                if structural:
                    shape = replace(shape, temporal=False, endpoints=zero, active=False)
                else:
                    shape = ShapeArr(shape.rows, zero, np.minimum(shape.keys, shape.rows),
                                     np.minimum(shape.groups, shape.rows), zero, temporal=False)
            elif op.kind == 'rank':
                ep = shape.endpoints + 2 if shape.temporal else np.zeros_like(shape.rows)
                n = op.k * (ep if shape.temporal else np.ones_like(shape.rows))
                if structural:
                    shape = replace(shape, rows=n, endpoints=ep, group_endpoints=2 * n, active=False)
                else:
                    shape = replace(shape, rows=n, endpoints=ep, keys=np.minimum(shape.keys, n),
                                    groups=np.minimum(shape.groups, n),
                                    group_endpoints=np.minimum(2 * n, shape.groups * ep),
                                    starts=n if shape.temporal else None, active=False)
            else:
                shape = None
        if op.kind not in ('select', 'project', 'map', 'extend', 'gate'):
            source_rows = False         # aggregates and transitions change the row lineage
        result.append(shape)
    return result
