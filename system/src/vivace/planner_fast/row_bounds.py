"""Declared-metadata row bounds of general plans (`planner_v5.row_bounds`, policy declared_v2) on arrays.

A task's v5 row count is input + join + output.  The policy lowers the input of a
source-reading task to the rows of the row groups its reader can keep (key range and
time window, every available footer evidence), the input of a merge task to the sum of
its children's narrowed outputs, and each output through per-operator row maps.  The
value-histogram bound of a raw-row select (the rows of the declared value bins a
predicate can match, per object) is supplied by the caller as arrays (`histogram`).
"""
import numpy as np

from .engine import engine
from .model_enum import Unsupported


def step(op, n, old, *, merge=False, temporal=True):
    """row_bounds._step: upper rows after one operator from n input rows (arrays)."""
    kind = op.kind
    if kind in ('select', 'project', 'map', 'extend', 'transition'):
        bound = n
    elif kind == 'gate':
        bound = 2 * n
    elif kind in ('fold', 'reduce'):
        bound = np.ones_like(n) if op.by == 'all' else n
    elif kind == 'at':
        bound = 2 * n + 1 if merge else 2 * n + (1 if op.by == 'all' else n)
    elif kind == 'rank':
        if merge or op.by != 'all':
            return old
        bound = op.k * (2 * n + 2) if temporal else np.minimum(op.k, n)
    elif kind == 'lookup':
        return old                  # no row map: the structural bound of the position, when there is one
    else:
        raise Unsupported('row map of operator ' + kind)
    return bound if old is None else np.minimum(old, bound)


def leaf_output_upper(ctx, rule, shapes, n, *, histogram=None):
    """row_bounds.leaf_output_upper: rows a source-reading task emits from n admitted rows, or None.

    `shapes` are the structural shapes before every operator for the task's nodes (the `shapes` of its
    structural quantities).

    `histogram(expression, excluded, projected)` returns (rows, known) per node: the sum
    over the node's objects of min(declared value-bin rows the predicate can match,
    admitted rows), and whether every object of the node declares a histogram; or None.
    """
    ops = ctx.ops
    prefix = rule.interface.prefix
    summary = rule.summary
    if prefix == 0:
        return None                      # no operator sequence
    if summary is not None and summary.at >= prefix:
        return None                      # the emitted partial is not in the formula sequence
    current = n
    source_rows = True
    excluded, projected = set(), None
    for position, op in enumerate(ops[:prefix]):
        old = shapes[position + 1]
        old = None if old is None else old.rows
        if current is None:
            current = old           # after an operator without a row map only the structural bound remains
        else:
            current = step(op, current, old, temporal=ctx.schemas[position].kind == 'timeline')
        if op.kind == 'select' and source_rows and histogram is not None and current is not None:
            found = histogram(op.expression, excluded, projected)
            if found is not None:
                bound, known = found
                current = np.where(known & (bound < current), bound, current)
        if op.kind not in ('select', 'project', 'map', 'extend', 'gate'):
            source_rows = False
        if op.kind == 'map':
            excluded.add('value')
        elif op.kind == 'extend':
            excluded.update(name for name, _ in op.assignments)
        elif op.kind == 'project':
            projected = set(op.columns) if projected is None else projected & set(op.columns)
    return current


def leaf_passed_upper(ctx, rule, n, *, histogram=None):
    """Rows of n admitted rows that can pass the predicate the reader applies before the kernel.

    The reader evaluates the task's leading selects that lower to the native predicate (READ, then POINTWISE
    selects with `select_supported`, projections between them: the native prefix of model_enum's structural
    walk); the kernel receives the rows that pass.  Each such select is bounded by the declared value bins
    (`histogram`, as in `leaf_output_upper`).  n where the task has no such select or its objects declare no bins.
    """
    ops = ctx.ops
    supported = getattr(rule, 'select_supported', None) or {}
    current, projected = n, None
    for action in rule.actions:
        if action.rule == 'READ':
            continue
        if action.rule != 'POINTWISE' or action.at >= len(ops):
            break
        op = ops[action.at]
        if op.kind == 'project':
            projected = set(op.columns) if projected is None else projected & set(op.columns)
        elif op.kind == 'select' and supported.get(action.at, False):
            found = histogram(op.expression, set(), projected) if histogram is not None else None
            if found is not None:
                bound, known = found
                current = np.where(known & (bound < current), bound, current)
        else:
            break
    return current


def merge_output_upper(ctx, rule, n):
    """row_bounds.merge_output_upper: rows a merge task emits after merging n received rows, or None."""
    ops = ctx.ops
    known = ('MERGE', 'FINALIZE', 'POINTWISE', 'APPLY', 'COMPLETE', 'LIFT')
    merges = [a.at for a in rule.actions if a.rule == 'MERGE']
    if not merges:
        return None
    first = min(merges)
    if any(a.rule not in known for a in rule.actions if a.at >= first):
        return None
    positions = sorted({a.at for a in rule.actions if first <= a.at < len(ops)})
    if not positions:
        return None
    current = n
    for position in positions:
        current = step(ops[position], current, None, merge=position == first,
                       temporal=ctx.schemas[position].kind == 'timeline')
        if current is None:
            return None
    return current


def narrow(ctx, plan, work, allowed, *, child_starts, histogram=None, start=0, stop=None, outputs=None,
           leaf_shapes=None):
    """row_bounds.narrow_general: lowers `work[level]['rows']` in place; returns the root's narrowed output.

    `allowed` is, per source-reading node, the rows of the row groups its reader can
    keep (None when no footer evidence exists).  `child_starts[d]` are the first
    children of the nodes of level d.

    The levels `start` to `stop` (default: all) are narrowed; with `start` above 0, `outputs` holds the narrowed
    outputs of level `start - 1`, as an earlier call for the levels below returned them.  The source-reading level
    reads the structural shapes of its nodes (`leaf_shapes`, default: those of the plan's structural quantities);
    the levels above read their estimate and rule only.
    """
    stop = len(plan.cost) if stop is None else stop
    for depth in range(start, stop):
        cost, rule = plan.cost[depth], plan.rules[depth]
        task_rows = work[depth]['rows']
        if depth == 0:
            shapes = plan.quant[0].extra['shapes'] if leaf_shapes is None else leaf_shapes
            cin, cjoin, cout = cost.kernel_input_rows, cost.kernel[3] + np.zeros_like(task_rows), cost.rows
            nin = cin
            zero = cost.extra.get('recorded_zero_input')
            if zero is not None:
                nin = np.where(zero, 0., nin)
            if allowed is not None:
                nin = np.minimum(nin, allowed)
            chain = leaf_output_upper(ctx, rule, shapes, nin, histogram=histogram)
            nout = cout if chain is None else np.minimum(cout, chain)
            # the rows the kernel receives: those of the reader's rows that can pass its native predicate
            work[depth]['passed'] = np.minimum(nin, leaf_passed_upper(ctx, rule, nin, histogram=histogram))
        else:
            cin, cjoin, cout = cost.decoded, np.zeros_like(task_rows), cost.rows
            received = np.add.reduceat(outputs, child_starts[depth])
            nin = np.minimum(cin, received)
            merged = merge_output_upper(ctx, rule, nin)
            nout = cout if merged is None else np.minimum(cout, merged)
        rows = nin + cjoin + nout
        work[depth]['rows'] = np.where(rows > task_rows + 1e-9, task_rows, rows)
        work[depth]['narrowed'] = (nin, nout)
        outputs = nout
    return outputs
