"""Physical workspace omitted by a single-tile or final-output estimate."""

from dataclasses import replace

import numpy as np

from . import model_enum as me
from .engine import engine


def fold_frames(tile, rule, query):
    """Estimate the per-tile columnar peak of a fold finalized inside the tile.

    PartialAccumulator._merged_moments holds the batch frames, normalized
    columns and grouped result. The record-based merge coefficient would
    charge each of these columnar rows as a decoded record.
    """
    pos = rule.completed_partial
    shapes = tile.extra['shapes']
    if pos is None:
        # A grouped leaf also holds batch frames before publishing a partial.
        return tile.extra.get('held_partial_bytes')
    if shapes[pos] is None or shapes[pos + 1] is None:
        return None
    held = tile.extra.get('held_partial_rows')
    if held is None:
        return None
    e = engine()
    op = query.ops[pos]
    contract = e.algebra.AGGREGATES.get(op.aggregate)
    if contract is None:
        return tile.extra['held_partial_bytes']
    # Mirror the physical columns produced by the moments kernel.
    state = next(a.summary for a in rule.actions if a.rule == 'LIFT' and a.at == pos)
    if state.observation is None:
        moments = {e.algebra.STATE_COMPONENTS[f].moment for f in contract.fields}
    else:
        projection = state.observation.projection
        moments = {name for basis in projection.basis
                   for name, weight in zip(projection.names, basis) if weight}
        moments.update(projection.atoms)
        moments.update(projection.supports)
    columns = {'n', 'rows'} | moments
    um = e.union_memory
    width = len(columns) * (um.INT128_BYTES + um.VALIDITY_BYTES) + um.VIEW_BYTES + um.VALIDITY_BYTES
    # A row qualifying for the fold contributes to at most one batch group.
    rows = np.minimum(held, shapes[pos].rows)
    groups = np.minimum(rows, shapes[pos + 1].rows)
    return (2 * rows + groups) * width + rows * um.INDEX_BYTES


def read_workspace(level, cost, quant, layout, ctx):
    """Apply read-phase floors before tier enumeration, then reuse in admission."""
    decoded = quant.extra.get('decoded_inputs')
    if decoded is not None:
        level['required'] = np.maximum(level['required'], decoded)
    frames = quant.extra.get('tile_fold_bytes')
    if frames is not None and 'internal_leaves' in cost.extra:
        # The serial reader spills each tile's completed output before the
        # next. Take the largest per-tile peak, not a sum over all tiles.
        internal = cost.extra['internal_leaves']
        peak = np.maximum.reduceat(me.required_bytes(ctx, internal) + frames, layout.starts)
        level['required'] = np.where(layout.sources > 1, np.maximum(level['required'], peak), level['required'])
    batch = quant.extra.get('event_batch')
    if batch is not None and 'input_buffers' in cost.extra:
        # Both estimates include decoding. Count it once and compare the
        # batch peak with the separate completion/encoding phase.
        events, decoded = batch
        reader = cost.extra['input_buffers'] * ctx.model.memory_coefficients[0]
        level['envelope'] = np.maximum(level['envelope'], events + np.maximum(decoded, reader))


def join_inputs(candidate):
    """Include the decoded build-side frames kept alongside the join index.

    The general cost model accounts for a single primary source frame and
    the build/probe workspace. The co-located reader retains the other
    input frames too. Only adjust the estimated (uncertified) path.
    """
    estimate = candidate.estimate
    tasks = estimate['invocations']
    if len(tasks) != 1:
        return candidate
    task = tasks[0]
    name = task.get('node_id', task.get('node'))
    details = estimate.get('structural_quantities', {}).get('nodes', {}).get(name, {})
    inputs = details.get('inputs', ())
    coefficients = candidate.model.memory_coefficients
    if (details.get('status') != 'unbounded' or len(inputs) < 2 or not coefficients or len(coefficients) < 5
            or not task.get('source_load_bytes') or task.get('source_load_mode') != 'whole_source_frame'):
        return candidate
    # A node may also have primary carry files and predecessor reads.
    # Only bindings from the joined input are missing in the primary term.
    names = {i.name for i in candidate.compilation.query.inputs}
    frames = sum(i['input_rows'] * i['row_width_bytes'] for i in inputs
                 if i.get('operand', '').removesuffix(':carry') in names
                 and i.get('input_rows') and i.get('row_width_bytes'))
    if not frames:
        return candidate
    extra = frames * coefficients[4]
    required = task['required_memory_bytes'] + extra
    predicted = task['predicted_memory_bytes'] + extra
    fits = task['fits_tier'] and required <= task['memory_mb'] * 1024**2
    components = {**task.get('memory_components', {}), 'join_input_frames': extra}
    task = dict(task, required_memory_bytes=required, predicted_memory_bytes=predicted,
                fits_tier=fits, memory_components=components)
    return replace(candidate, estimate=dict(estimate, invocations=[task], peak_node_memory_bytes=predicted,
                                           fits_memory=estimate['fits_memory'] and fits))
