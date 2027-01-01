"""Estimate the columnar buffers used to merge signed changes, decode intervals and compute a
consumer's result. Buffers that coexist contribute to the same peak."""
INT64, INT128, VIEW, IDX = 8, 16, 16, 4


def shape(compilation, node):
    """The partial-completion shape of `node`, or (None, reason) when it is not covered."""
    from .analysis import ObservationProgram
    from .observer_memory import completes_at_observer
    query = compilation.query
    if not completes_at_observer(query, node):
        return None, 'not_an_at_observer_completion'
    summary = node.children[0].interface.summary
    if any(c.interface != node.children[0].interface for c in node.children):
        return None, 'mixed_child_interfaces'
    consumer = next((a for a in node.actions if a.rule != 'MERGE'), None)
    if consumer is None or consumer.rule != 'FINALIZE' or consumer.summary != summary:
        return None, 'consumer_is_not_the_partial_finalize'
    program = summary.observation
    if program is None:
        return None, 'full_summary_records_codec'
    if type(program) is not ObservationProgram:
        return None, 'finite_mean_program_not_covered'
    op = query.ops[summary.at]
    projection = program.projection
    if op.by != 'all':
        return None, 'grouped_partial_not_covered'
    if projection.atoms:
        return None, 'ordered_atoms_merge_intervals_not_covered'
    if projection.presence or getattr(program, 'predicates', ()):
        return None, 'presence_or_predicate_filter_not_covered'
    from .planner import contextual_infer
    schemas, _ = contextual_infer(query, compilation.layout)
    schema = schemas[summary.end]
    if schema.identity != 'all':
        return None, 'keyed_identity_not_covered'
    names = sorted(compilation.analysis.live[summary.end])
    if not names or any(schema.types[n] != 'number' for n in names):
        return None, 'non_number_output_not_covered'
    if not _native_outputs(program, names):
        return None, 'fraction_output_not_covered'
    for action in node.actions[node.actions.index(consumer)+1:]:
        later = query.ops[action.at]
        if action.rule not in ('LIFT', 'FINALIZE') or later.kind not in ('fold', 'reduce') or later.by != 'all':
            return None, 'suffix_is_not_a_scalar_fold'
    width = len(projection.fields)
    dimensions = len(projection.basis)
    return dict(width=width, dimensions=dimensions, flags=width-dimensions, outputs=len(names),
                aggregate=op.aggregate, at=summary.at), None


def _native_outputs(program, names):
    """decode_observer's native branch: every live number output evaluates without the fraction path."""
    import polars as pl
    from .fast import Column, Unavailable, numeric
    from .partial_columnar import _evaluate, _observer_expr
    from .symbolic import UnsupportedSymbolic
    projection = program.projection
    env = {f'__observer_state_{i}': numeric(pl.col(f'_s{i}'), 1, 2**62) for i in range(len(projection.basis))}
    env.update({f'__observer_state_{i}': Column(pl.col(f'_s{i}'), 'bool', 1, 1)
                for i in range(len(projection.basis), len(projection.fields))})
    outputs = dict(program.outputs)
    try:
        for name in names:
            _evaluate(_observer_expr(outputs[name], projection), env)
    except (Unavailable, UnsupportedSymbolic, KeyError):
        return False
    return True


def widths(item, *, count_coordinates):
    """Per-row bytes of each frame on the completion path for one shape."""
    w, d, f, k = item['width'], item['dimensions'], item['flags'], item['outputs']
    coordinate = INT64 if count_coordinates else INT128
    # codec.read_table: Parquet decoded once per child. State changes carry the
    # boundary, one delta per kept coordinate (flags as 0/1 deltas) and the
    # activity change; intervals carry from/to, the coordinates and the flags.
    wire = 2*INT64 + d*coordinate + f*INT64
    # _child_changes: _ct Int64, _c{i} Int128 per field, _ca Int128 (kept in `parts`).
    parts = INT64 + w*INT128 + INT128
    # The child being processed: sorted copy, arg-sort index, diff check, running
    # sums (Int128 per field and activity), activity/change temporaries, |state|.
    child = parts + IDX + INT64 + (w+1)*INT128 + 3*INT128 + INT128
    # _merge_changes frames: _t Int64, _d{i} (Int128 when wide), _da Int64.
    frames = INT64 + w*INT128 + INT64
    # The merged frame decode_observer receives: the '_g' literal (16-byte
    # views once filtered), _t, _to, _s{i} Int128, Boolean flags, _coverage Int128.
    active = VIEW + 2*INT64 + d*INT128 + f + INT128
    # decode_observer's frame for the coalesce: the Int128 outputs and the
    # '_world' key literal (its _t/_to are the merged frame's).
    decoded = k*INT128 + VIEW
    # coalesce._coalesce_ordered keeps three frames until it returns: the run
    # starts (key, _t, outputs), the run ends (_to) and the hstack/select result
    # (key, _t, _to, outputs). On the multi-chunk decoded frame a filter whose
    # mask drops a row keeps a gathered copy of the selected columns besides its
    # result until the function returns, so both filtered frames are charged twice.
    starts = VIEW + INT64 + k*INT128
    scan = 2*starts + 2*INT64 + (VIEW + 2*INT64 + k*INT128)
    # fast.try_leaf scalar fold on the coalesced frame: bindings |value|, weight
    # and moment column per output.
    suffix = 3*k*INT128
    return dict(wire=wire, parts=parts, child=child, frames=frames, active=active, decoded=decoded,
                scan=scan, coalesced=VIEW + 2*INT64 + k*INT128, suffix=suffix)


def phases(item, *, received_rows, largest_child_rows, count_coordinates):
    """Live bytes of each phase; every phase keeps the decoded child tables (try_complete holds them)."""
    if received_rows is None or largest_child_rows is None:
        return None
    b = widths(item, count_coordinates=count_coordinates)
    r, n = received_rows, largest_child_rows
    wire = r*b['wire']
    result = dict(
        # _child_changes: every finished child's frame, plus the child in progress.
        children=wire + r*b['parts'] + n*b['child'],
        # The new frames are built while `parts` is alive.
        frames=wire + r*b['parts'] + r*b['frames'],
        # pl.concat(frames).sort(keys): the frames, a contiguous copy, the sorted copy, the index.
        sort=wire + 3*r*b['frames'] + r*IDX,
        # running sums per field and activity, the shifted _t, then the filtered copy.
        running=wire + 2*r*b['frames'] + r*(item['width']*INT128 + INT64 + INT64),
        # The output select while the previous merged frame is alive.
        outputs=wire + r*(b['frames'] + INT64) + r*b['active'],
        decode_coalesce=wire + r*(b['active'] + b['decoded'] + b['scan']),
        # try_complete still holds the merged frame and the coalesced result.
        suffix=wire + r*(b['active'] + b['coalesced'] + b['suffix']),
    )
    peak = max(result, key=result.get)
    return dict(phases=result, peak_phase=peak, peak_bytes=result[peak], bytes_per_row=b,
                received_rows=r, largest_child_rows=n, count_coordinates=count_coordinates,
                basis='columnar frames of partial_columnar.try_complete (changes domain, bounded_scan coalesce); '
                      'frames bound to locals live until their function returns; allocator retention not included')
