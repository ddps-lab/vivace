"""What each task of the selected plan reads of its objects: row groups and byte spans from the registered footers.

A task lists every object its key range covers. Which of their row groups it reads follows from facts the catalog has:
the key bounds of each range, the time bounds of each row group and, for a query over a few named keys, the row groups
that can hold one of them (`FileTable.read_mask`, `window_tables`, `cohort_groups`: the reader's own rules, which the
request counts and the row bounds use already). `planned` writes them down for the selected plan only, with the byte
spans of the needed column chunks, so that a task opens no object without a row group for it and asks for footer and
data at once (observation_exec.planned_reads).
"""
import numpy as np

GAP_BYTES = 512 * 1024          # the reader's: neighbouring column chunks up to this far apart share a request


def runs(groups):
    """[[first, stop], ...] of an increasing list of row groups."""
    if not len(groups):
        return []
    breaks = np.flatnonzero(np.diff(groups) != 1)
    return [[int(a), int(b) + 1] for a, b in zip(groups[np.concatenate(([0], breaks + 1))],
                                                 groups[np.concatenate((breaks, [len(groups) - 1]))])]


def spans(start, stop, groups, gap=GAP_BYTES):
    """Byte ranges of the chunks of `groups` (tables [row group, column]), merged over gaps of at most `gap` bytes."""
    a, b = start[groups].ravel(), stop[groups].ravel()
    order = np.argsort(a, kind='stable')
    a, reach = a[order], np.maximum.accumulate(b[order])
    first = np.flatnonzero(np.concatenate(([True], a[1:] > reach[:-1] + gap)))
    last = np.concatenate((first[1:] - 1, [len(a) - 1]))
    return [[int(x), int(y)] for x, y in zip(a[first], reach[last])]


class Object:
    """The kept row groups of one registered object, by key range and window."""

    def __init__(self, table, starts, ends, cohort):
        self.table, self.found, self.known = table, {}, {}
        lo, hi = np.asarray(starts, dtype=np.int64)[:, None], np.asarray(ends, dtype=np.int64)[:, None]
        dropped = table.prunable[None, :] & ((table.from_min_known[None, :] & (table.from_min[None, :] >= hi))
                                             | (table.to_max_known[None, :] & (table.to_max[None, :] <= lo)))
        self.admitted = ~dropped & (table.rows[None, :] > 0)            # [window, row group]
        if cohort is not None:
            self.admitted &= cohort[1][None, :]

    def chunks(self, columns):
        """The byte ranges of the chunks of `columns`, as tables [row group, column]; None if the file lacks footer facts."""
        if columns not in self.known:
            names = self.table.column_names
            at = None if names is None else [names.index(c) for c in columns if c in names]
            self.known[columns] = (self.table.chunk_start[:, at], self.table.chunk_stop[:, at]) if at else None
        return self.known[columns]

    def counted(self, name, groups):
        """Whether the reader leaves out a value column it only counts: a whole-number column without NULL there."""
        free, facts = getattr(self.table, 'null_free', None), getattr(self.table, 'column_facts', None)
        if free is None or facts is None or name not in facts[0]:
            return False
        kind = facts[0][name].get('type') or ''
        whole = kind.startswith(('int', 'uint')) or kind.startswith('decimal128') and not self.table.adapter
        return whole and bool(free[groups, self.table.column_names.index(name)].all())

    def read(self, key_range, window, reader):
        """The `read` entry of the object for a task (planned_reads.of)."""
        key = (key_range, window, id(reader))
        if key not in self.found:
            groups = np.flatnonzero(self.table.read_mask[key_range] & self.admitted[window])
            entry = dict(groups=runs(groups))
            if len(groups):
                columns = reader.columns
                if reader.counted is not None and self.counted(reader.counted, groups):
                    columns = reader.uncounted
                chunks = self.chunks(columns)
                found = spans(*chunks, groups) if chunks is not None else None
                # A read above the bounds of a local copy is left to the reader, which asks as its footer tells it.
                if (found and sum(b - a for a, b in found) <= reader.max_bytes
                        and (reader.max_rows is None or int(self.table.rows[groups].sum()) <= reader.max_rows)):
                    entry['spans'] = found
            self.found[key] = entry
        return self.found[key]


class Reader:
    """The columns and bounds of the reader that serves the leaves of a plan (planned_reads.leaf_columns)."""

    def __init__(self, compilation, node, record):
        from vivace.observation_exec import planned_reads
        model = __import__('vivace.planner_v5.model', fromlist=['WHOLE_COPY_MAX_BYTES'])
        columns, partial, self.counted, uncounted = planned_reads.leaf_columns(compilation, node, record)
        own = tuple((record.get('key_range') or {}).get('columns') or ())
        self.columns = tuple(dict.fromkeys([*columns, *own]))
        self.uncounted = tuple(dict.fromkeys([*uncounted, *own]))
        if self.counted in own:
            self.counted = None
        self.max_bytes, self.max_rows = model.WHOLE_COPY_MAX_BYTES, None if partial else model.WHOLE_COPY_MAX_ROWS


def planned(planner, row):
    """{source name: [read entry of each object, carry objects first]} of the leaves of the selected plan, or {}."""
    plan = row.plan
    if plan.layout < 0 or plan.extra.get('join') is not None or plan.extra.get('colocated') is not None:
        return {}
    ev = planner.evals[plan.layout]
    lg = ev.grid_input
    record = next(iter(lg.sources.values()))
    if lg.plain or record.get('read_mode') != 'certified_ranges' or record.get('row_group_range') is not None:
        return {}
    readers = leaf_readers(plan, record, ev.grid.n)
    starts, ends = planner.catalog.window_start, planner.catalog.window_end
    objects = {f: Object(table, starts, ends, planner.cohort(table, lg)) for f, table in ev.tables.items()}
    names, windows = ev.grid.names, lg.window.tolist()
    if lg.parts is None:
        return {name: [objects[f].read(r, w, reader)] for name, f, r, w, reader in
                zip(names, lg.file.tolist(), lg.range.tolist(), windows, readers)}
    out = {name: [] for name in names}
    for tile, f, r in zip(lg.parts['tile'].tolist(), lg.parts['file'].tolist(), lg.parts['range'].tolist()):
        out[names[tile]].append(objects[f].read(r, windows[tile], readers[tile]))
    return out


def leaf_readers(plan, record, tiles):
    """The reader of every tile's leaf: the exchange's producer, a leaf, or the inner leaf of a task with several sources."""
    from .shapes import _levels
    compilation, shape = plan.family.compilation, plan.shape
    if plan.extra.get('exchange') is not None:
        return [Reader(compilation, shape.producer, record)] * tiles
    outer = _levels(shape.plan)[0][0]
    if shape.internal is None:
        return [Reader(compilation, outer, record)] * tiles
    inner, own, level = Reader(compilation, _levels(shape.internal_plan)[0][0], record), None, plan.levels[0]
    readers = [inner] * tiles
    for first, count in zip(level.starts.tolist(), level.sources.tolist()):
        if count == 1:          # a node that holds one tile reads it with its own projection
            own = own or Reader(compilation, outer, record)
            readers[int(level.tiles[first])] = own
    return readers
