"""Unite the result parts of a union delivery without sorting them.

A plan whose root only unites ready results has no root task: every task of the last stage publishes a result part and
the client unites them.  `ready_merge.try_merge` concatenates the parts, sorts all rows by key and start and joins
adjacent equal rows.  The parts are already arranged better than that:

  * a task writes its rows in (key, start) order with its own adjacent equal rows joined, and all of them lie in the
    key range and the time range the task owns;
  * so rows of two parts can only belong together where the time range of one part ends and that of the next begins.

`arrange` checks one part (its order, its range, and that nothing is left to join inside it) and picks the rows that
touch the ends of its time range.  `link` matches the rows that end at an instant with the rows that start there, and
`unite` turns every chain of matched rows into one row.  The result is the relation `try_merge` returns; its rows keep
the order of the parts instead of one order over all keys.  Parts arranged in another way raise `NotArranged`, and the
caller falls back to `try_merge`.
"""
from fractions import Fraction

import numpy as np
import polars as pl


class NotArranged(Exception):
    """The parts are not in the arrangement this module relies on."""


class Columns:
    """The physical columns of a ready timeline: its key, its two instants and its payload."""

    def __init__(self, fields, identity):
        kinds = {name: d.get('kind') for name, d in fields.items()}
        if identity == 'all' or kinds.get(identity) != 'string':
            raise NotArranged('no single string key')
        if any(kinds.get(name) != 'scaled' for name in ('$from', '$to')):
            raise NotArranged('instants that are not scaled integers')
        if any(kind not in ('scaled', 'string', 'bool') for kind in kinds.values()):
            raise NotArranged('a payload that is not one plain column')
        if fields['$from']['scale'] != fields['$to']['scale']:
            raise NotArranged('two time scales')
        self.key, self.start, self.end = (fields[name]['column'] for name in (identity, '$from', '$to'))
        self.payload = [d['column'] for name, d in fields.items() if name not in (identity, '$from', '$to')]
        self.scale = int(fields['$from']['scale'])
        if len({self.key, self.start, self.end, *self.payload}) != len(fields):
            raise NotArranged('fields that share a column')


class Part:
    """One result part: its rows, and those that touch the ends of its time range."""

    def __init__(self, table, columns, lo, hi):
        self.table, self.columns = table, columns
        self.lo, self.hi = lo, hi
        self.dropped = self.kept_end = None         # rows that continue a row of the part before
        self.starts = self.ends = np.empty(0, dtype=np.int64)
        self.last = self.ends                       # per row of `ends` the end of its whole chain
        if not table.height:
            return
        c = columns
        if table.schema[c.start] != pl.Int64 or table.schema[c.end] != pl.Int64 or table.schema[c.key] != pl.String:
            raise NotArranged('column types')
        if any(table[name].null_count() for name in (c.key, c.start, c.end)):
            raise NotArranged('unknown keys or instants')
        if table[c.key].n_chunks() != 1:
            self.table = table = table.rechunk()
        self.start, self.end = table[c.start].to_numpy(), table[c.end].to_numpy()
        # positive intervals inside the range of the task
        if not (self.start < self.end).all() or self.start.min() < lo or self.end.max() > hi:
            raise NotArranged('rows outside the range of their task')
        key = table[c.key]
        new = key.ne_missing(key.shift(1)).to_numpy()
        heads = key.filter(pl.Series(new))
        if heads.len() > 1 and not (heads.slice(1) > heads.slice(0, heads.len() - 1)).all():
            raise NotArranged('keys that are not in order')
        inside = ~new[1:]
        if not (self.start[1:] >= self.end[:-1])[inside].all():
            raise NotArranged('rows of one key that are not in order')
        meets = np.flatnonzero(inside & (self.start[1:] == self.end[:-1])) + 1
        if len(meets) and self._equal_payload(table, meets - 1, table, meets).any():
            raise NotArranged('adjacent equal rows inside a part')
        self.starts, self.ends = np.flatnonzero(self.start == lo), np.flatnonzero(self.end == hi)
        self.last = np.full(len(self.ends), hi, dtype=np.int64)

    def _equal_payload(self, left, i, right, j):
        equal = np.ones(len(i), dtype=bool)
        for name in self.columns.payload:
            equal &= left[name].gather(i).eq_missing(right[name].gather(j)).to_numpy()
        return equal

    def edge(self, which):
        """The rows of one end of the range with their keys: a frame of (key, position in `which`)."""
        rows = self.starts if which == 'starts' else self.ends
        return pl.DataFrame({'key': self.table[self.columns.key].gather(rows), which: np.arange(len(rows))})


def link(before, after):
    """(positions in `before.ends`, positions in `after.starts`) of the rows that continue across the instant."""
    if not len(before.ends) or not len(after.starts):
        none = np.empty(0, dtype=np.int64)
        return none, none
    pairs = before.edge('ends').join(after.edge('starts'), on='key', how='inner')
    i, j = pairs['ends'].to_numpy(), pairs['starts'].to_numpy()
    if before.columns.payload and len(i):
        same = before._equal_payload(before.table, before.ends[i], after.table, after.starts[j])
        i, j = i[same], j[same]
    return i, j


def shorten(part, continued):
    """Leave out the rows of `part` that continue a row of the part before (`continued`: positions in `starts`)."""
    table = part.table
    if len(continued):
        part.dropped = np.sort(part.starts[continued])
        keep = np.ones(table.height, dtype=bool)
        keep[part.dropped] = False
        table = table.filter(pl.Series(keep))
    part.kept = table
    # a private copy of the ends, for the rows whose chain runs on
    part.kept_end = table[part.columns.end].to_numpy(writable=True) if len(part.ends) else None


def finish(parts, links):
    """The table of the united parts.  `links` holds (part before, part after, matched positions) per instant."""
    # from the last instant to the first, so that a row that runs through several parts takes the end of its chain
    for before, after, (i, j) in sorted(links, key=lambda x: -x[1].lo):
        if not len(i):
            continue
        rows = after.starts[j]
        ends = after.end[rows]
        through = np.flatnonzero(ends == after.hi)
        if len(through):
            ends[through] = after.last[np.searchsorted(after.ends, rows[through])]
        before.last[i] = ends
    tables = []
    for part in parts:
        table = part.kept
        changed = np.flatnonzero(part.last != part.hi)
        if len(changed):
            rows, values = part.ends[changed], part.last[changed]
            if part.dropped is not None:            # their places after the continued rows were left out
                at = np.searchsorted(part.dropped, rows)
                own = (at == len(part.dropped)) | (part.dropped[np.minimum(at, len(part.dropped) - 1)] != rows)
                rows, values = rows[own] - at[own], values[own]
            part.kept_end[rows] = values
            table = table.with_columns(pl.Series(part.columns.end, part.kept_end))
        if table.height:
            tables.append(table)
    return pl.concat(tables, rechunk=False) if tables else parts[0].table


def neighbours(ranges):
    """[(index before, index after)] of the parts that meet: `ranges` holds (key cells, start, end) per part."""
    begins = {}
    for index, (keys, lo, _) in enumerate(ranges):
        begins.setdefault(lo, []).append(index)
    return [(i, j) for i, (keys, _, hi) in enumerate(ranges) for j in begins.get(hi, ()) if not keys.isdisjoint(ranges[j][0])]


def ranges_of(cells, cuts, scale):
    """The key cells and the time range of one task, in the units of the instants (exact)."""
    from vivace.observation_exec.ready_merge import scope_spans
    spans = scope_spans(cells, cuts)
    if len(spans) != 1:
        raise NotArranged('a task with several time ranges')
    lo, hi = (Fraction(v) * scale for v in spans[0])
    if lo.denominator != 1 or hi.denominator != 1 or not -2**63 <= lo < hi < 2**63:
        raise NotArranged('a time range that the instants cannot express')
    return frozenset(k for k, _ in cells), int(lo), int(hi)


def unite(tables, ranges, columns):
    """All steps on parts that are in memory (the receiver runs them as the parts arrive)."""
    parts = [Part(table, columns, lo, hi) for table, (_, lo, hi) in zip(tables, ranges)]
    links = [(parts[i], parts[j], link(parts[i], parts[j])) for i, j in neighbours(ranges)]
    continued = {}
    for _, after, (_, j) in links:
        continued.setdefault(id(after), []).append(j)
    for part in parts:
        shorten(part, np.concatenate(continued[id(part)]) if id(part) in continued else ())
    return finish(parts, links)
