"""Metadata facts in batch: one table per file, key range and time window.

File catalog (`FileStore`; depends only on the files, their key ranges and their
declared statistics, never on a query; saved to disk and read by later queries):
  * `FileTable`: row-group arrays of one immutable object from its storage descriptor
    (rows, leading-key bounds, time bounds, compressed bytes) and from its footer
    (column-chunk byte ranges, which groups the range reader may prune by time).
  * `FileTable.add_range`: the row groups a key range reads and owns (the array form of
    `storage_pricing.read_footprint` and of the footer time statistics' bins).
  * `PlainTable`: an object bound without a storage descriptor (read whole): its rows,
    its row-group evidence and the declared statistics of each binding.

Query grid (`Catalog`; per query): `LayoutGrid` gives per tile of a layout its file,
key range and window index; `FileTable.window_tables` evaluates every (key range,
window) pair with matrix products over the row groups (rows that overlap a window,
endpoint bounds, rows of the row groups a time-pruning reader keeps), and
`request_profiles` gives the request geometry of each key range for one projected
column list.
"""
import gzip
import json
import pickle
from hashlib import sha256
from math import lcm

import numpy as np

from .engine import engine
from .stages import Grid
from . import catalog_file
from . import terms

WIDE = 2 ** 127
BIG = np.iinfo(np.int64).max // 4      # stands for +/-WIDE and the open-end sentinel in int64 comparisons


def _clip(value, missing):
    if value is None:
        return missing
    return max(-BIG, min(BIG, value))


def _row_bound_evidence(source, count=None):
    """Row groups of an object as planner_v5.row_bounds merges its footer evidence, or None.

    Per row group: rows, the largest lower and the smallest upper time bound over the
    evidence that knows the group's time range (a group is kept for a window when
    every evidence overlaps it).
    """
    e = engine()
    groups, used = e.row_bounds.object_groups(source, source)
    if groups is None or (count is not None and len(groups) != count):
        return None
    rows = np.array([g['rows'] for g in groups], dtype=np.int64)
    low = np.array([max((_clip(t[0], -BIG) for t in g['times']), default=-BIG) for g in groups], dtype=np.int64)
    high = np.array([min((_clip(t[1], BIG) for t in g['times']), default=BIG) for g in groups], dtype=np.int64)
    return dict(rows=rows, low=low, high=high, used=tuple(used), groups=groups)


def cohort_groups(table, keys, columns):
    """Row groups of an object that can hold a row of any cohort key (row_bounds._key_possible), or None.

    `keys` are the keys an equality select names (native_range.selected_keys) and
    `columns` the primary-key columns; a group is excluded when a key column's footer
    bounds exclude every cohort key.  None when the object has no footer evidence.
    """
    if table.evidence is None:
        return None
    memo = table.__dict__.setdefault('_cohorts', {})
    token = (json.dumps(keys, sort_keys=True, default=str), tuple(columns))
    if token not in memo:
        possible = engine().row_bounds._key_possible
        memo[token] = np.array([any(possible(group, key, columns) for key in keys)
                                for group in table.evidence['groups']], dtype=bool)
    return token, memo[token]


STATISTICS_DIRECTORIES = []        # where the sidecars of the objects are looked up before the engine's default directory


def statistics_directory(path):
    """Look for object sidecars in the statistics directory of the settings first (entry.plan sets it)."""
    STATISTICS_DIRECTORIES[:] = [str(path)] if path else []


def _instants(source):
    """Bin sums of an object's declared endpoint-instant sidecar (planner_v5.endpoint_instants), or None.

    The sidecar is looked up in the statistics directory of the settings, then in the engine's default directory.
    """
    e = engine()
    digest = source.get('sha256')
    document = None
    for directory in (*STATISTICS_DIRECTORIES, None):
        try:
            document = e.endpoint_instants.load(digest, directory=directory, object_bytes=source.get('bytes')) if digest else None
        except (ValueError, OSError):
            document = None
        if document is not None:
            break
    if document is None:
        return None
    statistics = document['statistics']

    def sums(rows, width):
        table = np.array([[_clip(v, None) for v in r[:2]] + list(r[2:]) for r in rows], dtype=np.int64).reshape(
            len(rows), width)
        return BinSums(table[:, 0], table[:, 1], table[:, 2].astype(np.float64))
    finite = lambda rows: [r for r in rows if r[1] != WIDE]
    return (sums(finite(statistics['starts']), 3), sums(finite(statistics['ends']), 3),
            sums(statistics['endpoints'], 4))


def received_instants(instants, starts, ends, senders):
    """Rows that `senders` timeline states over all rows hold together inside each window, from one object's sidecar.

    A sender's state has one row per distinct endpoint instant of its own rows inside the window (and two boundary
    rows, which the caller adds).  In one declared bin the senders together hold at most senders x (distinct
    instants of the bin) rows and at most the endpoint occurrences of the bin (each occurrence is a row of one
    sender); the bound is the sum of the smaller value over the bins that meet the window.
    """
    begin, finish, distinct = instants
    lo, hi = distinct.lo, distinct.hi
    per_bin = np.asarray(distinct.bin_values(0), dtype=np.float64)
    occurrences = begin.between(lo, hi) + finish.between(lo, hi)
    out = np.empty(len(starts), dtype=np.float64)
    for i, (s, e, n) in enumerate(zip(starts, ends, senders)):
        meet = (hi > s) & (lo < e)
        out[i] = np.minimum(n * per_bin[meet], occurrences[meet]).sum()
    return out


def _footer_length(metadata, source):
    """Bytes from the start of the Parquet metadata through the final magic."""
    if source.get("footer_sha256") and metadata.serialized_size > 0:
        length = metadata.serialized_size + 8
        if length <= min(source["bytes"], terms.DEFAULT_READER.footer_tail_cap):
            return length
    return None


class PlainTable:
    """One immutable object bound without a storage descriptor: every reader reads it whole.

    A "range" of this table is one binding of the object (its statistics key).  The
    declared statistics of a binding, when the catalog holds them, give the rows and
    endpoints inside a window for the structural bounds; the enumeration estimate has
    no statistics for such an object and uses its row count only.
    """
    plain = True

    def __init__(self, source, *, data_path=None):
        self.source = source
        self.object_bytes = source['bytes']
        self.descriptor_sha256 = None
        self.adapter = bool(source.get('schema_adapter'))
        self.path = data_path
        self.footer_rows = None
        self.group_rows = None
        if data_path is not None:
            self._footer(data_path)
        self.evidence = _row_bound_evidence(source)
        self.instants = _instants(source)
        self.ranges = {}
        self.range_rows = []
        self.frozen = False
        self._tables = {}

    def tile_instants(self, starts, ends):
        """(endpoint occurrences, distinct endpoint instants) per window from the declared sidecar, or None.

        row_bounds._tile_instants: the row starts and finite ends, and the distinct
        instants, in the declared bins that meet each window.
        """
        if self.instants is None:
            self.instants = _instants(self.source)      # look again: the settings may name a directory that holds the sidecar
        if self.instants is None:
            return None
        s = np.asarray(starts, dtype=np.int64)
        e = np.asarray(ends, dtype=np.int64)
        begin, finish, instants = self.instants
        return begin.between(s, e) + finish.between(s, e), instants.between(s, e)

    def _footer(self, path):
        """Row groups of the footer: rows and the From/To statistics the range reader prunes by.

        native_range.open_parquet_object drops a row group whose smallest From is at or
        after the window end, or whose largest To is at or before the window start; a
        group without the statistic is kept.  Times are kept in microseconds.
        """
        import pyarrow.parquet as pq
        metadata = pq.read_metadata(path)
        self.footer_length = _footer_length(metadata, self.source)
        self.footer_rows = int(metadata.num_rows)
        names = [metadata.schema.column(i).path for i in range(metadata.num_columns)]
        arrow = metadata.schema.to_arrow_schema()
        count = metadata.num_row_groups
        self.group_rows = np.array([metadata.row_group(g).num_rows for g in range(count)], dtype=np.int64)
        self.from_min = np.full(count, -BIG, dtype=np.int64)
        self.to_max = np.full(count, BIG, dtype=np.int64)
        self.from_known = np.zeros(count, dtype=bool)
        self.to_known = np.zeros(count, dtype=bool)
        if self.adapter:
            raise NotImplementedError('a schema-adapter object without a storage descriptor')
        scales = dict(s=1000000, ms=1000, us=1)
        for name, target, known, pick in (('From', self.from_min, self.from_known, 'min'),
                                          ('To', self.to_max, self.to_known, 'max')):
            if name not in names:
                continue
            position = names.index(name)
            unit = getattr(arrow.field(name).type, 'unit', None)
            if not str(arrow.field(name).type).startswith('timestamp') or unit not in scales:
                raise NotImplementedError('From/To statistics that are not second, millisecond or microsecond timestamps')
            for g in range(count):
                column = metadata.row_group(g).column(position)
                stats = column.statistics
                if stats is None or not stats.has_min_max or column.physical_type != 'INT64':
                    if stats is not None and stats.has_min_max:
                        raise NotImplementedError('From/To statistics on a non-INT64 column')
                    continue
                raw = stats.min_raw if pick == 'min' else stats.max_raw
                target[g] = _clip(int(raw) * scales[unit], None)
                known[g] = True

    def add_range(self, source, statistics=None):
        """Index of the binding of `source`; `statistics` maps statistics keys to declared documents."""
        e = engine()
        identity = e.metadata_bounds.statistics_key(source)
        if identity in self.ranges:
            return self.ranges[identity]
        if (source.get('key_range') or source.get('row_group_range') is not None or source.get('carry_sources')
                or source.get('read_mode') == 'certified_ranges'):
            raise NotImplementedError('a key range, row-group piece or carry object without a storage descriptor')
        document = (statistics or {}).get(identity)
        if document is not None and (document.get('schema') != 1 or document.get('object_sha256') != source.get('sha256')):
            raise ValueError('Carrier statistics must match the immutable source object and binding')
        self.ranges[identity] = len(self.range_rows)
        self.range_rows.append(dict(statistics=None if document is None else StatSums(document),
                                    keys=None if document is None else document['keys']))
        self.frozen = False
        self._tables.clear()
        return self.ranges[identity]

    def freeze(self):
        r = self.range_rows
        rows = float(self.footer_rows) if self.footer_rows is not None else np.nan
        self.owned = np.full(len(r), rows)
        self.decoded = np.full(len(r), rows)
        self.read_bytes = np.full(len(r), float(self.object_bytes))
        self.stat_keys = np.array([x['keys'] if x['statistics'] is not None else np.nan for x in r], dtype=np.float64)
        self.stat_groups = np.array([x['statistics'].groups if x['statistics'] is not None else np.nan for x in r],
                                    dtype=np.float64)
        self.has_statistics = np.array([x['statistics'] is not None for x in r], dtype=bool)
        self.whole_rows = np.array([x['statistics'].rows if x['statistics'] is not None else np.nan for x in r],
                                   dtype=np.float64)
        self.exact_instants = np.array([x['statistics'] is not None and x['statistics'].exact_instants for x in r],
                                       dtype=bool)
        self.frozen = True

    def window_tables(self, starts, ends, cohort=None):
        """Tables [binding, window]: declared-statistics rows and endpoints, rows read, rows the row-bound policy allows.

        `cohort`: (token, row-group mask) of the query's cohort keys (`cohort_groups`); the allowed rows
        then count only the groups that can hold one of those keys.
        """
        key = (tuple(starts), tuple(ends), None if cohort is None else cohort[0])
        if key in self._tables:
            return self._tables[key]
        s = np.asarray(starts, dtype=np.int64)
        e = np.asarray(ends, dtype=np.int64)
        shape = (len(self.range_rows), len(s))
        out = {k: np.full(shape, np.nan) for k in ('overlap', 'ep', 'gep', 'inside', 'er', 'ger', 'pairs', 'gpairs')}
        for index, entry in enumerate(self.range_rows):
            sums = entry['statistics']
            if sums is not None:
                out['overlap'][index], out['ep'][index], out['gep'][index], out['inside'][index] = sums.window(s, e)
                out['er'][index], out['ger'][index] = sums.closed(s, e)
                out['pairs'][index], out['gpairs'][index] = sums.pairs(s, e), sums.pairs(s, e, 1)
        rows = float(self.footer_rows) if self.footer_rows is not None else np.nan
        out['whole'] = np.full(shape, rows)
        if self.group_rows is not None:
            dropped = (self.from_known[:, None] & (self.from_min[:, None] >= e[None, :])) | (
                self.to_known[:, None] & (self.to_max[:, None] <= s[None, :]))
            kept = (self.group_rows[:, None] * ~dropped).sum(axis=0).astype(np.float64)
            out['kept'] = np.broadcast_to(kept, shape).copy()
        else:
            out['kept'] = np.full(shape, np.nan)
        if self.evidence is not None:
            ev = self.evidence
            time_ok = (ev['low'][:, None] < e[None, :]) & (ev['high'][:, None] > s[None, :]) & (ev['rows'][:, None] > 0)
            if cohort is not None:
                time_ok = time_ok & cohort[1][:, None]
            allowed = (ev['rows'][:, None] * time_ok).sum(axis=0).astype(np.float64)
            out['allowed'] = np.broadcast_to(allowed, shape).copy()
        else:
            out['allowed'] = np.full(shape, np.inf)
        self._tables[key] = out
        return out

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_tables'] = {}
        state.pop('_cohorts', None)
        return state


def index_groups(key_range, count):
    """Row groups a key-range reader opens, by the range's own footer index: a boolean array over `count` row groups,
    or None when the record carries no full index of that many row groups.

    The engine's reader selects row groups by the bounds of the footer index it is given, under the index's bound
    rule (key_ranges.footer_groups): the leading key column's bounds, or bounds over further key columns where the
    earlier ones are constant inside a row group (`constant_prefix`).  Under the leading rule this is the selection
    by the footer's leading-key statistics; under the other rule it can be fewer row groups, for a range cut inside
    one value of the leading column.
    """
    index = key_range.get('footer')
    if not isinstance(index, dict) or index.get('row_groups') is None or len(index['row_groups']) != count:
        return None
    opened = np.zeros(count, dtype=bool)
    opened[list(engine().key_ranges.footer_groups(index, key_range.get('lo'), key_range.get('hi'), len(key_range['columns'])))] = True
    return opened


class FileTable:
    """Row groups of one immutable object."""
    plain = False

    def __init__(self, source, *, data_path=None):
        e = engine()
        self.source = source
        _, descriptor = e.storage_pricing._load_read_descriptor(source)
        groups = descriptor['row_groups']
        obj = descriptor['object']
        self.frozen = False
        self.object_rows = obj['rows']
        self.object_bytes = obj['bytes']
        self.count = len(groups)
        self.rows = np.array([g['rows'] for g in groups], dtype=np.int64)
        self.rows_f = self.rows.astype(np.float64)
        self.key_min = [g.get('leading_key_min') for g in groups]
        self.key_max = [g.get('leading_key_max') for g in groups]
        epoch_us = e.metadata_bounds.epoch_us
        times = [[None if g.get(k) is None else epoch_us(g[k]) for k in ('from_min', 'from_max', 'to_max')]
                 for g in groups]
        self.time_known = np.array([None not in t for t in times], dtype=bool)
        self.from_min = np.array([_clip(t[0], -BIG) for t in times], dtype=np.int64)
        self.from_max = np.array([_clip(t[1], BIG) for t in times], dtype=np.int64)
        self.to_max = np.array([_clip(t[2], BIG) for t in times], dtype=np.int64)
        self.from_min_known = np.array([t[0] is not None for t in times], dtype=bool)
        self.to_max_known = np.array([t[2] is not None for t in times], dtype=bool)
        self.compressed = np.array([g['compressed_bytes'] for g in groups], dtype=np.int64)
        self.overhead = max(0, obj['bytes'] - int(self.compressed.sum()))
        self.time_unit_ok = descriptor['time_pruning'].get('physical_unit') in ('timestamp', 'epoch_us')
        self.physical_key = list(descriptor['keys']['physical_columns'])
        self.ordering_axis = descriptor['ordering']['axis']
        self.descriptor_sha256 = source['storage_descriptor']['sha256']
        self.adapter = bool(source.get('schema_adapter'))
        # Footer: column-chunk byte ranges and the groups a time-pruning reader may drop.
        self.path = data_path
        self.column_names, self.chunk_start, self.chunk_stop, self.prunable = self._footer(data_path)
        self.evidence = _row_bound_evidence(source, self.count)
        self.ranges = {}          # range key -> index
        self.range_rows = []      # per range: dict of arrays / scalars
        self._tables = {}
        self._profiles = {}

    def __getstate__(self):
        state = dict(self.__dict__)
        # the window tables, the request geometry of a projection and the cohort masks belong to the
        # query that asked for them: a saved catalog holds facts of the file only
        state['_tables'], state['_profiles'] = {}, {}
        for name in ('profiles_added', '_cohorts', '_runtime_requests', '_mask_sets', '_spans'):
            state.pop(name, None)
        if self.frozen and self.range_rows:
            # Per (key range, row group) the table holds three masks.  Their numeric copies
            # (freeze) and the per-range rows are rebuilt on load, so a saved table carries
            # each mask once, as booleans.
            whole, permitted = self.whole_f != 0, self.permitted_i != 0
            if (self.whole_f == whole).all() and (self.permitted_i == permitted).all():
                state['_packed'] = dict(read=self.read_mask, whole=whole, permitted=permitted)
                for name in ('read_mask', 'whole_f', 'permitted_i', 'read_i', 'whole_i'):
                    state.pop(name)
                state['range_rows'] = [{k: v for k, v in x.items() if k not in ('read', 'whole', 'permitted')}
                                       for x in self.range_rows]
            # The bin edges of the declared histograms are usually one grid per object: equal edge arrays
            # are made one object, which the saved file then holds once.
            edges = {}
            for _, sums in getattr(self, 'declared', ()):
                for bins in (sums.starts, sums.ends, sums.endpoints):
                    for name in ('lo', 'hi'):
                        array = getattr(bins, name)
                        setattr(bins, name, edges.setdefault((array.dtype.str, array.tobytes()), array))
            # The declared statistics of a range are kept as their bin sums (`declared`); the source
            # document is needed only to build those, so a saved table does not repeat it.
            state['range_rows'] = [dict(x, statistics=None if x['statistics'] is None else SUMMED)
                                   for x in state['range_rows']]
        return state

    def __setstate__(self, state):
        packed = state.pop('_packed', None)
        self.__dict__.update(state)
        if packed is not None:
            self.read_mask = packed['read']
            self.whole_f = packed['whole'].astype(np.float64)
            self.whole_i = packed['whole'].astype(np.int64)
            self.read_i = packed['read'].astype(np.int64)
            self.permitted_i = packed['permitted'].astype(np.int64)
            for i, row in enumerate(self.range_rows):
                row['read'], row['whole'] = packed['read'][i], packed['whole'][i]
                row['permitted'] = packed['permitted'][i] if self.permitted_known[i] else None

    def _footer(self, path):
        if path is None:
            return None, None, None, np.zeros(self.count, dtype=bool) if self.adapter else np.ones(self.count, dtype=bool)
        import pyarrow.parquet as pq
        metadata = pq.read_metadata(path)
        self.footer_length = _footer_length(metadata, self.source)
        if metadata.num_row_groups != self.count:
            raise ValueError('Footer and storage descriptor disagree on the row groups')
        names = [metadata.schema.column(i).path for i in range(metadata.num_columns)]
        start = np.empty((self.count, len(names)), dtype=np.int64)
        stop = np.empty((self.count, len(names)), dtype=np.int64)
        prunable = np.ones(self.count, dtype=bool)
        positions = [names.index(c) if c in names else None for c in ('sys_start', 'sys_end')] if self.adapter else []
        for g in range(self.count):
            group = metadata.row_group(g)
            for c in range(len(names)):
                column = group.column(c)
                offsets = [x for x in (column.dictionary_page_offset, column.data_page_offset)
                           if x is not None and x >= 0]
                start[g, c] = min(offsets)
                stop[g, c] = start[g, c] + column.total_compressed_size
            if self.adapter:
                ok = None not in positions
                if ok:
                    for position in positions:
                        stats = group.column(position).statistics
                        if stats is None or not stats.has_min_max or stats.null_count != 0:
                            ok = False
                prunable[g] = ok
        return names, start, stop, prunable

    # ------------------------------------------------------------ key ranges

    def add_range(self, source, statistics=None):
        """Index of the key range (or whole object) `source` reads; rows as storage_pricing.read_footprint."""
        e = engine()
        key_range = source.get('key_range')
        if source.get('row_group_range') is not None:
            raise NotImplementedError('row-group pieces are outside this slice')
        declared = (source.get('range_statistics') or {}).get('sha256')
        if key_range:
            identity = (source['key_range_manifest']['sha256'], repr(key_range.get('lo')), repr(key_range.get('hi')),
                        tuple(key_range['columns']), declared)
        else:
            identity = (None, declared)
        if identity in self.ranges:
            return self.ranges[identity]
        statistics = alias = None
        if declared:
            # A declared histogram of this ownership range replaces the footer time statistics.  The
            # document is bound to a column binding (group, value and extra columns); the statistics of
            # the range are the same under every binding with the same group column, so a range is
            # kept once and the other documents name it.
            statistics = e.metadata_bounds.source_statistics(source, {})
            digest = sha256(json.dumps(statistics, sort_keys=True, default=str).encode()).hexdigest()
            alias = (*identity[:-1], ('statistics', digest))
            if alias in self.ranges:
                self.ranges[identity] = self.ranges[alias]
                return self.ranges[identity]
        rows = self.rows
        positive = rows > 0
        if key_range:
            width = len(key_range['columns'])
            indexed = self.physical_key[:width] == list(key_range['columns'])
            if not (indexed or self.ordering_axis == 'key'):
                raise NotImplementedError('key range over columns other than the physical key')
            _, manifest = e.storage_pricing._reference(source['key_range_manifest'])
            key = {k: key_range.get(k) for k in ('columns', 'lo', 'hi')}
            pieces = self._manifest_index(source['key_range_manifest']['sha256'], manifest)
            piece = pieces.get((repr(key['lo']), repr(key['hi']), tuple(key['columns'])))
            if piece is None:
                raise ValueError('Requested key range has no manifest count')
            owned = piece['rows'] if piece.get('rows_exact', True) else piece['rows_upper']
            basis = 'footer_range_manifest' if piece.get('rows_exact', True) else 'footer_range_manifest_upper'
            lo, hi = key['lo'], key['hi']
            overlaps = e.key_ranges.group_overlaps
            contained = e.storage_pricing.group_contained
            selected = np.array([bool(positive[g]) and overlaps(int(rows[g]), self.key_min[g], self.key_max[g], lo, hi, width)
                                 for g in range(self.count)], dtype=bool)
            whole = np.array([bool(selected[g]) and contained(self.key_min[g], self.key_max[g], lo, hi, width)
                              for g in range(self.count)], dtype=bool)
            listed = set(piece['row_groups'])
            chosen = set(np.flatnonzero(selected).tolist())
            if not (listed == chosen if width == 1 else listed <= chosen):
                raise ValueError("Range manifest row groups disagree with the footer's overlapping row groups")
            # the row groups the reader opens: those the range's own footer index selects (index_groups), where the
            # record carries the index; else those whose leading-key bounds meet the range
            opened = index_groups(key_range, self.count)
            if opened is not None:
                opened &= positive
                if not listed <= set(np.flatnonzero(opened).tolist()):
                    raise ValueError('Range manifest row groups are not among those the footer index selects')
                selected, whole = opened, whole & opened
            read_groups = selected
        else:
            owned, basis = self.object_rows, 'whole_object_upper'
            read_groups = np.ones(self.count, dtype=bool)
            selected = positive.copy()
            whole = positive.copy()
        whole &= self.time_known
        pooled = selected & positive & ~whole
        rest = int(owned) - int(rows[whole].sum())
        if rest < 0:
            raise ValueError('Owned rows are fewer than the rows of fully owned row groups')
        if rest and not pooled.any():
            raise ValueError('Owned rows outside fully owned row groups need a straddling row group')
        # Row groups the row-bound policy allows for this range (row_bounds.allowed_rows).
        permitted = None
        if self.evidence is not None:
            positive_rb = self.evidence['rows'] > 0
            if not key_range:
                permitted = positive_rb
            else:
                footer = key_range.get('footer')
                if isinstance(footer, dict) and footer.get('row_groups') is not None:
                    if len(footer['row_groups']) == self.count:
                        chosen_rb = e.key_ranges.footer_groups(footer, key_range.get('lo'), key_range.get('hi'),
                                                               len(key_range.get('columns') or ()) or 1)
                        permitted = np.zeros(self.count, dtype=bool)
                        permitted[list(chosen_rb)] = True
                        permitted &= positive_rb
                else:
                    column = (key_range.get('columns') or [None])[0]
                    width_rb = len(key_range.get('columns') or ()) or 1
                    overlaps_rb = e.key_ranges.group_overlaps
                    permitted = np.array([bool(positive_rb[g]) and (
                        self.evidence['groups'][g]['columns'].get(column) is None or overlaps_rb(
                            self.evidence['groups'][g]['rows'], *self.evidence['groups'][g]['columns'][column],
                            key_range.get('lo'), key_range.get('hi'), width_rb)) for g in range(self.count)], dtype=bool)
        if declared:
            whole = np.zeros(self.count, dtype=bool)
            rest = 0
        entry = dict(owned=int(owned), basis=basis, read=read_groups, whole=whole, rest=rest, statistics=statistics,
                     permitted=permitted,
                     stat_rows=statistics['rows'] if statistics else int(owned),
                     stat_keys=statistics['keys'] if statistics else int(owned),
                     stat_groups=statistics['groups'] if statistics else int(owned),
                     # declared group values of the range: the union of several objects counts distinct values
                     group_values=(tuple(sorted(statistics['group_values'], key=repr))
                                   if statistics and 'group_values' in statistics else None),
                     decoded=int(rows[read_groups].sum()),
                     read_bytes=terms.read_bytes(self.overhead, int(self.compressed[read_groups].sum())),
                     pool_low=int(self.from_min[pooled].min()) if pooled.any() and self.from_min_known[pooled].all() else -BIG,
                     pool_first=int(self.from_max[pooled].max()) if pooled.any() and self.time_known[pooled].all() else BIG,
                     pool_last=int(self.to_max[pooled].max()) if pooled.any() and self.to_max_known[pooled].all() else BIG)
        index = len(self.range_rows)
        self.ranges[identity] = index
        if alias is not None:
            self.ranges[alias] = index
        self.range_rows.append(entry)
        self._tables.clear()
        self._profiles.clear()          # per-range arrays: a new range invalidates them
        self.frozen = False
        return index

    def _manifest_index(self, digest, manifest):
        cache = self.__dict__.setdefault('_manifests', {})
        if digest not in cache:
            cache[digest] = {(repr(r['key_range'].get('lo')), repr(r['key_range'].get('hi')),
                              tuple(r['key_range']['columns'])): r for r in manifest['ranges']}
        return cache[digest]

    def freeze(self):
        """Stack the per-range rows into matrices (end of catalog preparation)."""
        r = self.range_rows
        self.owned = np.array([x['owned'] for x in r], dtype=np.float64)
        self.stat_rows = np.array([x['stat_rows'] for x in r], dtype=np.float64)
        self.stat_keys = np.array([x['stat_keys'] for x in r], dtype=np.float64)
        self.stat_groups = np.array([x['stat_groups'] for x in r], dtype=np.float64)
        # Declared histograms: stacked per bin grid (`stacks`); a document whose bins are not ordered stays a
        # StatSums of its own (`declared`).  Ranges read from a saved table are already in one of the two.
        stacks = list(getattr(self, 'stacks', ()))
        loose = dict(getattr(self, 'declared', ()))
        known = {i for stack in stacks for i in stack.index} | set(loose)
        for i, x in enumerate(r):
            if x['statistics'] is not None and i not in known:
                loose[i] = StatSums(x['statistics'])
        by_grid = {_grid_token(stack.grid): stack for stack in stacks}
        for i in sorted(loose):
            grid = loose[i].grid()
            if grid is None:
                continue
            token = _grid_token(grid)
            if token not in by_grid:
                by_grid[token] = StackedSums(grid)
                stacks.append(by_grid[token])
            by_grid[token].add(i, loose.pop(i))
        self.stacks = stacks
        self.declared = sorted(loose.items())
        self.rest = np.array([x['rest'] for x in r], dtype=np.float64)
        self.decoded = np.array([x['decoded'] for x in r], dtype=np.float64)
        self.read_bytes = np.array([x['read_bytes'] for x in r], dtype=np.float64)
        self.read_mask = np.array([x['read'] for x in r], dtype=bool).reshape(len(r), self.count)
        self.whole_f = np.array([x['whole'] for x in r], dtype=np.float64).reshape(len(r), self.count)
        self.permitted_known = np.array([x['permitted'] is not None for x in r], dtype=bool)
        self.permitted_i = np.array([x['permitted'] if x['permitted'] is not None else np.zeros(self.count, dtype=bool)
                                     for x in r], dtype=np.int64).reshape(len(r), self.count)
        self.read_i = self.read_mask.astype(np.int64)
        self.whole_i = self.whole_f.astype(np.int64)
        self.pool_low = np.array([x['pool_low'] for x in r], dtype=np.int64)
        self.pool_first = np.array([x['pool_first'] for x in r], dtype=np.int64)
        self.pool_last = np.array([x['pool_last'] for x in r], dtype=np.int64)
        self.has_statistics = np.ones(len(r), dtype=bool)
        self.frozen = True

    # ------------------------------------------------------------ windows

    def tile_instants(self, starts, ends):
        """(endpoint occurrences, distinct endpoint instants) per window from the declared sidecar, or None.

        As `PlainTable.tile_instants`.  The sidecar of the object is looked up at the first call and
        kept with the table (the catalog writes the table again when it is saved).
        """
        if self.__dict__.get('instants') is None:
            # no sidecar found so far: look again (the settings may name a directory that holds one)
            self.instants = _instants(self.source)
            if self.instants is not None:
                self.profiles_added = True
        if self.instants is None:
            return None
        s = np.asarray(starts, dtype=np.int64)
        e = np.asarray(ends, dtype=np.int64)
        begin, finish, instants = self.instants
        return begin.between(s, e) + finish.between(s, e), instants.between(s, e)

    def window_tables(self, starts, ends, cohort=None):
        """Tables [range, window] of the footer range statistics (storage_pricing.footer_time_statistics).

        `cohort`: (token, row-group mask) of the query's cohort keys (`cohort_groups`); `allowed` then
        counts only the row groups that can hold one of those keys.

        overlap    metadata_bounds.overlap_rows / carrier_bounds._window rows
        ep, inside carrier_bounds._window interior endpoints and interior starts
        er         metadata_bounds.endpoint_rows without the boundary term
        kept       rows of the row groups a time-pruning range reader keeps
                   (source_memory.descriptor_time_overlap)
        """
        key = (tuple(starts), tuple(ends), None if cohort is None else cohort[0])
        if key in self._tables:
            return self._tables[key]
        if not self.time_unit_ok:
            raise NotImplementedError('descriptor without usable time statistics')
        s = np.asarray(starts, dtype=np.int64)[None, :]
        e = np.asarray(ends, dtype=np.int64)[None, :]
        a, f, t = self.from_min[:, None], self.from_max[:, None], self.to_max[:, None]
        rows = self.rows[:, None]
        pl, pf, pt = self.pool_low[:, None], self.pool_first[:, None], self.pool_last[:, None]
        rest, owned = self.rest[:, None], self.stat_rows[:, None]
        # sums of whole row counts far below 2**53: exact in float64, whose matrix product takes a tenth of the integer one
        w, rows = self.whole_f, rows.astype(np.float64)
        product = lambda mask: w @ (rows * mask)
        before = product(t <= s) + rest * (pt <= s)
        after = product(a >= e) + rest * (pl >= e)
        overlap = np.maximum(0., owned - before - after)
        inner_start = (f > s) & (a < e)
        inner_end = (t > s) & (a < e)
        p_start = (pf > s) & (pl < e)
        p_end = (pt > s) & (pl < e)
        ep = product(inner_start.astype(np.int64) + inner_end) + rest * (p_start.astype(np.float64) + p_end)
        inside = np.minimum(overlap, product(inner_start) + rest * p_start)
        er = (product(((f >= s) & (a <= e)).astype(np.int64) + ((t >= s) & (a <= e)))
              + rest * (((pf >= s) & (pl <= e)).astype(np.float64) + ((pt >= s) & (pl <= e))))
        dropped = self.prunable[:, None] & ((self.from_min_known[:, None] & (a >= e)) | (self.to_max_known[:, None] & (t <= s)))
        kept = self.read_mask.astype(np.float64) @ (rows * ~dropped)
        if self.evidence is not None:
            ev = self.evidence
            time_ok = (ev['low'][:, None] < e) & (ev['high'][:, None] > s)
            if cohort is not None:
                time_ok = time_ok & cohort[1][:, None]
            allowed = (self.permitted_i @ (ev['rows'][:, None] * time_ok)).astype(np.float64)
            allowed[~self.permitted_known] = np.inf      # no evidence for the range: the bound is absent
        else:
            allowed = np.full(kept.shape, np.inf)
        gep, ger = ep.copy(), er.copy()     # footer bins count one group per row
        pairs = np.full(er.shape, np.nan)   # known for the ranges with a declared histogram only (StatSums.pairs)
        gpairs = pairs.copy()
        for index, sums in self.declared:
            overlap[index], ep[index], gep[index], inside[index] = sums.window(s[0], e[0])
            er[index], ger[index] = sums.closed(s[0], e[0])
            pairs[index], gpairs[index] = sums.pairs(s[0], e[0]), sums.pairs(s[0], e[0], 1)
        for stack in getattr(self, 'stacks', ()):
            index = np.asarray(stack.index, dtype=np.int64)
            (overlap[index], ep[index], gep[index], inside[index], er[index], ger[index], pairs[index],
             gpairs[index]) = stack.tables(s[0], e[0])
        result = dict(overlap=overlap, ep=ep, gep=gep, inside=inside, er=er, ger=ger, kept=kept, allowed=allowed, pairs=pairs, gpairs=gpairs)
        self._tables[key] = result
        return result

    # ------------------------------------------------------------ request geometry

    def request_profiles(self, columns, *, rule=terms.DEFAULT_READER, workers=None, tail_bytes=None,
                         partial_accumulation=False):
        """Arrays [range] (requests, waves, request bytes, critical bytes) for one projected column list."""
        if tail_bytes is None:
            tail_bytes = getattr(self, "footer_length", None)
        key = (tuple(columns), rule, workers, tail_bytes, partial_accumulation)
        if key in self._profiles:
            return self._profiles[key]
        if self.column_names is None:
            raise ValueError('Local bound footer metadata is required for the request geometry')
        positions = [self.column_names.index(c) for c in columns]
        start, stop = self.chunk_start[:, positions], self.chunk_stop[:, positions]
        slots, sets, rows = read_sets(self, lambda groups: (int(groups[0]), int(groups[-1]), len(groups)) if len(groups) else ())
        out = terms.request_profiles(start, stop, sets, self.object_bytes, rows, rule=rule, workers=workers,
                                     spans=chunk_spans(self, columns, start, stop, sets, rule.gap_bytes),
                                     tail_bytes=tail_bytes, partial_accumulation=partial_accumulation)[:, slots]
        self._profiles[key] = out
        return out


def mask_sets(table):
    """(position of every key range's set, the distinct row-group sets the ranges of a file table read, their rows).

    Kept with the table for the process (it is not part of the catalog): each projection of a query asks for them.
    """
    kept = table.__dict__.get('_mask_sets')
    if kept is not None and len(kept[0]) == len(table.range_rows):
        return kept
    mask = np.asarray(table.read_mask, dtype=bool)
    if not mask.size:
        kept = np.zeros(len(mask), dtype=np.int64), [np.zeros(0, dtype=np.int64)] if len(mask) else [], np.zeros(min(1, len(mask)), dtype=np.int64)
    else:
        packed = np.packbits(mask, axis=1)
        _, first, slots = np.unique(np.ascontiguousarray(packed).view('V%d' % packed.shape[1]).ravel(), return_index=True, return_inverse=True)
        order = np.argsort(first, kind='stable')            # the sets in the order in which the ranges come to them
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(len(order))
        distinct = mask[first[order]]
        kept = rank[slots.ravel()], [np.flatnonzero(row) for row in distinct], distinct.astype(np.int64) @ np.asarray(table.rows, dtype=np.int64)
    table.__dict__['_mask_sets'] = kept
    return kept


def read_sets(table, token_of=None):
    """`mask_sets`, with the sets of one token taken as one (the first of them)."""
    slots, sets, rows = mask_sets(table)
    if token_of is None:
        return slots, sets, rows
    seen, first = {}, []
    place = np.empty(len(sets), dtype=np.int64)
    for index, groups in enumerate(sets):
        token = token_of(groups)
        if token not in seen:
            seen[token] = len(first)
            first.append(index)
        place[index] = seen[token]
    if len(first) == len(sets):
        return slots, sets, rows
    return place[slots], [sets[i] for i in first], rows[first]


def chunk_spans(table, columns, start, stop, sets, gap):
    """`terms.ChunkSpans` of a projection's chunks; the two request counts of one projection read the same."""
    if len(sets) < 2:
        return None
    kept = table.__dict__.setdefault('_spans', {})
    key = (tuple(columns), gap)
    if key not in kept or kept[key][0] is not sets:
        kept[key] = sets, terms.ChunkSpans.make(start, stop, sets, gap)
    return kept[key][1]


def runtime_requests(table, columns, pinned, *, streaming, partial, limits, tail_bytes=None, planned=False):
    """Per key range of a file table: the requests of one projected read under the executor's reader path.

    `pinned` is row 0 of `table.request_profiles` for the same projection (the pinned rule).  A read
    the batch reader serves (`streaming`) is counted as the object's sparse copy when
    `terms.whole_copy_requests` admits it (planner_v5.model._runtime_gets).  The kept row groups need
    not be one run: the copy holds the column chunks of every kept group and the reader scans one
    slice per run (stream_windows.whole_eligible; a key range of a file whose first row group has a
    wide footer bound keeps that group beside its own run).  `limits` are the engine's (bytes, rows,
    piece bytes).  The result is kept with the table object for the process only (it is not part of
    the catalog).

    `planned`: the plan names the row groups and spans of every task (reads.planned), whose copies ask in other pieces
    (`terms.planned_requests`); a read above the bounds of a copy is left to the reader as before.
    """
    if not streaming and not planned:
        return pinned
    if tail_bytes is None:
        tail_bytes = getattr(table, "footer_length", None)
    cache = table.__dict__.setdefault('_runtime_requests', {})
    key = (tuple(columns), bool(partial), tuple(limits), tail_bytes, planned)
    if key not in cache:
        positions = [table.column_names.index(c) for c in columns]
        start, stop = table.chunk_start[:, positions], table.chunk_stop[:, positions]
        slots, sets, rows = read_sets(table)
        spans = chunk_spans(table, columns, start, stop, sets, terms.DEFAULT_READER.gap_bytes)
        made = terms.whole_copies(start, stop, sets, table.object_bytes, rows, partial=partial, limit_bytes=limits[0],
                                  spans=spans, limit_rows=limits[1], piece_bytes=limits[2], tail_bytes=tail_bytes)
        if planned:
            empty = np.array([not len(groups) for groups in sets])
            made = np.where(np.isnan(made) & ~empty, np.nan, terms.planned_requests(start, stop, sets, spans=spans))
        cache[key] = made[slots]
    found = cache[key]
    return np.where(np.isnan(found), pinned, found)


def _bins(statistics):
    """Bin arrays of a schema-1 statistics document (metadata_bounds / carrier_bounds inputs)."""
    def columns(rows, width):
        if not rows:
            return tuple(np.zeros(0, dtype=np.int64 if i < 2 else np.float64) for i in range(width))
        try:
            table = np.array(rows, dtype=np.int64)
            edges = np.clip(table[:, :2], -BIG, BIG)
            return (edges[:, 0], edges[:, 1], *(table[:, i].astype(np.float64) for i in range(2, width)))
        except OverflowError:       # an open bin reaches the WIDE sentinel
            return tuple(np.array([_clip(r[i], None) if i < 2 else r[i] for r in rows],
                                  dtype=np.int64 if i < 2 else np.float64) for i in range(width))
    return dict(starts=columns(statistics['starts'], 3), ends=columns(statistics['ends'], 3),
                endpoints=columns(statistics['endpoints'], 4))


class BinSums:
    """Sums of bin values over the bins that meet a window, by prefix sums when the bins are ordered.

    Histogram bins are sorted, non-overlapping intervals, so "ends at or before s" is a
    prefix and "starts at or after e" a suffix of the bin list; any other bin list falls
    back to the dense comparison.
    """

    def __init__(self, lo, hi, *values):
        self.lo, self.hi, self.values = lo, hi, values
        self.ordered = bool(len(lo) == 0 or ((np.diff(lo) >= 0).all() and (np.diff(hi) >= 0).all()))
        if self.ordered:
            self.cumulative = [np.concatenate(([0.], np.cumsum(v))) for v in values]

    def __getstate__(self):
        # Saved form: the per-bin values as small integers and their prefix sums, both facts of the file.
        state = dict(self.__dict__)
        if self.ordered:
            values = self.values
            if values is None:          # a table read from the earlier saved form (prefix sums only)
                values = tuple(np.diff(c) for c in self.cumulative)
            compact = lambda v: (v.astype(np.uint32) if len(v) and (v >= 0).all() and (v < 2**32).all()
                                 and (v == np.floor(v)).all() else v)
            state['values'] = tuple(compact(np.asarray(v, dtype=np.float64)) for v in values)
            state['cumulative'] = [_whole(np.asarray(c)) for c in self.cumulative]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.ordered and 'cumulative' not in state:
            self.values = tuple(np.asarray(v, dtype=np.float64) for v in self.values)
            self.cumulative = [np.concatenate(([0.], np.cumsum(v))) for v in self.values]

    def bin_values(self, k=0):
        """The per-bin values of list k (a table saved in an earlier form holds the prefix sums only)."""
        return self.values[k] if self.values is not None else np.diff(self.cumulative[k])

    def between(self, s, e, k=0, *, closed=False):
        """Sum of values[k] over bins with hi > s and lo < e (hi >= s and lo <= e when `closed`)."""
        if self.ordered:
            first = np.searchsorted(self.hi, s, side='left' if closed else 'right')
            last = np.searchsorted(self.lo, e, side='right' if closed else 'left')
            c = self.cumulative[k]
            return np.where(last > first, c[np.maximum(last, first)] - c[first], 0.).astype(np.float64)
        lo, hi = self.lo[:, None], self.hi[:, None]
        mask = ((hi >= s) & (lo <= e)) if closed else ((hi > s) & (lo < e))
        return (self.values[k][:, None] * mask).sum(0)

    def ended(self, s, k=0):
        """Sum over bins with hi <= s."""
        if self.ordered:
            return self.cumulative[k][np.searchsorted(self.hi, s, side='right')].astype(np.float64)
        return (self.values[k][:, None] * (self.hi[:, None] <= s)).sum(0)

    def starting(self, e, k=0):
        """Sum over bins with lo >= e."""
        if self.ordered:
            c = self.cumulative[k]
            return (c[-1] - c[np.searchsorted(self.lo, e, side='left')]).astype(np.float64)
        return (self.values[k][:, None] * (self.lo[:, None] >= e)).sum(0)


SUMMED = 'bin sums kept in the table'      # stands for a statistics document in a saved range row


def _aligned_counts(lo, hi, values, target_lo, target_hi):
    """Gather counts on exact pairs of ordered bin edges. Absent bins contribute zero.

    Both edge arrays are nondecreasing. The shorter of the two prefixes
    ending at the requested edges gives the last possible matching bin.
    Check both edges, including when an edge is repeated or a bin is missing.
    """
    values = np.asarray(values, dtype=np.float64)
    if not len(lo):
        return np.zeros(values.shape[:-1] + (len(target_lo),))
    if (len(lo) == len(target_lo) and np.array_equal(lo, target_lo)
            and np.array_equal(hi, target_hi) and np.all(lo[1:] > lo[:-1])):
        return values
    i = np.minimum(np.searchsorted(lo, target_lo, side='right'),
                   np.searchsorted(hi, target_hi, side='right')) - 1
    match = (i >= 0) & (lo[i] == target_lo) & (hi[i] == target_hi)
    return np.where(match, values[..., i], 0.)


class StatSums:
    """The three bin lists of one statistics document as `BinSums`."""

    def __init__(self, statistics):
        bins = _bins(statistics)
        self.starts = BinSums(*bins['starts'])
        self.ends = BinSums(*bins['ends'])
        self.endpoints = BinSums(*bins['endpoints'])
        self.rows = statistics['rows']
        self.groups = statistics['groups']
        self.exact_instants = (statistics.get('endpoint_count_basis')
                               == 'exact_distinct_start_or_finite_end_instants_per_bin')

    def window(self, s, e):
        """(overlap rows, interior endpoints, interior grouped endpoints, interior starts) per window."""
        overlap = np.maximum(0., self.rows - self.ends.ended(s) - self.starts.starting(e))
        return (overlap, self.endpoints.between(s, e, 0), self.endpoints.between(s, e, 1),
                np.minimum(overlap, self.starts.between(s, e)))

    def closed(self, s, e):
        return self.endpoints.between(s, e, 0, closed=True), self.endpoints.between(s, e, 1, closed=True)

    def caps(self, starts, ends):
        """Per-window endpoint caps for the unpartitioned object."""
        overlap, ep, gep, _ = self.window(starts, ends)
        return np.minimum(2 * overlap, ep + 2), np.minimum(2 * overlap, gep + 2 * self.groups)

    def pairs(self, s, e, k=0):
        """Rows that start at the instant another row ends, per window (the bins `closed` counts), from the three lists.

        A bin with S starts, T finite ends and D distinct instants holds S + T - D meetings of an endpoint with
        another one and at most min(S, T) pairs of one start with one end, so min(S + T - D, S, T) bounds its pairs.
        Rows of one key that follow each other without a gap are such pairs; a pile of starts at one instant (the
        rows of an initial load) or of ends is left out by the smaller of S and T.  The leaf of an instant
        aggregation builds no endpoint events for a pair, and the pair's instant leaves the summed events.
        `k` = 1 counts the meetings inside one group (D: the distinct (group, instant) pairs of the bin).
        """
        kept = self.__dict__.setdefault('_pairs', {})
        if k not in kept:
            lo, hi = self.endpoints.lo, self.endpoints.hi
            distinct = np.asarray(self.endpoints.bin_values(k), dtype=np.float64)

            def aligned(listed):
                # the count of the list's bin with the same edges as each bin of the endpoint list (0 without one)
                if listed.ordered:
                    return _aligned_counts(listed.lo, listed.hi, listed.bin_values(), lo, hi)
                found = {(int(a), int(b)): float(v) for a, b, v in zip(listed.lo, listed.hi, listed.bin_values(0))}
                return np.array([found.get((int(a), int(b)), 0.) for a, b in zip(lo, hi)], dtype=np.float64)
            starts, ends = aligned(self.starts), aligned(self.ends)
            kept[k] = BinSums(lo, hi, np.maximum(0., np.minimum(starts + ends - distinct, np.minimum(starts, ends))))
        return kept[k].between(s, e, 0, closed=True)

    def grid(self):
        """The bin edges of the three lists when every list is ordered (the sums of such documents stack), else None."""
        lists = (self.starts, self.ends, self.endpoints)
        if not all(b.ordered for b in lists):
            return None
        return tuple(edge for b in lists for edge in (b.lo, b.hi))


def _whole(values):
    """Prefix sums of whole counts as 32-bit integers when they fit (differences stay exact), else as they are."""
    if values.size and values.min() >= 0 and values.max() <= np.iinfo(np.uint32).max and (values == np.floor(values)).all():
        return values.astype(np.uint32)
    return values


def _compact(values):
    """The smallest unsigned integer array holding nonnegative whole values, else the array itself."""
    values = np.asarray(values)
    if values.size and (values >= 0).all() and (values == np.floor(values)).all():
        top = values.max()
        for kind in (np.uint8, np.uint16, np.uint32):
            if top <= np.iinfo(kind).max:
                return values.astype(kind)
    return values


def _grid_token(grid):
    from hashlib import sha256
    digest = sha256()
    for edge in grid:
        digest.update(edge.dtype.str.encode() + b' %d ' % len(edge))
        digest.update(np.ascontiguousarray(edge).data)
    return digest.hexdigest()


class StackedSums:
    """The declared histograms of several key ranges of one object on one bin grid.

    The histograms of an object's key ranges share their bin edges (one grid per object),
    so the per-bin values are kept as one array [range, bin] per bin list.  Window sums
    for every range come from one prefix-sum array per list, and a table read from disk
    builds four prefix sums instead of four per range.  `index` holds the range position
    of each row.
    """

    NAMES = ('starts', 'ends', 'endpoints', 'grouped')

    def __init__(self, grid):
        self.grid = grid                 # (starts lo, hi, ends lo, hi, endpoints lo, hi)
        self.token = _grid_token(grid)
        self.index, self.rows = [], []
        self.values = {name: [] for name in self.NAMES}
        self._cumulative = None

    def add(self, position, sums):
        self.index.append(position)
        self.rows.append(float(sums.rows))
        for name, values in zip(self.NAMES, (sums.starts.bin_values(0), sums.ends.bin_values(0),
                                             sums.endpoints.bin_values(0), sums.endpoints.bin_values(1))):
            self.values[name].append(np.asarray(values, dtype=np.float64))
        self._cumulative = None

    def _bins(self, name):
        """Number of bins of one list: starts, ends and endpoints each have their own edges."""
        return len(self.grid[{'starts': 0, 'ends': 2, 'endpoints': 4, 'grouped': 4}[name]])

    def __getstate__(self):
        self._prefix()
        if len(self.index):
            self.pairs(np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64))      # makes both pair lists
        return dict(grid=self.grid, token=_grid_token(self.grid), index=list(self.index), rows=list(self.rows),
                    values={name: _compact(np.array(rows)) if len(rows) else np.zeros((0, self._bins(name)))
                            for name, rows in self.values.items()},
                    cumulative={name: _whole(stacked) for name, stacked in self._cumulative.items()})

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.values = {name: list(rows) for name, rows in state['values'].items()}     # rows of the saved array
        self._cumulative = self.__dict__.pop('cumulative', None)
        if self._cumulative is not None:
            self._rows = np.asarray(self.rows, dtype=np.float64)[:, None]

    def _prefix(self):
        if self._cumulative is None:
            count = len(self.index)
            self._cumulative = {}
            for name, rows in self.values.items():
                stacked = np.zeros((count, self._bins(name) + 1))
                if count:
                    np.cumsum(np.asarray(rows, dtype=np.float64), axis=1, out=stacked[:, 1:])
                self._cumulative[name] = stacked
            self._rows = np.asarray(self.rows, dtype=np.float64)[:, None]
        return self._cumulative

    @staticmethod
    def _between(c, lo, hi, s, e, closed=False):
        first = np.searchsorted(hi, s, side='left' if closed else 'right')
        last = np.searchsorted(lo, e, side='right' if closed else 'left')
        return np.where(last > first, c[:, np.maximum(last, first)] - c[:, first], 0.)

    def window(self, s, e):
        """StatSums.window for every row: arrays [range, window]."""
        c = self._prefix()
        s_lo, s_hi, e_lo, e_hi, p_lo, p_hi = self.grid
        ended = c['ends'][:, np.searchsorted(e_hi, s, side='right')]
        starting = c['starts'][:, -1:] - c['starts'][:, np.searchsorted(s_lo, e, side='left')]
        overlap = np.maximum(0., self._rows - ended - starting)
        return (overlap, self._between(c['endpoints'], p_lo, p_hi, s, e), self._between(c['grouped'], p_lo, p_hi, s, e),
                np.minimum(overlap, self._between(c['starts'], s_lo, s_hi, s, e)))

    def tables(self, s, e):
        """`window`, `closed` and both `pairs`: their sums read the bins between the same few positions."""
        c = self._prefix()
        if 'pairs' not in c:
            self.pairs(s[:1], e[:1])
        s_lo, s_hi, e_lo, e_hi, p_lo, p_hi = self.grid
        between = lambda values, first, last: values[:, last] - values[:, first]
        starts = c['starts']
        overlap = np.maximum(0., self._rows - c['ends'][:, e_hi.searchsorted(s, 'right')]
                             - (starts[:, -1:] - starts[:, s_lo.searchsorted(e, 'left')]))
        first = s_hi.searchsorted(s, 'right')
        inside = np.minimum(overlap, between(starts, first, np.maximum(first, s_lo.searchsorted(e, 'left'))))
        first = p_hi.searchsorted(s, 'right')
        last = np.maximum(first, p_lo.searchsorted(e, 'left'))
        ep, gep = between(c['endpoints'], first, last), between(c['grouped'], first, last)
        first = p_hi.searchsorted(s, 'left')
        last = np.maximum(first, p_lo.searchsorted(e, 'right'))
        return (overlap, ep, gep, inside, between(c['endpoints'], first, last), between(c['grouped'], first, last),
                between(c['pairs'], first, last), between(c['grouped pairs'], first, last))

    def closed(self, s, e):
        c = self._prefix()
        p_lo, p_hi = self.grid[4], self.grid[5]
        return (self._between(c['endpoints'], p_lo, p_hi, s, e, closed=True),
                self._between(c['grouped'], p_lo, p_hi, s, e, closed=True))

    def pairs(self, s, e, k=0):
        """StatSums.pairs for every row: arrays [range, window]."""
        c = self._prefix()
        name = 'pairs' if k == 0 else 'grouped pairs'
        if name not in c:
            s_lo, s_hi, e_lo, e_hi, p_lo, p_hi = self.grid
            count = len(self.index)

            # Both kinds of endpoint cap use the same alignment of starts and ends.
            def aligned(listed, lo, hi):
                rows = np.asarray(self.values[listed], dtype=np.float64).reshape(count, len(lo))
                return _aligned_counts(lo, hi, rows, p_lo, p_hi)
            starts, ends = aligned('starts', s_lo, s_hi), aligned('ends', e_lo, e_hi)
            total, limit = starts + ends, np.minimum(starts, ends)
            for result, listed in (('pairs', 'endpoints'), ('grouped pairs', 'grouped')):
                distinct = np.asarray(self.values[listed], dtype=np.float64).reshape(count, len(p_lo))
                stacked = np.zeros((count, len(p_lo) + 1))
                np.cumsum(np.maximum(0., np.minimum(total - distinct, limit)), axis=1, out=stacked[:, 1:])
                c[result] = stacked
        return self._between(c[name], self.grid[4], self.grid[5], s, e, closed=True)


def whole_caps(statistics, starts, ends):
    """Per window the endpoint caps of a whole-object statistics document (carrier_bounds._window)."""
    return StatSums(statistics).caps(np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64))


def _read_file(path):
    """One file of a catalog directory: mapped (catalog_file) or, in an earlier catalog, a compressed pickle."""
    if path.suffix == catalog_file.SUFFIX:
        return catalog_file.read(path)
    with gzip.open(path, 'rb') as stream:
        return pickle.load(stream)


class _Tables:
    """The catalog's tables by position.  A table of a directory catalog is read from its own file on first use."""

    def __init__(self, directory=None, names=(), ranges=()):
        self.directory = directory
        self.names = list(names)         # file of each table; None for a table built in this process
        self.ranges = list(ranges)       # key ranges of each table as saved
        self.loaded = {}
        self.read_seconds, self.read_files = 0., 0

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        table = self.loaded.get(index)
        if table is None:
            import time
            began = time.perf_counter()
            table = self.loaded[index] = _read_file(self.directory / self.names[index])
            self.read_seconds += time.perf_counter() - began
            self.read_files += 1
        return table

    def append(self, table):
        self.loaded[len(self.names)] = table
        self.names.append(None)
        self.ranges.append(0)

    def range_count(self):
        return sum(len(self.loaded[i].range_rows) if i in self.loaded else n for i, n in enumerate(self.ranges))


class _Documents:
    """Named documents of the catalog (the layout source of a source set), each read from its own file on first use."""

    def __init__(self, directory=None, files=None):
        self.directory = directory
        self.files = dict(files or {})   # name -> file in the directory
        self.loaded = {}
        self.changed = set()
        self.read_seconds, self.read_files = 0., 0

    def __contains__(self, name):
        return name in self.loaded or name in self.files

    def get(self, name):
        if name not in self.loaded:
            if name not in self.files:
                return None
            import time
            began = time.perf_counter()
            self.loaded[name] = _read_file(self.directory / self.files[name])
            self.read_seconds += time.perf_counter() - began
            self.read_files += 1
        return self.loaded[name]

    def put(self, name, value):
        self.loaded[name] = value
        self.changed.add(name)

    def everything(self):
        return {name: self.get(name) for name in {*self.files, *self.loaded}}


class FileStore:
    """The file catalog: one table per immutable object, independent of any query.

    `register` adds the objects and key ranges of a layout with their declared
    statistics; `save`/`load` keep the catalog on disk between queries.  A query whose
    layouts use only registered objects and ranges reads the tables without building
    anything; an unknown object or range is built on first use and marks the catalog
    `changed`.

    On disk the catalog is one file (a path ending in `.gz`: every table is read at
    load) or a directory (any other path: an index with the probe table, and one file
    per object that is read when a query first uses the object).  The directory form
    keeps the read time of a query proportional to the objects it uses.
    """

    FORMAT = 'vivace_planner_fast_file_catalog_v1'
    DIRECTORY_FORMAT = 'vivace_planner_fast_file_catalog_directory_v1'
    SUPPORTED = ('native_icp', 'native_scd2')

    def __init__(self, *, data_path=lambda source: source.get('local_path')):
        self.data_path = data_path
        self.tables, self.index = _Tables(), {}
        self.dirty = set()               # tables built or extended since they were read
        self.documents = _Documents()    # named registration documents (layout sources), one file each
        self.probes = _Probes(self)      # engine answers that depend on a file and a projection only
        self.built = dict(tables=0, ranges=0, probes=0)
        self.changed = False

    @staticmethod
    def key(source):
        descriptor = source.get('storage_descriptor')
        bound = isinstance(descriptor, dict) and 'path' in descriptor
        return (source.get('sha256'), source.get('bytes'), source.get('footer_sha256'),
                descriptor['sha256'] if bound else None, bool(source.get('schema_adapter')))

    def table(self, source):
        key = self.key(source)
        index = self.index.get(key)
        if (source.get('format') not in self.SUPPORTED or source.get('carry_sources')
                or source.get('prepared_events') or source.get('forms') or source.get('join_inputs')):
            # a record with carry objects is bound object by object (LayoutGrid)
            raise NotImplementedError('source form outside this slice (native interval objects without '
                                      'prepared events, input forms or join inputs)')
        if index is None:
            index = self.index[key] = len(self.tables)
            kind = FileTable if key[3] is not None else PlainTable
            self.tables.append(kind(source, data_path=self.data_path(source)))
            self.dirty.add(index)
            self.built['tables'] += 1
            self.changed = True
        return index, self.tables[index]

    def footer_lengths(self, sources):
        """Pass registered lengths to the reader for the selected objects only.

        The same footer can occur in many key ranges or time windows. An
        older catalog has no length and keeps its original read-ahead rule.
        """
        result = {}
        seen = set()
        for source in sources:
            for obj in (*source.get("carry_sources", ()), source):
                digest = obj.get("footer_sha256")
                if not digest or digest in seen:
                    continue
                seen.add(digest)
                slot = self.index.get(self.key(obj))
                if slot is not None:
                    length = getattr(self.tables[slot], "footer_length", None)
                    if length is not None:
                        result[digest] = length
        return result

    def register_value_indexes(self):
        """Index the numeric metadata of the registered layouts before accepting queries."""
        from . import value_index
        return value_index.register(self)

    def register_column_facts(self):
        """Keep physical field types and widths independently of queries or schema aliases.

        Projections and active width declarations are resolved during planning.
        A file with an unavailable footer retains the original probe path.
        """
        from pathlib import Path

        found = {}
        e = engine()
        for key, slot in self.index.items():
            table = self.tables[slot]
            if not key[2] or hasattr(table, 'column_facts'):
                continue
            name = self.data_path(table.source)
            if name is None:
                continue
            path = Path(name)
            with path.open("rb") as stream:
                if path.stat().st_size != key[1] or e.key_ranges.footer_digest(stream) != key[2]:
                    raise ValueError("The registered object and local Parquet footer differ")
            # The whole physical schema, with no window, predicate, or range.
            result = e.source_memory._structural_input(dict(local_path=str(path), bytes=key[1], sha256=key[0]))
            if result.get('input_rows'):
                found[slot] = (result['fields'], result['variable_columns'])
        for slot, fields in found.items():
            self.tables[slot].column_facts = fields
        self.dirty.update(found)
        # Older catalogs could include results of a particular query's
        # reader and its registered dataset's width declaration.
        stale = [k for k in self.probes if k[0] in ('width', 'footer', 'carry_footer', 'reader')]
        for key in stale:
            del self.probes[key]
        if found or stale:
            self.changed = True
        return len(found)

    def column_facts(self, record):
        slot = self.index.get(self.key(record))
        return getattr(self.tables[slot], 'column_facts', None) if slot is not None else None

    def register_null_facts(self):
        """Per row group and column of every registered file: whether its footer proves that no value is NULL.

        `reads.planned` leaves a value column that a leaf only counts out of the byte spans it names, as the reader
        does (native_range._known_value, key_ranges.non_null_columns).
        """
        from pathlib import Path
        import pyarrow.parquet as pq
        count = 0
        for key, slot in self.index.items():
            table = self.tables[slot]
            name = self.data_path(table.source)
            if table.plain or hasattr(table, 'null_free') or table.column_names is None or name is None:
                continue
            with Path(name).open("rb") as stream:
                if key[2] and engine().key_ranges.footer_digest(stream) != key[2]:
                    raise ValueError("The registered object and local Parquet footer differ")
                metadata = pq.read_metadata(stream)
            flat = [not metadata.schema.column(c).max_repetition_level and metadata.schema.column(c).max_definition_level <= 1
                    for c in range(metadata.num_columns)]
            free = np.zeros((metadata.num_row_groups, metadata.num_columns), dtype=bool)
            for g in range(metadata.num_row_groups):
                group = metadata.row_group(g)
                for c in range(metadata.num_columns):
                    chunk = group.column(c)
                    stats = chunk.statistics
                    free[g, c] = (flat[c] and chunk.num_values == group.num_rows and stats is not None
                                  and stats.has_null_count and stats.null_count == 0)
            table.null_free = free
            self.dirty.add(slot)
            self.changed = True
            count += 1
        return count

    def register_footer_lengths(self):
        """Upgrade a registered catalog from its local footer copies, before planning.

        Each copy can be sparse. Validate the recorded file size and the
        footer digest before using its length. Keep older catalogs usable
        without any registration-time files when this step is omitted.
        """
        from pathlib import Path
        import pyarrow.parquet as pq

        changes = {}
        for key, slot in self.index.items():
            if not key[2]:
                continue
            table = self.tables[slot]
            if hasattr(table, "footer_length"):
                continue
            source = table.source
            name = self.data_path(source)
            if name is None:
                continue
            path = Path(name)
            with path.open("rb") as stream:
                if path.stat().st_size != key[1] or engine().key_ranges.footer_digest(stream) != key[2]:
                    raise ValueError("The registered object and local Parquet footer differ")
                changes[slot] = _footer_length(pq.read_metadata(stream), source)
        for slot, size in changes.items():
            self.tables[slot].footer_length = size
        self.dirty.update(changes)
        if changes:
            self.changed = True
        return len(changes)

    def bind(self, source, statistics=None):
        """(table index, range index) of one source binding, building what the catalog lacks."""
        index, table = self.table(source)
        before = len(table.ranges)
        position = table.add_range(source, statistics)
        if len(table.ranges) != before:          # a new range, or a new document naming a known range
            self.dirty.add(index)
            self.built['ranges'] += 1
            self.changed = True
        return index, position

    def register(self, sources, declared=None):
        statistics = (declared or {}).get('carrier_statistics') or {}
        for source in sources.values():
            carry = source.get('carry_sources') or ()
            primary = {k: v for k, v in source.items() if k != 'carry_sources'} if carry else source
            for obj in carry:
                self.bind({**primary, **obj}, statistics)
            self.bind(primary, statistics)
        return self

    def freeze(self):
        for table in self.tables.loaded.values():
            if not table.frozen:
                table.freeze()

    def range_count(self):
        return self.tables.range_count()

    def save(self, path):
        from pathlib import Path
        self.freeze()
        path = Path(path)
        tables = self.tables
        if path.suffix == '.gz':
            payload = dict(format=self.FORMAT, tables=[tables[i] for i in range(len(tables))], index=self.index,
                           probes=dict(self.probes), documents=self.documents.everything())
            with gzip.open(path, 'wb', compresslevel=1) as stream:
                pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            path.mkdir(parents=True, exist_ok=True)
            elsewhere = tables.directory is not None and Path(tables.directory).resolve() != path.resolve()
            for position in range(len(tables)):
                profiled = getattr(tables.loaded.get(position), 'profiles_added', False)
                if not (position in self.dirty or tables.names[position] is None or elsewhere or profiled):
                    continue           # the object's file in this directory is current
                table = tables[position]
                table.__dict__.pop('profiles_added', None)
                name = 'object_%04d%s' % (position, catalog_file.SUFFIX)
                catalog_file.write(path / name, table)
                tables.names[position] = name
                tables.ranges[position] = len(table.range_rows)
            tables.directory = path
            documents = self.documents
            moved = documents.directory is not None and Path(documents.directory).resolve() != path.resolve()
            for name, value in (documents.everything() if moved else {n: documents.loaded[n] for n in documents.changed}).items():
                from hashlib import sha256
                file = 'document_%s%s' % (sha256(repr(name).encode()).hexdigest()[:16], catalog_file.SUFFIX)
                catalog_file.write(path / file, value)
                documents.files[name] = file
            documents.directory = path
            documents.changed.clear()
            payload = dict(format=self.DIRECTORY_FORMAT, index=self.index, names=tables.names, ranges=tables.ranges,
                           probes=dict(self.probes), documents=documents.files)
            catalog_file.write(path / ('index' + catalog_file.SUFFIX), payload)
        self.dirty.clear()
        self.changed = False

    @classmethod
    def load(cls, path, *, data_path=lambda source: source.get('local_path')):
        from pathlib import Path
        path = Path(path)
        store = cls(data_path=data_path)
        if path.is_dir():
            mapped = path / ('index' + catalog_file.SUFFIX)
            payload = _read_file(mapped if mapped.exists() else path / 'index.pickle.gz')
            if payload.get('format') != cls.DIRECTORY_FORMAT:
                raise ValueError('Unknown file catalog format')
            store.tables = _Tables(path, payload['names'], payload['ranges'])
            store.documents = _Documents(path, payload.get('documents'))
        else:
            with gzip.open(path, 'rb') as stream:
                payload = pickle.load(stream)
            if payload.get('format') != cls.FORMAT:
                raise ValueError('Unknown file catalog format')
            for table in payload['tables']:
                store.tables.append(table)
            store.documents.loaded.update(payload.get('documents') or {})
        store.index = payload['index']
        store.probes.update(payload.get('probes', {}))
        store.dirty.clear()
        store.changed = False
        store.built = dict(tables=0, ranges=0, probes=0)
        return store


class _Probes(dict):
    """Cache of per-file engine probes (width contract, footer facts) that counts what it adds."""

    def __init__(self, store):
        super().__init__()
        self.store = store

    def __setitem__(self, key, value):
        if key not in self:
            self.store.built['probes'] += 1
            self.store.changed = True
        super().__setitem__(key, value)

    def __reduce__(self):
        return (dict, (dict(self),))


class LayoutGrid:
    """A layout's tiles bound to file tables: per tile its file, key range and window.

    A tile whose source record lists carry objects reads several objects (`K` layouts
    over monthly files: one key range in every month).  `parts` then holds one entry
    per object: `tile`, `file`, `range`, with the parts of a tile adjacent and its
    primary object last (the engine's order `[*carry_sources, source]`); `first` is the
    position of each tile's first part and `objects` the number of parts per tile.
    `file` and `range` name the primary object, which is the only one the reader
    contract of the enumeration estimate looks at (source_memory.footprint).
    """

    def __init__(self, name, spec, sources, catalog, declared=None):
        self.name = name
        self.spec = spec
        self.sources = sources
        self.grid = Grid(spec)
        n = self.grid.n
        self.file = np.empty(n, dtype=np.int64)
        self.range = np.empty(n, dtype=np.int64)
        self.window = np.empty(n, dtype=np.int64)
        self.rows_before = np.empty(n, dtype=np.float64)
        self.batch_rows = np.empty(n, dtype=np.float64)
        self.time_bits = np.empty(n, dtype=np.int64)
        self.object_bytes = np.empty(n, dtype=np.float64)
        self.objects = np.ones(n, dtype=np.int64)
        statistics = (declared or {}).get('carrier_statistics') or {}
        store = catalog.store
        # The (object, key range) of a record is looked up once per distinct binding: the tiles of a time
        # refinement share their parent's key range, statistics reference and carry objects (the same
        # dictionaries), so those are found by identity.  The memo lives as long as the query's records.
        memo = catalog.__dict__.setdefault('_bound', {})

        def bind(record, token):
            found = memo.get(token)
            if found is None or found[0] is not record.get('range_statistics'):
                found = memo[token] = (record.get('range_statistics'), store.bind(record, statistics))
            return found[1]

        def token_of(record):
            return (record.get('sha256'), id(record.get('key_range')), id(record.get('range_statistics')),
                    id(record.get('key_range_manifest')), id(statistics))
        part_tile, part_file, part_range, self.part_records = [], [], [], []
        for i, tile in enumerate(self.grid.names):
            source = sources[tile]
            carry = source.get('carry_sources') or ()
            primary = source
            total = source['bytes']
            if carry:
                # each object has its own key range, storage descriptor and declared statistics; the
                # window, the format and the column bindings are those of the tile's record
                primary = {k: v for k, v in source.items() if k != 'carry_sources'}
                shared = memo.get(('carry', id(carry)))
                if shared is None or shared[0] is not carry:
                    records = [(obj, {**primary, **obj}) for obj in carry]
                    shared = memo[('carry', id(carry))] = (
                        carry, records, [bind(record, token_of(record)) for _, record in records],
                        sum(obj['bytes'] for obj in carry))
                for (obj, record), (f, r) in zip(shared[1], shared[2]):
                    part_tile.append(i), part_file.append(f), part_range.append(r)
                    self.part_records.append((obj, record))
                total += shared[3]
                self.objects[i] = 1 + len(carry)
            self.file[i], self.range[i] = bind(primary, token_of(primary))
            part_tile.append(i), part_file.append(self.file[i]), part_range.append(self.range[i])
            self.part_records.append((None, primary))
            self.window[i] = catalog.window(source)
            self.rows_before[i] = source['rows_before_admission']
            self.batch_rows[i] = source.get('batch_rows', 524288)
            self.time_bits[i] = catalog.time_bits(source)
            self.object_bytes[i] = total
        self.parts = None
        if len(part_tile) != n:
            self.parts = dict(tile=np.array(part_tile, dtype=np.int64), file=np.array(part_file, dtype=np.int64),
                              range=np.array(part_range, dtype=np.int64))
            self.first = np.concatenate(([0], np.cumsum(self.objects)[:-1]))
        else:
            self.part_records = None
        self.files = sorted({int(f) for f in part_file})      # (np.unique would import numpy.ma on first use)
        self.plain = bool(store.tables[self.files[0]].plain)
        if any(bool(store.tables[f].plain) != self.plain for f in self.files):
            raise NotImplementedError('a layout over objects with and without a storage descriptor')
        if self.parts is not None and self.plain:
            raise NotImplementedError('carry objects without a storage descriptor')

    def flat(self, order, starts):
        """(part positions, first part of each node) for tiles in read order `order` grouped at `starts`."""
        counts = self.objects[order]
        offsets = np.concatenate(([0], np.cumsum(counts)))
        positions = np.repeat(self.first[order] - offsets[:-1], counts) + np.arange(offsets[-1])
        return positions, offsets[starts]


class Catalog:
    """The query grid of one condition: layout tiles bound to the file catalog, and the time windows."""

    def __init__(self, layouts, *, data_path=lambda source: source.get('local_path'), store=None):
        self.data_path = data_path
        self.store = store if store is not None else FileStore(data_path=data_path)
        self.windows, self._window_index = [], {}
        self._time_bits = {}
        self.layouts = []
        self.unsupported = {}            # layout position -> why its source records are outside this slice
        for position, (name, spec, sources, declared) in enumerate(layouts):
            try:
                self.layouts.append(LayoutGrid(name, spec, sources, self, declared))
            except NotImplementedError as error:
                self.layouts.append(None)
                self.unsupported[position] = str(error)
        self.store.freeze()
        self.tables = self.store.tables
        self.window_start = np.array([w[0] for w in self.windows], dtype=np.int64)
        self.window_end = np.array([w[1] for w in self.windows], dtype=np.int64)

    def window(self, source):
        key = (source['start'], source['end'])
        index = self._window_index.get(key)
        if index is None:
            epoch_us = engine().metadata_bounds.epoch_us
            index = self._window_index[key] = len(self.windows)
            self.windows.append((epoch_us(source['start']), epoch_us(source['end'])))
        return index

    def time_bits(self, source):
        """Numerator bits of the time domain of one binding (structural_memory._certified_prefix_widths)."""
        key = (source['start'], source['end'], source.get('epoch', source['start']), source.get('time_unit'))
        if key not in self._time_bits:
            from datetime import timedelta
            to_utc = __import__('vivace.observation_exec.native', fromlist=['to_utc']).to_utc
            a, b = to_utc(source['start']), to_utc(source['end'])
            epoch = to_utc(source.get('epoch', source['start']))
            one = timedelta(microseconds=1)
            value = max(abs((a - epoch) // one), abs((b - epoch) // one), abs((b - a) // one))
            self._time_bits[key] = max(1, value.bit_length())
        return self._time_bits[key]
