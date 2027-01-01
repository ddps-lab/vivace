"""Stage-level selection planner: shapes per layout family, stage arrays, array models, selection.

The file catalog (`facts.FileStore`: file tables, key ranges, declared statistics)
depends only on the files; `Planner.register` builds it and it is saved to disk and
read by later queries (`Planner.use`).  `Planner.plan` is the per-query part:

0. the query grid: every layout's tiles bound to the file catalog, and the time windows;
1. plan shapes of each layout family, derived once on the family's smallest layout;
2. per (layout, shape) the structural quantities of every stage, bottom up, stopping
   at the first stage that fits no tier (`prune`);
3. for the remaining plans the enumeration estimate (tiers, row ledger), the tier
   variants, memory admission and the v5 price;
4. the selection rule, with the enumeration estimate's plan seconds and cost computed
   only for the candidates the v5 price leaves tied;
5. engine objects of the selected plan.

`plan(prune=False)` evaluates every stage of every plan (audit mode): it changes no
selection and gives the per-plan quantities the comparison scripts read.

The selection path (`plan()`, `bound` as `prune`) does steps 2 and 3 in another order
(`_evaluate_bounded`): every plan first gets a floor of its latency from its first stage,
the plans are evaluated in the order of those floors, and a plan whose floors show that
none of its rows can be selected (above the latency bound of the selection, or dearer
than a row that is certain to stay inside it) is not evaluated.  The selection is the
one of `plan(bound=False)`, which evaluates every plan and makes every row; the rows,
the census and the report of the selection path describe the plans it evaluated.
"""
from collections import defaultdict
from fractions import Fraction
from dataclasses import dataclass, field
import time

import numpy as np

from .engine import engine
from .facts import Catalog, FileStore
from . import facts as facts_module
from . import model_enum as me
from . import reader_memory
from . import model_struct as ms
from . import candidates as cd
from . import exchange
from . import join
from . import merged
from . import preparation
from . import row_bounds as rb
from . import shapes as shape_module
from . import terms
from . import value_index
from .shape_arrays import ShapeArr


def range_value_rows(statistics, columns, expression, bindings):
    """Rows of one key range that a predicate can match, by the value bins the range declares (None: no bound).

    `statistics` is the entry of the range in a range statistics document (axis_statistics.source_range_statistics):
    per numeric column the rows of the range by value bin, a bin as [least value, greatest value, rows] with the two
    values one float step outward; a bin of NULL values has no values and matches no comparison, and the rows that
    are not finite are counted apart.  `columns` maps the column names of the document to the physical columns that
    the bindings of the query name.  The bound is value_histogram.predicate_rows over those bins, with the rows of
    the range as the whole: AND takes the smaller side, OR the capped sum.
    """
    text = lambda value: str(Fraction(float.fromhex(value))) if isinstance(value, str) and 'x' in value else str(value)
    declared = {}
    for name, column in (statistics.get('numeric') or {}).items():
        if columns.get(name):
            declared[columns[name]] = dict(unknown_rows=column.get('unknown_rows', 0),
                                           bins=[[text(low), text(high), n] for low, high, n in column['bins'] if low is not None])
    if not declared:
        return None
    return engine().value_histogram.predicate_rows(dict(object=dict(rows=statistics['rows']), columns=declared), expression, bindings)

MIB = 1024**2


class Timers:
    def __init__(self):
        self.seconds = defaultdict(float)
        self.counts = defaultdict(int)

    def add(self, name, began):
        self.seconds[name] += time.perf_counter() - began
        self.counts[name] += 1


@dataclass
class PlanArrays:
    """One (layout, shape): per level the stage results in the level's node order."""
    layout: int
    shape: object
    family: object
    levels: list
    cost: list = None             # StageCost per level (enumeration estimate)
    quant: list = None            # StageQuantity per level (structural quantities)
    variants: object = None
    rules: list = None
    extra: dict = field(default_factory=dict)


@dataclass
class Row:
    """One admitted, priced candidate (a plan with one tier assignment and delivery)."""
    plan: object
    variant: int
    label: str
    seconds: float
    usd: float
    max_invocation: float
    delivery: str = 'materialized'
    detail: dict = None


def _options_key(options):
    """A hashable name of the reader options a request profile was asked with."""
    return tuple(sorted((name, repr(value)) for name, value in options.items()))


class LayoutEval:
    """Per-tile arrays of one layout for the current query."""

    def __init__(self, planner, index):
        self.index = index
        self.store = planner.store
        self.planned_reads = bool(planner.condition.extra.get('planned_reads', False))     # the plan names each task's reads
        self.grid_input = planner.catalog.layouts[index]
        lg = self.grid_input
        self.grid = lg.grid
        catalog = planner.catalog
        self.ctx = planner.context(planner.condition.layouts[index].profile)
        self.tables = {f: catalog.tables[f] for f in lg.files}
        self.table = self.tables[lg.files[0]] if len(lg.files) == 1 else None
        self.plain = lg.plain
        n = self.grid.n
        names = ('owned', 'decoded', 'read_bytes', 'stat_keys', 'stat_groups')
        windowed = ('overlap', 'ep', 'gep', 'inside', 'er', 'ger', 'kept', 'allowed', 'pairs', 'gpairs')

        def gather(files, ranges, windows):
            """Facts of (object, key range, window) triples from the file tables."""
            found = {k: np.empty(len(files), dtype=np.float64) for k in names + windowed}
            has = np.empty(len(files), dtype=bool)
            for f, table in self.tables.items():
                mask = files == f
                if not mask.any():
                    continue
                cohort = planner.cohort(table, lg)
                tables = table.window_tables(catalog.window_start, catalog.window_end, cohort)
                for k in names:
                    found[k][mask] = getattr(table, k)[ranges[mask]]
                for k in windowed:
                    found[k][mask] = tables[k][ranges[mask], windows[mask]]
                # Only the native range reader applies a finite key set while decoding.
                # Keep the entire group, including nonmatching rows. Missing evidence
                # leaves the full frame charge in place.
                if cohort is not None:
                    if 'cohort_rows' not in found:
                        found['cohort_rows'] = np.full(len(files), np.inf)
                    found['cohort_rows'][mask] = found['allowed'][mask]
                has[mask] = table.has_statistics[ranges[mask]]
            return found, has
        r, w = lg.range, lg.window
        facts, statistics = gather(lg.file, r, w)
        # a tile over several objects (carry objects): the facts of every object, and their sums per tile
        self.parts = self.sums = None
        if lg.parts is not None:
            self.parts, part_statistics = gather(lg.parts['file'], lg.parts['range'], w[lg.parts['tile']])
            if not part_statistics.all():
                raise me.Unsupported('a carry object without declared range statistics')
            add = lambda v: np.bincount(lg.parts['tile'], weights=v, minlength=n)
            self.sums = {k: add(self.parts[k]) for k in ('owned', 'decoded', 'read_bytes', 'kept', 'allowed')}
            # row bounds add the admitted rows of every object of a tile (row_bounds.leaf_input_upper)
            facts['allowed'] = self.sums['allowed']
            if 'cohort_rows' in self.parts:
                facts['cohort_rows'] = add(self.parts['cohort_rows'])
        facts.update(batch_rows=lg.batch_rows, rows_before=lg.rows_before)
        # per-source cardinality caps of the profile (native_planning.metadata_profile), by tile: a generated
        # layout lists them by tile name, a stored profile by the digest of each source record
        layout_input = planner.condition.layouts[index]
        supplied = layout_input.profile.get('source_metadata_bounds')
        found = None
        if layout_input.bounds is not None:
            found = [layout_input.bounds.get(name, {}) for name in self.grid.names]
        elif supplied:
            key = engine().native_planning.metadata_source_key
            found = [supplied.get(key(lg.sources[name]), {}) for name in self.grid.names]
        if found is not None:
            for field in ('records', 'keys', 'endpoints'):
                facts['bound_' + field] = np.array([b.get(field, np.nan) for b in found], dtype=np.float64)
        self.facts = facts
        # whole-object endpoint instants of each tile's window (cpu_terms.endpoint_estimate), when declared
        self.whole = None
        if lg.plain:
            whole_rows = np.empty(n, dtype=np.float64)
            exact = np.empty(n, dtype=bool)
            for f, table in self.tables.items():
                mask = lg.file == f
                whole_rows[mask] = table.whole_rows[r[mask]]
                exact[mask] = table.exact_instants[r[mask]]
            self.whole = dict(instants=facts['er'] + 2, rows=whole_rows, exact=exact, pairs=np.nan_to_num(facts['pairs']),
                              grouped=(facts['ger'] + 2, np.nan_to_num(facts['gpairs'])))
        self.source = next(iter(lg.sources.values()))
        self.time_scale = 1 if self.source.get('time_unit') == 'microseconds' else 1000000
        # `legacy`: the enumeration estimate has no carrier shape for the tiles (an object without a
        # storage descriptor, or a tile over carry objects) and scales the profile by the cell share
        self.legacy = self.plain or self.parts is not None
        if self.plain:
            # an object without a storage descriptor: the enumeration estimate has its row count only
            rows = planner.condition.layouts[index].profile.get('object_rows', {})
            scanned = np.array([rows.get(lg.sources[name].get('sha256'), lg.sources[name]['rows_before_admission'])
                                for name in self.grid.names], dtype=np.float64)
            facts.update(owned=scanned, decoded_footer=facts['decoded'], decoded=scanned)
            self.profile = me.plain_profile(self.ctx, facts)
            if not statistics.all():
                raise me.Unsupported('an object without a storage descriptor and without declared statistics')
            self.shape = me.tile_shape(facts)
        elif self.parts is not None:
            self.profile = me.carry_profile(self.ctx, facts, self.sums, lg.objects.astype(np.float64))
            # structural_memory._Derivation.scope without a statistics shape: the rows of the row groups
            # the reader keeps, summed over the tile's objects (two endpoints per row)
            pruned = self.source.get('read_mode') == 'certified_ranges'
            rows = self.sums['kept'] if pruned else self.sums['decoded']
            # Sum declared bounds only for tiles with histograms on every object.
            self.shape, summed = me.carry_shape(self.parts, lg.parts['tile'], n, rows)
            for name in ('er', 'ger', 'pairs', 'gpairs'):
                facts[name] = np.where(summed, add(np.nan_to_num(self.parts[name])), facts[name])
        else:
            if not self.ctx.carrier_metadata:
                raise me.Unsupported('legacy carrier bounds over descriptor-bound objects')
            self.profile = me.tile_profile(self.ctx, facts)
            self.shape = me.tile_shape(facts)
        # Declared group values per tile (carrier_bounds.union counts the distinct values of the tiles
        # under a node when every tile declares them): a tile x value matrix, or None.
        self.group_values = None
        if not self.legacy:
            declared = []
            for i in range(n):
                table = self.tables[int(lg.file[i])]
                declared.append(table.range_rows[int(lg.range[i])].get('group_values'))
            if all(values is not None for values in declared):
                vocabulary = {value: j for j, value in enumerate(sorted({v for values in declared for v in values},
                                                                        key=repr))}
                matrix = np.zeros((n, max(1, len(vocabulary))), dtype=bool)
                for i, values in enumerate(declared):
                    matrix[i, [vocabulary[v] for v in values]] = True
                self.group_values = matrix
        self.caps = None
        self.levels = {}
        self.leaf_cache = {}
        self.cache = {}

    def groups(self, order, starts):
        """Distinct declared group values under nodes whose tiles are `order` grouped at `starts`, or None."""
        if self.group_values is None:
            return None
        return np.logical_or.reduceat(self.group_values[order], starts, axis=0).sum(axis=1).astype(np.float64)

    def flat(self, order, starts):
        """(positions, starts) of the objects under nodes whose tiles are `order` grouped at `starts`.

        For a layout of one object per tile the objects are the tiles themselves.
        """
        if self.parts is None:
            return order, starts
        return self.grid_input.flat(order, starts)

    def predicate_records(self):
        """Distinct bound records and the map back to every occurrence in the layout.

        Time refinements share the actual dictionaries of their carry objects.
        A predicate over values has the same bound on each occurrence. The
        row-group and time bounds still apply separately to every occurrence.
        """
        if 'predicate_records' not in self.cache:
            lg = self.grid_input
            if lg.parts is None:
                found = [lg.sources[name] for name in self.grid.names], None
            else:
                records, positions = [], {}
                indices = np.empty(len(lg.part_records), dtype=np.intp)
                for i, (_, record) in enumerate(lg.part_records):
                    pos = positions.setdefault(id(record), len(records))
                    if pos == len(records):
                        records.append(record)
                    indices[i] = pos
                found = records, indices
            self.cache['predicate_records'] = found
        return self.cache['predicate_records']

    def request_profiles(self, columns=None, **options):
        """Per tile the read-request profile of its key range in its own object (FileTable.request_profiles).

        `columns=None` reads every column of each object.  A layout over several objects (one
        monthly file per tile) takes each tile's profile from that tile's object; a tile over
        carry objects adds the profiles of its objects (storage_pricing.source_io_profile,
        planner_v5.model._request_profile).
        """
        # the same for every plan of the layout that asks with the same projection and options: assembled once
        key = ('request_profiles', None if columns is None else tuple(columns), _options_key(options))
        if key in self.cache:
            return self.cache[key]
        lg = self.grid_input
        files, ranges = (lg.file, lg.range) if lg.parts is None else (lg.parts['file'], lg.parts['range'])
        out = None
        for f, table in self.tables.items():
            mask = files == f
            names = tuple(table.column_names) if columns is None else columns
            known = len(table._profiles)
            found = table.request_profiles(names, **options)[:, ranges[mask]]
            if len(table._profiles) != known:
                # the request geometry of a projection is kept with the object in the catalog
                self.store.built['probes'] += 1
                self.store.changed = True
            if out is None:
                out = np.empty((found.shape[0], len(files)), dtype=found.dtype)
            out[:, mask] = found
        if lg.parts is not None:
            out = np.stack([np.bincount(lg.parts['tile'], weights=row, minlength=self.grid.n) for row in out])
        out.setflags(write=False)       # shared by the plans of the layout
        self.cache[key] = out
        return out

    def runtime_requests(self, columns=None, *, streaming, partial, tail_bytes=None, **options):
        """Per tile the requests of its read under the executor's reader path (facts.runtime_requests).

        The same assembly as `request_profiles`: each tile from its own object, a tile over carry
        objects as the sum over its objects.  `options` are the ones of the pinned profile.
        """
        key = ('runtime_requests', None if columns is None else tuple(columns), streaming, partial, tail_bytes,
               _options_key(options))
        if key in self.cache:
            return self.cache[key]
        v5 = engine().v5
        limits = (v5.WHOLE_COPY_MAX_BYTES, v5.WHOLE_COPY_MAX_ROWS, v5.WHOLE_COPY_PIECE_BYTES)
        lg = self.grid_input
        planned = self.planned_reads
        files, ranges = (lg.file, lg.range) if lg.parts is None else (lg.parts['file'], lg.parts['range'])
        out = np.empty(len(files), dtype=np.float64)
        for f, table in self.tables.items():
            mask = files == f
            names = tuple(table.column_names) if columns is None else columns
            pinned = table.request_profiles(names, tail_bytes=tail_bytes, **options)[0]
            out[mask] = facts_module.runtime_requests(table, names, pinned, streaming=streaming, partial=partial,
                                                      limits=limits, tail_bytes=tail_bytes, planned=planned)[ranges[mask]]
        if lg.parts is not None:
            out = np.bincount(lg.parts['tile'], weights=out, minlength=self.grid.n)
        out.setflags(write=False)       # shared by the plans of the layout
        self.cache[key] = out
        return out

    def footer_requests(self, tail_bytes=None):
        """Per tile the footer requests of its objects (terms.footer_requests).

        A task requests the footer of every object its source record lists, whatever its window keeps of
        them; a tile over carry objects adds the requests of its objects, as `runtime_requests` does.
        """
        key = ('footer_requests', tail_bytes)
        if key in self.cache:
            return self.cache[key]
        lg = self.grid_input
        files = lg.file if lg.parts is None else lg.parts['file']
        out = np.empty(len(files), dtype=np.float64)
        ranges = lg.range if lg.parts is None else lg.parts['range']
        for f, table in self.tables.items():
            mask, one = files == f, terms.footer_requests(table.object_bytes, tail_bytes=tail_bytes)
            # with planned reads a task opens the objects that hold a row group of its range
            out[mask] = one * table.read_mask.any(axis=1)[ranges[mask]] if self.planned_reads else one
        if lg.parts is not None:
            out = np.bincount(lg.parts['tile'], weights=out, minlength=self.grid.n)
        out.setflags(write=False)       # shared by the plans of the layout
        self.cache[key] = out
        return out

    def tree(self, kind):
        if kind not in self.levels:
            self.levels[kind] = self.grid.levels(kind)
        return self.levels[kind]

    def token(self):
        """What a reader rule of this layout depends on besides the stage: the objects' contract."""
        if self.table is not None:
            return self.table.descriptor_sha256
        return ('layout', self.index)


def _binding(source):
    return (source.get('dataset'), tuple(source.get('pk_columns') or ()), source.get('value_column'),
            source.get('group_column'), source.get('group_literal_value'), source.get('time_unit'),
            tuple(sorted((source.get('extra_columns') or {}).items())),
            repr(source.get('schema_adapter')), repr(source.get('schema_width_bytes')))


class Planner:
    def __init__(self, condition, *, data_path=None, timers=None):
        self.condition = condition
        self.timers = timers or Timers()
        self.data_path = data_path or (lambda source: source.get('local_path'))
        self.catalog = None

    # ------------------------------------------------------------ catalog preparation

    def register(self, store=None):
        """Catalog registration: the file tables, key ranges and declared statistics of this condition's layouts."""
        began = time.perf_counter()
        store = store if store is not None else FileStore(data_path=self.data_path)
        for layout in self.condition.layouts:
            try:
                store.register(layout.sources, layout.declared)
            except NotImplementedError:
                pass        # the query grid reports the layout as outside this slice
        store.freeze()
        self.store = store
        join.register(self)
        self.timers.add('catalog:register', began)
        return store

    def use(self, store):
        """Plan against an existing file catalog (read from disk or registered in this process)."""
        self.store = store
        return self

    def grid(self):
        """The query grid: layout tiles bound to the file catalog, and the time windows."""
        began = time.perf_counter()
        c = self.condition
        if getattr(self, 'store', None) is None:
            self.store = FileStore(data_path=self.data_path)
        self.store.data_path = self.data_path
        self._built_before = dict(self.store.built)
        self.catalog = Catalog([(l.name, l.spec, l.sources, l.declared) for l in c.layouts],
                               data_path=self.data_path, store=self.store)
        self.skipped = defaultdict(int)
        self.timers.add('query:grid', began)
        return self.catalog

    @property
    def catalog_added(self):
        """What this query had to add to the file catalog (tables, key ranges, per-file probes)."""
        return {k: self.store.built[k] - v for k, v in self._built_before.items()}

    def prepare(self):
        """Registration followed by the grid (both in this process)."""
        self.register(getattr(self, 'store', None))
        return self.store

    # ------------------------------------------------------------ shapes

    def derive_shapes(self):
        """Families of layouts and the plan shapes of each (one derivation per family)."""
        began = time.perf_counter()
        c = self.condition
        groups = {}
        for index, layout in enumerate(c.layouts):
            if index in self.catalog.unsupported:
                self.skipped['unsupported:' + self.catalog.unsupported[index]] += 1
                continue
            key = shape_module.family_key(layout.spec, layout.sources, layout.options)
            groups.setdefault(key, []).append(index)
        self.families = []
        for key, members in groups.items():
            # The representative is the smallest layout that still has a bundle tree (more tiles than the
            # smallest bundle size), so that the family's bundle stages are derived at all.
            tiles = lambda i: len(c.layouts[i].spec.tiles)
            sizes = [n for n in c.layouts[members[0]].options.get('read_bundle_sizes', ()) if n > 1]
            bundled = [i for i in members if sizes and tiles(i) > min(sizes)]
            rep = min(bundled or members, key=tiles)
            layout = c.layouts[rep]
            t0 = time.perf_counter()
            comp, shapes, mixed = shape_module.derive(c.query,
                shape_module.shortened(layout.spec, layout.options.get('read_bundle_sizes', ())),
                observer_mode=layout.options.get('observer_mode', 'finite'),
                read_bundle_sizes=layout.options.get('read_bundle_sizes', ()),
                template=self.families[0].compilation if self.families else None)
            family = shape_module.Family(key, layout.name, shapes, mixed, comp, time.perf_counter() - t0)
            family.members = members
            family.rep = rep
            self.families.append(family)
        self.timers.add('query:shape_derivation', began)
        return self.families

    # ------------------------------------------------------------ query setup

    def begin(self):
        """Query-level constants: model context, floors, prices, per-layout tile arrays."""
        e = engine()
        c = self.condition
        began = time.perf_counter()
        options = c.select_options
        v5, ma = e.v5, e.memory_admission
        self.contexts = {}
        # a condition of key-exchange contracts only has no native layout and no layout context
        self.ctx = self.context(c.layouts[0].profile) if c.layouts else None
        self._reader_memo = {}
        self.kernel_bytes = dict(e.structural_memory.KERNEL_BYTES)
        self.runtime_bytes = e.structural_memory.RUNTIME_BYTES
        # The round profile supplies the base memory footprints for memory admission.
        self.floors = dict(default=cd.process_floors(ma.load_memory_constants(ma.DEFAULT_DERIVED_CONSTANTS)[0]),
                           round=cd.process_floors(ma.load_memory_constants(c.memory_constants_path)[0]))
        self.headroom = options.get('tier_headroom_fraction') or 0.
        self.memory_limit = options.get('memory_limit_bytes') or c.model.memory_limit_bytes
        self.prices = dict(gb_second=c.model.compute_gb_second_usd or v5.GB_SECOND_USD,
                           invocation=c.model.invocation_usd or v5.INVOCATION_USD,
                           **terms.exchange_store_prices(v5.REQUEST_RATES, c.extra.get('exchange_store')))
        self.timeout = (options.get('task_timeout_seconds', v5.TASK_TIMEOUT_S)
                        * options.get('task_timeout_margin', v5.TASK_TIMEOUT_MARGIN))
        self.either = options.get('terminal_delivery', 'materialized') == 'either'
        self.row_bounds = c.extra.get('row_bounds', 'declared_v2')
        # A node admitted on some tier needs its own envelope within the largest tier's budget.
        top = float(max(c.model.memory_tiers_mb))
        self.envelope_budget = min((1 - self.headroom) * top * MIB, self.memory_limit)
        self.rules, self.struct_rules, self.derivations, self.probe_cache = {}, {}, {}, {}
        self.evals, self.plans, self.rows = {}, [], []
        self.pricing = None
        # the latency bound of the selection (`_evaluate_bounded`): the smallest compared latency of the rows priced
        # so far, and the memory size on which a task is fastest
        self.floor_rule, self.bounds, self.bound_mode = None, None, None
        self.census = defaultdict(int)
        self.timers.add('query:setup', began)
        began = time.perf_counter()
        caps_cache = {}
        for index, layout in enumerate(c.layouts):
            if index in self.catalog.unsupported:
                continue
            ev = self.evals[index] = LayoutEval(self, index)
            declared = layout.declared or {}
            statistics = declared.get('carrier_statistics') or {}
            # the whole-object endpoint cap is shared by the tiles of one object and window; over a layout of
            # several objects the cap of a window is the sum of the objects' caps (the cap of one object says
            # nothing about the rows of another)
            keys = None
            if not ev.legacy:
                keys = [self.object_statistics_key(ev.grid_input.sources[name]) for name in ev.grid.names]
                if not all(key in statistics for key in keys):
                    keys = None
            if keys is not None:
                from .facts import StatSums
                tiles, window = ev.grid.n, ev.grid_input.window
                instants, rows, pairs, ginstants, gpairs = (np.empty(tiles) for _ in range(5))
                exact = np.empty(tiles, dtype=bool)
                objects = list(dict.fromkeys(keys))
                for key in objects:
                    whole = statistics[key]
                    if id(whole) not in caps_cache:
                        sums = StatSums(whole)
                        ws, we = self.catalog.window_start, self.catalog.window_end
                        closed, grouped = sums.closed(ws, we)
                        caps_cache[id(whole)] = (sums.caps(ws, we), closed + 2, sums, sums.pairs(ws, we),
                                                 grouped + 2, sums.pairs(ws, we, 1))
                    caps, closed, sums, counted, grouped, grouped_counted = caps_cache[id(whole)]
                    pick = np.array([k == key for k in keys], dtype=bool)
                    instants[pick], rows[pick], exact[pick] = closed[window[pick]], float(sums.rows), sums.exact_instants
                    pairs[pick] = counted[window[pick]]
                    ginstants[pick], gpairs[pick] = grouped[window[pick]], grouped_counted[window[pick]]
                    # A window spans at most the sum of the distinct endpoints of its objects.
                    ev.caps = caps if ev.caps is None else tuple(a + b for a, b in zip(ev.caps, caps))
                # per tile, of the tile's own object: the instants and the pairs of its window (facts.StatSums.pairs)
                ev.whole = dict(instants=instants, rows=rows, exact=exact, pairs=pairs, grouped=(ginstants, gpairs))
        self.timers.add('query:tile_facts', began)

    def object_statistics_key(self, source):
        """metadata_bounds.statistics_key of the whole object of a record: the tiles of an object share it."""
        memo = self.__dict__.setdefault('_statistics_keys', {})
        extra, columns = source.get('extra_columns'), source.get('pk_columns')
        token = (source.get('sha256'), source.get('format'), None if columns is None else tuple(columns), source.get('group_column'),
                 source.get('value_column'), repr(source.get('group_literal_value')), None if extra is None else repr(sorted(extra.items())),
                 source.get('time_unit', 'seconds'))
        if token not in memo:
            memo[token] = engine().metadata_bounds.statistics_key(source, unpartitioned=True)
        return memo[token]

    def cohort(self, table, layout_grid):
        """The row groups of an object that can hold a cohort key of this query (row_bounds._cohort_keys), or None.

        A query whose leading selects name keys by equality (an aligned cohort) reads only the row
        groups whose key bounds admit one of them; the row-bound policy counts those groups.  It
        applies to range readers of objects read without a schema adapter.
        """
        from .facts import cohort_groups
        if 'keys' not in self.__dict__.setdefault('_cohort', {}):
            try:
                self._cohort['keys'] = engine().native_range.selected_keys(self.condition.query)
            except Exception:       # noqa: BLE001 - the engine treats an unreadable cohort as none
                self._cohort['keys'] = None
        keys = self._cohort['keys']
        source = next(iter(layout_grid.sources.values()))
        if keys is None or source.get('read_mode') != 'certified_ranges' or source.get('schema_adapter'):
            return None
        return cohort_groups(table, keys, list(source.get('pk_columns') or ()))

    def context(self, profile):
        """The model context of one unconditional profile (layouts of a condition may have their own)."""
        found = self.contexts.get(id(profile))
        if found is None:
            c = self.condition
            found = self.contexts[id(profile)] = (profile, me.Context(c.query, c.model, profile))
        return found[1]

    # ------------------------------------------------------------ stage rules

    def _rule(self, family, shape, level, ev, *, internal=None):
        sig = shape.levels[level] if internal is None else shape.internal[internal]
        # source_memory.schema_widths reads the schema from `local_path` when that file exists on this
        # machine and assumes 16 bytes per column otherwise, so the path is part of a reader's contract
        key = (id(family), sig.key, ev.token(), internal, ev.source.get('local_path'),
               id(ev.source.get('schema_width_bytes')))
        if key not in self.rules:
            if internal is None:
                node = shape_module._levels(shape.plan)[level][0]
            else:
                node = shape_module._levels(shape.internal_plan)[internal][0]
            source = ev.source if not node.children else None
            self.rules[key] = me.StageRule(self.ctx, family.compilation, node, source, reader=self.reader)
        return self.rules[key]

    def text(self, value):
        """repr of an engine object, kept per object for the query (interfaces and action lists are asked per plan)."""
        memo = self.__dict__.setdefault('_text_memo', {})
        found = memo.get(id(value))
        if found is None or found[0] is not value:
            found = memo[id(value)] = (value, repr(value))
        return found[1]

    def reader(self, comp, node, source):
        """Compute a reader's projected columns and row width once per query and binding."""
        memo = self._reader_memo
        text = self.text
        key = ('reader', self.store.key(source), source.get('local_path'), _binding(source), text(node.interface),
               text(node.actions), len(node.sources) > 1,
               tuple(sorted((k, repr(source.get(k))) for k in ('read_mode', 'reader_mode', 'whole_single_batch',
                                                              'identity_elision', 'batch_rows',
                                                              'pk_bucket_partition') if source.get(k) is not None)))
        if key not in memo:
            memo[key] = me.reader_probe(comp, node, source)
        return memo[key]

    def _struct_rule(self, plan, level, ev, *, internal=None):
        family, shape = plan.family, plan.shape
        sig = shape.levels[level] if internal is None else shape.internal[internal]
        key = (id(family), sig.key, ev.token(), internal)
        if key not in self.struct_rules:
            c = self.condition
            if id(family) not in self.derivations:
                rep = c.layouts[family.rep]
                self.derivations[id(family)] = ms.structural_derivation(family.compilation, rep.sources,
                                                                        rep.declared or {})
            cost_rule = self._rule(family, shape, level, ev, internal=internal)
            node = cost_rule.node
            source = c.layouts[family.rep].sources[node.sources[0]] if not node.children else None
            self.struct_rules[key] = ms.StructRule(self.ctx, self.derivations[id(family)], cost_rule, node, source,
                                                   c.query, self.probe_cache, per_tile=ev.table is None,
                                                   reader=self.reader)
        return self.struct_rules[key]

    def layout_derivation(self, ev, family):
        """A structural derivation bound to one layout's tiles and sources (per-object probes)."""
        if 'derivation' not in ev.cache:
            e = engine()
            c = self.condition
            layout = c.layouts[ev.index]
            comp = e.planner.Compilation(c.query, layout.spec, [], [], family.compilation.analysis,
                                         witness_rounds=True,
                                         read_bundle_sizes=tuple(family.compilation.read_bundle_sizes))
            ev.cache['derivation'] = ms.structural_derivation(comp, layout.sources, layout.declared or {})
        return ev.cache['derivation']

    def _contracts(self, plan, depth, ev, *, internal=None):
        """Per tile the width contract and footer facts of a stage whose nodes read different objects."""
        return self.rule_contracts(self._struct_rule(plan, depth, ev, internal=internal), ev, plan.family)

    def rule_contracts(self, rule, ev, family):
        """Per tile (in tile order) the width contract and footer facts of one structural rule."""
        key = ('contracts', id(rule))
        if key not in ev.cache:
            c = self.condition
            layout = c.layouts[ev.index]
            derivation = self.layout_derivation(ev, family)
            registry = (layout.declared or {}).get('storage_descriptors') or {}
            tiles = {tile.name: tile for tile in layout.spec.tiles}
            widths, footers, memo = [], [], {}
            identity = lambda record: (record.get('sha256'), record.get('bytes'), _binding(record), (
                lambda reference: reference.get('sha256') if isinstance(reference, dict) else None)(
                    record.get('storage_descriptor') or registry.get(record.get('sha256'))))
            if 'tile_tokens' not in ev.cache:
                # which objects a tile reads does not depend on the stage: one token list per layout
                tokens, lists = [], {}
                for name in ev.grid.names:
                    source = layout.sources[name]
                    token = identity(source)
                    carry = source.get('carry_sources') or ()
                    if carry:
                        # the width contract of a tile covers every object it reads
                        found = lists.get(id(carry))
                        if found is None or found[0] is not carry:
                            found = lists[id(carry)] = (carry, tuple(identity(obj) for obj in carry))
                        token = (*token, found[1])
                    tokens.append(token)
                ev.cache['tile_tokens'] = tokens
            order = []
            for name, token in zip(ev.grid.names, ev.cache['tile_tokens']):
                if token not in memo:
                    # tiles over the same objects share one probe (the facts kept do not depend on the
                    # key range or the window)
                    source = layout.sources[name]
                    carry = source.get('carry_sources') or ()
                    contract = ms.tile_contract(derivation, rule, tiles[name], source, c.query,
                                                self.probe_cache, token, reader=self.reader, catalog=self.store)
                    others = [ms.object_footer(derivation, rule, tiles[name], source, obj, self.probe_cache,
                                               (identity(obj), _binding(source)), reader=self.reader, catalog=self.store)
                              for obj in carry] if rule.reads else []
                    # one input per object, the primary object last (LayoutGrid.parts)
                    memo[token] = dict(width=contract[0], footers=[*others, contract[1]])
                order.append(memo[token])
            entry = dict(widths=[found['width'] for found in order])
            if rule.reads:
                footers = [f for found in memo.values() for f in found['footers']]
                reasons = {bool(f['reasons']) for f in footers}
                wire = {any('width' in r for r in f['reasons']) for f in footers}
                known = {f['row_width_bytes'] is not None for f in footers}
                if len(reasons) != 1 or len(wire) != 1 or len(known) != 1:
                    raise me.Unsupported('objects of one stage with different input width contracts')
                # Per object (per tile when every tile reads one object): the declared fields as a code
                # into `field_list`, the decoded row bytes, the rounding bytes and the declared contract.
                # The arrays of a set of objects are built once and repeated for every tile over it.
                distinct, has_width = {}, known.pop()
                for found in memo.values():
                    found.update(
                        code=np.array([distinct.setdefault(id(f['fields']), len(distinct)) for f in found['footers']],
                                      dtype=np.int64),
                        row_width=(np.array([f['row_width_bytes'] for f in found['footers']], dtype=np.float64)
                                   if has_width else None),
                        rounding=np.array([len(f['fields']) if f['rounding'] else 0 for f in found['footers']],
                                          dtype=np.float64),
                        declared=[f['declared_width_contract'] for f in found['footers']])
                entry.update(field_code=np.concatenate([found['code'] for found in order]),
                             field_list=list({id(f['fields']): f['fields'] for f in footers}.values()),
                             input_reasons=(reasons.pop(), wire.pop()),
                             row_width=(np.concatenate([found['row_width'] for found in order]) if has_width else None),
                             rounding=np.concatenate([found['rounding'] for found in order]),
                             declared=[d for found in order for d in found['declared']])
            ev.cache[key] = entry
        return ev.cache[key]

    def _node_width(self, plan, depth, ev, order, starts, *, internal=None, tag=None):
        """The width contract of each node of a stage (None: the stage rule's own contract)."""
        if ev.table is not None:
            return None
        entry = self._contracts(plan, depth, ev, internal=internal)
        key = ('node_width', id(entry), plan.shape.kind, tag)
        if key not in ev.cache:
            ev.cache[key] = ms.WidthRule.union(entry['widths'], order, starts)
        return ev.cache[key]

    def _object_rows(self, ev, rule):
        """Rows of the row groups a source-reading stage keeps, per object (per tile when a tile is one object)."""
        if ev.parts is not None:
            return ev.parts['kept'] if rule.time_pruning else ev.parts['decoded']
        return ev.facts['kept'] if rule.time_pruning else ev.facts.get('decoded_footer', ev.facts['decoded'])

    def _leaf_inputs(self, plan, ev, rule, order, starts, *, internal=None):
        """`leaf` argument of node_quantities for a source-reading stage (tiles in read order).

        One input per object: a tile over carry objects contributes each of them with its own
        kept rows, batch contract and decoded row width (structural_memory._Derivation.visit).
        """
        lg = ev.grid_input
        if ev.parts is None:
            whole = ev.facts.get('decoded_footer', ev.facts['decoded'])
            rows_in = (ev.facts['kept'] if rule.time_pruning else whole)[order]
            leaf = dict(input_rows=rows_in, batch_rows=lg.batch_rows[order], starts=starts)
            positions = order
        else:
            positions, part_starts = lg.flat(order, starts)
            rows_in = (ev.parts['kept'] if rule.time_pruning else ev.parts['decoded'])[positions]
            leaf = dict(input_rows=rows_in, batch_rows=lg.batch_rows[lg.parts['tile'][positions]], starts=part_starts)
        # the keys of the whole source where its registered profile holds them (a profile of rows only repeats the rows)
        leaf['keys_cap'] = float(ev.ctx.profile['keys'])
        if ev.table is None:
            entry = self._contracts(plan, 0, ev, internal=internal)
            leaf.update(row_width=None if entry['row_width'] is None else entry['row_width'][positions],
                        rounding=entry['rounding'][positions], input_reasons=entry['input_reasons'])
        return leaf

    # ------------------------------------------------------------ per-plan stages

    def _levels(self, family, ev, shape):
        levels = ev.tree(shape.kind)
        if len(levels) != len(shape.levels):
            raise me.Unsupported('tree depth differs from the family representative')
        single = ev.cache.get(('single', shape.kind))
        if single is None:
            single = ev.cache[('single', shape.kind)] = bool((levels[0].sources == 1).all())
        if (shape.internal is not None) == single:
            raise me.Unsupported('bundle width differs from the family representative')
        return PlanArrays(ev.index, shape, family, levels)

    def _tiles(self, ev, plan):
        """Tile arrays of a tree kind in the read order of its source-reading level."""
        key = ('tiles', plan.shape.kind)
        if key not in ev.cache:
            order = plan.levels[0].tiles
            lg = ev.grid_input
            s = ev.shape
            tshape = ShapeArr(s.rows[order], s.endpoints[order], s.keys[order], s.groups[order],
                              s.group_endpoints[order], True, s.starts[order])
            ev.cache[key] = (tshape, lg.window[order], lg.time_bits[order].astype(np.float64))
        return ev.cache[key]

    def _starts(self, ev, plan, depth):
        """First tile (in read order) of each node of level `depth`."""
        key = ('starts', plan.shape.kind, depth)
        if key not in ev.cache:
            starts = plan.levels[0].starts
            for d in range(1, depth + 1):
                starts = starts[_child_starts(plan.levels[d - 1], plan.levels[d])]
            ev.cache[key] = starts
        return ev.cache[key]

    def _quantities(self, plan, *, prune, part='all'):
        """Structural quantities bottom up.  False when a stage fits no tier (and `prune`).

        A stage is dropped early only when a task's requirement cannot change with the
        tiers: a certified task in a stage of several tasks (or the source-reading
        stage) whose own envelope exceeds the largest tier's budget.  A single-task
        stage above an uncertified one may fall back to the enumeration estimate
        (fused chain), and the merge root of a ready-union plan is not a task of the
        ready delivery, so those are left to the admission.

        `part`: 'leaf' makes the source-reading stage only, 'upper' the stages above it for a plan whose
        source-reading stage is made, 'all' both.
        """
        ev = self.evals[plan.layout]
        levels, shape, query = plan.levels, plan.shape, self.condition.query
        order = levels[0].tiles
        common = dict(time_scale=ev.time_scale, runtime_bytes=self.runtime_bytes, kernel_bytes=self.kernel_bytes)
        last = len(levels) - 1
        node_shape = lambda depth: self._node_shape(plan, ev, depth)

        def hopeless(quantity, depth):
            if not prune or (depth == last and shape.delivery == 'union' and self.either):
                return False
            if depth and quantity.envelope.shape[0] == 1 and uncertified_below:
                return False
            return bool((~quantity.unbounded & (quantity.envelope > self.envelope_budget)).any())
        if part == 'upper':
            quants = plan.quant
            uncertified_below = bool(quants[0].unbounded.any())
        else:
            quants = self._leaf_quantity(plan, ev, common)
            plan.quant = quants
            uncertified_below = bool(quants[0].unbounded.any())
            if hopeless(quants[0], 0):
                return False
            if part == 'leaf':
                return True
        for depth in range(1, len(levels)):
            rule = self._struct_rule(plan, depth, ev)
            shape_d, bits_d, memo_d = node_shape(depth)
            starts = _child_starts(levels[depth - 1], levels[depth])
            quants.append(ms.node_quantities(rule, query, shape_d, time_bits=bits_d, is_root=depth == last,
                                             children=quants[-1], starts=starts, memo=memo_d,
                                             width=self._node_width(plan, depth, ev, order,
                                                                    self._starts(ev, plan, depth), tag=depth),
                                             **common))
            if hopeless(quants[-1], depth):
                return False
            uncertified_below = uncertified_below or bool(quants[-1].unbounded.any())
        return True

    def _declared_values(self, plan, ev):
        """(`_value_rows` under the time pruning of the plan's reader, that flag)."""
        pruning = bool(getattr(self._struct_rule(plan, 0, ev), 'time_pruning', False))
        return self._value_rows(ev, pruning), pruning

    def _selected_rows(self, plan, ev, starts):
        """Per select position the declared value-bin row cap of every node that starts at `starts`."""
        declared_values = self._declared_values(plan, ev)[0]
        order = plan.levels[0].tiles
        tshape = self._tiles(ev, plan)[0]
        found = {}
        for at, (value, footer) in declared_values.items():
            has = ~np.isnan(value[order])
            term = np.where(has, np.minimum(np.minimum(tshape.rows, value[order]), footer[order]), tshape.rows)
            found[at] = (np.add.reduceat(term, starts), np.logical_or.reduceat(has, starts))
        return found

    def _node_shape(self, plan, ev, depth):
        """(capped union shape, time bits, memo) of the nodes of one level of a plan.

        Made once per layout, tree kind, level and time pruning of the plan's reader: the declared value rows of the
        memo (`_selected_rows`) depend on that flag, so plans of one tree kind whose readers differ in it do not
        share a memo, whichever of them is evaluated first.
        """
        declared_values, pruning = self._declared_values(plan, ev)
        key = ('struct_shape', plan.shape.kind, depth, pruning)
        if key not in ev.cache:
            order = plan.levels[0].tiles
            tshape, window, tile_bits = self._tiles(ev, plan)
            starts = self._starts(ev, plan, depth)
            memo = dict(selected=self._selected_rows(plan, ev, starts)) if declared_values else {}
            ev.cache[key] = (ms.capped_union(tshape, starts, window, ev.caps, ev.groups(order, starts)),
                             np.maximum.reduceat(tile_bits, starts), memo)
        return ev.cache[key]

    def _leaf_shapes(self, plan, ev):
        """The structural shapes before every operator for the nodes of the source-reading stage: what the row
        bounds of that stage read.  `model_struct.node_quantities` keeps the same list in the memo of the level."""
        shape0, _, memo = self._node_shape(plan, ev, 0)
        if 'shapes' not in memo:
            memo['shapes'] = ms.prefix_shapes(shape0, self.condition.query, structural=True, selected=memo.get('selected'))
        return memo['shapes']

    def _leaf_quantity(self, plan, ev, common):
        """[structural quantities of the source-reading stage], made once per layout and leaf (`_quantities`)."""
        levels, shape, query = plan.levels, plan.shape, self.condition.query
        first = levels[0]
        order = first.tiles
        cache = ev.cache
        tshape, window, tile_bits = self._tiles(ev, plan)
        last = len(levels) - 1
        declared_values = self._declared_values(plan, ev)[0]
        node_shape = lambda depth: self._node_shape(plan, ev, depth)
        selected_rows = lambda starts: self._selected_rows(plan, ev, starts)
        quants = []
        rule0 = self._struct_rule(plan, 0, ev)
        key0 = ('struct_leaf', shape.kind, shape.levels[0].key, last == 0,
                None if shape.internal is None else tuple(s.key for s in shape.internal))
        if key0 not in cache:
            shape0, bits0, memo0 = node_shape(0)
            q0 = ms.node_quantities(rule0, query, shape0, time_bits=bits0, is_root=last == 0, memo=memo0,
                                    leaf=self._leaf_inputs(plan, ev, rule0, order, first.starts),
                                    width=self._node_width(plan, 0, ev, order, first.starts, tag='outer'), **common)
            if shape.internal is not None:
                il = self._struct_rule(plan, 0, ev, internal=0)
                ir = self._struct_rule(plan, 0, ev, internal=1)
                every = np.arange(len(order), dtype=np.int64)
                tile_capped = ms.capped_union(tshape, every, window, ev.caps, ev.groups(order, every))
                qi = ms.node_quantities(il, query, tile_capped, time_bits=tile_bits, is_root=False,
                                        memo=dict(selected=selected_rows(every)) if declared_values else None,
                                        leaf=self._leaf_inputs(plan, ev, il, order, every, internal=0),
                                        width=self._node_width(plan, 0, ev, order, every, internal=0, tag='il'),
                                        **common)
                qr = ms.node_quantities(ir, query, shape0, time_bits=bits0, is_root=last == 0, children=qi,
                                        starts=first.starts, memo=memo0,
                                        width=self._node_width(plan, 0, ev, order, first.starts, internal=1, tag='ir'),
                                        **common)
                # serial bundle: the largest internal stage is the task's envelope, and the task is
                # certified when every internal stage is.  A node that holds one tile has no internal
                # stages: its envelope is that of the node itself.
                single = first.sources == 1
                q0.envelope = np.where(single, q0.envelope,
                                       np.maximum(np.maximum.reduceat(qi.envelope, first.starts), qr.envelope))
                q0.unbounded = np.where(single, q0.unbounded,
                                        np.logical_or.reduceat(qi.unbounded, first.starts) | qr.unbounded)
                if q0.extra.get('held_partial_rows') is not None:
                    # the internal reducer of a bundle receives the partial rows of its tiles (its merge rows)
                    for name in ('held_partial_rows', 'held_partial_bytes'):
                        q0.extra[name] = np.where(single, q0.extra[name], 0.)
                if single.any():
                    qr.received = np.where(single, 0., qr.received)     # no internal reducer, no union frames
                q0.extra['internal'] = (qi, qr)
                if il.selected and il.partial_position is not None and query.ops[il.partial_position].kind == 'fold':
                    q0.extra['tile_fold_bytes'] = reader_memory.fold_frames(qi, il, query)
            cache[key0] = q0
        quants.append(cache[key0])
        return quants

    def _value_rows(self, ev, time_pruning):
        """Declared value-histogram rows per tile for every select over source rows (structural row bound).

        Returns {operator position: (value rows per tile, NaN where the object declares no
        histogram for the predicate's columns; footer rows the reader decodes per tile)}.
        The declarations are the profile's `value_histograms` (structural_memory reads them
        through planner_v5.value_histogram.SourceBounds).
        """
        key = ('value_rows', time_pruning)
        if key not in ev.cache:
            e = engine()
            c = self.condition
            declarations = (c.layouts[ev.index].declared or {}).get('value_histograms')
            found = {}
            if declarations:
                holders = self.__dict__.setdefault('_value_bounds', {})
                bounds = holders.setdefault(id(declarations), e.value_histogram.SourceBounds(declarations))
                lg = ev.grid_input
                records, positions = ev.predicate_records()
                if lg.parts is None:
                    footer = ev.facts['kept'] if time_pruning else ev.facts.get('decoded_footer', ev.facts['decoded'])
                    overlap = None
                else:
                    footer = ev.parts['kept'] if time_pruning else ev.parts['decoded']
                    overlap = ev.parts['overlap']
                excluded, projected, source_rows = set(), None, True
                for at, op in enumerate(c.query.ops):
                    if op.kind == 'select' and source_rows:
                        rows = np.full(len(records), np.nan)
                        # A logical field may refer to different physical columns of the same
                        # immutable file. Both the local and persisted lookup need the binding.
                        by_object = {}
                        text = repr(op.expression)
                        for i, source in enumerate(records):
                            fields = {'value': source.get('value_column'), **(source.get('extra_columns') or {})}
                            bindings = tuple(sorted((k, v) for k, v in fields.items()
                                                    if k not in excluded and (projected is None or k in projected)))
                            which = (self.store.key(source), source.get('format'), bool(source.get('prepared_events')),
                                     bindings)
                            if which not in by_object:
                                reference = declarations.get(source.get('sha256')) or {}
                                bound = value_index.lookup(self.store, self.probe_cache, source,
                                                           ('declared', reference.get('sha256')), op.expression, text, bindings)
                                if bound is value_index.MISSING:
                                    token = ('declared_value_rows', which, reference.get('sha256'),
                                             text, tuple(sorted(excluded)),
                                             None if projected is None else tuple(sorted(projected)))
                                    if token not in self.store.probes:
                                        self.store.probes[token] = bounds.rows(
                                            source, op.expression, frozenset(excluded),
                                            None if projected is None else frozenset(projected))
                                    bound = self.store.probes[token]
                                by_object[which] = bound
                            value = by_object[which]
                            if value is not None:
                                rows[i] = value
                        if lg.parts is not None:
                            # an object's key range declares its own value bins (the record's range statistics):
                            # the rows of the range that the predicate can match bound the object's term too
                            rows = np.fmin(rows, self._range_value_rows(ev, op.expression, excluded, projected))[positions]
                            # a tile has a declared bound when every object of it has one; its term is the
                            # sum over the objects of min(value rows, kept rows, the object's range rows)
                            tile = lg.parts['tile']
                            missing = np.bincount(tile, weights=np.isnan(rows), minlength=ev.grid.n) > 0
                            term = np.minimum(np.minimum(np.where(np.isnan(rows), 0., rows), footer), overlap)
                            rows = np.where(missing, np.nan, np.bincount(tile, weights=term, minlength=ev.grid.n))
                            if not np.isnan(rows).all():
                                found[at] = (rows, np.full(ev.grid.n, np.inf))
                        elif not np.isnan(rows).all():
                            found[at] = (rows, footer)
                    elif op.kind == 'map':
                        excluded.add('value')
                    elif op.kind == 'extend':
                        excluded.update(name for name, _ in op.assignments)
                    elif op.kind == 'project':
                        projected = set(op.columns) if projected is None else projected & set(op.columns)
                    if op.kind not in ('select', 'project', 'map', 'extend', 'gate'):
                        source_rows = False
            ev.cache[key] = found
        return ev.cache[key]

    def _previous(self, ev, tiles, starts):
        """Left-limit reads of a transition: scan rows, bytes and objects of the previous tiles per node."""
        flat, owner = ev.grid.boundary(tiles, starts)
        count = len(starts)
        sp = ev.profile
        return dict(scan=np.bincount(owner, weights=sp['scan_records'][flat], minlength=count),
                    bytes=np.bincount(owner, weights=sp['source_bytes'][flat], minlength=count),
                    gets=np.bincount(owner, weights=ev.grid_input.objects[flat], minlength=count).astype(np.float64))

    def _leaf_cost(self, family, ev, shape, *, outgoing, internal=False):
        """Enumeration estimate of a source-reading stage in tile order (cached per layout)."""
        sig = shape.internal[0] if internal else shape.levels[0]
        key = (sig.key, outgoing, internal)
        if key not in ev.leaf_cache:
            rule = self._rule(family, shape, 0, ev, internal=0 if internal else None)
            span = None
            if rule.bound_ranges:
                source = ev.source
                g = ev.request_profiles(rule.columns, workers=source.get('prefetch_workers'),
                                        tail_bytes=source.get('footer_tail_bytes'),
                                        partial_accumulation=rule.selected)
                span = (g[0], g[1], g[2], g[3], ev.grid_input.objects.astype(np.float64))
            facts, shape0, fractions = ev.facts, None, None
            if ev.legacy:
                grid = ev.grid
                fractions = (grid.key_cells / grid.key_units, grid.time_cells / grid.time_atoms)
                facts = dict(facts, row_width=self.row_width(family, ev, rule.node))
                if ev.sums is not None:
                    # memory of the decoded source rows: every object of a tile (model_enum.leaf_stage)
                    facts['decoded_objects'] = ev.sums['decoded']
            else:
                every = np.arange(ev.grid.n, dtype=np.int64)
                declared_groups = ev.groups(every, every)
                shape0 = ShapeArr(ev.shape.rows, ev.shape.endpoints,
                                  np.minimum(ev.shape.keys, ev.ctx.profile['keys']),
                                  ev.shape.groups if declared_groups is None else declared_groups,
                                  ev.shape.group_endpoints, True, ev.shape.starts)
            previous = None
            if rule.transition is not None:
                every = np.arange(ev.grid.n, dtype=np.int64)
                previous = self._previous(ev, every, every)
            ev.leaf_cache[key] = (rule, me.leaf_stage(ev.ctx, rule, facts, ev.profile, shape0, span,
                                                      fractions=fractions, outgoing=outgoing, local_exchange=internal,
                                                      previous=previous))
        return ev.leaf_cache[key]

    def row_width(self, family, ev, node):
        """Decoded row bytes per tile for a reader node (source_memory.footprint), one probe per object.

        The width follows the object's schema when its recorded path exists on this machine
        and 16 bytes per projected column otherwise, so it is read per object.
        """
        e = engine()
        lg = ev.grid_input
        out = np.empty(ev.grid.n, dtype=np.float64)
        memo = {}
        for i, name in enumerate(ev.grid.names):
            source = lg.sources[name]
            token = (source.get('local_path'), source.get('sha256'), id(source.get('schema_width_bytes')))
            if token not in memo:
                memo[token] = self.reader(family.compilation, node, source)[1]
            out[i] = memo[token]
        return out

    def _union(self, ev, plan, depth):
        """carrier_bounds.Bounds.source of the nodes of a level: the union of the tile shapes below."""
        if ev.legacy:
            return None        # no carrier shape in the enumeration profile
        key = ('enum_shape', plan.shape.kind, depth)
        if key not in ev.cache:
            tshape, _, _ = self._tiles(ev, plan)
            starts = self._starts(ev, plan, depth)
            ev.cache[key] = me.union_shape(tshape, starts, keys_cap=ev.ctx.profile['keys'],
                                           groups=ev.groups(plan.levels[0].tiles, starts))
        return ev.cache[key]

    def _costs(self, plan, *, part='all'):
        """The enumeration estimate of every stage of one plan.

        `part`: 'leaf' makes the source-reading stage only, 'upper' the stages above it for a plan whose
        source-reading stage is made, 'all' both.
        """
        ev = self.evals[plan.layout]
        family, shape, levels = plan.family, plan.shape, plan.levels
        if part != 'upper':
            # the source-reading stage is the same for the plans of a layout that share it (`_leaf_key`)
            key = ('leaf_costs',) + self._leaf_key(plan)
            if key not in ev.cache:
                made = self._leaf_costs(plan, ev)
                ev.cache[key] = (made[0][0], made[1][0])
            held = ev.cache[key]
            if isinstance(held, merged.Later):
                held = ev.cache[key] = held.now()
            plan.cost, plan.rules = [held[0]], [held[1]]
            if part == 'leaf':
                return
        costs, rules = plan.cost, plan.rules
        for depth in range(1, len(levels)):
            level = levels[depth]
            rule = self._rule(family, shape, depth, ev)
            starts = _child_starts(levels[depth - 1], level)
            counts = np.diff(np.concatenate((starts, [levels[depth - 1].count]))).astype(np.float64)
            fractions = (level.key_cells / ev.grid.key_units, level.time_cells / ev.grid.time_atoms)
            costs.append(me.merge_stage(ev.ctx, rule, costs[-1], starts, counts, self._union(ev, plan, depth),
                                        fractions=fractions, is_root=depth == len(levels) - 1))
            rules.append(rule)

    def _leaf_costs(self, plan, ev):
        """([estimate], [rule]) of the source-reading stage of one plan (`_costs`)."""
        family, shape, levels = plan.family, plan.shape, plan.levels
        first = levels[0]
        costs, rules = [], []
        outgoing = len(levels) > 1
        if shape.internal is not None:
            leaf_rule, leaves = self._leaf_cost(family, ev, shape, outgoing=False, internal=True)
            root_rule = self._rule(family, shape, 0, ev, internal=1)
            fractions = (first.key_cells / ev.grid.key_units, first.time_cells / ev.grid.time_atoms)
            counts = first.sources.astype(np.float64)
            object_bytes = np.add.reduceat(ev.grid_input.object_bytes[first.tiles], first.starts)
            # one source request per object: a tile over carry objects opens each of them
            gets = (None if ev.parts is None else
                    np.add.reduceat(ev.grid_input.objects[first.tiles], first.starts).astype(np.float64))
            cost = me.bundle_stage(ev.ctx, leaf_rule, root_rule, _take(leaves, first.tiles), first.starts,
                                   counts, self._union(ev, plan, 0), object_bytes,
                                   fractions=fractions, outgoing=outgoing, gets=gets)
            single = first.sources == 1
            if single.any():
                # A node of a bundle tree that holds one tile (33 tiles in runs of 4 leave one) is not
                # refined into internal stages: the engine prices it as a source-reading node with the
                # node's own actions (cost.estimate applies the bundle estimator to several sources only).
                _, plain = self._leaf_cost(family, ev, shape, outgoing=outgoing)
                cost = _blend(cost, single, _take(plain, first.tiles[first.starts]))
            costs.append(cost)
            rules.append(root_rule)
        else:
            rule, leaf = self._leaf_cost(family, ev, shape, outgoing=outgoing)
            costs.append(_take(leaf, first.tiles))
            rules.append(rule)
        return costs, rules

    # ------------------------------------------------------------ candidates of one plan

    def _v5_work(self, plan):
        """Per level the v5 task quantities (planner_v5.model.work_from_candidate, general plans)."""
        return [self._stage_work(plan, depth) for depth in range(len(plan.levels))]

    def _stage_work(self, plan, depth):
        """The v5 task quantities of one level (`_v5_work`)."""
        ev = self.evals[plan.layout]
        level, cost = plan.levels[depth], plan.cost[depth]
        rule = plan.rules[depth]
        zero = np.zeros(level.count)
        if depth == 0:
            source = ev.source
            options = dict(workers=source.get('prefetch_workers'), tail_bytes=source.get('footer_tail_bytes'))
            # `runtime`: the billed requests under the executor's reader path (model._runtime_gets);
            # the batch reader serves a streamed read, and an enforced partial has no row limit
            reader = lambda r: dict(streaming=r.streaming, partial=r.selected and not r.single)
            if ev.plain:
                # no footer geometry for an object without a storage descriptor: the byte rule on
                # each source's share of the task's read bytes (model._request_profile)
                count = level.sources.astype(np.float64)
                g, w = terms.byte_rule_profile(cost.source_read_bytes / np.maximum(1., count))
                gets, waves = g * count, w * count
                runtime = gets
                footers = count                 # the byte rule's one request per source for the footer
            elif plan.shape.internal is not None:
                # a bundle's ledger names no projection: every column of each source object
                g = ev.request_profiles(None, **options)[:, level.tiles]
                gets = np.add.reduceat(g[0], level.starts)
                waves = np.add.reduceat(g[1], level.starts)
                inner = self._rule(plan.family, plan.shape, 0, ev, internal=0)
                runtime = np.add.reduceat(ev.runtime_requests(None, **reader(inner), **options)[level.tiles], level.starts)
                single = level.sources == 1
                if single.any():
                    # a node that holds one tile is a source-reading node with its own projection
                    outer = self._rule(plan.family, plan.shape, 0, ev)
                    if not outer.bound_ranges:
                        raise me.Unsupported('request profile of an unbound source read')
                    g = ev.request_profiles(outer.columns, partial_accumulation=outer.selected,
                                            **options)[:, level.tiles[level.starts]]
                    gets, waves = np.where(single, g[0], gets), np.where(single, g[1], waves)
                    own = ev.runtime_requests(outer.columns, partial_accumulation=outer.selected, **reader(outer),
                                              **options)[level.tiles[level.starts]]
                    runtime = np.where(single, own, runtime)
                footers = np.add.reduceat(ev.footer_requests(options['tail_bytes'])[level.tiles], level.starts)
            elif rule.bound_ranges:
                g = ev.request_profiles(rule.columns, partial_accumulation=rule.selected, **options)[:, level.tiles]
                gets, waves = g[0], g[1]
                runtime = ev.runtime_requests(rule.columns, partial_accumulation=rule.selected, **reader(rule),
                                              **options)[level.tiles]
                footers = ev.footer_requests(options['tail_bytes'])[level.tiles]
            else:
                raise me.Unsupported('request profile of an unbound source read')
            # model.read_rounds: footer and body of the source read, once per object of a read bundle
            rounds = np.where(cost.source_read_bytes + zero > 0,
                              2. * (level.sources if plan.shape.internal is not None else 1.), 0.)
            return dict(rows=cost.kernel_input_rows + cost.kernel[3] + cost.rows + zero,
                        source_bytes=cost.source_read_bytes + zero, source_gets=gets, exchange_gets=zero,
                        request_waves=waves, output_bytes=1024 + 24 * cost.rows, output_objects=1.,
                        read_rounds=rounds, runtime_source_gets=runtime + zero, footer_gets=footers + zero)
        children = np.diff(np.concatenate((_child_starts(plan.levels[depth - 1], level),
                                           [plan.levels[depth - 1].count]))).astype(np.float64)
        return dict(rows=cost.decoded + cost.rows, source_bytes=zero, source_gets=zero,
                    exchange_gets=children, request_waves=np.ceil(children / 8),
                    output_bytes=1024 + 24 * cost.rows, output_objects=1.)

    def _narrowing(self, plan):
        """(allowed rows per source-reading task or None, histogram function) of the row bounds of a plan."""
        ev = self.evals[plan.layout]
        first = plan.levels[0]
        allowed = np.add.reduceat(ev.facts['allowed'][first.tiles], first.starts)
        if np.isinf(allowed).any() or any(op.kind == 'transition' for op in self.condition.query.ops):
            allowed = None      # no footer evidence, or a transition (it also reads previous objects)
        histogram = lambda expression, excluded, projected: self._histogram_rows(
            plan, expression, excluded, projected)
        return allowed, histogram

    def _leaf_work(self, plan):
        """(work record of the source-reading stage as it is priced, narrowed output rows of its tasks or None).

        The record depends on the stage itself only (its estimate, its structural quantities and the row bounds of
        its reader), so it is made before the stages above it: the latency floor of a plan reads it first.
        """
        narrowed = self.row_bounds == 'declared_v2'
        work = self._stage_work(plan, 0)
        outputs = None
        if narrowed:
            allowed, histogram = self._narrowing(plan)
            outputs = rb.narrow(self.ctx, plan, [work], allowed, child_starts=[None], histogram=histogram, stop=1,
                                leaf_shapes=self._leaf_shapes(plan, self.evals[plan.layout]))
        # cpu_terms.augment: the time form reads the row units without the repeated-merge proxy and the
        # rows of the batched event read; the v5 form reads the rows with the proxy added
        work['row_units'] = work['rows']
        if narrowed:
            # cpu_terms.read_share: the share of the source read its reader keeps (narrowed over current input rows)
            current, kept = plan.cost[0].kernel_input_rows + np.zeros_like(work['rows']), work['narrowed'][0]
            work['read_share'] = np.where((work['source_bytes'] > 0) & (current > 0) & (kept < current),
                                          kept / np.where(current > 0, current, 1.), 1.)
            # structure.row_count = passed: the row term is kernel work, and the kernel receives the rows that pass
            # the predicate its reader applies (row_bounds.leaf_passed_upper): of the rows the reader keeps, those the
            # declared value bins do not rule out.  Decoding the rows the predicate drops is in the byte term.
            passed = work.get('passed')
            if passed is not None and getattr(self.condition.constants, 'row_count', 'kept') == 'passed':
                work['row_units'] = work['rows'] - np.maximum(0., kept - passed)
        events = work['narrowed'][0] if narrowed else plan.cost[0].kernel_input_rows
        if getattr(self.condition.constants, 'event_count', 'rows') == 'summed':
            # the rows of the leaf's summed events: its distinct instants less the pairs it leaves out (`_event_counts`);
            # a layout without declared bins keeps the rows
            counts = self._event_counts(plan)
            if counts is not None:
                events = np.maximum(0., counts[0] - counts[1])
        work['event_rows'] = np.where(self._event_gate(plan), events, 0.)
        extra_rows = self._event_extra(plan)
        if extra_rows is not None:
            work['rows'] = work['rows'] + extra_rows
        return work, outputs

    def _leaf_record(self, plan, *, floor=False):
        """(`_leaf_work` of the plan: its own copy of the record, the narrowed outputs[, what the floors read of the stage]).

        The record is made once for the plans of a layout that share their source-reading stage (`_leaf_key`); with
        `floor` the parts of that stage (candidates.Floor.stage_parts) are kept with it.
        """
        ev = self.evals[plan.layout]
        key = ('leaf_work',) + self._leaf_key(plan)
        if key not in ev.cache:
            ev.cache[key] = [*self._leaf_work(plan), None]
        made = ev.cache[key]
        if floor and made[2] is None:
            made[2] = self.floor_rule_of().stage_parts(plan.levels[0].count, made[0])
        return dict(made[0]), made[1], made[2]

    def _work(self, plan):
        """(work records of every stage as they are priced, narrowed output rows of the root or None)."""
        first, outputs = self._leaf_record(plan)[:2]
        work = [first] + [self._stage_work(plan, depth) for depth in range(1, len(plan.levels))]
        if self.row_bounds == 'declared_v2' and len(work) > 1:
            starts = [None] + [_child_starts(plan.levels[d - 1], plan.levels[d]) for d in range(1, len(plan.levels))]
            outputs = rb.narrow(self.ctx, plan, work, None, child_starts=starts, start=1, outputs=outputs)
        return work, outputs

    def _range_value_rows(self, ev, expression, excluded, projected):
        """Per object record of a key-range tile: the rows of its own key range that a predicate can match.

        A record of a key range names the declared statistics of that range (`range_statistics`); they hold the rows
        of the range by value bin (`range_value_rows`).  An object's value histogram bounds the rows of the whole
        object, and that bound cannot be divided among the key ranges of the object; the bins of the range bound
        the range itself.  NaN where the record reads no key range with declared statistics, is no native interval
        object read without an adapter, or the predicate compares no declared column.

        Use the catalog's numeric index when present. Earlier catalogs
        resolve each predicate against the declared statistics on first use.
        """
        text = repr(expression)
        key = ('range_value_rows', text, frozenset(excluded), None if projected is None else frozenset(projected))
        if key in ev.cache:
            return ev.cache[key]
        records, _ = ev.predicate_records()
        declared = __import__('vivace.observation_exec.axis_statistics', fromlist=['source_range_statistics'])
        probes = self.store.probes
        rows = np.full(len(records), np.nan)
        for i, source in enumerate(records):
            reference, key_range = source.get('range_statistics'), source.get('key_range')
            if (not reference or not key_range or source.get('format') not in ('native_icp', 'native_scd2')
                    or source.get('schema_adapter') or source.get('prepared_events')):
                continue
            bindings = {'value': source.get('value_column'), **(source.get('extra_columns') or {})}
            bindings = tuple(sorted((k, v) for k, v in bindings.items()
                                    if v and k not in excluded and (projected is None or k in projected)))
            found = value_index.lookup(self.store, self.probe_cache, source, 'range', expression, text, bindings)
            if found is not value_index.MISSING:
                if found is not None:
                    rows[i] = found
                continue
            token = ('range_value_rows', reference.get('sha256'), repr(key_range.get('lo')), repr(key_range.get('hi')),
                     tuple(key_range['columns']), text, bindings)
            if token not in probes:
                found = None
                if bindings:
                    names = declared._reference(reference)[1].get('numeric_column_binding') or {}
                    found = range_value_rows(declared.source_range_statistics(source), names, expression, dict(bindings))
                probes[token] = found
            found = probes[token]
            if found is not None:
                rows[i] = found
        ev.cache[key] = rows
        return rows

    def _histogram_rows(self, plan, expression, excluded, projected):
        """Declared value-histogram rows of a raw-row select per source-reading task (row_bounds.histogram_rows).

        Per object: the rows of the declared value bins the predicate can match, at most
        the rows of the row groups the reader can keep.  Returns (rows, known) per task, or
        None when the objects are not native interval objects read without an adapter.
        """
        e = engine()
        ev = self.evals[plan.layout]
        lg = ev.grid_input
        first = plan.levels[0]
        key = ('histogram', repr(expression), tuple(sorted(excluded)),
               None if projected is None else tuple(sorted(projected)))
        if key not in ev.cache:
            records, positions = ev.predicate_records()
            rows = np.full(len(records), np.nan)
            applicable = True
            for i, source in enumerate(records):
                if (source.get('format') not in ('native_icp', 'native_scd2') or source.get('schema_adapter')
                        or source.get('prepared_events')):
                    applicable = False
                    break
                bindings = {'value': source.get('value_column'), **(source.get('extra_columns') or {})}
                bindings = {k: v for k, v in bindings.items()
                            if v and k not in excluded and (projected is None or k in projected)}
                fields = tuple(sorted(bindings.items()))
                found = value_index.lookup(self.store, self.probe_cache, source, 'implicit', expression, key[1], fields)
                if found is value_index.MISSING:
                    token = ('value_rows', self.store.key(source), key[1:], fields)
                    if token not in self.store.probes:
                        document = e.row_bounds._value_document(source) if bindings else None
                        self.store.probes[token] = (None if document is None else
                                                    e.value_histogram.predicate_rows(document, expression, bindings))
                    found = self.store.probes[token]
                if found is not None:
                    rows[i] = found
            if not applicable:
                ev.cache[key] = None
            elif lg.parts is None:
                ev.cache[key] = np.minimum(rows, ev.facts['allowed'])
            else:
                # per tile the sum over its objects of min(value rows, admitted rows); unknown when any is.  The value
                # rows of an object are at most those of its own key range (`_range_value_rows`)
                rows = np.fmin(rows, self._range_value_rows(ev, expression, excluded, projected))[positions]
                tile = lg.parts['tile']
                missing = np.bincount(tile, weights=np.isnan(rows), minlength=ev.grid.n) > 0
                term = np.minimum(np.where(np.isnan(rows), 0., rows), ev.parts['allowed'])
                ev.cache[key] = np.where(missing, np.nan, np.bincount(tile, weights=term, minlength=ev.grid.n))
        bound = ev.cache[key]
        if bound is None:
            return None
        tiles = bound[first.tiles]
        known = np.logical_and.reduceat(~np.isnan(tiles), first.starts)
        return np.add.reduceat(np.where(np.isnan(tiles), 0., tiles), first.starts), known

    EVENT_AGGREGATES = terms.EVENT_AGGREGATES

    def _event_gate(self, plan):
        """Per source-reading task: whether its read is a batched event read (cpu_terms.event_rows)."""
        ev = self.evals[plan.layout]
        shape, first = plan.shape, plan.levels[0]
        ops = self.condition.query.ops
        internal = shape.internal is not None
        gate = np.full(first.count, terms.event_read(self._rule(plan.family, shape, 0, ev, internal=0 if internal else None), ops))
        single = first.sources == 1
        if internal and single.any():
            # a node of a bundle tree that holds one tile reads it with the node's own actions
            gate = np.where(single, terms.event_read(self._rule(plan.family, shape, 0, ev), ops), gate)
        return gate

    def _event_extra(self, plan):
        """Row-equivalent CPU work of batched event reads per source-reading task (cpu_terms.event_terms).

        A read whose reader enforces batches and whose first partial is a linear at-lift
        merges each batch into the retained endpoint state.  The endpoint estimate is the
        declared distinct instants of the object's window scaled by the owned row share,
        capped by the event-state bound; the formula lives in `terms.event_extra_rows`.
        """
        ev = self.evals[plan.layout]
        shape, first = plan.shape, plan.levels[0]
        internal = shape.internal is not None
        ops = self.condition.query.ops
        lg = ev.grid_input

        def per_tile(inner):
            rule = self._rule(plan.family, shape, 0, ev, internal=0 if inner else None)
            if not (rule.selected and not rule.single and rule.event and rule.partial_position is not None):
                return None
            op = ops[rule.partial_position]
            if op.kind != 'at' or op.aggregate not in self.EVENT_AGGREGATES:
                return None
            leaf = self._leaf_cost(plan.family, ev, shape, outgoing=False if inner else len(plan.levels) > 1,
                                   internal=inner)[1]
            upper = leaf.extra['event_rows']
            estimate = upper
            if ev.whole is not None:
                fraction = np.minimum(1., lg.rows_before / np.maximum(1., ev.whole['rows']))
                estimate = np.where(ev.whole['exact'], np.minimum(upper, ev.whole['instants'] * fraction), upper)
            return terms.event_extra_rows(estimate, lg.batch_rows, lg.rows_before,
                                          policy=self.condition.extra.get('cpu_terms', 'event_join_v1'))
        extra = per_tile(internal)
        total = None if extra is None else np.add.reduceat(extra[first.tiles], first.starts)
        single = first.sources == 1
        if internal and single.any():
            # a node of a bundle tree that holds one tile reads it with the node's own actions
            own = per_tile(False)
            own = np.zeros(first.count) if own is None else own[first.tiles[first.starts]]
            total = np.where(single, own, np.zeros(first.count) if total is None else total)
        return total

    def _event_counts(self, plan):
        """Per source-reading task (distinct instants, pairs) of its read from the declared bins, or None.

        instants   the distinct endpoint instants of the read: those of the tile's own key range and window where the
                   range has a declared histogram (summed over the objects of a tile that reads several), else the
                   object's instants of the window scaled by the owned row share (the endpoint estimate of
                   `_event_extra` without its cap)
        pairs      rows of the read that start at the instant another row ends (facts.StatSums.pairs), from the same
                   bins and with the same scaling
        The leaf of an instant aggregation builds no endpoint events for a pair, and for all groups together its
        summed events are its instants less its pairs.  None for a layout without declared bins.  The producers of
        a time exchange are the tiles themselves.
        """
        ev = self.evals[plan.layout]
        if 'exchange' in plan.extra:
            rules = [plan.extra['producers']['rule']]
        else:
            # a node of a bundle tree that holds one tile reads it with the node's own actions (`_event_extra`)
            internal = getattr(plan.shape, 'internal', None) is not None
            rules = [self._rule(plan.family, plan.shape, 0, ev, internal=0 if internal else None), self._rule(plan.family, plan.shape, 0, ev)]
        by_all = next((rule.event_by_all for rule in rules if getattr(rule, 'event_by_all', None) is not None), None)
        if by_all is None:
            return None                 # no instant aggregation in the leaf's read
        own = np.isfinite(ev.facts['pairs'])
        if ev.whole is None and not own.all():
            return None
        # for a by-group aggregation the summed events are per (group, instant): the grouped counts of the bins
        instants = ev.facts['er' if by_all else 'ger'] + 2
        pairs = np.nan_to_num(ev.facts['pairs' if by_all else 'gpairs'])
        if ev.whole is not None:
            lg = ev.grid_input
            fraction = np.minimum(1., lg.rows_before / np.maximum(1., ev.whole['rows']))
            whole = (ev.whole['instants'], ev.whole['pairs']) if by_all else ev.whole['grouped']
            instants = np.where(own, instants, whole[0] * fraction)
            pairs = np.where(own, pairs, whole[1] * fraction)
        if 'exchange' in plan.extra:
            return instants, pairs
        first = plan.levels[0]
        return np.add.reduceat(instants[first.tiles], first.starts), np.add.reduceat(pairs[first.tiles], first.starts)

    def _union_width(self, plan, depth, ev):
        """Declared row bytes of the raw ready union a stage merges (`union_memory.workspace`), or None.

        The frames hold the columns whose width every contributing source declares; the
        stage must merge raw timeline children (no partial state).  For a serial bundle
        the frames are those of its internal reducer.
        """
        e = engine()
        um = e.union_memory
        family, shape = plan.family, plan.shape
        comp = family.compilation
        internal = depth == 0 and shape.internal is not None
        if internal:
            node = shape_module._levels(shape.internal_plan)[1][0]
        else:
            node = shape_module._levels(shape.plan)[depth][0]
        leaf_rule = self._struct_rule(plan, 0, ev, internal=0 if internal else None)
        key = ('union', id(family), self.text(node.children[0].interface) if node.children else None,
               self.text(node.actions[0]) if node.actions else None,
               any(a.rule != 'MERGE' for a in node.actions), id(leaf_rule),
               None if ev.table is not None else (shape.kind, depth))
        if key not in self.probe_cache:
            width = None
            form = um.shape(comp, node)
            if form is not None:
                prefix = form['prefix']
                logical_types = e.algebra.infer(comp.query)[0][prefix].types
                live = set(comp.analysis.live[prefix])
                unchanged = set(live)
                for op in comp.query.ops[:prefix]:
                    if op.kind in ('map', 'at', 'fold', 'reduce', 'rank', 'aligned_join'):
                        unchanged.discard('value')
                    if op.kind == 'extend':
                        unchanged.difference_update(name for name, _ in op.assignments)
                wanted = sorted(live | {'$from', '$to'})
                if ev.table is not None:
                    entry = um._source_widths(ev.source, leaf_rule.fields, live, unchanged, logical_types)
                    known = [entry[k] for k in wanted if k in entry]
                    width = sum(known) if known else None
                else:
                    # the tiles are different objects: a column counts where every object under a node
                    # declares it, with the largest declared width
                    contracts = self._contracts(plan, 0, ev, internal=0 if internal else None)
                    columns = self._union_columns(ev, leaf_rule, contracts, prefix, live, unchanged, logical_types,
                                                  wanted)
                    order, starts = ev.flat(plan.levels[0].tiles,
                                            plan.levels[0].starts if internal else self._starts(ev, plan, depth))
                    total = np.zeros(len(starts))
                    any_known = np.zeros(len(starts), dtype=bool)
                    for values in columns:
                        values = values[order]
                        known = np.logical_and.reduceat(~np.isnan(values), starts)
                        largest = np.maximum.reduceat(np.where(np.isnan(values), -np.inf, values), starts)
                        total = total + np.where(known, largest, 0.)
                        any_known |= known
                    if any_known.all():
                        width = total
                    elif any_known.any():
                        raise me.Unsupported('declared union columns known under some nodes of a stage only')
            self.probe_cache[key] = width
        return self.probe_cache[key]

    def _union_columns(self, ev, leaf_rule, contracts, prefix, live, unchanged, logical_types, wanted):
        """Per wanted column the declared width under every object a layout's source-reading stage reads.

        One array per column over the layout's objects (NaN where an object does not declare
        the column): union_memory.declared_columns takes one entry per input of every leaf, from
        the declared fields of that object under the column bindings of its tile's record.  An
        object that contributes no row declares no string width (ms.empty_fields).  The entry
        depends on the object's fields and on the bindings only, so it is computed once per
        distinct pair.
        """
        key = ('union_columns', id(contracts), prefix, bool(leaf_rule.time_pruning))
        if key not in ev.cache:
            um = engine().union_memory
            lg = ev.grid_input
            sources = self.condition.layouts[ev.index].sources
            if 'bindings' not in ev.cache:
                ev.cache['bindings'] = {(s.get('value_column'), s.get('group_column'),
                                         tuple(sorted((s.get('extra_columns') or {}).items())),
                                         tuple(s.get('pk_columns') or ()), s.get('group_literal_value'))
                                        for s in sources.values()}
            if len(ev.cache['bindings']) != 1:
                raise me.Unsupported('tiles of one layout with different column bindings')
            source = next(iter(sources.values()))
            # one entry per distinct (declared fields, has rows): the entries of the layout's objects
            # are gathered from those
            code = contracts['field_code'] * 2 + (self._object_rows(ev, leaf_rule) > 0)
            memo = ev.cache.setdefault(('union_entries', prefix), {})
            table = np.full((len(wanted), 2 * len(contracts['field_list'])), np.nan)
            for value in np.flatnonzero(np.bincount(code, minlength=table.shape[1])):
                fields = contracts['field_list'][value // 2]
                token = (id(fields), value % 2)
                found = memo.get(token)
                if found is None or found[0] is not fields:
                    found = memo[token] = (fields, um._source_widths(
                        source, fields if value % 2 else ms.empty_fields(fields), live, unchanged, logical_types))
                table[:, value] = [found[1].get(k, np.nan) for k in wanted]
            ev.cache[key] = [table[i][code] for i in range(len(wanted))]
        return ev.cache[key]

    def _admission_levels(self, plan):
        """Per level the inputs of the memory admission (candidates.admission)."""
        e = engine()
        ev = self.evals[plan.layout]
        frames, index = e.union_memory.FRAME_COPIES, e.union_memory.INDEX_BYTES
        out = []
        for depth, (cost, quant) in enumerate(zip(plan.cost, plan.quant)):
            level = dict(envelope=quant.envelope, unbounded=quant.unbounded, memory=cost.memory,
                         required=me.required_bytes(self.ctx, cost))
            # Partial rows a batch-reading leaf holds until it completes them (model_struct.completed_partial): the
            # structural envelope holds them; the enumeration estimate, which stands for a node that is not
            # certified, has no such rows, so the same bytes are added to it.
            held = quant.extra.get('held_partial_bytes')
            if held is not None:
                level.update(memory=level['memory'] + held, required=level['required'] + held)
            if depth == 0:
                reader_memory.read_workspace(level, cost, quant, plan.levels[0], self.ctx)
            width = self._union_width(plan, depth, ev)
            received = None
            if width is not None:
                received = (quant.extra['internal'][1].received if depth == 0 and plan.shape.internal is not None
                            else quant.received)
            # no workspace floor without the rows the stage receives (union_memory.workspace)
            if received is not None and not np.isnan(received).any():
                level.update(union_bytes=received * (frames * width + index),
                             input_buffers=cost.extra.get('input_buffers', 0.) + np.zeros_like(received))
            out.append(level)
        return out

    def _ready(self, plan, levels, common):
        """Ready-union delivery of a plan (`terminal_delivery.variant`): its admission, or None with a reason.

        The merge root of a `union` plan is not a task: its children publish the result
        parts.  The remaining tasks are the ones of the materialized delivery and are admitted by
        the same requirements.  The tasks that publish add the writer buffers and the manifest
        framing to theirs.
        """
        e = engine()
        td = e.v5_terminal_delivery
        shape = plan.shape
        if shape.delivery is None:
            return 'result_not_complete_before_root'
        keep = len(plan.levels) - 1 if shape.delivery == 'union' else len(plan.levels)
        if self.certified_parts and any(bool(q.unbounded.any()) for q in plan.quant[:keep]):
            return 'unbounded_remaining_task'
        ev = self.evals[plan.layout]
        c = self.condition
        layout = c.layouts[plan.layout]
        from . import materialize
        from dataclasses import replace
        import json
        dumps = lambda value: len(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())
        serde = __import__('vivace.observation_exec.serde', fromlist=['encode'])
        if 'layout_json' not in ev.cache:
            ev.cache['layout_json'] = dumps(serde.encode(layout.spec))
        if 'query_json' not in self.probe_cache:
            self.probe_cache['query_json'] = dumps(serde.encode(c.query))
        root = plan.extra.get('engine_plan')
        if root is None:
            # the manifest names the root and its children only: those nodes are made without the tree below
            shallow = materialize.shallow_root(layout.spec, shape, cache=ev.cache,
                                               read_bundle_sizes=layout.options.get('read_bundle_sizes', ()))
        else:
            shallow = replace(root, children=tuple(replace(child, children=(), actions=()) for child in root.children))
        terminal = plan.levels[keep - 1].count
        # {"layout":L,"node":N,"query":Q} with sorted keys and compact separators
        manifest = 28 + ev.cache['layout_json'] + dumps(serde.encode(shallow)) + self.probe_cache['query_json']
        manifest = 4 * (manifest + terminal * 1024)
        extra = td.PART_WRITE_BUFFER_BYTES + manifest
        (values, requireds), flags = cd.ready_admission([t for t in plan.variants.tiers[:keep]], levels[:keep],
                                                        extra, **common)
        return dict(keep=keep, flags=flags, values=values, requireds=requireds, extra=extra, manifest=manifest)

    def _rows(self, plan):
        """Tier variants, memory admission and the v5 price of one plan (both result deliveries)."""
        admitted, ready, ready_admitted = self._admit(plan)
        found = []
        if not len(admitted) and not len(ready_admitted):
            return found
        began = time.perf_counter()
        work, root_output = self._work(plan)
        self._price(plan, work, root_output, admitted, ready, ready_admitted)
        self.timers.add('query:v5_work', began)
        return found

    def _admit(self, plan, *, ready=True):
        """Tier variants and memory admission of one plan: (admitted variants, ready-union record or None, its
        admitted variants).  `ready=False` leaves the ready-union delivery out."""
        c = self.condition
        began = time.perf_counter()
        levels = self._admission_levels(plan)
        variants = plan.variants = cd.tier_variants(self.ctx, plan.cost,
            stage_floors=c.extra.get("stage_floors") == "all", **(
            dict(levels=levels, headroom=self.headroom, floor=self.floors['round'], runtime_bytes=self.runtime_bytes)
            if c.extra.get('start_tier') == 'admission_with_headroom' else {}))
        common = dict(runtime_bytes=self.runtime_bytes, memory_limit_bytes=self.memory_limit, floors=self.floors,
                      headroom=self.headroom, coefficient=c.model.memory_coefficients[0],
                      safety=c.model.memory_safety_factor)
        (values, requireds, unbounded), flags = cd.admission(variants.tiers, levels, fused_root=c.model.fused_root,
                                                             **common)
        plan.extra.update(values=values, requireds=requireds, unbounded=unbounded, flags=flags, admission_levels=levels)
        count = variants.tiers[0].shape[0]
        self.census['candidates'] += count
        admitted = np.flatnonzero(flags['round'])
        self.census['admitted'] += len(admitted)
        wanted, ready, ready_admitted = ready, None, np.zeros(0, dtype=np.int64)
        retained = flags['default:plain'] | flags['round:plain']
        if self.either and wanted:
            ready = self._ready(plan, levels, common)
            if isinstance(ready, str):
                self.census['ready_union:' + ready] += count
                plan.extra['ready_reason'] = ready
                ready = None
            else:
                ready_admitted = np.flatnonzero(ready['flags']['round'])
                self.census['ready_union:generated'] += count
                self.census['ready_union:admitted'] += len(ready_admitted)
                plan.extra['ready'] = ready
                retained = retained | ready['flags']['default:plain'] | ready['flags']['round:plain']
        plan.extra['retained'] = retained
        self.census['retained'] += int(retained.sum())
        self.timers.add('query:tiers_and_admission', began)
        return admitted, ready, ready_admitted

    def _price(self, plan, work, root_output, admitted, ready, ready_admitted):
        """The price requests of one plan's admitted variants (materialized result, then ready union)."""
        e = engine()
        c = self.condition
        options = c.select_options
        v5 = e.v5
        variants = plan.variants
        narrowed = self.row_bounds == 'declared_v2'
        physical = e.model_physical.PHYSICAL
        encode_bytes = self.kernel_bytes['encode']
        price = dict(slots=options['slots'], accounting=options['accounting'], prices=self.prices,
                     control_mb=v5.CONTROL_MEMORY_MB, deployed=v5.DEPLOYED_TIERS,
                     preference=v5.STATUS_TIER_PREFERENCE, gap_seconds=v5.CONTINUATION_GAP_SECONDS,
                     request_wave_seconds=v5.REQUEST_WAVE_SECONDS)
        pricing = self.pricer(price)
        if len(admitted):
            tiers = [t[admitted] for t in variants.tiers]
            client = gets = None
            if self.either:
                # terminal_delivery.price_materialized: the client reads and decodes the root's result
                root_q, root_c = plan.quant[-1], plan.cost[-1]
                # without a structural output bound the client reads the estimate's rows (fmin skips NaN)
                rows = np.fmin(root_q.output, root_c.rows)[0]
                if root_output is not None:
                    rows = min(rows, root_output[0])
                width = (root_q.wire[0] if root_q.wire is not None else 0) or encode_bytes
                client, gets = terms.materialized_client(rows, width, constants=c.constants, physical=physical)

            def finish(priced, admitted=admitted, client=client, gets=gets):
                seconds, usd = priced['seconds'], priced['usd']
                if client is not None:
                    seconds = seconds + client
                    usd = usd + gets * self.prices['exchange_get']
                made = []
                for j, v in enumerate(admitted):
                    if priced['max_invocation'][j] > self.timeout:
                        self.census['duration_withheld'] += 1
                        continue
                    made.append(Row(plan, int(v), variants.labels[v], float(seconds[j]), float(usd[j]),
                                    float(priced['max_invocation'][j])))
                return made
            pricing.add(tiers, work, finish, fused_root=c.model.fused_root)
        if len(ready_admitted):
            keep = ready['keep']
            quant, cost = plan.quant[keep - 1], plan.cost[keep - 1]
            # row_bounds.client_rows: the parts hold at most the narrowed output of each publishing task
            part_rows = np.fmin(quant.sent, cost.rows)      # (no structural bound: the estimate's rows)
            if narrowed:
                part_rows = np.minimum(part_rows, work[keep - 1]['narrowed'][1])
            width = quant.wire if quant.wire is not None else np.zeros_like(part_rows)
            width = np.where(width > 0, width, encode_bytes)
            size = part_rows * width + 4096
            io = __import__('vivace.observation_exec.exchange_io', fromlist=['MULTIPART_PART_BYTES'])
            puts, put_waves = terms.ready_part_requests(
                size, multipart_threshold=v5.MULTIPART_THRESHOLD_BYTES, multipart_part_bytes=io.MULTIPART_PART_BYTES,
                multipart_workers=io.MULTIPART_PART_WORKERS, constants=c.constants)
            stage = dict(work[keep - 1])
            stage.update(request_waves=stage['request_waves'] + put_waves,
                         output_transfer_seconds=physical.beta * size, put_objects=puts)
            tasks = plan.levels[keep - 1].count
            terminal = terms.ready_manifest(tasks, physical)
            tiers = [t[ready_admitted] for t in variants.tiers[:keep]]
            client, gets = terms.ready_client(tasks, float(part_rows.sum()), float(size.sum()),
                                              constants=c.constants, physical=physical,
                                              parallelism=io.RUNTIME_READER_PARALLELISM,
                                              rule=terms.delivery_rule(c.constants))

            def finish_ready(priced, ready_admitted=ready_admitted, client=client, gets=gets):
                seconds = priced['seconds'] + client
                usd = priced['usd'] + gets * self.prices['exchange_get']
                made = []
                for j, v in enumerate(ready_admitted):
                    if priced['max_invocation'][j] > self.timeout:
                        self.census['duration_withheld'] += 1
                        continue
                    made.append(Row(plan, int(v), variants.labels[v], float(seconds[j]), float(usd[j]),
                                    float(priced['max_invocation'][j]), delivery='ready_union'))
                return made
            pricing.add(tiers, [*work[:keep - 1], stage], finish_ready, fused_root=False, terminal=terminal)

    def pricer(self, common=None):
        """The price collector of this query (candidates.Pricing): plans of equal stage sizes are priced together."""
        if self.pricing is None:
            if common is None:
                e = engine()
                v5, options = e.v5, self.condition.select_options
                common = dict(slots=options['slots'], accounting=options['accounting'], prices=self.prices,
                              control_mb=v5.CONTROL_MEMORY_MB, deployed=v5.DEPLOYED_TIERS,
                              preference=v5.STATUS_TIER_PREFERENCE, gap_seconds=v5.CONTINUATION_GAP_SECONDS,
                              request_wave_seconds=v5.REQUEST_WAVE_SECONDS)
            self.pricing = cd.Pricing(self.condition.constants,
                                      client_submit=self.condition.extra.get("client_submit", False), **common)
        return self.pricing

    # ------------------------------------------------------------ the bounds of the selection

    certified_parts = False     # offer the ready union only to plans whose tasks all have a certified envelope
    joined = True               # price the source-reading stages of a family's layouts together (merged.fill)
    FIRST_BATCH = 8             # plans evaluated before the first prices are known; later batches double

    def bound_factor(self):
        """The factor F of the selection's latency bound, or None when the selection has none.

        The selection takes the cheapest candidate whose compared latency is within F times the smallest compared
        latency (objective `cost` with `latency_bound_factor`), or the fastest one (objective `latency`: F is 1).
        A candidate above F times the latency of any priced candidate is therefore neither selected nor the
        fastest.  The floors of a plan are defined on the time form (candidates.Floor).
        """
        options = self.condition.select_options
        if not terms.time_form(self.condition.constants):
            return None
        if options['objective'] == 'latency':
            return 1.
        if options['objective'] == 'cost' and options.get('latency_bound_factor'):
            return float(options['latency_bound_factor'])
        return None

    def compared(self, rows):
        """(compared latency of each row, its preparation part or None): `compared_seconds` of this query."""
        return compared_seconds(self.condition, rows)

    def floor_rule_of(self):
        """`candidates.Floor` of this query: the constants, the memory sizes a task may get, and what a job is billed."""
        if self.floor_rule is None:
            c = self.condition
            v5 = engine().v5
            tiers = sorted({float(t) for t in c.model.memory_tiers_mb} | {float(t) for t in c.select_options['slots']})
            # predict: the control function runs on CONTROL_MEMORY_MB or on a deployed size of the preference
            status = min([float(v5.CONTROL_MEMORY_MB)] + [float(t) for t in v5.STATUS_TIER_PREFERENCE if t in v5.DEPLOYED_TIERS])
            self.floor_rule = cd.Floor(c.constants, tiers, accounting=c.select_options['accounting'],
                                       request_wave_seconds=v5.REQUEST_WAVE_SECONDS, prices=self.prices,
                                       control_mb=v5.CONTROL_MEMORY_MB, status_mb=status,
                                       client_submit=c.extra.get("client_submit", False))
        return self.floor_rule

    def selection_floors(self, plan, parts, *, fuse, keep=None, terminal=None):
        """(a compared latency no row of `plan` is below, a function giving a cost no row of it is below), from the
        parts of the stages made so far (`candidates.Floor.stage_parts` of the first stages; the cost reads all).

        `keep` and `terminal` name the stages and the closing step of a ready union.  The latency holds the graph
        preparation time the selection adds to a row of the plan (`compared_seconds`).
        """
        c = self.condition
        rule = self.floor_rule_of()
        sizes = [level.count for level in plan.levels]
        if keep is not None:
            sizes, parts = sizes[:keep], parts[:keep]
        job = rule.job(sizes, parts, fuse=fuse, terminal=terminal)
        least = rule.latency(sizes, parts, fuse=fuse, terminal=terminal, job=job)
        client = c.extra.get('client')
        if client and any(client.get(name) for name in preparation.VALUES):
            least = least + preparation.seconds(client, plan)
        return least, lambda room=None: rule.cost(sizes, parts, fuse=fuse, terminal=terminal, job=job, room=room)

    def excluded(self, floors):
        """Why no row with these floors is selected or is the fastest row, or None (`candidates.Bounds.excluded`)."""
        return self.bounds.excluded(floors)

    def _floors(self, plan, work, first):
        """(materialized result, ready union) floors of a general plan; None for a delivery the plan does not have.
        `work` are the records made so far (all stages, or none), `first` the parts of the first stage."""
        rule = self.floor_rule_of()
        parts = [first]
        for depth in range(1, len(work)):
            parts.append(rule.stage_parts(plan.levels[depth].count, work[depth], work[depth - 1]))
        plain = self.selection_floors(plan, parts, fuse=self.condition.model.fused_root)
        ready = None
        if self.either and plan.shape.delivery is not None:
            # terminal_delivery.variant: the merge root of a union is not a task of the ready delivery, no task is fused
            keep = len(plan.levels) - 1 if plan.shape.delivery == 'union' else len(plan.levels)
            tasks = plan.levels[keep - 1].count
            terminal = terms.ready_manifest(tasks, engine().model_physical.PHYSICAL)
            if len(work) >= keep:
                # the publishing tasks write their part and its fragment header: under the time form the PUTs of a
                # task do not depend on the size of its part (terms.ready_part_requests), so a part of no rows gives them
                e = engine()
                io = __import__('vivace.observation_exec.exchange_io', fromlist=['MULTIPART_PART_BYTES'])
                puts = terms.ready_part_requests(np.zeros(tasks), multipart_threshold=e.v5.MULTIPART_THRESHOLD_BYTES,
                                                 multipart_part_bytes=io.MULTIPART_PART_BYTES,
                                                 multipart_workers=io.MULTIPART_PART_WORKERS, constants=self.condition.constants)[0]
                publishing = dict(parts[keep - 1], units=rule.units_of(tasks, dict(work[keep - 1], put_objects=puts)))
                parts = [*parts[:keep - 1], publishing]
            ready = self.selection_floors(plan, parts, fuse=False, keep=keep, terminal=terminal)
        return plain, ready

    def _leaf_key(self, plan):
        """What the source-reading stage of a plan depends on within its layout: tree kind, the stage's signature
        (and those of its internal stages), and whether a stage follows."""
        return plan.shape.leaf_key

    def _evaluate_bounded(self, factor, *, prune, mode):
        """`evaluate` without the plans the selection cannot take.

        1. Every plan gets a floor of its compared latency from the work record of its first stage and its stage
           sizes (the stages above count as a dispatch and the fixed work of a task each); a join plan, whose stage
           arrays are made with it, gets the floor of all its stages.
        2. In the order of these floors a plan makes the work records of all its stages, which give a larger latency
           floor and a cost floor, and goes back in line with the larger floor (`candidates.in_floor_order`).
        3. The plans are evaluated in the order of the larger floors, a batch at a time; after each batch the rows are
           priced and the smallest compared latency is known.  A plan whose floor is above F times that latency has
           no row inside the bound and no fastest row, so the loop ends at the first such plan.  A plan `excluded` by
           its floors stops before its structural quantities, tier assignments, admission and price.

        `mode`: 'first_stage' uses the floors of step 1 throughout and 'latency' leaves the cost floor out (both exist
        to measure the steps apart); True applies all of them.  The rows are put back in the order `evaluate` makes them, so the
        selection reads the rows inside the bound exactly as it does after `evaluate`, with the same ties.
        """
        c = self.condition
        self.bound_mode = mode
        bounds = self.bounds = cd.Bounds(factor, costs=mode is True and c.select_options['objective'] == 'cost')
        items = []          # (floor, sequence, (kind, plan))
        sequence = 0
        for family in self.families:
            self.skipped['mixed_schedule'] += len(family.mixed) * len(family.members)
            if self.joined:
                began = time.perf_counter()
                merged.fill(self, family)       # the first stages of the family's layouts in one pass
                self.timers.add('query:joined_first_stages', began)
            for index in family.members:
                ev = self.evals[index]
                for shape in self._layout_shapes(family, index):
                    if shape.witness:
                        self.skipped['witness_round'] += 1
                        continue
                    sequence += 1
                    try:
                        began = time.perf_counter()
                        plan = self._levels(family, ev, shape)
                        # the floors read the record of the first stage, the stage sizes and the delivery: they are made
                        # once for the plans of a layout that have the same ones
                        leaf = self._leaf_key(plan)
                        key = ('floors', shape.delivery) + leaf
                        if key not in ev.cache:
                            if ('leaf_work',) + leaf not in ev.cache:      # (merged.fill has made most of the records)
                                self._costs(plan, part='leaf')
                            self.timers.add('query:enumeration_estimate', began)
                            began = time.perf_counter()
                            ev.cache[key] = self._floors(plan, [], self._leaf_record(plan, floor=True)[2])
                        floors = ev.cache[key]
                        self.timers.add('query:latency_floor', began)
                    except me.Unsupported as error:
                        self.skipped['unsupported:' + str(error)] += 1
                        continue
                    except Exception:
                        if self._dropped(plan, prune=prune):
                            continue
                        raise
                    plan.extra['floors'] = [f for f in floors if f is not None]
                    items.append((min(f[0] for f in plan.extra['floors']), sequence, ('general', plan)))
                try:
                    began = time.perf_counter()
                    for plan in exchange.candidates(self, family, index):
                        sequence += 1
                        try:
                            plan.extra['floors'] = [exchange.first_floor(self, plan)]
                            items.append((plan.extra['floors'][0][0], sequence, ('exchange', plan)))
                        except me.Unsupported as error:
                            self.skipped['unsupported:' + str(error)] += 1
                    self.timers.add('query:time_exchange', began)
                except me.Unsupported as error:
                    self.skipped['unsupported:' + str(error)] += 1
        # join plans of the condition's key-exchange contracts: their stage arrays are made with the plan
        began = time.perf_counter()
        setup, joined = join.candidates(self)
        for plan in joined:
            sequence += 1
            plan.extra['floors'] = [join.floors(setup, plan)]
            items.append((plan.extra['floors'][0][0], sequence, ('join', plan)))
        self.timers.add('query:join_stage_arrays', began)
        # the co-located plans, one task that reads both originals, are priced by the engine as a whole; they are in
        # line with the least time that task can take, so the engine is not asked for them when others are far faster
        if setup is not None and c.colocated:
            sequence += 1
            items.append((join.single_task_floor(setup, joined), sequence, ('co_located', None)))
        fresh = []

        def above(plan):
            """Whether the floors leave out every delivery of the plan (the rows priced since may do so by their cost)."""
            if mode == 'first_stage' or any(bounds.excluded(floors) is None for floors in plan.extra['floors']):
                return False
            self.census['plans_above_selection_bound'] += 1
            return True

        def step(kind, plan, general, routed, other):
            """One step of a plan of each kind, timed; None for a plan the model does not support."""
            try:
                if kind == 'general':
                    return general(plan, prune=prune)
                began = time.perf_counter()
                done = routed(self, plan) if kind == 'exchange' else other(plan)
                self.timers.add('query:time_exchange' if kind == 'exchange' else 'query:join_stage_arrays', began)
                return done
            except me.Unsupported as error:
                self.skipped['unsupported:' + str(error)] += 1
                return None

        def tighten(item):
            floor, _, (kind, plan) = item
            if kind == 'co_located':
                return floor
            if above(plan) or not step(kind, plan, self._work_records, exchange.work_records, lambda plan: True):
                return None
            return floor if mode == 'first_stage' else min(f[0] for f in plan.extra['floors'])

        def priced_join(plan):
            fresh.extend(join.priced(setup, plan))
            return True

        def evaluate(item):
            _, sequence, (kind, plan) = item
            if kind == 'co_located':
                began = time.perf_counter()
                plans, rows = join.co_located(setup)
                self.timers.add('query:join_co_located_engine', began)
                for plan in plans:
                    plan.extra['sequence'] = sequence
                self.plans.extend(plans)
                fresh.extend(rows)
                self.census['plans'] += len(plans)
                self.census['co_located_join:plans'] += len(plans)
                return bool(rows)
            done = not above(plan) and step(kind, plan, self._finish, exchange.finish, priced_join)
            if done:
                plan.extra['sequence'] = sequence
                self.plans.append(plan)
                self.census['plans'] += 1
                if kind != 'general':
                    self.census['exchange_plans' if kind == 'exchange' else 'join_plans'] += 1
            return bool(done)

        def price():
            found = []
            if self.pricing is not None and self.pricing.jobs:
                began = time.perf_counter()
                found = self.pricing.run()
                self.timers.add('query:v5_price', began)
            found = found + fresh
            del fresh[:]
            return found, (self.compared(found)[0] if found else []), [row.usd for row in found]
        rows, left = cd.in_floor_order(items, tighten, evaluate, price, bounds, first_batch=self.FIRST_BATCH)
        self.census['plans_above_latency_bound'] += left
        # the order `evaluate` makes plans and rows in (a row's plan was evaluated, so it has its sequence)
        self.plans.sort(key=lambda plan: plan.extra['sequence'])
        self.rows.extend(sorted(rows, key=lambda row: row.plan.extra['sequence']))
        return self.plans

    def _dropped(self, plan, *, prune):
        """Whether `evaluate` drops the plan for its structural quantities (a stage that fits no tier), counted.

        `evaluate` makes the structural quantities of a plan before its enumeration estimate, so the estimate of a
        plan it drops there is never made.  Here the estimate comes first: when it cannot be made for such a plan
        (an estimate the registration model holds no entry for), the plan is dropped as `evaluate` drops it, and the
        error stands for every other plan.
        """
        if not prune:
            return False
        try:
            feasible = self._quantities(plan, prune=prune)
        except Exception:      # noqa: BLE001 - the first error is the one to report
            return False
        if feasible:
            return False
        self.census['plans_without_fitting_tier'] += 1
        return True

    def _work_records(self, plan, *, prune):
        """The work records of the stages above the source-reading one, and with them the floors of each delivery of
        the plan.  They need the enumeration estimate only.  Returns whether the plan stays in line."""
        try:
            began = time.perf_counter()
            self._costs(plan)               # (the source-reading stage is kept with the layout)
            self.timers.add('query:enumeration_estimate', began)
            began = time.perf_counter()
            work, root_output = self._work(plan)
            self.timers.add('query:v5_work', began)
        except me.Unsupported:
            raise
        except Exception:
            if self._dropped(plan, prune=prune):
                return False
            raise
        plain = ready = None
        if self.bound_mode != 'first_stage':
            began = time.perf_counter()
            plain, ready = self._floors(plan, work, self._leaf_record(plan, floor=True)[2])
            plan.extra['floors'] = [f for f in (plain, ready) if f is not None]
            self.timers.add('query:latency_floor', began)
        plan.extra['records'] = work, root_output, plain, ready
        return True

    def _finish(self, plan, *, prune):
        """The rows of a plan the floors of its stages have not left out: a delivery `excluded` by its floors gets
        none.  Returns whether the plan reached its admission."""
        work, root_output, plain, ready = plan.extra.pop('records')
        want_plain = want_ready = True
        if self.bound_mode != 'first_stage':
            want_plain, want_ready = self.excluded(plain) is None, ready is not None and self.excluded(ready) is None
        began = time.perf_counter()
        feasible = self._quantities(plan, prune=prune)
        self.timers.add('query:structural_quantities', began)
        if not feasible:
            self.census['plans_without_fitting_tier'] += 1
            return False
        admitted, ready, ready_admitted = self._admit(plan, ready=want_ready)
        if not want_plain:
            admitted = admitted[:0]
        if len(admitted) or len(ready_admitted):
            began = time.perf_counter()
            self._price(plan, work, root_output, admitted, ready, ready_admitted)
            self.timers.add('query:v5_work', began)
        return True

    # ------------------------------------------------------------ the plan loop

    def evaluate(self, *, prune=True, bound=False):
        """Every (layout, shape): structural quantities, then estimate, tiers, admission and price.

        With `bound`, the plans the selection cannot take are not evaluated (`_evaluate_bounded`); the selection is
        the same, and the rows and the census describe the plans that were evaluated.
        """
        factor = self.bound_factor() if bound else None
        if factor is not None:
            return self._evaluate_bounded(factor, prune=prune, mode=bound)
        for family in self.families:
            self.skipped['mixed_schedule'] += len(family.mixed) * len(family.members)
            for index in family.members:
                ev = self.evals[index]
                for shape in self._layout_shapes(family, index):
                    if shape.witness:
                        # a witness round is a second graph; the selection path prices one graph
                        self.skipped['witness_round'] += 1
                        continue
                    try:
                        began = time.perf_counter()
                        plan = self._levels(family, ev, shape)
                        feasible = self._quantities(plan, prune=prune)
                        self.timers.add('query:structural_quantities', began)
                        if not feasible:
                            self.census['plans_without_fitting_tier'] += 1
                            continue
                        began = time.perf_counter()
                        self._costs(plan)
                        self.timers.add('query:enumeration_estimate', began)
                        found = self._rows(plan)
                    except me.Unsupported as error:
                        self.skipped['unsupported:' + str(error)] += 1
                        continue
                    self.plans.append(plan)
                    self.census['plans'] += 1
                    self.rows.extend(found)
                # time exchange plans of the layout (one producer per tile, one reducer per time slice)
                try:
                    began = time.perf_counter()
                    plans, found = exchange.evaluate(self, family, index, prune=prune)
                    self.timers.add('query:time_exchange', began)
                except me.Unsupported as error:
                    self.skipped['unsupported:' + str(error)] += 1
                    continue
                self.plans.extend(plans)
                self.census['plans'] += len(plans)
                self.census['exchange_plans'] += len(plans)
                self.rows.extend(found)
        # the prices of every collected plan, in the order the plans were evaluated
        if self.pricing is not None:
            began = time.perf_counter()
            self.rows.extend(self.pricing.run())
            self.timers.add('query:v5_price', began)
        # join plans of the condition's key-exchange contracts (range exchange, broadcast, co-located task)
        plans, found = join.evaluate(self, prune=prune)
        self.plans.extend(plans)
        self.rows.extend(found)
        return self.plans

    def _layout_shapes(self, family, index):
        """The family's plan shapes as they apply to one layout.

        A bundle tree (`read_bundle_N`: runs of N tiles, one task each) exists for a layout
        with more than N tiles; with N tiles or fewer the bundle of every tile is the
        `read_all` tree.  The stages of a bundle plan do not depend on N, so the bundle
        shapes derived on the representative are applied with every size the layout has.
        """
        from dataclasses import replace as clone
        layout = self.condition.layouts[index]
        count = len(layout.spec.tiles)
        bundles = [s for s in family.shapes if s.kind.startswith('read_bundle_')]
        if not bundles:
            return family.shapes
        template = bundles[0].kind
        found = [s for s in family.shapes if not s.kind.startswith('read_bundle_')]
        for size in sorted({n for n in layout.options.get('read_bundle_sizes', ()) if 1 < n < count}):
            for shape in bundles:
                if shape.kind == template:
                    found.append(clone(shape, kind=f'read_bundle_{size}', index=shape.index + 1000 * size))
        return found

    # ------------------------------------------------------------ selection

    def old_estimate(self, row):
        """(predicted_seconds, predicted_total_usd) of the enumeration estimate for a row's tiers.

        Selection only uses it to order candidates whose v5 price is equal.  Node seconds
        come from the stage arrays; the stage-wave schedule, the control cost and the wave
        counts are the engine's own functions on that ledger.
        """
        e = engine()
        model = self.condition.model
        plan, v = row.plan, row.variant
        nodes = []
        routed = plan.extra.get('exchange')
        order = (_postorder(plan.levels) if routed is None else
                 [(d, i) for d, level in enumerate(plan.levels) for i in range(level.count)])
        for depth, index in order:
            cost = plan.cost[depth]
            tier = float(plan.variants.tiers[depth][v, index])
            cpu, io = float(cost.cpu[index]), float(cost.io[index])
            scaled = cpu * (5120 / tier) ** model.cpu_scaling_alpha
            # a repriced node (a tier variant, or an exchange producer) holds its I/O as (cpu + io) - cpu
            exact = row.label == 'minimum_fit' and not cost.extra.get('repriced')
            seconds = (io if exact else (cpu + io) - cpu) + scaled
            nodes.append(dict(node_id=plan.levels[depth].names[index], predicted_seconds=seconds, memory_mb=int(tier)))
        groups = [sorted(level.names) for level in plan.levels]
        compute = sum(n['predicted_seconds'] * n['memory_mb'] / 1024 for n in nodes)
        result = dict(invocations=nodes, predicted_compute_gb_seconds=compute,
                      predicted_total_usd=compute * model.compute_gb_second_usd + len(nodes) * model.invocation_usd)
        result = e.latency.price_stages(result, groups, model, aliases=0 if routed is None else routed.count)
        result = e.cost.add_control_cost(result, model)
        axis = __import__('vivace.observation_exec.axis_cost', fromlist=['ALPHA'])
        if axis.enabled(self.condition.layouts[plan.layout].sources):
            # axis_cost.add_fixed_cost: additive task-boundary and stage-transition scenario
            by_name = {n['node_id']: n for n in nodes}
            waves = e.wave_pricing.stage_wave_counts(groups, by_name, model,
                                                     dispatch=result.get('forecast_dispatch', 'invoke'))
            tiers = {n['node_id']: n['memory_mb'] for n in nodes}
            wall = axis.ALPHA * sum(waves) + axis.BETA * (len(groups) - 1)
            extra = (axis.ALPHA * sum(t / 1024 for t in tiers.values())
                     + axis.BETA * sum(max(tiers[n] for n in group) / 1024 for group in groups[1:]))
            result = {**result, 'predicted_seconds': result['predicted_seconds'] + wall,
                      'predicted_compute_gb_seconds': result['predicted_compute_gb_seconds'] + extra,
                      'predicted_total_usd': result.get('predicted_task_usd', result['predicted_total_usd'])
                      + extra * model.compute_gb_second_usd}
            result = e.cost.add_control_cost(result, model)
        return result['predicted_seconds'], result['predicted_total_usd']

    def select(self, *, tolerance=1e-9):
        """The v5 objective on the priced rows (planner_v5.model.choose), ties as the engine breaks them."""
        c = self.condition
        options = c.select_options
        began = time.perf_counter()
        rows = self.rows
        self.selected, self.report = None, dict(feasible=len(rows))
        if not rows:
            self.timers.add('query:selection', began)
            return None
        usd = np.array([r.usd for r in rows])
        objective = options['objective']
        # the latency the candidates are compared on runs to the result table from the arrival of the query: with
        # the client values of the profile it holds the graph preparation time of each candidate (preparation.py);
        # a row keeps its execution forecast, and the forecast cost does not hold client time
        client = c.extra.get('client')
        seconds, prepared = compared_seconds(c, rows)
        fastest = seconds.min()
        report = dict(feasible=len(rows), minimum_seconds=float(fastest), minimum_usd=float(usd.min()))
        if objective == 'cost':
            factor = options.get('latency_bound_factor')
            cap = fastest * factor if factor else np.inf
            pool = np.flatnonzero(seconds <= cap * (1 + tolerance))
            tied = pool[usd[pool] <= usd[pool].min() * (1 + tolerance)]
            tied = tied[seconds[tied] <= seconds[tied].min() * (1 + tolerance)]
            report.update(latency_cap=float(cap), within_bound=len(pool))
        elif objective == 'latency':
            tied = np.flatnonzero(seconds <= fastest * (1 + tolerance))
            tied = tied[usd[tied] <= usd[tied].min() * (1 + tolerance)]
        else:
            raise me.Unsupported('objective outside this slice: ' + str(objective))
        finalists = [rows[i] for i in tied]
        report['finalists'] = len(finalists)
        chosen = finalists[0]
        exchanged = [r for r in finalists if r.plan.extra.get('join') is not None]
        if len(finalists) > 1 and exchanged:
            # a key-exchange row carries no enumeration tie (model.select_v5: tie = ()), which orders before
            # every other row; equal rows are then ordered by the plan fingerprint and the pool position
            if len({r.plan.extra['ownership'] for r in exchanged}) > 1:
                exchanged.sort(key=lambda r: join.fingerprint(self, r))
            chosen = exchanged[0]
            report['tie_break'] = dict(key_exchange_rows=len(exchanged))
        elif len(finalists) > 1:
            from .materialize import build_plan
            scored = []
            for row in finalists:
                if row.plan.extra.get('colocated') is not None:
                    old_seconds, old_usd = row.detail['tie']      # the engine's own row of a co-located task
                else:
                    old_seconds, old_usd = self.old_estimate(row)
                    row.detail = dict(tie=(old_seconds, old_usd))
                scored.append((old_usd, old_seconds) if objective == 'cost' else (old_seconds, old_usd))
            first = min(s[0] for s in scored)
            keep = [i for i, s in enumerate(scored) if s[0] <= first * (1 + tolerance)]
            second = min(scored[i][1] for i in keep)
            keep = [i for i in keep if scored[i][1] <= second * (1 + tolerance)]
            if len(keep) > 1:
                # equal tie tuples are ordered by the plan fingerprint
                def fingerprint(i):
                    row = finalists[i]
                    if row.plan.extra.get('colocated') is not None:
                        return row.plan.extra['fingerprint']
                    if row.plan.extra.get('exchange') is not None:
                        return exchange.engine_plan(self, row.plan)[0].fingerprint
                    layout = c.layouts[row.plan.layout]
                    row.detail['plan'] = build_plan(layout.spec, row.plan.shape,
                                                    read_bundle_sizes=layout.options.get('read_bundle_sizes', ()))
                    return row.detail['plan'].fingerprint
                keep.sort(key=fingerprint)
            chosen = finalists[keep[0]]
            report['tie_break'] = dict(old_estimate_groups=len(set(scored)), fingerprint_ties=len(keep))
        if prepared is not None:
            report['preparation_seconds'] = float(preparation.seconds(client, chosen.plan))
            report['execution_seconds'] = float(chosen.seconds)
        self.selected, self.report = chosen, report
        self.timers.add('query:selection', began)
        return chosen

    def materialize(self):
        """Reconstruct the selected execution plan with the profile and options used to estimate it."""
        candidate = self._materialize()
        if candidate is None:
            return None
        reader = dict(self.condition.extra.get('reader') or {})
        store = getattr(self, 'store', None)
        if store is not None and 'footer_tail_bytes' not in reader and 'footer_lengths' not in reader:
            execution = candidate.execution or {}
            inputs = (execution.get('exchange_time') or {}).get('sources', candidate.sources)
            sources = list(inputs.values())
            join = execution.get('key_exchange')
            if join:
                sources.append(join['right_source'])
            lengths = store.footer_lengths(sources)
            if lengths:
                reader['footer_lengths'] = lengths
            if self.condition.extra.get('planned_reads', False):
                from .reads import planned
                reads = planned(self, self.selected)
                if reads:
                    reader['reads'] = reads
            if join and self.condition.extra.get('overlap_footer', False):
                from .read_ahead import attach
                attach(reader, store, join)
        if reader or self.condition.extra.get("client_submit", False):
            from dataclasses import replace
            execution = dict(candidate.execution or {})
            if reader:
                execution['reader'] = reader
            if self.condition.extra.get("client_submit", False):
                execution['client_submit'] = True
            candidate = replace(candidate, execution=execution)
        return candidate

    def _materialize(self):
        """The selected plan as engine objects."""
        from . import materialize
        began = time.perf_counter()
        row = self.selected
        c = self.condition
        if row.plan.layout >= 0 and c.layouts[row.plan.layout].origin is not None:
            # a generated layout carries no snapshot digest until its plan is selected
            from . import layouts as layout_module
            c.layouts[row.plan.layout] = layout_module.seal(c.layouts[row.plan.layout], selected=True)
        if row.plan.extra.get('join') is not None or row.plan.extra.get('colocated') is not None:
            candidate = join.engine_candidate(self, row)
            self.timers.add('query:materialize_selected', began)
            return candidate
        if row.plan.extra.get('exchange') is not None:
            candidate = exchange.engine_candidate(self, row)
            self.timers.add('query:materialize_selected', began)
            return candidate
        layout = c.layouts[row.plan.layout]
        sizes = layout.options.get('read_bundle_sizes', ())
        plan = ((row.detail or {}).get('plan') or row.plan.extra.get('engine_plan')
                or materialize.build_plan(layout.spec, row.plan.shape, read_bundle_sizes=sizes))
        comp = materialize.compilation(c.query, layout.spec, plan, analysis=row.plan.family.compilation.analysis,
                                       read_bundle_sizes=sizes)
        tiers = {row.plan.levels[d].names[i]: int(row.plan.variants.tiers[d][row.variant, i])
                 for d, i in _postorder(row.plan.levels)}
        name, execution = layout.name, {}
        if row.delivery == 'ready_union':
            # terminal_delivery.variant: the merge root of a union is not a task; the client materializes
            if row.plan.shape.delivery == 'union':
                tiers.pop(plan.node)
            name = layout.name + '/ready_union'
            execution = dict(terminal_delivery='ready_union', runtime_options=dict(root_continuation=False))
        contracts = {}
        for rule in self.struct_rules.values():
            declared = getattr(rule, 'declared_contract', None)
            if declared:
                contracts[declared['dataset']] = declared['sha256']
        ev = self.evals[row.plan.layout]
        if ev.table is None:
            # per-object contracts: the declared widths the admission of this plan used are those of
            # the inputs that hold rows (structural_memory.declared_width_contracts)
            internal = 0 if row.plan.shape.internal is not None else None
            rule = self._struct_rule(row.plan, 0, ev, internal=internal)
            entry = self._contracts(row.plan, 0, ev, internal=internal)
            for declared, n in zip(entry['declared'], self._object_rows(ev, rule)):
                if declared and n > 0:
                    contracts[declared['dataset']] = declared['sha256']
        candidate = materialize.candidate(name, comp, layout.sources, plan, tiers, model=c.model,
                                          execution=execution, declared_width_contracts=contracts)
        self.timers.add('query:materialize_selected', began)
        return candidate

    def plan(self, *, prune=True, bound=None):
        """Per-query planning; returns the selected candidate (engine objects) or None.

        `bound` (default: as `prune`): leave out the plans the selection cannot take (`_evaluate_bounded`).
        `plan(bound=False)` evaluates every plan and makes every row the selection could compare; scripts that read
        the rows, the census or the report of a planning ask for it.
        """
        self.grid()
        self.derive_shapes()
        self.begin()
        self.evaluate(prune=prune, bound=prune if bound is None else bound)
        if self.select() is None:
            return None
        return self.materialize()


def compared_seconds(condition, rows):
    """The latency the selection compares candidates on: the forecast of each row and the graph preparation time
    of its plan under the client values of the profile (preparation.py).  Returns (seconds, preparation or None);
    the selection and the latency bound of the plan loop read the same values."""
    seconds = np.array([r.seconds for r in rows])
    client = condition.extra.get('client')
    prepared = None
    if client and any(client.get(name) for name in preparation.VALUES):
        prepared = np.array([preparation.seconds(client, r.plan) for r in rows])
        seconds = seconds + prepared
    return seconds, prepared


def _child_starts(below, level):
    """First child (index into `below`) of each node of `level`; children are contiguous."""
    if level.child_starts is not None:
        return level.child_starts
    if level.count == 1:
        return np.zeros(1, dtype=np.int64)
    raise me.Unsupported('non-contiguous children')


def _blend(cost, mask, other):
    """`cost` with the nodes at `mask` taken from `other` (both per node of one level)."""
    def pick(a, b):
        if isinstance(a, np.ndarray) and a.shape[:1] == mask.shape and isinstance(b, np.ndarray) and b.shape == a.shape:
            return np.where(mask, b, a)
        return a
    return me.StageCost(rows=pick(cost.rows, other.rows), bytes=pick(cost.bytes, other.bytes),
                        support=pick(cost.support, other.support), memory=pick(cost.memory, other.memory),
                        resident=pick(cost.resident, other.resident), envelope=None,
                        cpu=pick(cost.cpu, other.cpu), io=pick(cost.io, other.io),
                        kernel=tuple(pick(a + np.zeros_like(cost.rows), b + np.zeros_like(cost.rows))
                                     for a, b in zip(cost.kernel, other.kernel)),
                        source_read_bytes=pick(cost.source_read_bytes, other.source_read_bytes),
                        source_gets=pick(cost.source_gets, other.source_gets),
                        decoded=pick(cost.decoded + np.zeros_like(cost.rows), other.decoded + np.zeros_like(cost.rows)),
                        serialized=pick(cost.serialized + np.zeros_like(cost.rows),
                                        other.serialized + np.zeros_like(cost.rows)),
                        kernel_input_rows=pick(cost.kernel_input_rows, other.kernel_input_rows),
                        task_cpu=pick(cost.task_cpu, other.task_cpu),
                        source_object_cpu=pick(cost.source_object_cpu, other.source_object_cpu),
                        extra={**cost.extra,
                               **{k: pick(cost.extra[k], other.extra[k]) for k in cost.extra
                                  if k in other.extra and isinstance(cost.extra[k], np.ndarray)},
                               'plain_nodes': mask})


def _take(cost, order):
    """A StageCost reordered from tile order to a level's node order."""
    if len(order) == len(cost.rows) and (order == np.arange(len(order))).all():
        return cost
    pick = lambda v: v[order] if isinstance(v, np.ndarray) and v.shape[:1] == cost.rows.shape else v
    return me.StageCost(rows=pick(cost.rows), bytes=pick(cost.bytes), support=pick(cost.support),
                        memory=pick(cost.memory), resident=pick(cost.resident), envelope=None,
                        cpu=pick(cost.cpu), io=pick(cost.io), kernel=tuple(pick(k) for k in cost.kernel),
                        source_read_bytes=pick(cost.source_read_bytes), source_gets=pick(cost.source_gets),
                        decoded=pick(cost.decoded), serialized=pick(cost.serialized),
                        kernel_input_rows=pick(cost.kernel_input_rows), task_cpu=pick(cost.task_cpu),
                        source_object_cpu=pick(cost.source_object_cpu),
                        extra={k: pick(v) for k, v in cost.extra.items()})


def _postorder(levels):
    """(level, index) of every node in the engine's ledger order (children before their parent)."""
    out = []

    def visit(depth, index):
        if depth:
            starts = _child_starts(levels[depth - 1], levels[depth])
            stop = starts[index + 1] if index + 1 < len(starts) else levels[depth - 1].count
            for child in range(int(starts[index]), int(stop)):
                visit(depth - 1, child)
        out.append((depth, index))
    visit(len(levels) - 1, 0)
    return out
