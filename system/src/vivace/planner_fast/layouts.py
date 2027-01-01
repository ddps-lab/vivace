"""Candidate layouts of a query, generated from the file catalog.

The existing planner receives its candidate layouts ready-made.  Here they are
generated: registration stores what depends on the files only (a *layout source*
per registered source set), and a query adds its time window.

Three kinds of source set occur in D1, and a fourth in D2 (SpotLake):

  ordinary         one original object: `raw` (one tile over the window), key ranges at
                   footer cuts (`key_ranges.footer_equi_cuts`), key ranges at the cuts of
                   an earlier key scan (manifest and range statistics on disk), and the
                   time refinement of each (`time_tiling.window_cuts`)
  physical_copies  layouts over rewritten copies; their bindings are stored as registered
  join             key-exchange contracts of two originals: one contract document, footer
                   range manifests per side, and the enumeration of (left ranges, right
                   ranges, time parts, exchange kind)
  monthly          the monthly interval files of one provider over one window (D2): `T/monthly`
                   (one tile per file), `K/<cut rule>/<N>` (key ranges cut over the pooled row
                   groups of the files, each range read from every file), and the window-wide
                   time refinement of each

What is enumerated is decided in `RULES` only.

A generated layout is *unsealed*: its tiles and source records are complete, but no
snapshot digest is computed (the digest serializes every source record with the
object's footer index, which costs seconds for a thousand tiles).  `seal` computes
the digest of one layout; the planner calls it for the layout of the selected plan.
"""
from dataclasses import dataclass, field, replace
from datetime import timedelta
from fractions import Fraction
from hashlib import sha256
import json

from .engine import engine
from .record_text import Texts
from .inputs import Condition, JoinInput, LayoutInput


@dataclass(frozen=True)
class Rules:
    """The enumeration rules of the candidate layouts (one place to widen or narrow the search)."""
    # Key partitions of one original.  The file record references one histogram document: the range
    # statistics of the object's finest key ranges, with the range manifest they were made for.  A key
    # partition is those ranges (`declared_ranges`) or the ranges merged with their neighbours into
    # `declared_merged` ranges, with the statistics merged from the same document (`merged_ranges`); the
    # whole object is the partition of one range.  No file is read for a merged partition.
    declared_ranges: bool = True
    declared_merged: tuple = (32, 16, 8, 4, 2)
    # An object without a histogram document gets footer cuts at these range counts instead (row-group
    # boundaries, footer statistics only).
    key_partitions: tuple = (2, 4, 8, 16, 32, 64)
    time_parts: tuple = (4, 16)                          # time refinements of every base layout
    # Slices of a time exchange over a base layout: the powers of two up to 64, all priced, for every kind
    # of object.  A count whose reducers fit no memory tier drops out at admission.
    exchange_time_parts: tuple = (2, 4, 8, 16, 32, 64)
    join_left: tuple = (2, 4, 8, 16, 32, 64)             # producer ranges of a range exchange
    join_right: tuple = (2, 4, 8, 16, 32, 64)            # key ranges of a range exchange
    # The key ranges of a join divide the join key.  Its registered statistic is the join-key sketch of
    # the left original (source statistics sidecar: equal-depth buckets of the join key with the rows of
    # both originals and the join-pair upper count per bucket).  The cuts are bucket boundaries chosen so
    # that every range gets the same weight: `inputs` (rows of both originals) or `work` (those rows plus
    # the join pairs).  The sketch of the whole object is used: a key task reads its range over all time.
    # Footer cuts of the right original are used when no sketch was registered.
    join_sketch_weights: tuple = ('inputs', 'work')
    join_time_parts: tuple = (2, 4, 8, 16, 32, 64)       # time tasks of a temporal range exchange
    join_time_min_left: int = 16                         # time tasks are enumerated from this many producers
    join_time_min_right: int = 32                        # ... and this many key ranges
    broadcast_right: int = 2                             # right manifest listed with a broadcast contract
    copy_bundle_sizes: tuple = (4, 12, 16)               # files one task reads in a layout over physical copies
    monthly_key_partitions: tuple = (2, 4, 8, 16)        # requested key ranges over the monthly files of a window
    monthly_time_parts: tuple = (4, 16)                  # window-wide time refinements of a layout over monthly files
    monthly_bundle_sizes: tuple = (4, 12, 16)            # tiles one task reads in a layout over monthly files
    # Key-cut rules of the layouts over monthly files, by name (KEY_CUT_RULES).  A rule is used for a
    # source set when its footer indexes, range manifests and declared statistics were registered: a set
    # registered with the indexes of the first rule only gets the layouts of that rule.
    key_cut_rules: tuple = ('leading', 'extended_prefix')

    def monthly_options(self, refined):
        """Generator options of one layout over monthly files (the D2 driver's options, per layout)."""
        options = dict(read_bundle_sizes=self.monthly_bundle_sizes, time_parts=(1,), expand_time_parts=False,
                       exchange_time_parts=() if refined else self.exchange_time_parts)
        if refined:
            options['single_task'] = False       # the single-task plan belongs to the layout as given
        return options

    def options(self, refined, *, copies=False):
        """Generator options of one layout (what the existing driver passes with it)."""
        return dict(observer_mode='finite', read_bundle_sizes=self.copy_bundle_sizes if copies else (),
                    time_parts=(1,), expand_time_parts=False,
                    exchange_time_parts=() if refined else self.exchange_time_parts, single_task=True)


RULES = Rules()
UNSEALED = 'unsealed'
# cut rule name -> the row-group key bound it cuts on (key_ranges.PREFIX_RULES): `leading` bounds a row
# group by its leading key column, `extended_prefix` extends the bound to the next column while the
# earlier ones are constant inside the group (planner_v5.key_owner_rules)
KEY_CUT_RULES = dict(leading='leading', extended_prefix='constant_prefix')


def saved_json_sha(value):
    """Compute the digest of a serialized manifest."""
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False,
                      default=str) + '\n').encode()
    return sha256(raw).hexdigest()


def saved_json_bytes(value):
    """A manifest as bytes in the saved form (`saved_json_sha` is the digest of these bytes)."""
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False,
                       default=str) + '\n').encode()


def manifest_writer(directory):
    """manifest -> reference, writing the manifest under `directory` (one file per digest).

    A source record names its range manifest by path and SHA-256, and the engine reads the
    file through that reference.  A registration that computes the manifests from the
    footer keeps them next to the catalog.
    """
    from pathlib import Path
    directory = Path(directory)

    def write(manifest):
        raw = saved_json_bytes(manifest)
        digest = sha256(raw).hexdigest()
        path = directory / (digest + '.json')
        if not path.is_file():
            directory.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        return dict(path=str(path), sha256=digest)
    return write


def document_writer(directory):
    """document -> reference, writing it as gzip JSON under `directory` (one file per digest of its bytes).

    The engine reads a statistics document through a reference of path and SHA-256 of the
    file bytes; the gzip header carries no time, so equal documents give equal files.
    """
    import gzip
    from pathlib import Path
    directory = Path(directory)

    def write(document):
        raw = gzip.compress(saved_json_bytes(document), mtime=0)
        digest = sha256(raw).hexdigest()
        path = directory / (digest + '.json.gz')
        if not path.is_file():
            directory.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        return dict(path=str(path), sha256=digest)
    return write


def merge_statistics(parts, whole=None):
    """The range statistics of the union of key-disjoint ranges of one object (axis_statistics entries).

    Exact sums: `rows`; `keys` (the ranges hold different keys, so their distinct keys add);
    the per-bin counts of `starts` and `ends`.  The group count is the number of distinct
    declared `group_values` when every range declares them; without them it is the largest
    range's count when no range has more than one group (a constant group), else the sum
    capped by the rows, an upper bound.  `endpoints` holds distinct instants per bin (count,
    grouped count), which do not add: an instant present in two ranges is one instant of
    their union.  The merged value is the sum over the ranges, capped per bin by the count
    of the whole object (`whole`, the document's entry for the object) - both are upper
    bounds of the distinct instants of the union.
    """
    first = parts[0]
    rows = sum(p['rows'] for p in parts)

    def add(name, width):
        total = {}
        for p in parts:
            for row in p[name]:
                counts = total.setdefault((row[0], row[1]), [0] * width)
                for i in range(width):
                    counts[i] += row[2 + i]
        return [[lo, hi, *counts] for (lo, hi), counts in sorted(total.items())]

    out = {k: v for k, v in first.items() if k.endswith('_basis') or k in ('schema', 'object_sha256')}
    if any(p.get('endpoint_count_basis') != first.get('endpoint_count_basis') for p in parts):
        raise ValueError('Range statistics with different endpoint count bases cannot be merged')
    if all('group_values' in p for p in parts):
        values = sorted({json.dumps(v, sort_keys=True): v for p in parts for v in p['group_values']}.items())
        out['group_values'] = [v for _, v in values]
        groups = len(values)
    elif all(p['groups'] <= 1 for p in parts):
        groups = max(p['groups'] for p in parts)
    else:
        groups = min(rows, sum(p['groups'] for p in parts))
    endpoints = add('endpoints', 2)
    if whole is not None and whole.get('endpoints'):
        limit = {(row[0], row[1]): row[2:4] for row in whole['endpoints']}
        if all((lo, hi) in limit for lo, hi, _, _ in endpoints):
            endpoints = [[lo, hi, min(count, limit[(lo, hi)][0]), min(grouped, limit[(lo, hi)][1])]
                         for lo, hi, count, grouped in endpoints]
    out.update(rows=rows, keys=sum(p['keys'] for p in parts), groups=groups, starts=add('starts', 1),
               ends=add('ends', 1), endpoints=endpoints)
    return out


def merged_ranges(manifest, statistics, footer, parts, *, origin=None):
    """The declared key ranges of an object merged into `parts` runs of neighbours: (range manifest, statistics).

    `manifest` is the range manifest a file record references and `statistics` the range
    statistics document made for it (one entry per range); `footer` is the footer index.
    Range i of the result holds the consecutive declared ranges [bounds[i], bounds[i+1]) with
    bounds[i] = round(i * ranges / parts).  The merged manifest entry keeps the outer key
    bounds, adds the rows (exact where the declared rows are), lists the union of the row
    groups and takes the decode and byte upper counts of those groups from the footer; the
    statistics entry is `merge_statistics` of the members.  Returns None when the document
    has no more than `parts` ranges.  The statistics document refers to the merged manifest
    by digest: the caller sets `range_manifest_sha256` after writing the manifest.
    """
    ranges = manifest['ranges']
    count = len(ranges)
    if parts < 2 or parts >= count:
        return None
    token = lambda key_range: json.dumps({k: key_range.get(k) for k in ('columns', 'lo', 'hi')}, sort_keys=True)
    declared = {token(entry['key_range']): entry['statistics'] for entry in statistics['ranges']}
    groups = {group['index']: group for group in footer['row_groups']}
    bounds = [round(i * count / parts) for i in range(parts + 1)]
    entries, merged = [], []
    for a, b in zip(bounds, bounds[1:]):
        members = ranges[a:b]
        key_range = dict(columns=list(members[0]['key_range']['columns']), lo=members[0]['key_range']['lo'],
                         hi=members[-1]['key_range']['hi'])
        listed = sorted({index for member in members for index in member['row_groups']})
        entry = dict(key_range=key_range, rows=sum(member['rows'] for member in members), row_groups=listed,
                     decoded_row_upper=sum(groups[i]['rows'] for i in listed),
                     compressed_bytes_estimate=sum(groups[i]['compressed_bytes'] for i in listed),
                     uncompressed_bytes_estimate=sum(groups[i]['uncompressed_bytes'] for i in listed))
        if not all(member.get('rows_exact', True) for member in members):
            entry.update(rows_exact=False, rows_upper=sum(member.get('rows_upper', member['rows']) for member in members))
        entries.append(entry)
        merged.append(dict(key_range=key_range, statistics=merge_statistics(
            [declared[token(m['key_range'])] for m in members], statistics.get('whole'))))
    kept = ('kind', 'object', 'key_columns', 'rows', 'coverage', 'bytes_estimate_scope', 'row_count_verification',
            'row_count_basis', 'footer_key_bounds_sha256', 'prefix_rule')
    origin = dict(origin or {}, rule='neighbouring declared ranges merged', declared_ranges=count, ranges=parts)
    new_manifest = {**{k: manifest[k] for k in kept if k in manifest},
                    'cuts': [manifest['cuts'][b - 1] for b in bounds[1:-1]], 'ranges': entries, 'derived_from': origin}
    new_statistics = {**{k: v for k, v in statistics.items() if k not in ('ranges', 'range_manifest_sha256')},
                      'ranges': merged, 'derived_from': origin}
    return new_manifest, new_statistics


def statistics_locator(directory, *, memo=None):
    """record -> reference of the declared range statistics of one object, key-range manifest and column binding.

    The statistics documents of a dataset are stored under `directory/<dataset>/` by the digest
    of (object SHA-256, range manifest SHA-256, column binding), the naming of the scan that
    made them.  Returns None when no document exists for the record.  The reference holds the
    document's own SHA-256, so the file is read once here.
    """
    from pathlib import Path
    axis = __import__('vivace.observation_exec.axis_statistics', fromlist=['_binding'])
    directory = Path(directory)
    memo = {} if memo is None else memo

    def locate(record):
        body = dict(source=record['sha256'], manifest=record['key_range_manifest']['sha256'],
                    binding=axis._binding(record))
        token = sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()
        path = directory / record['dataset'] / (token + '.json.gz')
        if path not in memo:
            memo[path] = (dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())
                          if path.is_file() else None)
        return memo[path]
    return locate


def digest_of(spec, sources):
    """The snapshot digest of a layout: its source records and its definition."""
    e = engine()
    return sha256(Texts().text({'sources': sources, 'layout': e.serde.encode(replace(spec, snapshot='reference-v1'))}
                               ).encode()).hexdigest()


def _seconds(record, text):
    to_utc = __import__('vivace.observation_exec.native', fromlist=['to_utc']).to_utc
    delta = to_utc(text) - to_utc(record['epoch'])
    return Fraction(delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds, 1_000_000)


# ------------------------------------------------------------------ ordinary: one original object

def ordinary_source(record, footer, references, scans, *, rules=RULES, manifests=None, statistics=None):
    """Registration record of one original object.

    `record` is the file record (location, size, digests, column binding, storage
    descriptor reference), `footer` its footer index.  The range manifest of each footer
    cut is either looked up in `references` (saved manifests by digest: the layouts then
    name the same files as an archived pool) or, with `references=None`, written by
    `manifests` (`manifest_writer`).  `scans` lists (manifest reference, statistics
    reference) pairs of earlier key scans; a registration by rule passes none, and the
    one pair the file record itself references is then used (`rules.declared_ranges`),
    followed by its ranges merged with their neighbours (`rules.declared_merged`), whose
    manifests and statistics documents `manifests` and `statistics` (`document_writer`) write.
    Those are then the key partitions of the object; footer cuts are made by rule only for
    an object whose record references no such document (`source['key_partitions']` says which).
    """
    e = engine()
    kr = e.key_ranges
    reference_of = __import__('vivace.observation_exec.storage_pricing', fromlist=['_reference'])._reference
    origin = 'archive' if references is not None or scans else 'footer_cuts'
    if references is None and not scans and rules.declared_ranges:
        own = (record.get('key_range_manifest'), record.get('range_statistics'))
        if all(own):
            origin = 'declared_histogram'
            scans = [own]
            if rules.declared_merged and manifests is not None and statistics is not None:
                declared = (reference_of(own[0])[1], reference_of(own[1])[1])
                derived = dict(range_manifest_sha256=own[0]['sha256'], range_statistics_sha256=own[1]['sha256'])
                for parts in rules.declared_merged:
                    made = merged_ranges(*declared, footer, parts, origin=derived)
                    if made is None:
                        continue
                    merged_manifest = made[0]
                    if 'footer_key_bounds_sha256' in declared[0]:
                        # the declared manifest was made from the footer (row counts of a range that shares a
                        # row group are upper counts): the footer gives the merged ranges the same way
                        merged_manifest = kr.footer_range_manifest(footer, merged_manifest['cuts'],
                                                                   columns=declared[0]['key_columns'])
                    manifest_reference = manifests(merged_manifest)
                    scans.append((manifest_reference,
                                  statistics({**made[1], 'range_manifest_sha256': manifest_reference['sha256']})))
    partitions, seen = [], set()
    for width in (() if origin == 'declared_histogram' else rules.key_partitions):
        cuts = kr.footer_equi_cuts(footer, width)
        if not cuts or tuple(map(tuple, cuts)) in seen:
            continue        # a footer with fewer distinct boundaries gives fewer ranges
        seen.add(tuple(map(tuple, cuts)))
        manifest = kr.footer_range_manifest(footer, cuts)
        reference = manifests(manifest) if references is None else references.get(saved_json_sha(manifest))
        if reference is None:
            raise ValueError('No saved range manifest for the footer cuts of %d key ranges' % (len(cuts) + 1))
        partitions.append(dict(kind='footer', requested=width, cuts=cuts, columns=list(manifest['key_columns']),
                               manifest=reference, statistics=None))
    for manifest_reference, statistics_reference in scans:
        _, saved = reference_of(manifest_reference)
        partitions.append(dict(kind='scan', requested=len(saved['cuts']) + 1, cuts=saved['cuts'],
                               columns=list(saved['key_columns']), manifest=manifest_reference,
                               statistics=statistics_reference))
    # the record keeps the window it was registered with; a query replaces `start` and `end` in place
    source = dict(family='ordinary', record=dict(record), footer=footer, partitions=partitions, key_partitions=origin)
    # Per partition the layout definition and the source record of every range are built once, with the
    # engine's own builders; only the window differs between queries.  The rows a range owns
    # (storage_pricing.read_footprint) are a file-level value kept in its record.
    footprint = e.storage_pricing.read_footprint
    memo = {}
    for partition in partitions:
        spec, bound = _bind_key_layout(source, partition, record['start'], record['end'])
        for value in bound.values():
            value['rows_before_admission'] = footprint(value)['owned_rows']
        if partition['kind'] == 'scan':
            # Reproduce the JSON representation used to register a layout.
            bound = {tile: _name_order(bound[tile], memo) for tile in sorted(bound)}
        partition.update(spec=replace(spec, snapshot=UNSEALED), sources=bound,
                         rows=[value['rows_before_admission'] for value in bound.values()])
    return source


def _raw_layout(source, start, end):
    e = engine()
    record = {**source['record'], 'start': start, 'end': end}
    spec = replace(e.planner.layout(('all',), (_seconds(record, start), _seconds(record, end)), 'T', 1),
                   universal_key_unit='all')
    return replace(spec, snapshot=UNSEALED), {spec.tiles[0].name: record}


def _bind_key_layout(source, partition, start, end):
    """`raw/key_ranges/N` by the engine's builder: one history owner per key range (native_objects.key_range_manifest)."""
    e = engine()
    builder = __import__('vivace.observation_exec.native_objects', fromlist=['key_range_manifest']).key_range_manifest
    record = {**source['record'], 'start': start, 'end': end}
    identity = e.key_ranges.key_source_identity(record)
    if partition['statistics'] is not None:
        # cuts of an earlier key scan: the layout the engine builds from the manifest and range statistics
        # attached to the file record (axis_planning.key_range_layout)
        axis = __import__('vivace.observation_exec.axis_planning', fromlist=['key_range_layout'])
        entry = {**record, 'key_range_manifest': partition['manifest'], 'range_statistics': partition['statistics']}
        try:
            return axis.key_range_layout({'t0': entry})
        except e.algebra.NotAdmitted:
            # a composite-key descriptor without declared key types: the same construction on the footer index
            spec, bound = builder({'t0': entry}, {identity: source['footer']}, partition['cuts'],
                                  columns=partition['columns'])
            for value in bound.values():
                for name in ('storage_descriptor', 'key_range_manifest', 'range_statistics'):
                    value[name] = entry[name]
            return spec, bound
    spec, bound = builder({'t0': record}, {identity: source['footer']}, partition['cuts'], columns=partition['columns'])
    for value in bound.values():
        value['storage_descriptor'] = record['storage_descriptor']
        value['key_range_manifest'] = partition['manifest']
        value.pop('range_statistics', None)
    return spec, bound


def _name_order(value, memo):
    """A record with the fields of every nested record in name order (shared sub-records stay shared)."""
    if isinstance(value, dict):
        found = memo.get(id(value))
        if found is None or found[0] is not value:
            found = memo[id(value)] = (value, {k: _name_order(value[k], memo) for k in sorted(value)})
        return found[1]
    if isinstance(value, list):
        return [_name_order(v, memo) for v in value]
    return value


def _key_layout(source, partition, start, end):
    """`raw/key_ranges/N` for a window: the registered definition and range records with the window replaced."""
    record = source['record']
    unit = 1_000_000 if record.get('time_unit') == 'microseconds' else 1      # cuts are in the record's time unit
    cuts = tuple(_seconds(record, t) * unit for t in (start, end))
    spec = replace(partition['spec'], cuts=cuts)
    return spec, {tile: {**value, 'start': start, 'end': end} for tile, value in partition['sources'].items()}


def refine(spec, sources, parts):
    """The time refinement of a layout without its digest (time_tiling.refine_native_time), or None when nothing is cut."""
    e = engine()
    tt = __import__('vivace.observation_exec.time_tiling', fromlist=['window_cuts'])
    to_utc = __import__('vivace.observation_exec.native', fromlist=['to_utc']).to_utc
    Tile = e.planner.Tile
    cuts = tuple(Fraction(t) for t in tt.window_cuts(spec, parts))
    if cuts == tuple(spec.cuts):
        return None
    epoch = to_utc(next(iter(sources.values()))['epoch'])
    stamp = [(epoch + timedelta(microseconds=int(t * 1_000_000))).isoformat() for t in cuts]
    tiles, refined = [], {}
    for tile in spec.tiles:
        (old,) = {t for _, t in tile.cells}
        keys = {k for k, _ in tile.cells}
        low, high = spec.cuts[old], spec.cuts[old + 1]
        base = sources[tile.name]
        for t, (a, b) in enumerate(zip(cuts, cuts[1:])):
            if not low <= a < b <= high:
                continue
            name = f'{tile.name}/time/{t}'
            tiles.append(Tile(name, frozenset((k, t) for k in keys)))
            refined[name] = {**base, 'start': stamp[t], 'end': stamp[t + 1]}
    return replace(spec, cuts=cuts, tiles=tuple(tiles), snapshot=UNSEALED), refined


def placeholder_profile(sources):
    """The profile the existing pool gives a layout that has none (fresh_pool.c_dummy_profile): rows only."""
    rows = sum(x['rows_before_admission'] for x in sources.values())
    return dict(records=rows, keys=rows, groups=1, endpoints=2 * rows + 2,
                object_rows={x['sha256']: x['rows_before_admission'] for x in sources.values()})


def profile_key(origin):
    return (origin['kind'], origin.get('partition'), origin.get('time_parts'))


def ordinary_layouts(source, start, end, profile, declared, *, rules=RULES):
    """Every candidate layout of one original object for a window, in the existing pool's order (unsealed).

    `source['profiles']` names the layouts whose unconditional profile is not the object's:
    'placeholder' (rows only, from the layout's own source records) or a recorded profile.
    """
    found = []
    special = source.get('profiles') or {}

    def add(name, spec, sources, origin):
        rule = special.get(profile_key(origin))
        mine = profile if rule is None else placeholder_profile(sources) if rule == 'placeholder' else rule
        found.append(LayoutInput(name, spec, sources, mine, rules.options('/time/' in name), declared, len(found),
                                 origin))

    def family(name, spec, sources, origin, refinements=True):
        add(name, spec, sources, origin)
        if not refinements:
            return
        for parts in rules.time_parts:
            refined = refine(spec, sources, parts)
            if refined is not None:
                add(f'{name}/time/{parts}', *refined, dict(origin, time_parts=parts, base=(spec, sources)))
    family('raw', *_raw_layout(source, start, end), dict(kind='raw'))
    for index, partition in enumerate(source['partitions']):
        spec, bound = _key_layout(source, partition, start, end)
        # Every key partition is combined with the time partitions of the window.  An archived pool
        # lists its layouts at earlier scan cuts without time refinements (archive-following registration).
        family(f'raw/key_ranges/{len(spec.tiles)}', spec, bound,
               dict(kind='key_ranges', partition=index, scan=partition['kind'] == 'scan'),
               refinements=partition['kind'] == 'footer' or source.get('key_partitions') == 'declared_histogram')
    return found


# The snapshot of a layout of a selected plan whose key ranges carry footer indexes.  Its execution graph and its recipe
# hold the records with those indexes in their compact form, and `row_group_binding.compact_candidate`, which makes that
# form, takes the digest over it; the digest over the full records would be replaced there unread.
REPLACED = 'digest-of-the-compact-records'


def seal(layout, *, selected=False):
    """The layout with its snapshot digest (and, for a time refinement, the refinement of its base layout).

    `selected`: the layout goes into the candidate of the selected plan, see `REPLACED`.

    The refinement is `exchange.refine_time`: the records and the digest of the engine's
    `time_tiling.refine_native_time`, with the JSON text of a tile's record written once for all of its slices.
    """
    if layout.spec.snapshot != UNSEALED:
        return layout
    origin = layout.origin or {}
    if origin.get('time_parts'):
        from .exchange import refine_time
        tt = __import__('vivace.observation_exec.time_tiling', fromlist=['window_cuts'])
        base_spec, base_sources = origin['base']        # (the refined layout does not hold the digest of its base)
        spec, sources, _ = refine_time(base_spec, base_sources, tt.window_cuts(base_spec, origin['time_parts']),
                                       digest=not (selected and base_spec.key_range_ownership is not None))
    else:
        sources = layout.sources
        if origin.get('scan'):
            # The pool's scan-cut layouts were read back from saved files, so every range record holds its
            # own copy of the footer index; the recipe's row-group compaction counts them per record.
            def own(footer):
                return {k: [dict(group) for group in v] if k == 'row_groups' else v for k, v in footer.items()}
            sources = {tile: {**value, 'key_range': {**value['key_range'], 'footer': own(value['key_range']['footer'])}}
                       for tile, value in sources.items()}
        spec = replace(layout.spec, snapshot=REPLACED if selected and layout.spec.key_range_ownership is not None
                       else digest_of(layout.spec, sources))
    return replace(layout, spec=spec, sources=sources)


# ------------------------------------------------------------------ monthly: interval files of one provider

def binding_key(record):
    """The column binding of a query on a source set: group column, value column and extra columns."""
    return (record.get('group_column'), record.get('value_column'),
            tuple(sorted((record.get('extra_columns') or {}).items())))


def monthly_cuts(footers, rule, *, rules=RULES):
    """Key cuts of the layouts over monthly files under one cut rule: [(cuts, key columns, requested parts)].

    The row groups of every file are pooled in key order and cut at equal row counts
    (planner_v5.key_owner_rules.geometry) for each requested number of ranges; requests
    with the same cuts are one layout.  Under `leading` a cut at the lowest key is
    dropped, because the range below it holds no row.
    """
    geometry = __import__('vivace.planner_v5.key_owner_rules', fromlist=['geometry']).geometry
    prefix = KEY_CUT_RULES[rule]
    lowest = min(g['key_min'] for f in footers for g in f['row_groups'] if g['rows'])
    found = {}
    for parts in rules.monthly_key_partitions:
        result = geometry(footers, parts, rule=prefix)
        cuts = [cut for cut in result['cuts'] if cut[0] > lowest] if prefix == 'leading' else result['cuts']
        key = json.dumps(cuts)
        if key in found:
            found[key][2].append(parts)
        else:
            found[key] = (cuts, list(footers[0]['key_columns'][:result['width']]), [parts])
    return list(found.values())


def opened_rows(record, footprint):
    """Rows of the row groups a reader of `record` opens: those its key range's footer index selects under the
    index's bound rule, where the record carries the index (the reader's selection, key_ranges.footer_groups);
    else the engine's descriptor footprint (the leading-key bounds)."""
    key = record.get('key_range') or {}
    index = key.get('footer')
    if isinstance(index, dict) and index.get('row_groups') is not None:
        opened = set(engine().key_ranges.footer_groups(index, key.get('lo'), key.get('hi'), len(key['columns'])))
        return sum(g['rows'] for g in index['row_groups'] if g['index'] in opened)
    return footprint(record)['decoded_rows']


def monthly_source(files, footers, references, statistics, profile, model, *, rules=RULES, write_manifest=None):
    """Registration record of the monthly interval files of one provider over one window.

    `files` are the file records in time order (location, size, digests, storage descriptor
    reference, the months each covers as `start` and `end`, and the column binding they are
    registered with); `footers` maps a key-bound rule to the footer indexes of the files in
    the same order; `statistics(record)` returns the declared range statistics reference of
    one object and key range under the record's binding (`statistics_locator`); `profile`
    is the unconditional profile of the source set without per-source caps.  Range manifests
    are looked up in `references` (saved manifests by digest, as an archived pool names
    them) or, with `references=None`, computed from the footers and written by `write_manifest`
    (`manifest_writer`), the whole-object manifest of each file included.

    Per cut rule the key ranges are cut by the rule (`monthly_cuts`) and bound to the files by
    the engine's builder (native_objects.key_range_manifest).  The owned rows, distinct keys
    and scanned rows of every range (the profile's per-source caps) are read from the
    declared statistics here, once.
    """
    e = engine()
    builder = __import__('vivace.observation_exec.native_objects', fromlist=['key_range_manifest']).key_range_manifest
    declared = __import__('vivace.observation_exec.axis_statistics', fromlist=['source_range_statistics']).source_range_statistics
    footprint = e.storage_pricing.read_footprint
    identity = e.key_ranges.key_source_identity
    binding = binding_key(files[0])
    table, group_values = {}, {}

    def count(tile_record, per_object=None):
        """Rows, keys and scanned rows of one tile from the declared statistics of its objects (in place).

        `per_object` receives the same counts for each object of the tile, in the order of the
        tile's objects: a window over some of the files sums the objects it reads.
        """
        records = keys = scanned = 0
        for obj in [*tile_record.get('carry_sources', ()), tile_record]:
            effective = {**tile_record, **obj}
            effective.pop('carry_sources', None)
            reference = statistics(effective)
            effective['range_statistics'] = reference
            stats = declared(effective)
            obj.update(range_statistics=reference, rows_before_admission=stats['rows'])
            table[(obj['sha256'], obj['key_range_manifest']['sha256'])] = reference
            decoded = opened_rows({**tile_record, **obj}, footprint)
            records += stats['rows']
            keys += stats['keys']
            scanned += decoded
            if per_object is not None:
                per_object.append(dict(sha256=obj['sha256'], records=stats['rows'], keys=stats['keys'],
                                       scan_records=decoded))
            elif 'group_values' in stats:
                group_values[obj['sha256']] = sorted(stats['group_values'], key=repr)
        tile_record['rows_before_admission'] = records
        return dict(records=records, scan_records=scanned, keys=keys, endpoints=2 * records + 2)

    base = [dict(record) for record in files]
    if references is None:
        # the whole-object manifest of a file: one range under the leading key column of the first rule
        first = footers[KEY_CUT_RULES[rules.key_cut_rules[0]]]
        for record, footer in zip(base, first):
            record['key_range_manifest'] = write_manifest(e.key_ranges.footer_range_manifest(
                footer, [], columns=footer['key_columns'][:1]))
    base_bounds = [count(record) for record in base]
    partitions = []
    for rule in rules.key_cut_rules:
        indexes = footers.get(KEY_CUT_RULES[rule])
        if indexes is None:
            if rule == rules.key_cut_rules[0]:
                raise ValueError('No footer indexes registered for the key-cut rule ' + rule)
            continue        # no footer indexes of this rule were registered for the source set
        by_identity = {identity(record): footer for record, footer in zip(files, indexes)}
        for cuts, columns, requested in monthly_cuts(indexes, rule, rules=rules):
            # the builder takes the files without the per-layout fields the driver adds afterwards
            plain = {'t%d' % i: {k: v for k, v in record.items()
                                 if k not in ('key_range_manifest', 'range_statistics', 'batch_rows')}
                     for i, record in enumerate(files)}
            spec, bound = builder(plain, by_identity, cuts, columns=columns)
            # the range manifest of each file under these cuts, as saved with the files
            manifests = {}
            for record, footer in zip(files, indexes):
                manifest = e.key_ranges.footer_range_manifest(footer, cuts, columns=columns)
                reference = (write_manifest(manifest) if references is None
                             else references.get(saved_json_sha(manifest)))
                if reference is None:
                    raise ValueError('No saved range manifest for %d key ranges of %s'
                                     % (len(cuts) + 1, record['sha256']))
                manifests[record['sha256']] = (reference, record['storage_descriptor'])
            for record in bound.values():
                record['batch_rows'] = files[0].get('batch_rows', 131072)
                for obj in [*record.get('carry_sources', ()), record]:
                    reference, descriptor = manifests[obj['sha256']]
                    obj.update(read_mode='certified_ranges', storage_descriptor=descriptor,
                               key_range_manifest=reference)
            for record in bound.values():
                # the driver first records the footer's owned rows per object and tile, then the declared ones
                for obj in [*record.get('carry_sources', ()), record]:
                    obj['rows_before_admission'] = None
            objects = {tile: [] for tile in bound}
            bounds = {tile: count(record, objects[tile]) for tile, record in bound.items()}
            partitions.append(dict(rule=rule, name='K/%s/%d' % (rule, len(spec.tiles)), requested=requested, cuts=cuts,
                                   columns=columns, spec=replace(spec, snapshot=UNSEALED), sources=bound,
                                   bounds=bounds, object_bounds=objects))
    return dict(family='monthly', model=model, window=(files[0]['start'], files[-1]['end']),
                periods=[(record['start'], record['end']) for record in files],
                files=base, bounds=base_bounds, partitions=partitions, profile=profile,
                # declared group values of each file under the registered binding (None: not declared)
                file_groups=[group_values.get(record['sha256']) for record in base],
                bindings={binding: dict(group_column=files[0]['group_column'], value_column=files[0]['value_column'],
                                        extra_columns=dict(files[0].get('extra_columns') or {}), statistics=table)})


def add_binding(source, binding, references):
    """Register another column binding of a monthly source set: its declared statistics references.

    `references` maps (object digest, range manifest digest) to the reference under that
    binding.  The statistics themselves do not depend on the extra columns of a query.
    """
    registered = next(iter(source['bindings'].values()))['statistics']
    if set(references) != set(registered):
        raise ValueError('A binding needs the declared statistics of every registered object and key range')
    source['bindings'][binding_key(binding)] = dict(
        group_column=binding['group_column'], value_column=binding['value_column'],
        extra_columns=dict(binding.get('extra_columns') or {}), statistics=dict(references))


def binding_references(source, binding, locate):
    """The declared statistics references of every registered object and key range under another column binding.

    `locate` is a `statistics_locator`.  Returns None when a document is missing: the
    statistics of that binding were never made for this source set.
    """
    shown = dict(group_column=binding['group_column'], value_column=binding['value_column'],
                 extra_columns=dict(binding.get('extra_columns') or {}))
    by_object = {record['sha256']: record for record in source['files']}
    found = {}
    for digest, manifest in next(iter(source['bindings'].values()))['statistics']:
        reference = locate({**by_object[digest], **shown, 'key_range_manifest': dict(sha256=manifest)})
        if reference is None:
            return None
        found[(digest, manifest)] = reference
    return found


def window_profile(source, chosen):
    """The profile of a window over some of the registered files.

    Rows and keys are the sums over the files of the window, as in the registered profile of
    a whole source set; the groups are the distinct declared group values of those files.
    """
    profile = dict(source['profile'])
    picked = {record['sha256'] for _, _, record, _ in chosen}
    rows = sum(caps['records'] for _, _, _, caps in chosen)
    profile.update(records=rows, keys=sum(caps['keys'] for _, _, _, caps in chosen), endpoints=2 * rows + 2)
    listed = [values for record, values in zip(source['files'], source.get('file_groups') or ())
              if record['sha256'] in picked]
    if len(listed) == len(picked) and all(values is not None for values in listed):
        profile['groups'] = len({repr(value) for values in listed for value in values})
    if profile.get('value_histograms'):
        profile['value_histograms'] = {k: v for k, v in profile['value_histograms'].items() if k in picked}
    return profile


def window_partition(partition, picked):
    """A registered key partition for a window over some of the files: (ownership, sources, caps).

    The key cuts stay the cuts of the source set.  Every tile keeps its key range and reads
    the objects of the window, in the registered order; the last of them is the tile's own
    object and the earlier ones are its `carry_sources`, as the engine's builder orders them
    (native_objects.key_range_manifest).  The caps of a tile are the sums over the objects it
    reads.  Returns None for a partition registered without per-object counts.
    """
    if 'object_bounds' not in partition:
        return None
    sources, caps = {}, {}
    names = set()
    for tile, record in partition['sources'].items():
        objects = [*record.get('carry_sources', ()), record]
        counts = partition['object_bounds'][tile]
        kept = [(obj, count) for obj, count in zip(objects, counts) if obj['sha256'] in picked]
        if len(kept) != len(picked):
            raise ValueError('A key range does not read every file of the window')
        own = kept[-1][0]
        out = dict(record)
        if own is not record:
            # another object becomes the tile's own: its fields replace the registered ones in place
            out.update({k: v for k, v in own.items()})
        if len(kept) > 1:
            out['carry_sources'] = [obj for obj, _ in kept[:-1]]
        else:
            out.pop('carry_sources', None)
        rows = sum(count['records'] for _, count in kept)
        out['rows_before_admission'] = rows
        sources[tile] = out
        caps[tile] = dict(records=rows, scan_records=sum(count['scan_records'] for _, count in kept),
                          keys=sum(count['keys'] for _, count in kept), endpoints=2 * rows + 2)
        names.update(obj.get('s3_uri') or obj.get('local_path') for obj, _ in kept)
    ownership = partition['spec'].key_range_ownership
    ownership = replace(ownership, footer_refs=tuple(ref for ref in ownership.footer_refs if ref[0] in names))
    return ownership, sources, caps


def monthly_layouts(source, start, end, binding, *, rules=RULES):
    """Every candidate layout of a monthly source set for a window and a column binding (unsealed).

    The registered records keep their field order; a query replaces the window, the
    binding columns and the declared statistics references of that binding.

    The window may cover some of the registered files.  The monthly-file layouts then hold
    the files of the window, and the key-range layouts keep the key cuts of the source set
    and read the objects of those files (`window_partition`): the cuts are made once, over
    all registered files, because the declared statistics exist per object and cut set.
    """
    e = engine()
    to_utc = __import__('vivace.observation_exec.native', fromlist=['to_utc']).to_utc
    bound = source['bindings'].get(binding_key(binding))
    if bound is None and source.get('statistics_directory'):
        # a column binding no earlier query used: its statistics documents are looked up in the statistics
        # store now (one file read per object and key-range layout) and kept with the source set
        found = binding_references(source, binding, statistics_locator(source['statistics_directory']))
        if found is not None:
            add_binding(source, binding, found)
            source['bindings_added'] = source.get('bindings_added', 0) + 1
            bound = source['bindings'][binding_key(binding)]
    if bound is None:
        raise KeyError('The source set has no declared statistics for the binding %r' % (binding_key(binding),))
    table = bound['statistics']
    columns = dict(group_column=bound['group_column'], value_column=bound['value_column'])
    first, last = to_utc(start), to_utc(end)
    microseconds = lambda delta: delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds

    def rebind(record, a, b):
        """The record for this query: window, binding columns and statistics reference (field order kept)."""
        out = {**record, 'start': a, 'end': b, 'epoch': start, **columns,
               'extra_columns': dict(bound['extra_columns']),
               'range_statistics': table[(record['sha256'], record['key_range_manifest']['sha256'])]}
        if 'carry_sources' in record:
            out['carry_sources'] = [{**obj, 'range_statistics': table[(obj['sha256'], obj['key_range_manifest']['sha256'])]}
                                    for obj in record['carry_sources']]
        return out

    # T/monthly: the files whose months meet the window, each clipped to it
    chosen = [(max(to_utc(a), first), min(to_utc(b), last), record, caps)
              for (a, b), record, caps in zip(source['periods'], source['files'], source['bounds'])
              if to_utc(a) < last and to_utc(b) > first]
    if not chosen or chosen[0][0] != first or chosen[-1][1] != last:
        raise KeyError('The registered files do not cover the window')
    whole = len(chosen) == len(source['files'])
    picked = {record['sha256'] for _, _, record, _ in chosen}
    cuts = tuple(Fraction(microseconds(t - first), 1_000_000) for t in [first, *(b for _, b, _, _ in chosen)])
    spec = replace(e.planner.layout(('all-native-keys',), cuts, 'T'), universal_key_unit='all-native-keys')
    sources, caps = {}, {}
    for tile in spec.tiles:
        (_, index), = tile.cells
        a, b, record, tile_caps = chosen[index]
        sources[tile.name] = rebind(record, a.isoformat(), b.isoformat())
        caps[tile.name] = tile_caps
    found = []
    profile = source['profile'] if whole else window_profile(source, chosen)

    bases = []

    def family(name, spec, sources, caps, origin):
        base_position = len(bases)       # the layout as given and its refinements share the driver's call
        bases.append(name)
        found.append(LayoutInput(name, spec, sources, profile, rules.monthly_options(False), profile,
                                 base_position, origin, caps))
        for parts in rules.monthly_time_parts:
            refined = refine(spec, sources, parts)
            if refined is None:
                continue
            # a time slice keeps its tile's caps; clipping can add the two window boundaries
            inherited = {tile: {**caps[tile.rsplit('/time/', 1)[0]],
                                'endpoints': caps[tile.rsplit('/time/', 1)[0]]['endpoints'] + 2}
                         for tile in refined[1]}
            found.append(LayoutInput(f'{name}/time/{parts}', *refined, profile, rules.monthly_options(True), profile,
                                     base_position, dict(origin, time_parts=parts, base=(spec, sources)), inherited))
    family('T/monthly', replace(spec, snapshot=UNSEALED), sources, caps, dict(kind='monthly'))
    window = (Fraction(0), Fraction(microseconds(last - first), 1_000_000))
    for index, partition in enumerate(source['partitions']):
        if partition['rule'] not in rules.key_cut_rules:
            continue
        registered, tile_caps, layout = partition['sources'], partition['bounds'], replace(partition['spec'], cuts=window)
        if not whole:
            reduced = window_partition(partition, picked)
            if reduced is None:
                continue
            ownership, registered, tile_caps = reduced
            layout = replace(layout, key_range_ownership=ownership)
        bound_sources = {tile: rebind(record, start, end) for tile, record in registered.items()}
        family(partition['name'], layout, bound_sources, tile_caps,
               dict(kind='monthly_key_ranges', partition=index, **({} if whole else {'files': len(chosen)})))
    return found


# ------------------------------------------------------------------ catalog entry and query

# ------------------------------------------------------------------ physical copies and join contracts

def copies_source(stored, model, *, bundles=True):
    """Registration record of layouts over rewritten copies: the bindings as stored with the copies.

    `stored` lists (name, layout definition, source records, profile, declared statistics).
    The copies were written for one window, so nothing here depends on the query.
    """
    return dict(family='physical_copies', model=model, bundles=bundles,
                layouts=[dict(name=name, spec=spec, sources=sources, profile=profile, declared=declared)
                         for name, spec, sources, profile, declared in stored])


def sketch_ranges(sketch, right_source, right_footer, *, rules=RULES):
    """The key ranges of a join from the join-key sketch of the whole left original: per weight, the right manifests.

    `sketch` is the sketch of every row of the left original as its statistics sidecar holds it
    (label `all`), aligned with this right original; None or a sketch of another right object
    gives no ranges.  The key tasks read their range of the right original over all its time, so
    the ranges are balanced on the whole object, whatever window a query asks for.  The cuts are
    `planner_v5.candidates.balanced_cuts` (bucket boundaries, equal weight per range) for every
    count of `rules.join_right`; the manifest of a cut list is made from the right footer.
    """
    e = engine()
    right = (sketch or {}).get('right') or {}
    if right.get('object_sha256') != right_source['sha256'] or not right.get('right_rows'):
        return []
    found = []
    for weight in rules.join_sketch_weights:
        if weight == 'work' and not right.get('join_upper'):
            continue
        manifests, seen = [], set()
        for width in rules.join_right:
            cuts = e.join_geometry.balanced_cuts(sketch, width, weight=weight)
            key = tuple(map(tuple, cuts))
            if not cuts or key in seen:
                continue
            seen.add(key)
            manifests.append(e.key_ranges.footer_range_manifest(right_footer, cuts))
        if manifests:
            found.append(dict(weight=weight, manifests=manifests))
    return found


def join_source(contract, footers, extras, model, *, rules=RULES, sketch=None):
    """Registration record of the key-exchange contracts of two originals.

    `contract` is the contract document (both file records, footer indexes, certificates,
    the affinity proof, width contracts and the measured profile of the filtered right
    relation).  The producer ranges divide the left original along its sort key: the ranges of
    its histogram document when the catalog holds one for the object (`join_producer_ranges`,
    resolved when a query is planned), footer cuts by `rules` otherwise.  The key ranges divide
    the join key: from the join-key sketch when `sketch` is given (`sketch_ranges`), from the
    right footer otherwise.  `extras` lists contracts at the cuts of an earlier key scan as
    (left manifest, right manifest, time parts, exchange kind).
    """
    kr = engine().key_ranges
    manifests = {}
    for side, widths in (('left', rules.join_left), ('right', rules.join_right)):
        found, seen = [], set()
        for width in widths:
            cuts = kr.footer_equi_cuts(footers[side], width)
            if not cuts or tuple(map(tuple, cuts)) in seen:
                continue
            seen.add(tuple(map(tuple, cuts)))
            found.append(kr.footer_range_manifest(footers[side], cuts))
        manifests[side] = found
    return dict(family='join', contract=contract, manifests=manifests, extras=list(extras), model=model,
                sketch_ranges=sketch_ranges(sketch, contract['right_source'], footers['right'], rules=rules))


_PRODUCER_CUTS = ('declared_key_cuts_v1',)


def _object_key(record, footer):
    """Identity shared by the reader and the corresponding join input."""
    if (not record.get('sha256') or not footer.get('footer_sha256') or not footer.get('key_columns')
            or not footer.get('key_types') or not footer.get('bytes') or record.get('bytes') != footer['bytes']
            or record.get('footer_sha256', footer['footer_sha256']) != footer['footer_sha256']):
        return None
    return (record['sha256'], footer['bytes'], footer['footer_sha256'],
            tuple(footer['key_columns']), tuple(footer['key_types']))


def _producer_entry(source):
    if source.get('family') != 'ordinary' or source.get('key_partitions') != 'declared_histogram':
        return None
    key = _object_key(source['record'], source['footer'])
    if key is None:
        return None
    cuts = tuple(tuple(tuple(c) for c in p['cuts']) for p in source['partitions']
                 if p['kind'] == 'scan' and p['cuts'] and tuple(p['columns']) == key[3])
    return (key, cuts) if cuts else None


def register_producer_cuts(store):
    """Upgrade an older catalog from registrations only, without inspecting queries.

    Remember the owner of each declaration so replacing it removes stale
    cuts. Only immutable object identity and key schema participate in lookup.
    """
    docs = store.documents
    by_owner, by_object = {}, {}
    for key in sorted(set(docs.files) | set(docs.loaded), key=repr):
        if key[:1] == ('layout_source',):
            resident = key in docs.loaded
            entry = _producer_entry(docs.get(key))
            if entry is not None:
                identity, partitions = entry
                by_owner[key[1]] = identity
                by_object.setdefault(identity, {})[key[1]] = partitions
            if not resident:
                del docs.loaded[key]
    docs.put(_PRODUCER_CUTS, (by_owner, by_object))
    store.changed = True
    return by_owner


def join_producer_ranges(store, source):
    """Reuse the registered sort-key partitions of this exact input object.

    Two registrations may describe the same file. Duplicate cuts agree.
    If they disagree at one width, fall back to the existing footer
    partitioner. Catalog names and insertion order cannot break ties.
    """
    contract = source['contract']
    left, footer = contract['left_source'], contract['left_footer']
    key = _object_key(left, footer)
    if key is None:
        return None, False
    if _PRODUCER_CUTS not in store.documents:
        register_producer_cuts(store)
    _, by_object = store.documents.get(_PRODUCER_CUTS)
    unique = {}
    for partitions in by_object.get(key, {}).values():
        for split in partitions:
            if unique.setdefault(len(split), split) != split:
                return None, False
    if not unique:
        return None, False
    cuts = [unique[size] for size in sorted(unique)]
    saved = source.get('left_declared')
    kr = engine().key_ranges
    token = saved_json_sha([key, kr.binding(footer), cuts])
    if saved is not None and saved['token'] == token:
        return saved['manifests'], False
    made = [kr.footer_range_manifest(footer, c) for c in cuts]
    source['left_declared'] = dict(token=token, manifests=made)
    return made, True


def join_key_ranges(source):
    """[(label, right manifests)] of a join source set.

    With sketch ranges: one list per weight, labelled as the existing pools label them
    (`raw_balanced_<weight>`).  Without: the footer cuts of the right original (`raw`).
    """
    groups = source.get('sketch_ranges') or []
    if groups:
        return [('raw_balanced_' + g['weight'], g['manifests']) for g in groups]
    return [('raw', source['manifests']['right'])]


def join_requests(source, query, *, rules=RULES, lefts=None):
    """Every contract the planner prices for a query, in the existing pool's order.

    `lefts`: the producer manifests from the left original's histogram document
    (`join_producer_ranges`); without them the footer cuts of the left original.
    """
    contract, manifests = source['contract'], source['manifests']
    timed = any(op.kind == 'at' for op in query.ops)
    count = lambda manifest: len(manifest['ranges'])

    # Registered manifests can predate the search rules. Apply the caps
    # before constructing requests, including explicitly stored contracts.
    # A requested cut can produce fewer ranges when adjacent cuts coincide.
    left_cap = max(rules.join_left, default=1)
    right_cap = max(rules.join_right, default=1)
    time_cap = max(rules.join_time_parts, default=1)
    producers = [m for m in (lefts or manifests['left']) if count(m) <= left_cap]

    def request(left, right, parts, kind, label='raw'):
        made = {**contract, 'left_manifests': [left], 'right_manifests': [right], 'time_parts': [parts],
                'exchange_kinds': [kind]}
        if label != 'raw':
            made['label'] = label
        return made
    found = []
    for label, rights in join_key_ranges(source):
        rights = [m for m in rights if count(m) <= right_cap]
        for left in producers:
            for right in rights:
                found.append(request(left, right, 1, 'range', label))
                if (timed and count(left) >= rules.join_time_min_left and count(right) >= rules.join_time_min_right):
                    found += [request(left, right, parts, 'range', label) for parts in rules.join_time_parts]
    if not timed and rules.broadcast_right <= right_cap:
        right = next(m for m in manifests['right'] if count(m) == rules.broadcast_right)
        found += [request(left, right, 1, 'broadcast') for left in producers]
    found += [request(left, right, parts, kind) for left, right, parts, kind in source['extras']
              if count(left) <= left_cap and count(right) <= right_cap and parts <= time_cap]
    return found


def register(store, name, source):
    """Keep the layout source of one registered source set in the file catalog (a document of its own)."""
    store.documents.put(('layout_source', name), source)
    registered = store.documents.get(_PRODUCER_CUTS)
    if registered is not None:
        entry = _producer_entry(source)
        by_owner, by_object = registered
        if name in by_owner or entry is not None:
            if name in by_owner:
                previous = by_owner.pop(name)
                del by_object[previous][name]
                if not by_object[previous]:
                    del by_object[previous]
            if entry is not None:
                identity, partitions = entry
                by_owner[name] = identity
                by_object.setdefault(identity, {})[name] = partitions
            store.documents.put(_PRODUCER_CUTS, registered)
            store.changed = True
    elif source.get('family') == 'ordinary':
        register_producer_cuts(store)
    if source.get('family') == 'monthly':
        # the monthly source sets of a dataset with the months of each: a query may name the dataset only
        dataset = source['files'][0]['dataset']
        index = dict(store.documents.get(('monthly_sets', dataset)) or {})
        listed = [tuple(period) for period in source['periods']]
        if index.get(name) != listed:
            index[name] = listed
            store.documents.put(('monthly_sets', dataset), index)


def monthly_set(store, dataset, start, end):
    """The registered monthly source set of a dataset that serves a window, or None.

    The set whose files are exactly the months the window meets; else the set with the
    fewest files among those that contain them.
    """
    to_utc = __import__('vivace.observation_exec.native', fromlist=['to_utc']).to_utc
    first, last = to_utc(start), to_utc(end)
    best = None
    for name, periods in sorted((store.documents.get(('monthly_sets', dataset)) or {}).items()):
        inside = [(a, b) for a, b in periods if to_utc(a) < last and to_utc(b) > first]
        if not inside or to_utc(inside[0][0]) > first or to_utc(inside[-1][1]) < last:
            continue
        if len(inside) == len(periods):
            return name
        if best is None or len(periods) < best[1]:
            best = (name, len(periods))
    return best[0] if best else None


def condition(store, query, selection, *, rules=RULES):
    """The planner inputs of one query: generated layouts plus the selection-side settings.

    `query` is the query document: name, arm, query object, the registered source set
    it reads and its time window.  `selection` holds the settings the planner is run
    with (v5 constants, request accounting, tier slots, objective options, floors).
    """
    source = None if query.get('source_set') is None else store.documents.get(('layout_source', query['source_set']))
    if source is None and query.get('dataset'):
        # the query names a dataset and a window: the monthly source set registered for those months
        name = monthly_set(store, query['dataset'], *query['window'])
        if name is not None:
            query = dict(query, source_set=name)
            source = store.documents.get(('layout_source', name))
    if source is None:
        raise KeyError('The catalog has no layout source for ' + str(query.get('source_set') or query.get('dataset')))
    layouts, joins, colocated = [], [], []
    if source['family'] == 'ordinary':
        start, end = query['window']
        layouts = ordinary_layouts(source, start, end, source['profile'], source['declared'], rules=rules)
    elif source['family'] == 'physical_copies':
        # a stored layout whose tiles read a join input next to their own object is planned as the
        # co-located single task (join.colocated), like the co-located layout of a join contract
        joined = [bool(item['spec'].inputs) for item in source['layouts']]
        layouts = [LayoutInput(item['name'], item['spec'], item['sources'], item['profile'],
                               rules.options(False, copies=source.get('bundles', True)), item['declared'], position)
                   for position, (item, join) in enumerate(zip(source['layouts'], joined)) if not join]
        colocated = [LayoutInput(item['name'], item['spec'], item['sources'], item['profile'], dict(single_task=True),
                                 item['declared'], position)
                     for position, (item, join) in enumerate(zip(source['layouts'], joined)) if join]
    elif source['family'] == 'monthly':
        start, end = query['window']
        known = len(source['bindings'])
        layouts = monthly_layouts(source, start, end, query['binding'], rules=rules)
        if len(source['bindings']) != known:
            register(store, query['source_set'], source)        # the new binding is saved with the catalog
            store.changed = True
    elif source['family'] == 'join':
        from .inputs import _colocated
        lefts = None
        if source.get('sketch_ranges'):
            # registration by rule: the producer ranges follow the left original's histogram document
            lefts, made = join_producer_ranges(store, source)
            if made:
                register(store, query['source_set'], source)        # kept with the catalog
                store.changed = True
        joins = [JoinInput(request, None, position)
                 for position, request in enumerate(join_requests(source, query['query'], rules=rules, lefts=lefts))]
        colocated = _colocated(query['query'], joins, lambda name, sources, profile, call: source.get('colocated_declared'))
    else:
        raise NotImplementedError('layout source family ' + source['family'])
    model = source['model']
    tiers = selection.get('tiers')
    if tiers and tuple(tiers) != tuple(model.memory_tiers_mb or ()):
        # the planner profile's tier set (settings.load_profile): a tier the registered model does not
        # carry is planned with the profile's slots, as a tier is planned before it is deployed
        added = sorted(set(tiers) - set(model.memory_tiers_mb or ()))
        reservations = {int(selection['slots'][t]) for t in added}
        if len(reservations) > 1:
            raise NotImplementedError('tiers added by a planner profile share one reservation')
        model = engine().native_planning.with_memory_tiers(
            model, tiers, planned_reservation=reservations.pop() if reservations else None)
    return Condition(pool_id=query['name'], arm=query['arm'], query=query['query'], layouts=layouts,
                     model=model, constants=selection['constants'], accounting=selection['accounting'],
                     slots=selection['slots'], select_options=selection['select_options'],
                     memory_constants_path=selection['memory_constants_path'],
                     stats_directory=selection['stats_directory'], runtime_profile=selection['runtime_profile'],
                     extra=dict(source='catalog_layout_generation', source_set=query['source_set'],
                                key_exchange_calls=len(joins)), joins=joins, colocated=colocated)
