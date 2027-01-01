"""Exact endpoint-instant statistics of immutable sources, declared as carrier statistics.

A batched count/sum event state keeps one summed delta row per distinct
clipped (group, instant) (observation_exec.stream_partials.PartialAccumulator).
Clipping a row that overlaps [t0, t1) yields t0, t1, or one of its own start
or finite end instants inside the window. A sidecar
`<object_sha256>.endpoint_instants.json` in source_stats.DEFAULT_DIRECTORY
records, on the object's equal-extent grid (time_histogram.build_time_histogram),
the exact row starts and finite ends per bin and the exact numbers of distinct
start/finite-end instants and of distinct (group, instant) pairs per bin, as
schema-1 carrier statistics (observation_exec.carrier_bounds.source_shape).
Summing the bins that meet a window and adding the two boundaries therefore
bounds the retained endpoint rows E of any source window, subset or selection.

Sidecars are git-tracked; `load` checks their internal consistency and the
source size. `InstantDeclarations` adds them to the profile of any declarations
object under the declared-histogram condition, and `declare_profile` adds them
to a profile dict that a harness builds itself. The grouped count is valid only
for the group binding it was scanned with; any other binding receives the
distinct-instant count and a grouped bound from occurrences or a declared group
count. Scanning is `scan_endpoint_instants`.
"""
from functools import lru_cache
import json
from pathlib import Path

KIND = 'vivace_source_endpoint_instants_v1'
SUFFIX = '.endpoint_instants.json'
WIDE = 2**127


def sidecar_path(directory, object_sha256):
    return Path(directory) / (object_sha256 + SUFFIX)


def _bins(rows, width, name):
    if not isinstance(rows, list) or any(not isinstance(r, list) or len(r) != width or any(type(v) is not int for v in r)
                                         or r[0] >= r[1] or any(v < 0 for v in r[2:]) for r in rows):
        raise ValueError('Invalid endpoint-instant bins: ' + name)
    keys = [tuple(r[:2]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Repeated endpoint-instant bin: ' + name)
    return {tuple(r[:2]): r[2:] for r in rows}


def validate(document):
    """Internal consistency of one sidecar (kind, identity, sums, 0 <= e <= g <= occurrences)."""
    if not isinstance(document, dict) or document.get('kind') != KIND:
        raise ValueError('Not an endpoint-instant sidecar')
    obj, statistics, binding = document.get('object'), document.get('statistics'), document.get('group_binding')
    if (not isinstance(obj, dict) or not isinstance(obj.get('object_sha256'), str) or len(obj['object_sha256']) != 64
            or any(type(obj.get(k)) is not int or obj[k] < 0 for k in ('bytes', 'rows'))):
        raise ValueError('Invalid endpoint-instant object identity')
    if not isinstance(statistics, dict) or statistics.get('schema') != 1 or statistics.get('object_sha256') != obj['object_sha256']:
        raise ValueError('Endpoint-instant statistics differ from their object')
    rows = obj['rows']
    if statistics.get('rows') != rows or type(statistics.get('keys')) is not int or type(statistics.get('groups')) is not int \
            or not 0 <= statistics['groups'] <= rows or not 0 <= statistics['keys'] <= rows:
        raise ValueError('Invalid endpoint-instant row or group counts')
    if not isinstance(binding, dict) or binding.get('kind') not in ('column', 'constant') \
            or not isinstance(binding.get('column' if binding.get('kind') == 'column' else 'value'), str):
        raise ValueError('Invalid endpoint-instant group binding')
    edges = document.get('edges_us')
    if not isinstance(edges, list) or len(edges) < 2 or any(type(v) is not int for v in edges) \
            or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError('Invalid endpoint-instant grid')
    starts = _bins(statistics.get('starts'), 3, 'starts')
    ends = _bins(statistics.get('ends'), 3, 'ends')
    endpoints = _bins(statistics.get('endpoints'), 4, 'endpoints')
    opened = sum(n for (lo, hi), (n,) in ends.items() if hi == WIDE)
    if (sum(n for (n,) in starts.values()) != rows or sum(n for (n,) in ends.values()) != rows
            or opened != document.get('open_rows')):
        raise ValueError('Endpoint-instant row conservation failed')
    occurrences = {}
    for table in (starts, ends):
        for key, (n,) in table.items():
            if key[1] != WIDE:
                occurrences[key] = occurrences.get(key, 0) + n
    for key, (e, g) in endpoints.items():
        if not 0 <= e <= g <= occurrences.get(key, 0) or (binding['kind'] == 'constant' and g != e):
            raise ValueError('Endpoint-instant counts exceed their bin occurrences')
    if any(occurrences[k] and k not in endpoints for k in occurrences):
        raise ValueError('Endpoint-instant bin without an instant count')
    if (sum(e for e, _ in endpoints.values()) != document.get('distinct_instants')
            or sum(occurrences.values()) != document.get('endpoint_occurrences')):
        raise ValueError('Endpoint-instant totals differ from their bins')
    if binding['kind'] == 'constant' and statistics['groups'] != (1 if rows else 0):
        raise ValueError('A constant group binding has one group')
    return document


@lru_cache(maxsize=256)
def _read(path, size, modified):
    return validate(json.loads(Path(path).read_text()))


def load(object_sha256, *, directory=None, object_bytes=None):
    """The validated sidecar of one immutable object, or None when none is registered."""
    if directory is None:
        from .source_stats import DEFAULT_DIRECTORY as directory
    path = sidecar_path(directory, object_sha256)
    if not path.is_file():
        return None
    stat = path.stat()
    document = _read(str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if document['object']['object_sha256'] != object_sha256:
        raise ValueError('Endpoint-instant sidecar names a different object')
    if object_bytes is not None and document['object']['bytes'] != object_bytes:
        raise ValueError('Endpoint-instant statistics and source size disagree')
    return document


def source_binding(source):
    """The group a native source assigns: ('constant', value) or ('column', name)."""
    if source.get('schema_adapter') is not None:
        return 'constant', 'all'  # original_scd2 emits group='all'.
    if source.get('group_literal_value') is not None:
        return 'constant', str(source['group_literal_value'])
    return 'column', source.get('group_column')


def bound_statistics(document, source, existing=None):
    """Carrier statistics for one source binding; sound for any binding.

    The scanned (group, instant) count applies when the source groups by the
    scanned column, or when both bindings are constant. Otherwise each bin's
    grouped bound is the minimum of its occurrences (one pair per start or
    finite end), the existing declaration's grouped value for the same bin,
    and G x distinct instants when the group count G is declared (one for a
    constant binding, else the existing declaration's group count).
    """
    statistics = document['statistics']
    kind, value = source_binding(source)
    scanned = document['group_binding']
    if kind == 'column' and scanned['kind'] == 'column' and scanned['column'] == value:
        return statistics
    result = {k: v for k, v in statistics.items() if k != 'group_values'}
    if kind == 'constant' and scanned['kind'] == 'constant':
        return {**result, 'group_values': [value] if statistics['rows'] else []}
    occurrences = {}
    for table in ('starts', 'ends'):
        for lo, hi, n in statistics[table]:
            if hi != WIDE:
                occurrences[(lo, hi)] = occurrences.get((lo, hi), 0) + n
    previous = {}
    if existing is not None:
        previous = {(r[0], r[1]): r[3] for r in existing.get('endpoints', ())}
    if kind == 'constant':
        groups = 1 if statistics['rows'] else 0
    elif existing is not None and type(existing.get('groups')) is int:
        groups = min(statistics['rows'], existing['groups'])
    else:
        groups = statistics['rows']
    endpoints = []
    for lo, hi, e, _ in statistics['endpoints']:
        g = occurrences[(lo, hi)]
        if (lo, hi) in previous:
            g = min(g, previous[(lo, hi)])
        g = max(e, min(g, groups * e))
        endpoints.append([lo, hi, e, g])
    result.update(endpoints=endpoints, groups=groups,
                  grouped_endpoint_count_basis=('distinct instants for one constant group' if kind == 'constant' else
                                                'min(bin occurrences, existing grouped bound, G x distinct instants); '
                                                'scanned group binding differs'),
                  **({'group_values': [value] if statistics['rows'] else []} if kind == 'constant' else {}))
    return result


def profile_sources(candidate):
    """The bound sources of a candidate, including its exchange-time sources."""
    sources = list(candidate.sources.values())
    sources += list(((candidate.execution or {}).get('exchange_time') or {}).get('sources', {}).values())
    return sources


class _Registry:
    """Registered sidecars of one directory, loaded once per object."""

    def __init__(self, directory=None):
        self.directory = directory
        self.documents = {}

    def document(self, source):
        digest = source.get('sha256')
        if digest is None:
            return None
        if digest not in self.documents:
            self.documents[digest] = load(digest, directory=self.directory)
        document = self.documents[digest]
        if document is None or source.get('bytes') is None:
            return None  # An unsized binding cannot be matched to the scanned object.
        if document['object']['bytes'] != source['bytes']:
            raise ValueError('Endpoint-instant statistics and source size disagree')
        return document


def declare_profile(profile, sources, *, directory=None, registry=None, used=None):
    """A copy of `profile` whose carrier statistics include every registered source's sidecar.

    Each source with a sidecar gets bound_statistics(...) under both its
    whole-object key and its binding key (metadata_bounds.statistics_key).
    carrier_bounds.source_shape reads the binding key for a footer-described
    native ICP source; for a source with a read descriptor it reads its range
    statistics and uses the whole-object key only as the per-window endpoint
    cap. A source without a sidecar keeps the profile's statistics.
    """
    from vivace.observation_exec.metadata_bounds import statistics_key
    registry = registry or _Registry(directory)
    statistics = dict(profile.get('carrier_statistics') or {})
    for source in sources:
        document = registry.document(source)
        if document is None:
            continue
        bound = bound_statistics(document, source, statistics.get(statistics_key(source)))
        statistics[statistics_key(source, unpartitioned=True)] = bound
        statistics[statistics_key(source)] = bound
        if used is not None:
            used.add(source['sha256'])
    return {**profile, 'carrier_statistics': statistics}


class InstantDeclarations:
    """Add endpoint-instant carrier statistics to another declarations object's profiles.

    The base object supplies `profile(candidate, condition)`, `column_widths`,
    `statistics` and `profiles` (and optionally `clear`). Only the listed
    conditions change; a source without a registered sidecar keeps the base
    statistics. A harness that builds profile dicts itself uses
    `declare_profile` directly.
    """

    def __init__(self, base, *, directory=None, conditions=('H',)):
        self.base = base
        self.conditions = frozenset(conditions)
        self.registry = _Registry(directory)
        self.profiles = {}
        self.used = set()

    @property
    def column_widths(self):
        return getattr(self.base, 'column_widths', {})

    @property
    def statistics(self):
        return self.base.statistics

    def clear(self):
        self.profiles.clear()
        if callable(getattr(self.base, 'clear', None)):
            self.base.clear()
        else:
            self.base.profiles.clear()
            self.base.statistics.clear()

    def profile(self, candidate, condition):
        out = self.base.profile(candidate, condition)
        if condition not in self.conditions:
            return out
        key = (id(candidate.profile), id(candidate.sources), id(candidate.execution), condition)
        if key in self.profiles:
            return self.profiles[key][1]
        result = declare_profile(out, profile_sources(candidate), registry=self.registry, used=self.used)
        self.profiles[key] = (candidate, result)
        return result
