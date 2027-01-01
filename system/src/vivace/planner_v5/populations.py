"""Receipt-free exchange work populations for v5 prices of saved geometries.

All source rows are retained, including rows outside a query window. This is
option (a), no predicate/window or state reduction credit. The full-domain
sketch is needed: a window sketch alone cannot distribute its rows among
producer ranges on a different key. Timed state is one row per received row,
a pricing assumption, not a proof of the post-join timeline maximum.

Cached memory admission remains the caller's separate policy. This module
replaces the work counts used in v5 prices, never infers metadata by dividing
old empirical counts, and never opens a measurement receipt or source table.
"""
from functools import lru_cache
from pathlib import Path

from . import candidates as geometry
from . import source_stats

_SHAPES = {}


@lru_cache(maxsize=32)
def _stats(directory, sha):
    return source_stats.load_source_stats(directory, sha)


def _allocate(total, parts):
    return [total // parts + (i < total % parts) for i in range(parts)]


def quantities(candidate, roles, *, stats_directory=None):
    execution = candidate.execution or {}
    raw = execution.get('key_exchange') or execution.get('v5_metadata_raw')
    if not raw:
        raise ValueError('v5 metadata pricing requires bound exchange manifests; use ledger only for a historical comparison')
    left, right = raw['left_manifest'], raw['right_manifest']
    directory = str(Path(stats_directory or source_stats.DEFAULT_DIRECTORY).resolve())
    stats = _stats(directory, raw['left_source']['sha256'])
    if stats['object']['rows'] != left['rows'] or stats['object']['bytes'] != raw['left_source']['bytes']:
        raise ValueError('Exchange manifest and source sidecar disagree')
    columns = right['key_columns']
    if len(columns) != 1:
        raise ValueError('Aligned single-key sidecar required for exchange pricing')
    left_column = raw['affinity']['partition_field']
    sketch = stats['join_key_sketches'][left_column]['all']
    if sketch['right']['object_sha256'] != raw['right_source']['sha256']:
        raise ValueError('Aligned right sidecar identity differs from the exchange input')
    if sketch['right']['column'] != columns[0] or sum(sketch['right']['right_rows']) != right['rows']:
        raise ValueError('Aligned right key/population differs from the exchange manifest')
    shape_key = (directory, raw['left_source']['sha256'], raw['right_source']['sha256'],
                 geometry.manifest_digest(left), geometry.manifest_digest(right))
    if shape_key not in _SHAPES:
        _SHAPES[shape_key] = geometry.exact_shape(left, right, sketch)
    shape = _SHAPES[shape_key]
    from vivace.observation_exec.serde import decode
    timed = any(op.kind == 'at' for op in decode(raw['query']).ops)
    groups = execution.get('key_exchange_groups') or candidate.estimate['physical_stages']
    names = {role: [n for group in groups for n in group if roles[n] == role] for role in set(roles.values())}
    producers, keys, times = names.get('producer', []), names.get('key', []), names.get('time', [])
    broadcast = bool(names.get('prepare'))
    if len(producers) != len(left['ranges']) or (not broadcast and len(keys) != len(right['ranges'])):
        raise ValueError('Exchange tasks and metadata ranges disagree')
    t = len(times) or 1
    result, states = {}, []
    if broadcast:
        rhs = right['rows']
        for name in names['prepare']:
            result[name] = dict(rows=rhs + rhs, sent=rhs, source_rows=rhs)
        total_join = sum(sketch['right']['join_upper'])
        for i, name in enumerate(producers):
            owned = left['ranges'][i]['rows']
            decoded = left['ranges'][i]['decoded_row_upper']
            joined = min(owned * rhs, total_join)
            whole = max(1, owned) if timed else 1
            sent = whole + 2 * (t - 1)
            result[name] = dict(rows=decoded + rhs + joined + sent, sent=sent, source_rows=decoded)
            states.append(whole)
    else:
        for i, name in enumerate(producers):
            decoded = left['ranges'][i]['decoded_row_upper']
            sent = shape['produced'][i]
            result[name] = dict(rows=decoded + sent, sent=sent, source_rows=decoded)
        for i, name in enumerate(keys):
            decoded = right['ranges'][i]['decoded_row_upper']
            whole = shape['state_guard'][i] if timed else 1
            sent = whole + 2 * (t - 1)
            result[name] = dict(rows=decoded + shape['received'][i] + shape['joined_guard'][i] + sent,
                                sent=sent, source_rows=decoded)
            states.append(whole)
    total = sum(states)
    if times:
        received = _allocate(total + 2 * len(states) * (t - 1), t)
        for name, n in zip(times, received):
            result[name] = dict(rows=n + 1, sent=1, source_rows=0)
    for name in names.get('root', []):
        result[name] = dict(rows=(len(times) if times else total) + 1, sent=1, source_rows=0)
    if set(result) != set(roles):
        raise ValueError('Unknown exchange role in metadata pricing')
    return result, dict(policy='no_reduction', sketch_window='all',
                        left_sha256=raw['left_source']['sha256'], right_sha256=raw['right_source']['sha256'],
                        off_bucket_counts_approximate=shape['origin']['approximate'],
                        state_basis='one state row per input; pricing assumption, not a timeline upper bound',
                        time_basis='uniform density plus structural carry rows; no measured time fractions',
                        broadcast_join_basis='min(owned rows * right rows, global join upper)' if broadcast else None)
