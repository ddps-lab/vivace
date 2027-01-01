"""Opt-in constraints on immutable input ownership, before time refinement.

The read partition axis and the row ordering inside a Parquet file are separate
properties. A yearly tile sorted by key still has time ownership. Hash/range
key contracts retain their key read axis when the computation is time-refined.
"""
from itertools import product


def validate_read_axis(axis):
    if axis is not None and axis not in ('key','time'):
        raise ValueError('Read axis must be key, time, or None')


REDUCER_AXES = ('root', 'T', 'K')


def validate_reducer_axis(axis):
    if axis is not None and axis not in REDUCER_AXES:
        raise ValueError('Reducer axis must be root, T, K, or None')


def reducer_axis_of(candidate):
    """Return the partitioning axis of the reducers, or root when there is no exchange."""
    execution = getattr(candidate, 'execution', None) or {}
    if execution.get('exchange_key') or execution.get('key_exchange'):
        return 'K'
    if execution.get('exchange_time'):
        return 'T'
    return 'root'


def candidate_axes(candidate, layout_axes=None):
    """(producer axis, reducer axis) of a candidate; the producer axis of a plain plan is its input layout's."""
    execution = getattr(candidate, 'execution', None) or {}
    if execution.get('exchange_key'):
        producer = 'time'
    elif execution.get('exchange_time') or execution.get('key_exchange'):
        producer = 'key'
    else:
        axes = layout_axes if layout_axes is not None else layout_read_axes(candidate.compilation.layout)
        producer = next(iter(axes)) if len(axes) == 1 else None
    return producer, reducer_axis_of(candidate)


def layout_read_axes(spec):
    """Classify the source ownership proof without consulting layout labels."""
    spec.validate()
    if spec.contribution_partition:
        return frozenset()  # arbitrary row owners do not establish either axis
    if not spec.keys:
        return frozenset(('key','time'))
    all_keys=frozenset(spec.keys)
    all_times=frozenset(range(len(spec.cuts)-1))
    key=True;time=True
    for tile in spec.tiles:
        keys=frozenset(k for k,_ in tile.cells)
        times=frozenset(t for _,t in tile.cells)
        key &= tile.cells==frozenset(product(keys,all_times))
        time &= tile.cells==frozenset(product(all_keys,times))
    if time and not key:
        return frozenset(('time',))
    if key and not time:
        return frozenset(('key',))
    if (spec.key_range_ownership is not None or spec.key_buckets is not None or spec.co_partition is not None
            or spec.native_hash_partition is not None or spec.native_bucket_partition is not None
            or spec.partition_modulus or spec.entity_partition):
        return frozenset(('key',))
    if spec.universal_key_unit is not None:
        return frozenset(('time',))
    return frozenset(axis for axis,valid in (('key',key),('time',time)) if valid)


def constrain_layouts(layouts,axis):
    validate_read_axis(axis)
    if axis is None:
        return layouts
    return [entry for entry in layouts if axis in layout_read_axes(entry[1])]
