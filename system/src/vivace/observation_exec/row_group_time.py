"""Conservative footer-time bounds shared by the reader and planner.

No I/O or dependency imports: the caller supplies its already-open footer.
Unknown lower/upper bounds mean -infinity/+infinity respectively.
"""


def overlaps(bounds, start_us, end_us):
    """Whether a group can contain an interval meeting [start_us, end_us)."""
    low, high = bounds
    return (low is None or low < end_us) and (high is None or high > start_us)


def int64_bounds(group, start_index, end_index, *, open_end):
    """Read certified epoch-us endpoint bounds, retaining unknown/null groups.

    Both endpoints must have non-null INT64 min/max statistics. A missing
    null count is unknown too. No fallback scan is allowed on this path.
    """
    if start_index is None or end_index is None:
        return None, None
    low_column, high_column = group.column(start_index), group.column(end_index)
    if low_column.physical_type != 'INT64' or high_column.physical_type != 'INT64':
        return None, None
    low, high = low_column.statistics, high_column.statistics
    if any(s is None or not s.has_min_max or s.null_count != 0 for s in (low, high)):
        return None, None
    first, last = low.min_raw, high.max_raw
    if type(first) is not int or type(last) is not int:
        return None, None
    return first, None if last >= open_end else last
