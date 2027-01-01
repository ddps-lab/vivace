"""Memory envelope of a node that completes an at-observer from partial carriers.

Such a node (a K-axis root, or a time-slice reducer) keeps the decoded child
frames, merges the change rows into an Int128 active frame, decodes observer
intervals and coalesces them. Its peak grows with the active rows. A fused
root also starts above the runtime floor: its invocation ran the last source
first, and part of that RSS stays resident.

    envelope = floor + FUSED_RETAINED_FRACTION * max(0, predecessor peak - floor)
               + OBSERVER_BYTES_PER_ROW[decode] * active rows

Calibration procedure

* OBSERVER_BYTES_PER_ROW: local root-only VmHWM increment per merged active
  row over the 16 real D1 count_all partials (13,876,936 rows): bounded_scan
  3,097.7 MiB peak, legacy 5,846.0 MiB peak, same answer and payload SHA.
* FUSED_RETAINED_FRACTION: the largest share of the predecessor peak above the
  floor that the 24 remote bounded_scan fused root invocations (count_all,
  count_open, sum_open; REPORT Max Memory Used 3,425-4,550 MiB) need on top
  of floor + increment.

The envelope is an observed maximum, so admission applies no further data
safety factor to it; the existing measured model still applies to the rest.
The row count is the planner's own estimate of the merged rows (the two
endpoints per input interval bound when no tighter metadata exists).
"""
from math import isfinite

OBSERVER_BYTES_PER_ROW = {'bounded_scan': 228.61, 'legacy': 436.27}
FUSED_RETAINED_FRACTION = 0.2586


def completes_at_observer(query, node):
    """Merge node whose action finalizes the at-partial its children send."""
    if not node.children:
        return False
    summary = node.children[0].interface.summary
    if summary is None or summary.functional or summary.at >= len(query.ops):
        return False
    if query.ops[summary.at].kind != 'at':
        return False
    return any(a.rule == 'FINALIZE' and a.at == summary.at for a in node.actions)


def envelope(work, *, decode, floor_bytes):
    """Admission bytes for one observer completion, or None without a decode path."""
    if decode is None:
        return None
    if decode not in OBSERVER_BYTES_PER_ROW:
        raise ValueError('Observer decode must be legacy or bounded_scan')
    rows = work['active_rows']; previous = work.get('predecessor_peak_bytes', 0)
    for value in (rows, previous, floor_bytes):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
            raise ValueError('Finite nonnegative observer memory quantities required')
    retained = FUSED_RETAINED_FRACTION * max(0., previous - floor_bytes) if work.get('fused_predecessor', True) else 0.
    return floor_bytes + retained + OBSERVER_BYTES_PER_ROW[decode] * rows
