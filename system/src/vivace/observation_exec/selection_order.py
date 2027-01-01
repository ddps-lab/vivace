"""Stable runtime ranking keys shared with certificate annotation.

An estimate priced against a runtime pin records how many tasks exceed their
tier's slots (stage_overflow_tasks). Only on an exact objective tie does a plan
whose stages fit the slots rank first; a wider plan is never excluded.
"""


def overflow_rank(row):
    return int(row.get('stage_overflow_tasks', 0) > 0)


def objective_key(row, metric):
    return row[metric],overflow_rank(row),row.get('source_read_bytes',0),row['plan_id']


def latency_fallback_key(row):
    return row['predicted_seconds'],row['predicted_total_usd'],overflow_rank(row),row['plan_id']
