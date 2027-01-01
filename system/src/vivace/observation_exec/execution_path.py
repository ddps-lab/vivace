"""Persist the selected worker path and nested fallback evidence in task metrics.

An optimization that declines is recorded as evidence; it does not downgrade
a later successful kernel. A selected general executor, including a nested
source or reducer suffix, makes the task's grade ``general_exact``.
"""
from functools import wraps


def annotate(metrics):
    kernel = metrics.get('kernel', 'general_exact')
    selected = [{'path': 'kernel', 'kernel': kernel}]
    fallbacks = []

    def visit(value, path=''):
        if isinstance(value, dict):
            for key, child in value.items():
                if key.startswith('execution_path_'):
                    continue  # Idempotent when an adapter persists worker metrics.
                location = f'{path}.{key}' if path else key
                if key == 'actual_kernel' and isinstance(child, str):
                    selected.append({'path': location, 'kernel': child})
                if 'fallback' in key and child and not isinstance(child, (dict, list)):
                    fallbacks.append({'path': location, 'reason': str(child)})
                if key.endswith('_general_exact') and child is True:
                    selected.append({'path': location, 'kernel': 'general_exact'})
                visit(child, location)
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(child, f'{path}[{index}]')

    visit(metrics)
    # This trace is emitted only when the finalized relation's suffix actually
    # enters the rational executor, rather than when a candidate is declined.
    if any(item['path'].endswith('projected_finalize_suffix_fallback') for item in fallbacks):
        selected.append({'path': 'projected_finalize_suffix_fallback', 'kernel': 'general_exact'})
    metrics['execution_path_grade'] = (
        'general_exact' if any(item['kernel'] == 'general_exact' for item in selected) else 'dedicated')
    metrics['execution_path_trace'] = {'selected': selected, 'fallbacks': fallbacks}
    return metrics


def report_worker(function):
    """Leave worker dispatch/publication unchanged, including early returns."""
    @wraps(function)
    def reported(*args, **kwargs):
        result = function(*args, **kwargs)
        annotate(result['metrics'])
        return result
    return reported
