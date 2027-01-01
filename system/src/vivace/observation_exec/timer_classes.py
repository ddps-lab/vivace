"""Map task phase timers to execution categories used in the measurement records."""

KERNEL, OUTPUT, FIXED, WAIT = 'kernel', 'output_proportional', 'fixed', 'wait'
CLASSES = (KERNEL, OUTPUT, FIXED, WAIT)

# Exchange-graph tasks (key_exchange_async.handle_task): wall worker_seconds.
EXCHANGE_COMMON = {
    'graph_load_seconds': FIXED, 'graph_part_seconds': FIXED,
    'graph_certification_seconds': FIXED, 'task_commit_check_seconds': FIXED,
}
EXCHANGE_ROLES = {
    'producer': {
        'native_read_seconds': KERNEL, 'native_pointwise_seconds': KERNEL, 'native_binding_seconds': KERNEL,
        'native_kernel_seconds': KERNEL, 'key_exchange_prepare_seconds': OUTPUT,
        'key_exchange_split_seconds': OUTPUT, 'key_exchange_write_seconds': OUTPUT,
    },
    'key': {
        'prior_commit_read_seconds': WAIT, 'key_exchange_manifest_seconds': FIXED,
        'key_exchange_read_seconds': KERNEL, 'key_exchange_validate_seconds': KERNEL,
        'right_read_wait_seconds': KERNEL, 'right_validate_seconds': OUTPUT,
        'native_kernel_seconds': KERNEL, 'output_publish_seconds': OUTPUT,
    },
    # time reducers and the root (execute_reducer): the worker's phases.
    'reducer': {
        'prior_commit_read_seconds': WAIT, 'task_document_seconds': FIXED,
        'reducer_merge_seconds': KERNEL, 'output_write_seconds': OUTPUT,
    },
}
# Ordinary-graph tasks (async_backend._handle_task): wall task_handler_seconds_before_commit.
ORDINARY = {
    'graph_load_seconds': FIXED, 'task_commit_check_seconds': FIXED, 'prior_commit_read_seconds': WAIT,
    'task_prepare_seconds': FIXED, 'task_document_seconds': FIXED, 'side_input_seconds': KERNEL,
    'leaf_execute_seconds': KERNEL, 'reducer_merge_seconds': KERNEL, 'output_write_seconds': OUTPUT,
}
# Waits measured inside an output timer: {nested key: candidate parents}.
NESTED_WAITS = {
    'key_exchange_put_seconds_sum': ('key_exchange_write_seconds',),
    'output_write_profile.put_wait_seconds': ('output_publish_seconds', 'output_write_seconds'),
}


def value(metrics, key):
    """The number at `key` (dotted keys name nested fields), or None."""
    node = metrics
    for part in key.split('.'):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node if isinstance(node, (int, float)) and not isinstance(node, bool) else None


def declare(metrics, *, wall, role=None):
    """{'timer_wall': wall, 'timer_classes': {...}} for the timers `metrics` holds.

    `role` selects an exchange role table (producer, key; any other role is a
    reducer); None declares an ordinary-graph task.
    """
    if role is None:
        table = ORDINARY
    else:
        table = {**EXCHANGE_COMMON, **EXCHANGE_ROLES.get(role, EXCHANGE_ROLES['reducer'])}
    classes = {key: {'class': kind} for key, kind in table.items() if value(metrics, key) is not None}
    for key, parents in NESTED_WAITS.items():
        parent = next((p for p in parents if p in classes), None)
        if parent is not None and value(metrics, key) is not None:
            classes[key] = {'class': WAIT, 'overlaps_with': parent}
    return {'timer_wall': wall, 'timer_classes': classes}


def totals(metrics):
    """{class: seconds} of a declared task record, nested timers moved to their own class, plus residual."""
    classes, wall = metrics.get('timer_classes') or {}, value(metrics, metrics.get('timer_wall', ''))
    out = dict.fromkeys(CLASSES, 0.0)
    for key, entry in classes.items():
        seconds = value(metrics, key) or 0.0
        out[entry['class']] += seconds
        if entry.get('overlaps_with'):
            out[classes[entry['overlaps_with']]['class']] -= seconds
    disjoint = sum(value(metrics, k) or 0.0 for k, e in classes.items() if not e.get('overlaps_with'))
    out['residual'] = (wall or 0.0) - disjoint
    return out
