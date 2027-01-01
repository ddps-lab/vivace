"""Pass committed references from a stage's closing worker to the next stage. A task can retrieve
remaining references from the job store."""
import json

from .algebra import NotAdmitted

MAX_CARRIED_BYTES = 128 * 1024
KIND = 'runtime_key_exchange_v1'


class Carried(dict):
    """Carried inputs with their JSON text, which is made once: for the limit, and for every message that has them."""

    @property
    def text(self):
        if '_text' not in self.__dict__:
            self._text = json.dumps(self, separators=(',', ':'))
        return self._text


def _entry(graph, task_id, frames):
    """The task's stage entry from its stored frame (task documents) or the full graph."""
    if frames and task_id in frames:
        from .graph_parts import decompress
        return json.loads(decompress(frames[task_id])).get('node')
    for entry in graph['stages'][graph['node_stage'][task_id]]:
        if entry.get('node') == task_id and ('cells' in entry or 'children' in entry):
            return entry
    return None


def part_prefix(graph):
    """Return the commit prefix for the destination key bucket or time slice."""
    return 'key/' if graph.get('exchange_key') else 'time/'


def _storage(graph):
    return ((graph.get('derivation') or {}).get('exchange_options') or {}).get('storage')


def wanted(graph, task_id, entry):
    """{producer task: [output names]} that `task_id` reads, or None when not derivable."""
    from .serde import decode
    if graph.get('kind') is None:           # an ordinary graph (async_backend._handle_task reads these entries)
        routes, result = graph.get('exchange_routes') or {}, {}
        for child in (entry.get('children') or {}).get('$tuple', ()):
            name = child['node']
            result.setdefault(routes.get(name, name), {})[
                part_prefix(graph) + name if name in routes else 'message'] = None
        return {producer: list(names) for producer, names in result.items()} or None
    role = graph['roles'].get(task_id)
    if role == 'key':
        units = {key for key, _ in decode(entry['cells'])}
        if len(units) != 1:
            return None
        names = (['range_object', 'range_manifest'] if _storage(graph) == 'producer_row_groups'
                 else ['key/' + units.pop()])
        return {producer: names for producer in graph['certificate']['coverage']['producers']}
    if role in ('time', 'root'):
        routes = graph['routes']
        result = {}
        for child in (entry.get('children') or {}).get('$tuple', ()):
            name = child['node']
            result.setdefault(routes.get(name, name), []).append('time/' + name if name in routes else 'message')
        return result or None
    return None


def _covered(graph, commits):
    """The reader's coverage check for every producer commit of the closed stage."""
    from .serde import decode
    if _storage(graph) == 'producer_row_groups':
        expected = {'range_object', 'range_manifest'}
    else:
        expected = {'key/' + u for u in decode(graph['layout']).co_partition.ownership.units}
    return all(set(c['outputs']) == expected for c in commits)


def carry(graph, stage, messages, commits, frames=None):
    """`messages` of the stage after `stage`, each with the committed inputs it reads.

    `commits` are the closed stage's successful commits. Returns the messages
    unchanged where nothing can be carried.
    """
    from dataclasses import replace
    if graph.get('kind') not in (KIND, None) or not messages:
        return messages
    by_task = {c['task_id']: c for c in commits}
    if any(c.get('status') != 'ok' for c in commits):
        return messages
    roles = {m.task_id: (graph.get('roles') or {}).get(m.task_id) for m in messages}
    if 'key' in roles.values() and not _covered(graph, commits):
        return messages
    result, shared = [], None
    if 'key' in roles.values() and _storage(graph) == 'producer_row_groups':
        # Every key task reads its row groups from the same objects: 64 tasks after 64 producers got one
        # dictionary each, and each was written out twice, in 60 ms of the task that closed the stage.
        names, producers = ('range_object', 'range_manifest'), graph['certificate']['coverage']['producers']
        if set(producers) <= set(by_task):
            shared = Carried({p: {name: by_task[p]['outputs'][name] for name in names} for p in producers})
            shared = shared if len(shared.text) <= MAX_CARRIED_BYTES else None
    for message in messages:
        if shared is not None and roles[message.task_id] == 'key':
            result.append(replace(message, carried_inputs=shared))
            continue
        entry = _entry(graph, message.task_id, frames)
        reads = wanted(graph, message.task_id, entry) if entry is not None else None
        if not reads or not set(reads) <= set(by_task):
            result.append(message)
            continue
        try:
            subset = Carried({producer: {name: by_task[producer]['outputs'][name] for name in names}
                              for producer, names in reads.items()})
        except KeyError:
            result.append(message)
            continue
        if len(subset.text) > MAX_CARRIED_BYTES:
            result.append(message)
            continue
        result.append(replace(message, carried_inputs=subset))
    return result


def committed(names, carried):
    """Commit records for `names` from a message's carried inputs, or None to read the store."""
    if not isinstance(carried, dict) or not set(names) <= set(carried):
        return None
    result = {}
    for name in names:
        outputs = carried[name]
        if not isinstance(outputs, dict) or not outputs:
            raise NotAdmitted('COMPLETION_SET', 'Carried inputs must name committed outputs')
        result[name] = {'task_id': name, 'status': 'ok', 'outputs': outputs, 'coverage_checked': True}
    return result
