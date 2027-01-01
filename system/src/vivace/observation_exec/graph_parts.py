"""Per-task documents of bound graphs (wire and storage format graph_parts_v1).

An exchange graph (key range or broadcast) whose tasks bind to the
control-approved job identity (`graph_validation='identity'`) and whose control
check is the planner binding (`planner_identity`) is moved as one core and one
part per task instead of one document that every task parses whole. Bound
ordinary graphs use the same representation when their dictionary wire exceeds
1 MB. Their core binds each source field digest; the task checks its sources
against those digests, including transition predecessors and merged join inputs.

- core: every graph field except the per-task members. A stage entry becomes a
  stub `{'$type': 'Plan', 'node': id}` and the per-task maps (MEMBERS) become
  empty. The control's binding check (key_exchange_graph.certify_binding) and
  every dispatcher (submit, advance, paced successors, failure records) read
  only these fields.
- part: the task's stage entry, its children reduced to the shallow form the
  reducer executes (`replace(child, children=(), actions=())`), and its own
  entries of MEMBERS. An entry value equal to a core value at a known position
  (SHARED: the time layout, the two footer indexes) travels as
  `{'$core': path}` and resolves to that core object.

The client sends the core and the parts in one xz envelope. The control checks
the core, stores the parts as independently compressed frames of one object and
the core with the frame index (`task_documents`) as the approved graph
document. A task reads the core once per process (read_worker_graph keeps the
decoded object) and its own frame by a SHA-256 verified byte range; the view it
executes on equals the full graph in every member the task reads. The approved
SHA covers the core and through the index every frame.
"""
from hashlib import sha256
from time import perf_counter
import base64
import json
import lzma
import zlib

from .algebra import NotAdmitted
from .runtime_common import json_bytes

FORMAT = 'graph_parts_v1'
MAGIC = b'VIVACE-GRAPH-PARTS-1\n'
KINDS = ('runtime_key_exchange_v1', 'runtime_broadcast_exchange_v1')
MEMBERS = ('sources', 'right_sources', 'time_outputs', 'reader_nodes')
SHARED = (
    ('sources', ('key_range', 'footer'), ('derivation', 'left_footer')),
    ('right_sources', ('key_range', 'footer'), ('derivation', 'right_footer')),
    ('time_outputs', ('layout',), ('layout',)),
)
REFERENCE = '$core'
XZ_PRESET = 0
PARALLEL_PART_BYTES = 128 * 1024


# A root's document up to this size is part of the core, which every task message holds.
CARRIED_DOCUMENT_MAX_BYTES = 2048


def compress(body):
    """xz (LZMA2, preset 0): long repeated plan values compress 20-350x, decode in ms."""
    return lzma.compress(body, preset=XZ_PRESET)


def deflate(body):
    """Compress the graph core and individual task documents at zlib level 1."""
    return zlib.compress(body, 1)


def decompress(body):
    """A document stored by `deflate` or, by an earlier client, by `compress`."""
    try:
        return lzma.decompress(body) if body[:6] == b'\xfd7zXZ\x00' else zlib.decompress(body)
    except (lzma.LZMAError, zlib.error) as error:
        raise NotAdmitted('GRAPH_TRANSPORT', 'Invalid compressed graph document') from error


def ordinary(graph):
    return (graph.get('kind') is None and 'planner_identity' in graph
            and set(graph.get('binding') or {}) == {'source_snapshot', 'query_id'}
            and not graph.get('manual_functional_sources'))


def eligible(graph):
    return (isinstance(graph.get('stages'), dict) and (ordinary(graph)
            or graph.get('kind') in KINDS and graph.get('graph_validation') == 'identity'
            and 'planner_identity' in graph))


def _names(encoded):
    if isinstance(encoded, dict) and isinstance(encoded.get('$tuple'), list):
        return list(encoded['$tuple'])
    raise NotAdmitted('GRAPH_TRANSPORT', 'Expected an encoded tuple of names')


def _members(graph, task_id, node):
    """The MEMBERS entries a task of this kind and role reads (execute_task, broadcast_exec)."""
    from .serde import decode
    if ordinary(graph):
        names = _names(node['sources'])
        children = _names(node['children'])
        if not names and not children:
            names = [task_id]
        transition = not children and any(a.get('rule') == 'TRANSITION'
                                         for a in _names(node['actions']))
        if transition or children and graph.get('layout_inputs'):
            from .graph_codec import decode_node
            plan = decode_node(node, graph.get('summary_definitions', {}))
            layout = decode((graph.get('exchange_key') or graph.get('exchange_time') or {}).get('source_layout')
                            if task_id in graph.get('exchange_producers', ()) else graph['layout'])
            extra = set()
            if transition:
                from .transitions import previous_cells
                wanted = previous_cells(layout, plan.cells)
                extra.update(t.name for t in layout.tiles if t.cells & wanted)
            if children and graph.get('layout_inputs'):
                from .native_join import needs_join_inputs
                scope = graph.get('node_scope', {}).get(task_id)
                document = graph['scopes'][scope] if scope is not None else graph
                if needs_join_inputs(decode(document['query']), plan):
                    extra.update(t.name for t in layout.tiles if t.cells <= plan.cells)
            names = sorted(set(names) | extra)
        return {'sources': names} if names else {}
    role = graph['roles'][task_id]
    if graph['kind'] == 'runtime_key_exchange_v1':
        if role == 'producer':
            return {'sources': _names(node['sources'])}
        if role == 'key':
            units = sorted({key for key, _ in decode(node['cells'])})
            members = {'right_sources': [u for u in units if u in graph['right_sources']]}
            if task_id in graph['time_outputs']:
                members['time_outputs'] = [task_id]
            return members
        return {}
    if role == 'producer':
        members = {'reader_nodes': [task_id], 'sources': _names(graph['reader_nodes'][task_id]['sources'])}
        if task_id in graph['time_outputs']:
            members['time_outputs'] = [task_id]
        return members
    return {}


def _shallow(node):
    """The stage entry with its children as the reducer executes them (no grandchildren, no actions)."""
    children = node.get('children')
    if not (isinstance(children, dict) and children.get('$tuple')):
        return node
    empty = {'$tuple': []}
    return {**node, 'children': {'$tuple': [{**c, 'children': empty, 'actions': empty}
                                              for c in children['$tuple']]}}


def _at(value, path):
    for name in path:
        value = value[name]
    return value


def _shared_entry(graph, member, entry):
    """Replace a value equal to its core counterpart by a reference; keep everything else."""
    for name, path, core_path in SHARED:
        if name != member:
            continue
        try:
            value, target = _at(entry, path), _at(graph, core_path)
        except (KeyError, TypeError):
            continue
        if value is target or value == target:
            entry = _replaced(entry, path, {REFERENCE: list(core_path)})
    return entry


def _replaced(entry, path, value):
    head, *rest = path
    return {**entry, head: _replaced(entry[head], rest, value) if rest else value}


def split(graph, *, check=True):
    """(core, parts) of an eligible full graph; parts maps task id -> part document.

    `check=False`: the caller has just built the graph, and its binding is not derived a second time."""
    if not eligible(graph):
        raise NotAdmitted('GRAPH_TRANSPORT', 'Task documents need a planner-bound supported graph')
    core = {k: v for k, v in graph.items() if k != 'stages' and k not in MEMBERS}
    if ordinary(graph):
        from .plain_binding import certify, source_field_hashes
        if check:
            certify(graph)
        core['source_field_hashes'] = source_field_hashes(graph['sources'])
    core['stages'] = {stage: [{'$type': 'Plan', 'node': n['node']} for n in nodes]
                      for stage, nodes in graph['stages'].items()}
    for member in MEMBERS:
        if member in graph:
            core[member] = {}
    parts = {}
    for nodes in graph['stages'].values():
        for node in nodes:
            task = node['node']
            part = {'node': _shallow(node)}
            for member, keys in _members(graph, task, node).items():
                part[member] = {key: _shared_entry(graph, member, graph[member][key]) for key in keys}
            parts[task] = part
    return core, parts


class SplitGraph(dict):
    """A decoded core whose parts (task id -> part JSON bytes) travel beside it.

    stored_documents adds `frames` (task id -> stored xz frame) for the
    submit's first dispatch.
    """
    parts = None
    frames = None


def encode_envelope(core, parts):
    """MAGIC, header length, header JSON {core, part offsets}, then the part JSON bytes."""
    blobs = {task: bytes(part) if isinstance(part, (bytes, memoryview)) else json_bytes(part)
             for task, part in parts.items()}
    offsets, position = {}, 0
    for task in sorted(blobs):
        offsets[task] = [position, len(blobs[task])]
        position += len(blobs[task])
    header = json_bytes({'graph_wire_format': FORMAT, 'core': core, 'parts': offsets})
    return b''.join((MAGIC, str(len(header)).encode(), b'\n', header, *(blobs[t] for t in sorted(blobs))))


def is_envelope(body):
    return bytes(body[:len(MAGIC)]) == MAGIC


def decode_envelope(body):
    """SplitGraph(core) with .parts; parts are kept as bytes (the control never parses them)."""
    body = memoryview(body)
    if not is_envelope(body):
        raise NotAdmitted('GRAPH_TRANSPORT', 'Not a task-document envelope')
    start = len(MAGIC)
    try:
        newline = bytes(body[start:start + 24]).index(b'\n') + start
        size = int(bytes(body[start:newline]))
        header = json.loads(bytes(body[newline + 1:newline + 1 + size]))
    except ValueError as error:
        raise NotAdmitted('GRAPH_TRANSPORT', 'Invalid task-document envelope header') from error
    data = body[newline + 1 + size:]
    offsets = header.get('parts')
    core = header.get('core')
    if (header.get('graph_wire_format') != FORMAT or not isinstance(core, dict) or not isinstance(offsets, dict)
            or not eligible(core)):
        raise NotAdmitted('GRAPH_TRANSPORT', 'Invalid task-document envelope')
    tasks = [n.get('node') for nodes in core['stages'].values() for n in nodes]
    position = 0
    for task in sorted(offsets):
        entry = offsets[task]
        if (not isinstance(entry, list) or len(entry) != 2 or entry[0] != position
                or type(entry[1]) is not int or entry[1] < 1):
            raise NotAdmitted('GRAPH_TRANSPORT', 'Task parts must tile the envelope')
        position += entry[1]
    if position != len(data) or sorted(offsets) != sorted(tasks) or len(tasks) != len(set(tasks)):
        raise NotAdmitted('GRAPH_TRANSPORT', 'Envelope parts must cover every task once')
    graph = SplitGraph(core)
    graph.parts = {task: bytes(data[o:o + n]) for task, (o, n) in offsets.items()}
    return graph


def _compress_parts(parts):
    """Independent streams, returned in stage order for the offset index."""
    if len(parts) < 2 or sum(map(len, parts)) < PARALLEL_PART_BYTES:
        return [deflate(part) for part in parts]
    from concurrent.futures import ThreadPoolExecutor
    from os import cpu_count

    workers = min(4, cpu_count() or 1, len(parts))
    size = -(-len(parts) // workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        done = pool.map(lambda some: [deflate(part) for part in some],
                        [parts[at:at + size] for at in range(0, len(parts), size)])
        return [frame for some in done for frame in some]


def stored_documents(graph):
    """(core document name, core bytes, parts object name, parts bytes, metrics) for the control.

    Each part is compressed alone so a task decodes only its own frame. The
    parts object is content addressed and the core lists its reference and every
    frame's offset, length and SHA-256; the core's own SHA-256 is the approved
    graph identity, so the job record binds every frame.
    """
    began = perf_counter()
    index, position = {}, 0
    # Group frames by stage so a dispatcher can read a stage in one range.
    order = [n['node'] for stage in sorted(graph['stages']) for n in graph['stages'][stage]]
    if sorted(order) != sorted(graph.parts):
        raise NotAdmitted('GRAPH_TRANSPORT', 'Task parts must cover the stage entries')
    frames = _compress_parts([graph.parts[task] for task in order])
    graph.frames = dict(zip(order, frames))
    for task, frame in zip(order, frames):
        index[task] = [position, len(frame), sha256(frame).hexdigest()]
        position += len(frame)
    blob = b''.join(frames)
    compressed = perf_counter()
    blob_sha = sha256(blob).hexdigest()
    job = graph['job_id']
    blob_name = f'jobs/{job}/graph_parts.{blob_sha}.bin'
    # Include the root document in the core so the final worker can run it without another fetch.
    root = graph.get('root')
    carried = ({root: base64.b64encode(graph.frames[root]).decode()}
               if root in graph.frames and len(graph.frames[root]) <= CARRIED_DOCUMENT_MAX_BYTES else {})
    document = {**graph, 'task_documents': {'format': FORMAT, 'compression': 'zlib',
                                            'object': {'key': blob_name, 'bytes': len(blob), 'sha256': blob_sha},
                                            'frames': index, **({'carried': carried} if carried else {})}}
    body = json_bytes(document)
    serialized = perf_counter()
    stored = deflate(body)
    name = f'jobs/{job}/graph.{sha256(stored).hexdigest()}.json.zz'
    return name, stored, blob_name, blob, dict(
        store_parts_compress_seconds=compressed - began, store_core_serialize_seconds=serialized - compressed,
        store_core_compress_seconds=perf_counter() - serialized, store_parts_bytes=len(blob),
        store_parts_raw_bytes=sum(len(p) for p in graph.parts.values()), store_core_json_bytes=len(body),
        store_core_bytes=len(stored), store_parts=len(index))


# One process keeps the views of the last core it read (read_worker_graph keeps one graph).
_views = {'core': None, 'views': {}}


def _resolve(core, member, entry):
    for name, path, core_path in SHARED:
        if name != member:
            continue
        try:
            value = _at(entry, path)
        except (KeyError, TypeError):
            continue
        if isinstance(value, dict) and set(value) == {REFERENCE}:
            if value[REFERENCE] != list(core_path):
                raise NotAdmitted('GRAPH_TRANSPORT', 'Part references an unknown core value')
            entry = _replaced(entry, path, _at(core, core_path))
    return entry


WRITTEN_WITHIN_SECONDS = 10.


def once_written(read):
    """`read()` of a stored graph object, asked for again while the object is not there yet.

    The client stores the graph while it sends the calls of the first stage, which have all of the graph that their
    tasks read.  A task of a later stage reads the stored object when its message had no room for the graph, and may
    come before a slow write has ended.  S3 answers NoSuchKey until then and has the object for every read after it.
    """
    from time import monotonic, sleep
    end = monotonic() + WRITTEN_WITHIN_SECONDS
    while True:
        try:
            return read()
        except Exception as error:
            code = ((getattr(error, 'response', None) or {}).get('Error') or {}).get('Code')
            if code not in ('NoSuchKey', '404') or monotonic() > end:
                raise
        sleep(.01)


def frames_span(graph, stage):
    """The byte range of the parts object that holds the documents of one stage."""
    entries = [graph['task_documents']['frames'][n['node']] for n in graph['stages'][stage]]
    return min(offset for offset, _, _ in entries), max(offset + length for offset, length, _ in entries)


def stage_frames(store, graph, stage, *, count=True):
    """{task id: stored frame} of one stage, read as one range of the parts object.

    Every frame is verified against its index entry (the approved core covers
    the index). Returns {} for a graph without task documents. `count=False`:
    the caller has counted the request (async_backend.StageAhead, which reads
    in another thread).
    """
    index = graph.get('task_documents')
    if index is None:
        return {}
    from .exchange_io import read_exact_range
    tasks = [n['node'] for n in graph['stages'][stage]]
    try:
        entries = {task: index['frames'][task] for task in tasks}
    except (KeyError, TypeError) as error:
        raise NotAdmitted('TASK_IDENTITY', 'The approved graph has no document for a stage task') from error
    start, stop = frames_span(graph, stage)
    block = once_written(lambda: read_exact_range(store, index['object'], start, stop, None))
    if count:
        store.gets += 1
        store.read_bytes += len(block)
    frames = {}
    for task, (offset, length, digest) in entries.items():
        frame = block[offset - start:offset - start + length]
        if len(frame) != length or sha256(frame).hexdigest() != digest:
            raise NotAdmitted('OBJECT_DIGEST', 'Task document differs from its approved index')
        frames[task] = frame
    return frames


def task_view(store, graph, task_id, frame=None):
    """Reconstruct a task's graph from the common metadata and its own part. A self-contained graph
    needs no additional read."""
    index = graph.get('task_documents')
    if index is None:
        return graph, {}
    if _views['core'] is not graph:
        _views['core'], _views['views'] = graph, {}
    cached = _views['views'].get(task_id)
    if cached is not None:
        return cached, dict(graph_part_cache_hit=True, graph_part_seconds=0.)
    began = perf_counter()
    try:
        offset, length, digest = index['frames'][task_id]
    except (KeyError, TypeError, ValueError) as error:
        raise NotAdmitted('TASK_IDENTITY', 'The approved graph has no document for this task') from error
    source = 'message'
    if frame is None and task_id in (index.get('carried') or {}):
        frame, source = base64.b64decode(index['carried'][task_id]), 'core'
    carried = frame is not None
    if carried:
        if len(frame) != length or sha256(frame).hexdigest() != digest:
            raise NotAdmitted('OBJECT_DIGEST', 'Task message document differs from its approved index')
    else:
        from .exchange_io import read_exact_range
        frame = once_written(lambda: read_exact_range(store, index['object'], offset, offset + length, digest))
    read = perf_counter()
    try:
        part = json.loads(decompress(frame))
    except ValueError as error:
        raise NotAdmitted('GRAPH_TRANSPORT', 'Invalid task document') from error
    node = part.get('node')
    if not isinstance(node, dict) or node.get('node') != task_id:
        raise NotAdmitted('TASK_IDENTITY', 'Task document names another task')
    view = dict(graph)
    stage = graph['node_stage'][task_id]
    view['stages'] = {**graph['stages'],
                      stage: [node if entry['node'] == task_id else entry for entry in graph['stages'][stage]]}
    for member in MEMBERS:
        if member in part:
            view[member] = {key: _resolve(graph, member, entry) for key, entry in part[member].items()}
    if ordinary(graph):
        from .plain_binding import source_field_hashes
        wanted = _members(graph, task_id, node).get('sources', [])
        actual = part.get('sources', {})
        expected = graph.get('source_field_hashes', {})
        if (set(actual) != set(wanted) or not set(wanted) <= set(expected)
                or source_field_hashes(actual) != {name: expected[name] for name in wanted}):
            raise NotAdmitted('SOURCE_BINDING', 'Task source values differ from their approved binding')
    _views['views'][task_id] = view
    return view, dict(graph_part_cache_hit=False, graph_part_read_seconds=read - began,
                      graph_part_seconds=perf_counter() - began, graph_part_bytes=length,
                      graph_part_source=source if carried else 'range_read')
