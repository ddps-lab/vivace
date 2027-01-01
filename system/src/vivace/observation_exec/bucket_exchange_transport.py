"""Encode bucket contributions from a time slice for its destination reducers."""
from .algebra import NotAdmitted
from .serde import encode, decode, encode_cells

PACK_SUFFIX = '.key.pack'


def publish(store, name, compilation, node, result, contract):
    from .codec import encode_records
    from .kernels import query_id
    from .key_buckets import split_buckets
    from .native_objects import (EXCHANGE_ENCODE_PARALLELISM, EXCHANGE_OBJECT_MAX_BYTES,
                                 EXCHANGE_OBJECT_MIN_BYTES)
    from .ready_merge import ColumnarReady
    target = decode(contract['layout'])
    buckets = target.key_buckets
    if buckets is None or contract['source_snapshot'] != compilation.layout.snapshot:
        raise NotAdmitted('KEY_EXCHANGE', 'Exchange must bind its producing snapshot and bucket contract')
    if target.cuts != compilation.layout.cuts:
        raise NotAdmitted('KEY_EXCHANGE', 'Bucket refinement keeps every time cut')
    times = {t for _, t in node.cells}
    if len(times) != 1 or {k for k, _ in node.cells} != set(compilation.layout.keys):
        raise NotAdmitted('KEY_EXCHANGE', 'A producer owns all keys of one time atom')
    time = times.pop()
    by_unit, seen = {}, set()
    for child in (decode(x) for x in contract['targets']):
        cells = child.cells
        if child.interface != node.interface or len(cells) != 1 or seen & cells:
            raise NotAdmitted('KEY_EXCHANGE', 'Bucket ownership or state differs from its producer')
        unit, cell_time = next(iter(cells))
        if cell_time != time or unit not in buckets.units:
            raise NotAdmitted('KEY_EXCHANGE', 'Bucket cell lies outside the producer atom')
        seen |= cells
        by_unit[unit] = child
    if set(by_unit) != set(buckets.units):
        raise NotAdmitted('KEY_EXCHANGE', 'Parts must cover every bucket of the producer once')
    if isinstance(result, ColumnarReady):
        table, description, witnesses = result.table, result.description, result.witnesses
    else:
        table, description = encode_records(result.records)
        description['encoding'] = 'intervals'
        witnesses = result.witnesses
    if witnesses:
        raise NotAdmitted('KEY_EXCHANGE', 'Witness sets need their separate consumption contract')
    parts = split_buckets(table, description, buckets)
    snapshot, identity = target.snapshot, query_id(compilation.query)
    items = []
    for unit in buckets.units:
        frame, shape = parts[unit]
        child = by_unit[unit]
        items.append((child.node, frame, shape, dict(owner=child.node, cells=encode_cells(child.cells),
                                                     query_id=identity, snapshot=snapshot,
                                                     interface=encode(child.interface))))
    objects, references, payload = store.write_message_segments(
        name + PACK_SUFFIX, items, max_workers=EXCHANGE_ENCODE_PARALLELISM,
        max_object_bytes=EXCHANGE_OBJECT_MAX_BYTES, min_object_bytes=EXCHANGE_OBJECT_MIN_BYTES)
    rows = {by_unit[u].node: parts[u][0].height for u in buckets.units}
    exchange_parts = {alias: {**reference, 'rows': rows[alias]} for alias, reference in references.items()}
    first = objects[0]
    return {**first, 'key_pack': True, 'payload_bytes': payload, 'message_bytes': sum(o['bytes'] for o in objects),
            'pack_objects': len(objects), 'exchange_parts': exchange_parts}, table.height


def part_rows(parts):
    """{alias: rows} of a producer's committed parts (planner and receipt audits)."""
    return {alias: int(reference.get('rows', 0)) for alias, reference in parts.items()}


def execute_local(compilation, plan, sources, contract, *, node_memory_mb):
    """Run the certified producer and reducer workers serially, without an entrypoint adapter."""
    from dataclasses import replace
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from .bucket_exchange import derive
    from .codec import ObjectStore
    from .kernels import query_id
    from .runtime_common import leaf_nodes
    from .task_exec import worker
    original = decode(contract['source_layout'])
    proofs = derive(replace(compilation, layout=original), contract['sources'], decode(contract['buckets']), plan)
    if len(proofs) != 1:
        raise NotAdmitted('KEY_EXCHANGE', 'Local exchange needs one certified physical derivation')
    comp, root, refined, producers, routes, _, _ = proofs[0]
    if comp.layout != compilation.layout or refined != sources:
        raise NotAdmitted('KEY_EXCHANGE', 'Local refinement differs from its input sources')
    aliases = {n.node: n for n in leaf_nodes(root)}
    with TemporaryDirectory(prefix='vivace-key-exchange-serial-') as directory:
        store = ObjectStore(Path(directory))
        committed, metrics = {}, []

        def run(node, spec, inputs, output=None):
            shallow = replace(node, children=tuple(replace(c, children=(), actions=()) for c in node.children))
            task = dict(job_id='local-key-exchange', stage_id='serial', task_id=node.node,
                        query_id=query_id(compilation.query), query=encode(compilation.query), layout=encode(spec),
                        node=encode(shallow), observation_aware=bool(plan.compression),
                        observer_mode=compilation.analysis.observer_mode, vectorized=True, inputs=inputs,
                        output_name='outputs/' + node.node.replace('/', '_'), memory_mb=node_memory_mb[node.node])
            if output is not None:
                task['key_exchange_output'] = output
            result = worker(directory, None, object_store=store, task_document=task)
            metrics.append({'owner': node.node, **result['metrics']})
            return result
        for name, node in producers.items():
            output = dict(layout=encode(comp.layout), source_snapshot=original.snapshot,
                          targets=[encode(aliases[alias]) for alias, producer in routes.items() if producer == name])
            result = run(node, original, [contract['sources'][s] for s in node.sources], output)
            committed.update(result['exchange_parts'])

        def visit(node):
            if node.node in committed:
                return
            for child in node.children:
                visit(child)
            committed[node.node] = run(node, comp.layout, [committed[c.node] for c in node.children])['output']
        visit(root)
        return store.read_message(committed[root.node]), metrics
