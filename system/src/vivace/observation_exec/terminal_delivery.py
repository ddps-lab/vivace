"""Refine a terminal MERGE-READY into an immutable union of completed objects."""

from dataclasses import replace
import json
from time import perf_counter, process_time
from hashlib import sha256
from math import isfinite
from .algebra import NotAdmitted
from .analysis import analyze
from .planner import Action, Compilation, contextual_infer, disjoint_outputs
from .kernels import Message, validate_messages, query_id, execute_node
from .serde import encode, decode, encode_cells


def eligible(query, layout, root):
    if (
        not root.children
        or root.interface.deferred
        or root.interface.summary is not None
        or root.interface.prefix != len(query.ops)
        or any(a.rule != "MERGE" for a in root.actions)
        or any(c.interface != root.interface for c in root.children)
    ):
        return False
    def height(node):
        return 1 + max((height(c) for c in node.children), default=-1)
    if len({height(c) for c in root.children}) != 1:
        return False  # the final barrier must contain every fragment producer
    schema = contextual_infer(query, layout)[0][-1]
    return disjoint_outputs(root.children, schema.consumed)



def delivery_kind(query, layout, root):
    """Ready children omit a merge root; a complete single task publishes itself."""
    if eligible(query, layout, root):
        return 'union'
    if (not root.children and root.interface.prefix == len(query.ops)
            and root.interface.summary is None and not root.interface.deferred
            and root.cells == frozenset(c for tile in layout.tiles for c in tile.cells)):
        return 'single_part'
    return None


def producers(root):
    """Physical tasks publishing completed results (the root itself for L=1)."""
    return root.children or (root,)


def _merge_proof(root):
    # A client-only MERGE-READY proof for one completed result. This node is
    # never inserted in a graph or counted/priced as a Lambda task.
    if root.children:
        return root
    child = replace(root, actions=(), sources=())
    return replace(root, children=(child,), actions=(Action('MERGE'),), sources=())


def write_union(compilation, root, store, references, name):
    kind = delivery_kind(compilation.query, compilation.layout, root)
    if kind is None:
        raise NotAdmitted("TERMINAL_DELIVERY", "The result still needs computation")
    if len(references) != len(producers(root)):
        raise NotAdmitted("COMPLETION_SET", "Missing final result fragment")
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(16, len(references))) as pool:
        headers = list(pool.map(store.read_header, references))
    skeletons = [
        Message(
            h["owner"],
            decode(h["cells"]),
            h["query_id"],
            h["snapshot"],
            decode(h["interface"]),
            [],
        )
        for h in headers
    ]
    validate_messages(_merge_proof(root), skeletons, compilation.query, compilation.layout)
    if any(
        h["records"].get("has_state") or h["records"].get("state_width")
        for h in headers
    ):
        raise NotAdmitted(
            "TERMINAL_DELIVERY", "A final fragment contains partial state"
        )
    schema = contextual_infer(compilation.query, compilation.layout)[0][-1]
    for h in headers:
        d = h["records"]
        if d.get("encoding") == "state_changes":
            raise NotAdmitted(
                "TERMINAL_DELIVERY", "A final fragment encodes state changes"
            )
        if d["rows"] and (
            not compilation.analysis.live[-1] <= set(d.get("fields", {}))
            or bool(d.get("temporal")) != (schema.kind == "timeline")
        ):
            raise NotAdmitted(
                "OUTPUT_SCHEMA", "Final fragment metadata differs from its interface"
            )
    shallow = replace(
        root, children=tuple(replace(c, children=(), actions=()) for c in root.children)
    )
    header = {
        "encoding": "ready_union",
        "owner": root.node,
        "cells": encode_cells(root.cells),
        "query_id": query_id(compilation.query),
        "snapshot": compilation.layout.snapshot,
        "interface": encode(root.interface),
        "query": encode(compilation.query),
        "layout": encode(compilation.layout),
        "node": encode(shallow),
        "observation_aware": bool(root.compression),
        "fragments": references,
        # The fragments' headers, read above, travel in the manifest; its reader fetches each payload
        # without first fetching the header object.
        "fragment_headers": headers,
        "parts": [_part(reference, h) for reference, h in zip(references, headers)],
        "client_operation": "union_sort_coalesce" if schema.kind == "timeline" else "union_validate_identity",
        "contract_version": 1,
        "delivery_kind": kind,
        "records": {
            "rows": sum(h["records"]["rows"] for h in headers),
            "has_state": False,
            "state_width": 0,
        },
        "return_equivalence": "snapshot_equivalent",
        "materialized": False,
    }
    return store.put(
        name + ".json",
        json.dumps(header, sort_keys=True, separators=(",", ":")).encode(),
    )


def read_union(store, header, *, trace=None):
    from .ready_merge import try_merge, ColumnarReady
    from .codec import encode_records

    query, layout, root = (decode(header[k]) for k in ("query", "layout", "node"))
    if delivery_kind(query, layout, root) is None or (
        header["query_id"],
        header["snapshot"],
        decode(header["interface"]),
        decode(header["cells"]),
    ) != (query_id(query), layout.snapshot, root.interface, root.cells):
        raise NotAdmitted("TERMINAL_DELIVERY", "Union manifest differs from its proof")
    comp = Compilation(
        query, layout, [], [], analyze(query, enabled=header["observation_aware"])
    )
    read_at = perf_counter()
    carried = header.get('fragment_headers')
    if carried is not None:
        # The manifest's digest covers the carried headers; each payload is
        # verified against its header's reference when it is read.
        if len(carried) != len(header['fragments']):
            raise NotAdmitted('COMPLETION_SET', 'Union manifest carries a different number of fragment headers')
        pairs = list(zip(store.read_payload_tables(carried), carried))
    else:
        pairs = store.read_tables(header['fragments'])
    read_seconds = perf_counter() - read_at
    parts = [_part(r, h) for r, (_, h) in zip(header['fragments'], pairs)]
    if (len(pairs) != len(producers(root))
            or any(t.height != h['records']['rows'] for t, h in pairs)
            or sum(t.height for t, _ in pairs) != header['records']['rows']
            or ('parts' in header and parts != header['parts'])):
        raise NotAdmitted('COMPLETION_SET', 'Result part manifest differs from its verified fragments')
    merge_at = perf_counter()
    merge_root = _merge_proof(root)
    result = try_merge(comp, merge_root, store, header["fragments"], pairs=pairs)
    if result is None:
        result = execute_node(
            comp, merge_root, messages=[store.read_message(r) for r in header["fragments"]]
        )
    if isinstance(result, ColumnarReady):
        table, description = result.table, result.description
    else:
        table, description = encode_records(result.records)
    if trace is not None:
        trace.update(fragment_count=len(parts), part_count=sum(p['part_count'] for p in parts),
                     part_bytes=sum(p['bytes'] for p in parts), part_rows=sum(p['rows'] for p in parts),
                     parts=parts, client_operation=header.get('client_operation'),
                     delivery_kind=delivery_kind(query, layout, root),
                     client_read_seconds=read_seconds, client_merge_seconds=perf_counter() - merge_at)
    return table, {**header, "records": description, "materialized": True}



def _part(reference, header):
    payloads = header.get('fragments') if header.get('encoding') == 'columnar_parts' else [header['payload']]
    return dict(owner=header['owner'], reference=reference, rows=header['records']['rows'],
                part_count=len(payloads), bytes=sum(p.get('message_bytes', p['bytes'] + p.get('payload_bytes', 0))
                                                  for p in payloads))


def audit_receipt(receipt, tasks=None):
    """Result-part evidence shared by local checks and measurement_audit."""
    missing = []
    for key in ('client_read_seconds', 'client_merge_seconds', 'client_decode_seconds', 'client_get_requests'):
        value = receipt.get(key)
        if not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
            missing.append(key)
    parts = receipt.get('parts', [])
    owners = [p['owner'] for p in parts]
    if receipt.get('fragment_count') != len(parts):
        missing.append('fragment_count')
    if any(not p.get('reference', {}).get('sha256') for p in parts):
        missing.append('part digests')
    if not parts or len(owners) != len(set(owners)):
        missing.append('unique final fragment owners')
    for key, field in (('part_count', 'part_count'), ('part_bytes', 'bytes'), ('part_rows', 'rows')):
        if receipt.get(key) != sum(p[field] for p in parts):
            missing.append(key)
    if not receipt.get('canonical_sha256') or len(receipt['canonical_sha256']) != 64:
        missing.append('canonical_sha256')
    if 'client_aws_delta' in receipt:
        attempts = receipt['client_aws_delta'].get('api_attempts', {}).get('s3.GetObject', 0)
        if attempts < receipt.get('client_get_requests', 0):
            missing.append('client result GET meter coverage')
    if tasks is not None:
        actual = {t.get('owner', t.get('task_id')): t for t in tasks}
        for part in parts:
            task = actual.get(part['owner'])
            if task is None or task.get('rows') != part['rows']:
                missing.append('fragment task receipt: ' + part['owner'])
            elif task.get('output_payload_bytes') != part['bytes']:
                missing.append('fragment task bytes: ' + part['owner'])
    return dict(complete=not missing, missing=missing, fragment_owners=owners)


def read_result(store, reference, *, meter=None, table_digest=None):
    """Materialize a union with digest/ownership checks and part-aware client receipt.

    A columnar caller can supply its canonical SHA-256 function over a
    ColumnarReady result. This avoids converting large tables to Python
    records solely to compute the caller's own digest.
    """
    from .codec import decode_records
    from .algebra import canonical
    before, began, cpu = store.metrics(), perf_counter(), process_time()
    aws_before = meter.report() if meter is not None else None
    header = store.read_header(reference)
    if header.get('encoding') != 'ready_union':
        raise NotAdmitted('TERMINAL_DELIVERY', 'Expected a ready_union result manifest')
    trace = dict(terminal_delivery='ready_union', manifest_sha256=reference['sha256'])
    table, materialized = read_union(store, header, trace=trace)
    decode_at = perf_counter()
    # The merged columnar result is in memory here: client_table_seconds is the
    # endpoint before record decoding and the canonical digest of the records.
    trace.update(client_table_seconds=decode_at - began)
    if table_digest is None:
        records = decode_records(table, materialized['records'])
        message = Message(materialized['owner'], decode(materialized['cells']), materialized['query_id'],
                          materialized['snapshot'], decode(materialized['interface']), records)
        decoded_at = perf_counter()
        digest = sha256(repr(canonical(records)).encode()).hexdigest()
        count = len(records)
    else:
        from .ready_merge import ColumnarReady
        message = ColumnarReady(table, materialized['records'])
        decoded_at = decode_at
        digest = table_digest(message)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Expected a canonical table SHA-256")
        count = table.height
        trace["answer_check"] = "table"
    trace.update(client_decode_seconds=decoded_at - decode_at, result_rows=count,
                 canonical_sha256=digest, client_canonical_seconds=perf_counter() - decoded_at,
                 client_result_seconds=perf_counter() - began,
                 client_get_requests=store.metrics()['get_requests'] - before['get_requests'],
                 client_read_bytes=store.metrics()['object_bytes_read'] - before['object_bytes_read'])
    trace['client_cpu_seconds'] = process_time() - cpu
    if meter is not None:
        after = meter.report()
        trace['client_aws_delta'] = {key: {name: count - aws_before.get(key, {}).get(name, 0)
            for name, count in after.get(key, {}).items()}
            for key in ('api_attempts', 'logical_api_calls', 'hedge_duplicate_calls')}
    trace['audit'] = audit_receipt(trace)
    return message, trace
