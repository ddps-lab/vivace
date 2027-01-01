"""Global exchange work by carrier, independent of query or dataset names.

Ready interval messages require normalization at a consumer. Full scalar
states can finalize through exact row values; projected columnar states and
witness identity sets retain their columnar path. Their per-row restoration
costs are fitted globally alongside serialization and logical-byte transfer.
"""

DECODER_KINDS = ('ready', 'full_state', 'columnar')


def decoder_kind(node, *, compilation=None):
    summary = node.children[0].interface.summary if node.children else None
    if summary is None:
        # task_exec first tries ready_merge, then ready_merge_then_leaf. These
        # paths keep typed columns through union/coalescing and pointwise gates;
        # they do not construct Python Record/Fraction objects per input row.
        if compilation is not None and node.children and all(
                c.interface == node.children[0].interface for c in node.children):
            suffix = [a for a in node.actions if a.rule != 'MERGE']
            def columnar_action(action):
                if action.at >= len(compilation.query.ops):
                    return False
                kind = compilation.query.ops[action.at].kind
                if kind in ('gate', 'select', 'project'):
                    return action.rule in ('APPLY', 'COMPLETE', 'POINTWISE', 'WITNESS')
                # ready_merge.try_merge_then_leaf passes the ready table to
                # fast.try_leaf. Native at/fold lift and finalize consume those
                # columns without restoring the input as Python records.
                return (kind in ('at', 'fold')
                        and action.rule in ('LIFT', 'FINALIZE')
                        and action.summary is not None
                        and action.summary.functional is None)
            if all(columnar_action(a) for a in suffix):
                return 'columnar'
        return 'ready'
    if summary.representation == 'full' and any(a.rule == 'FINALIZE' and a.summary == summary for a in node.actions):
        return 'full_state'
    return 'columnar'


def price_exchange(node, model, *, read_bytes=0, write_bytes=0, serialized_rows=0,
                   decoded_rows=(0, 0, 0), witness_read_bytes=0):
    """Replace generic object I/O for remote edges; reprice CPU at its tier."""
    if model.exchange_coefficients is None:
        return node
    from .cost import price_tier
    byte_s, encode_s, *decode_s = model.exchange_coefficients
    transfer = read_bytes + write_bytes
    codec = serialized_rows * encode_s + sum(n * c for n, c in zip(decoded_rows, decode_s))
    cpu = node.get('reference_cpu_seconds', node['predicted_cpu_seconds'])
    seconds = cpu + node.get('predicted_io_seconds', node['predicted_seconds'] - node['predicted_cpu_seconds'])
    io = transfer * byte_s
    return price_tier({**node,
        'predicted_seconds': seconds - transfer / model.object_bytes_per_second + io + codec,
        'predicted_cpu_seconds': cpu + codec,
        'io_bytes': node['io_bytes'] - transfer,
        'exchange_read_bytes': read_bytes, 'exchange_write_bytes': write_bytes,
        'exchange_witness_read_bytes': witness_read_bytes,
        'exchange_serialized_rows': serialized_rows, 'exchange_decoded_rows': list(decoded_rows),
        'exchange_reference_cpu_seconds': codec, 'exchange_io_seconds': io,
    }, model)
