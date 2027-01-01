"""Global opt-in request overhead, isolated from the shared whole-reader model."""
from math import ceil
from .streaming_io import BUFFER_BYTES


# The request residual was fitted by nonnegative least squares on 206 warm leaf executions.
REQUEST_SECONDS = 0.060475006532520977


def request_overhead(node, metadata, fitted, model):
    output_bytes = max(node.get('predicted_bytes', 0),
                       node.get('predicted_rows', 0) * metadata['output_row_width_bytes'])
    # Greedy flushes can leave unused space. Two adjacent retained buffers
    # exceed the limit; cap the estimate by the original per-chunk publication.
    limit = fitted.get('io_buffer_bytes', BUFFER_BYTES)
    parts = (min(fitted['chunks'] + 1, max(1, ceil(2 * output_bytes / limit) + 1))
             if limit else fitted['chunks'] + 1)
    gets, puts = fitted['range_gets'], 2 * parts + 1
    waves = fitted.get('range_get_waves', gets)
    existing = node.get('io_gets', 0) * model.object_request_seconds
    seconds = max(0, (waves + puts) * REQUEST_SECONDS - existing)
    return dict(streaming_range_gets=gets, streaming_output_parts=parts, streaming_put_requests=puts,
                streaming_range_get_waves=waves, streaming_request_units=waves+puts,
                streaming_request_seconds=REQUEST_SECONDS, streaming_request_overhead_seconds=seconds,
                streaming_latency_scope='Warm leaf residual per GET wave or serial PUT. Values for larger buffers are estimates.')
