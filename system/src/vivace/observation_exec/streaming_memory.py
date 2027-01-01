"""Estimate memory for a streamed leaf from metadata, including its read buffers and active state."""
from dataclasses import dataclass, replace
from math import ceil, floor, isfinite
from .streaming_io import BUFFER_BYTES, metadata_ranges, request_profile


@dataclass(frozen=True)
class StreamingMemory:
    runtime_bytes: float = 272 * 1024**2
    column_copies: float = 4.5
    state_bytes_per_item: float = 160.0

    def __post_init__(self):
        if any(not isfinite(x) or x <= 0 for x in
               (self.runtime_bytes, self.column_copies, self.state_bytes_per_item)):
            raise ValueError('Positive finite global streaming coefficients required')

    def peak(self, rows, width, keys, endpoints=2, *, io_buffer_bytes=BUFFER_BYTES):
        return self.runtime_bytes + self.column_copies * rows * width + self.state_bytes_per_item * (keys + endpoints) + 5*io_buffer_bytes


def _footer_row_counts(source):
    """Row counts per row group from footer evidence only (inline index, descriptor or local footer)."""
    footer = (source.get('key_range') or {}).get('footer') or {}
    if isinstance(footer.get('row_groups'), list):
        return [g['rows'] for g in footer['row_groups']]
    reference = source.get('storage_descriptor')
    if isinstance(reference, dict) and reference.get('path'):
        from .storage_pricing import _load_read_descriptor
        _, descriptor = _load_read_descriptor(source)
        return [g['rows'] for g in descriptor['row_groups']]
    path = source.get('local_path')
    if path:
        from pathlib import Path
        import pyarrow.parquet as pq
        if Path(path).is_file():
            metadata = pq.ParquetFile(path).metadata
            return [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]
    return None


def metadata(compilation, node, source, profile):
    from .chunked_leaf import eligibility, ordering_contract
    from .source_memory import schema_widths
    from .metadata_bounds import source_statistics, predicate_rows
    if eligibility(compilation, node, source): return None
    contract, _ = ordering_contract(compilation, node, source)
    if contract is None: return None
    counts = _footer_row_counts(source)
    if counts is None: return None
    widths, origin = schema_widths(source)
    if widths is None: return None
    from vivace.core.config import resolve_dataset_spec
    ds = resolve_dataset_spec(source['dataset'])
    columns = set([*source['pk_columns'], 'From', 'To', source['group_column'], source['value_column'],
        *ds.sentinel_columns, 'Ceased', *[source.get('extra_columns', {}).get(n, n)
        for n in compilation.analysis.live[0] - {'key','group','value'}]]) & widths.keys()
    width = sum(widths[c] for c in columns)
    if not isfinite(width) or width <= 0 or not {*source['pk_columns'], 'From', 'To'} <= columns:
        return None
    piece = source.get('row_group_range') or dict(start=0, stop=len(counts))
    groups = list(range(piece['start'], piece['stop']))
    bucket = source.get('pk_bucket_partition')
    from .native_range import bucket_metadata
    index = bucket_metadata(source).get('bucket_row_group_index')
    if bucket and index and index.get('source_sha256') in (None, source.get('sha256')):
        m, p, j = bucket['bucket_count'], bucket['parts'], bucket['part']
        lo, hi = (j*m+p-1)//p, ((j+1)*m+p-1)//p
        groups = [i for i in groups if index['bounds'][i][1] >= lo and index['bounds'][i][0] < hi]
    scanned = sum(counts[i] for i in groups)
    keys = 0
    physical = source_statistics(source, profile)
    for action in node.actions:
        if action.rule != 'DEFER': continue
        op = compilation.query.ops[action.at]
        # A footer has no distinct-key count: every scanned row bounds the keys.
        bound = scanned
        if physical:
            bound = min(bound, physical['keys'], predicate_rows(physical, op.expression))
        keys += min(1, bound) if op.by == 'all' else bound
    key_width = sum(widths[c] + len(c.encode()) + 4 for c in source['pk_columns']) + 18
    return dict(row_groups=groups, row_counts=counts, column_width_bytes=width,
        columns=sorted(columns), schema_origin=origin, witness_keys_upper=keys,
        live_endpoints_upper=2, ordering_contract=contract, source_footer_sha256=source.get('footer_sha256'),
        output_row_width_bytes=max(width, key_width), source_bytes=source['bytes'],
        compressed_ranges=metadata_ranges(source, sorted(columns)))


def fit_chunk(meta, tier_mb, *, model=StreamingMemory(), safety_factor=1.25):
    """Largest RG-aligned chunk fitting peak * safety, or explicit rejection."""
    from .chunked_leaf import chunks
    if not isfinite(safety_factor) or safety_factor < 1: raise ValueError('Safety factor must be at least one')
    width, keys = meta['column_width_bytes'], meta['witness_keys_upper']
    groups, counts = meta['row_groups'], meta['row_counts']
    minimum = max((counts[i] for i in groups), default=1)
    spare = tier_mb*1024**2/safety_factor - model.peak(minimum, width, keys, io_buffer_bytes=0)
    if spare < 0: return None
    # One global cap; each task's allowance follows only its tier and metadata.
    io_buffer = min(BUFFER_BYTES, floor(spare/5))
    capacity = floor((tier_mb*1024**2/safety_factor - model.peak(0, width, keys, io_buffer_bytes=io_buffer)) / (model.column_copies*width))
    if capacity < minimum: return None
    partition = list(chunks(groups, counts, capacity))
    largest = max((sum(counts[i] for i in part) for part in partition), default=0)
    ranges = meta.get('compressed_ranges')
    requests = (request_profile(partition, ranges, io_buffer) if ranges is not None else None)
    gets = (requests['requests'] if requests else
            1 + len(groups) * len(meta.get('columns', ())) + ceil(meta.get('source_bytes', 0)/(256*1024)))
    return dict(max_chunk_rows=max(1, largest), chunks=max(1, len(partition)),
        range_gets=gets, range_get_waves=requests['waves'] if requests else gets, io_buffer_bytes=io_buffer,
        predicted_memory_bytes=model.peak(largest, width, keys, io_buffer_bytes=io_buffer),
        required_memory_bytes=model.peak(largest, width, keys, io_buffer_bytes=io_buffer)*safety_factor,
        memory_components=dict(runtime=model.runtime_bytes,
            chunk_columns=model.column_copies*largest*width,
            persistent_state=model.state_bytes_per_item*(keys+2), io_buffers=5*io_buffer),
        witness_keys_upper=keys, live_endpoints_upper=2, source_row_width_bytes=width)


def variants(candidates, configuration):
    """Enumerate streamed leaf allocations while retaining each reducer's memory requirement."""
    from .native_planning import _tier_assignment
    from .side_witness import round_plans
    from .runtime_common import leaf_nodes
    output = []
    for candidate in candidates:
        if (candidate.execution.get('exchange_time') or candidate.execution.get('exchange_key')
                or not candidate.model.memory_tiers_mb): continue
        memory = StreamingMemory(**{'runtime_bytes': candidate.model.base_memory_bytes,
                                    **configuration.get('coefficients', {})})
        eligible = {}
        for scope, comp, root, _ in round_plans(candidate.compilation, candidate.plan):
            for node in leaf_nodes(root):
                if len(node.sources) != 1: continue
                source = candidate.sources[node.sources[0]]
                meta = metadata(comp, node, source, candidate.profile)
                if meta: eligible[scope+node.node] = meta
        if not eligible: continue
        for tier in candidate.model.memory_tiers_mb:
            if tier not in (512, 1024, 1769): continue
            if configuration.get('leaf_tier') is not None and tier != configuration['leaf_tier']: continue
            nodes, options = [], {}
            assignment = dict(candidate.estimate['node_memory_mb'])
            for original in candidate.estimate['invocations']:
                name = original['node_id']
                meta = eligible.get(name)
                fitted = fit_chunk(meta, tier, model=memory, safety_factor=candidate.model.memory_safety_factor) if meta else None
                node = dict(original)
                if fitted:
                    node.update(fitted, streaming_memory_model='global_chunk_columns_witness_and_io_buffers',
                        memory_headroom_scope='entire chunk peak',
                        streaming_metadata={k:v for k,v in meta.items() if k != 'compressed_ranges'},
                        source_load_mode='certified_row_group_chunks',
                        source_loaded_rows=fitted['max_chunk_rows'],
                        source_load_bytes=fitted['max_chunk_rows']*meta['column_width_bytes'],
                        input_memory_mode='chunked_native_source')
                    from .streaming_latency import request_overhead
                    overhead = request_overhead(node, meta, fitted, candidate.model)
                    node.update(overhead)
                    node['predicted_io_seconds'] += overhead['streaming_request_overhead_seconds']
                    options[name] = dict(mode='chunked', max_chunk_rows=fitted['max_chunk_rows'],
                        io_buffer_bytes=fitted['io_buffer_bytes'])
                    assignment[name] = tier
                nodes.append(node)
            if not options: continue
            adjusted = replace(candidate, estimate={**candidate.estimate, 'invocations': nodes},
                execution={**candidate.execution, 'leaf_execution': options}, time_fallbacks=None)
            adjusted = _tier_assignment(adjusted, assignment)
            adjusted.estimate.update(streaming_enabled=True,
                streaming_prediction_scope='Larger buffers were checked locally. Remote memory and request counts are estimates.',
                peak_node_memory_bytes=max(n['predicted_memory_bytes'] for n in adjusted.estimate['invocations']))
            # _tier_assignment's legacy rule exempts its runtime floor from
            # headroom. Enforce this consumer's stricter entire-peak rule.
            for n in adjusted.estimate['invocations']:
                if n['node_id'] in options:
                    n['memory_headroom_scope'] = 'entire chunk peak'
                    n['required_memory_bytes'] = n['predicted_memory_bytes']*candidate.model.memory_safety_factor
                    n['fits_tier'] = n['required_memory_bytes'] <= n['memory_mb']*1024**2
            adjusted.estimate['fits_memory'] = all(n['fits_tier'] for n in adjusted.estimate['invocations'])
            output.append(adjusted)
    return output
