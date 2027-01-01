"""Bind a worker's compact key-range metadata to the Parquet footer it must read."""
from dataclasses import replace
from hashlib import sha256

from .runtime_common import json_bytes

MODE = 'footer_v1'


class FooterBindings:
    """One compilation's compacted footer evidence; never a mutable global cache."""

    def __init__(self):
        self._by_identity = {}
        self.compacted = self.full = 0
        self.groups_removed = 0

    def footer(self, obj):
        from .key_ranges import INDEX_KIND, binding
        footer = (obj.get('key_range') or {}).get('footer')
        if not isinstance(footer, dict) or footer.get('kind') != INDEX_KIND:
            return footer
        if obj.get('row_group_range') is not None:
            self.full += 1
            return footer
        hit = self._by_identity.get(id(footer))
        if hit is None or hit[0] is not footer:
            hit = self._by_identity[id(footer)] = (footer, binding(footer))
            self.groups_removed += len(footer['row_groups'])
        self.compacted += 1
        return hit[1]

    def sources(self, sources):
        def source(value):
            result = dict(value)
            if isinstance(value.get('key_range'), dict):
                footer = self.footer(value)
                if footer is not None:
                    result['key_range'] = {**value['key_range'], 'footer': footer}
            if value.get('carry_sources'):
                result['carry_sources'] = [source(obj) for obj in value['carry_sources']]
            if value.get('join_inputs'):
                result['join_inputs'] = {name: source(child) for name, child in value['join_inputs'].items()}
            return result
        return {name: source(value) for name, value in sources.items()}

    def layout(self, layout, sources):
        from .serde import encode
        if layout.key_range_ownership is None:
            return layout
        bare = replace(layout, snapshot='reference-v1')
        return replace(bare, snapshot=sha256(json_bytes({'sources': sources, 'layout': encode(bare)})).hexdigest())


DIGESTED = '_digested_sources'          # (sources, their snapshot digest) of a candidate made in this process


def compact_candidate(candidate):
    """Compile a fresh physical source representation; keep the selected plan/tiers.

    Input row ownership, cuts, footer references and the selected plan are
    unchanged. The source snapshot changes with the wire representation.
    Range-exchange derivations keep the full footer index: their manifest
    coverage check reads the per-group bounds.
    """
    if candidate.compilation.layout.key_range_ownership is None or candidate.execution.get('key_exchange'):
        return candidate, dict(mode='full_index', compacted_footers=0, full_footers=0)
    from .serde import decode, encode
    binder = FooterBindings()
    sources = binder.sources(candidate.sources)
    layout = binder.layout(candidate.compilation.layout, sources)
    compilation = replace(candidate.compilation, layout=layout)
    execution = dict(candidate.execution)
    if execution.get('exchange_time'):
        contract = dict(execution['exchange_time'])
        original = decode(contract['source_layout'])
        originals = binder.sources(contract['sources'])
        original = binder.layout(original, originals)
        execution['exchange_time'] = {**contract, 'sources': originals, 'source_layout': encode(original)}
    changed = replace(candidate, compilation=compilation, sources=sources, execution=execution)
    if layout is not candidate.compilation.layout:
        # the snapshot of this layout is the digest of these sources, made two lines above: `ordinary_graph` hands it on
        # so that the source check does not serialise them a second time
        object.__setattr__(changed, DIGESTED, (sources, layout.snapshot))
    return changed, dict(mode=MODE, compacted_footers=binder.compacted,
                         full_footers=binder.full, unique_row_groups_removed=binder.groups_removed)
