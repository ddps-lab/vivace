"""Price the physical input selected by the same certificate as the reader."""
from .input_forms import select_source_form


def has_form_metadata(source):
    return bool(source.get('prepared_events') or source.get('forms')
                or any(s.get('forms') for s in source.get('join_inputs', {}).values()))


def selected_binding(compilation, source, node=None):
    selected = select_source_form(compilation, source, node=node)
    if any(s.get('forms') for s in source.get('join_inputs', {}).values()):
        selected = {**selected, 'join_inputs': {
            name: select_source_form(compilation, value)
            for name, value in source['join_inputs'].items()}}
    return selected


def physical_source_key(compilation, source, node=None):
    # Includes the selected digest/order, runtime binding and full catalog.
    # Both changes in the available choices and in the chosen object matter.
    from .native_planning import metadata_source_key, observation_source_key
    return (observation_source_key(source), metadata_source_key(selected_binding(compilation, source, node)))


def source_profile(compilation, node, source, profile, original):
    selected = selected_binding(compilation, source, node)
    if selected is not source:
        from .native_planning import metadata_profile, metadata_source_key
        original = metadata_profile({'selected': selected}, profile)['source_nodes']['selected']
        original = {**original, 'selected_form': selected.get('selected_form', 'interval'),
                    'physical_source_sha256': metadata_source_key(selected),
                    'selected_join_forms': {name: value.get('selected_form', 'interval')
                                            for name, value in selected.get('join_inputs', {}).items()}}
    if selected.get('prepared_events'):
        from .layout_events import source_profile as prepared_profile
        original = prepared_profile(compilation, node, selected, original)
    return original


def join_profile(compilation, node, profile):
    """A reducer reads its co-located inputs using each input's form selector."""
    sources = profile.get('source_descriptors', {})
    owned = {t.name: sources[t.name] for t in compilation.layout.tiles
             if t.cells <= node.cells and t.name in sources}
    if not any(s.get('forms') for source in owned.values() for s in source.get('join_inputs', {}).values()):
        return {}
    from .native_planning import metadata_profile
    bound = {name: selected_binding(compilation, source) for name, source in owned.items()}
    priced = metadata_profile(bound, profile)
    return {**{k: priced[k] for k in ('join_input_rows', 'join_input_bytes', 'join_input_gets')},
            'selected_join_forms': {f'{tile}/{name}': value.get('selected_form', 'interval')
                for tile, source in bound.items() for name, value in source.get('join_inputs', {}).items()}}
