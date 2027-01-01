"""Choose equivalent physical input forms from query requirements and metadata.

The producer certifies each alternative against one immutable history tile.
Selection uses row work, then stored bytes, then a stable form name. It has no
timing observations, per-query IDs, fitted coefficients or cloud access.
"""
from .algebra import NotAdmitted
from .layout_events import compatibility, query_compatible

INTERVAL_FORMS = ('standard_icp', 'sorted_icp')
FORM_NAMES = (*INTERVAL_FORMS, 'events')
PHYSICAL_FIELDS = ('local_path', 's3_uri', 'bytes', 'sha256', 'rows_before_admission',
                   'sorted_by', 'identity_sort', 'prepared_events', 'co_partition')


def sorted_identity(source):
    return (source.get('pk_columns') == ['key']
            and source.get('sorted_by') == ['key', 'From']
            and source.get('identity_sort') == 'single_string_json_ascii')


def _needs_identity_order(compilation):
    # The ready-table coalescer before a unary identity gate can use this
    # order. Hash joins and direct aggregate lifts receive no order credit:
    # their join/group/endpoint order need not match the stored identity.
    if compilation.query.inputs:
        return False
    for op in compilation.query.ops:
        if op.kind == 'select':
            continue
        return op.kind == 'transition' or op.kind == 'gate' and op.by == 'key'
    return False


def form_score(compilation, name, source):
    """(input rows + rows requiring identity order, stored bytes, name)."""
    physical = source['prepared_events'] if name == 'events' else source
    rows = physical['rows'] if name == 'events' else physical['rows_before_admission']
    size = physical['bytes']
    if any(type(n) is not int or n < 0 for n in (rows, size)):
        raise NotAdmitted('INPUT_FORM', 'Forms require nonnegative integer rows/bytes')
    sort_rows = rows if name != 'events' and _needs_identity_order(compilation) and not sorted_identity(source) else 0
    return rows + sort_rows, size, name


def choose_form(query_compilation, tile_forms):
    """Return a form name from fully bound source alternatives; pure function.

    Events must satisfy the global additive snapshot certificate. Certified
    key order saves one full-row ordering pass before an identity gate.
    Otherwise rows/bytes rank the compatible inputs. Unknown forms fail closed.
    The actual node may require a stricter event fallback at execution time.
    """
    choices = []
    for name, source in tile_forms.items():
        if name not in FORM_NAMES or source.get('format') != 'native_icp':
            raise NotAdmitted('INPUT_FORM', 'Unknown or non-ICP form')
        if name == 'sorted_icp' and not sorted_identity(source):
            raise NotAdmitted('INPUT_FORM', 'Sorted ICP lacks its identity-order certificate')
        if name == 'events' and not query_compatible(query_compilation, source):
            continue
        choices.append(form_score(query_compilation, name, source))
    if not choices:
        raise NotAdmitted('INPUT_FORM', 'No compatible interval or event input')
    return min(choices)[2]


def bound_forms(source):
    """Overlay only physical fields; runtime windows/bindings remain intact."""
    certificate = source.get('form_equivalence')
    if (not certificate or certificate.get('schema_version') != 1
            or certificate.get('dataset') != source['dataset']
            or certificate.get('interval_rows') != source['rows_before_admission']
            or certificate.get('projection') != 'tpcbih_state_v1'):
        raise NotAdmitted('INPUT_FORM', 'Missing or incompatible form-equivalence certificate')
    from .native import to_utc
    if not (certificate.get('epoch') == source['epoch']
            and to_utc(certificate['start']) <= to_utc(source['start'])
            < to_utc(source['end']) <= to_utc(certificate['end'])):
        raise NotAdmitted('INPUT_FORM', 'Form equivalence does not cover this window/epoch')
    base = {k: v for k, v in source.items() if k not in (*PHYSICAL_FIELDS, 'forms')}
    choices = {}
    for name, form in source['forms'].items():
        if form.get('form_equivalence') != certificate:
            raise NotAdmitted('INPUT_FORM', 'Alternative refers to a different logical tile')
        if form.get('rows_before_admission') != certificate['interval_rows']:
            raise NotAdmitted('INPUT_FORM', 'Interval alternatives must represent the same rows')
        choices[name] = {**base, **{k: form[k] for k in PHYSICAL_FIELDS if k in form}}
        if name != 'events':
            choices[name].pop('prepared_events', None)
    if not set(choices) & set(INTERVAL_FORMS):
        raise NotAdmitted('INPUT_FORM', 'An interval fallback is required')
    return choices


def select_source_form(compilation, source, *, node=None):
    """Bind a form inside the reader without mutating a source descriptor.

    Physical ranges and carry ownership bind one object; keep that reader.
    Time refinement, group overrides and explicit kernels remain in force.
    """
    if (not source.get('forms') or source.get('carry_sources')
            or source.get('read_mode') == 'certified_ranges'
            or any(source.get(k) for k in ('row_group_range', 'physical_hash_bucket', 'pk_bucket_partition'))):
        return source
    choices = bound_forms(source)
    if source.get('_point_data_estimate') and source.get('_point_original_source'):
        # Lifetime ablation changes numeric forecasts for the existing
        # physical input choice. Keep its real compatibility/order decision.
        actual = select_source_form(compilation, source['_point_original_source'], node=node)
        name = actual['selected_form']
        return {**choices[name], 'selected_form': name,
                'form_selection_score': actual['form_selection_score'],
                'form_selection_basis': 'unchanged physical form; point-data forecast sizes'}
    name = choose_form(compilation, choices)
    if name == 'events' and node is not None and compatibility(compilation, node, choices[name])[0] is None:
        choices.pop('events')
        name = choose_form(compilation, choices)
    return {**choices[name], 'selected_form': name,
            'form_selection_score': list(form_score(compilation, name, choices[name]))}
