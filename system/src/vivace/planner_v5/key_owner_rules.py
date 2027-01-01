"""Derive key-range ownership from the ordered key columns in the row-group footer statistics."""
from vivace.observation_exec.key_ranges import (CONSTANT_PREFIX, LEADING, PREFIX_RULES, footer_equi_cuts,
                                                     footer_range_manifest)

OPTIONS = (*PREFIX_RULES, 'auto')


def merged(footers):
    groups = sorted((g for f in footers for g in f['row_groups'] if g['rows']),
                    key=lambda g: (g['key_min'], g['key_max']))
    return dict(row_groups=groups)


def geometry(footers, parts, *, rule, width=None):
    """Owners, cuts and decode volume of footer equi-row cuts under one key-bound rule."""
    footers = list(footers)
    width = (width or 2) if rule == CONSTANT_PREFIX else 1
    cuts = footer_equi_cuts(merged(footers), parts, width=width)
    rows = sum(f['rows'] for f in footers)
    decoded, owner_rows = 0, [0] * (len(cuts) + 1)
    for footer in footers:
        manifest = footer_range_manifest(footer, cuts, columns=footer['key_columns'][:width])
        decoded += sum(r['decoded_row_upper'] for r in manifest['ranges'])
        for index, entry in enumerate(manifest['ranges']):
            owner_rows[index] += entry['rows_upper']
    return dict(rule=rule, width=width, requested_owners=parts, owners=len(cuts) + 1, cuts=cuts,
                rows=rows, decoded_rows_upper=decoded, decode_amplification=decoded / max(1, rows),
                max_owner_rows_upper=max(owner_rows), max_owner_share=max(owner_rows) / max(1, rows))


def choose(footers_by_rule, parts, *, option=LEADING, width=None):
    """(rule, report): the key-bound rule for `parts` owners and both geometries.

    `footers_by_rule` maps each rule to the footer indexes of every original
    under that rule. `option` is the planner option: a fixed rule, or `auto`.
    """
    if option not in OPTIONS:
        raise ValueError('Key-bound option must be leading, constant_prefix or auto')
    report = {rule: geometry(footers, parts, rule=rule, width=width) for rule, footers in footers_by_rule.items()}
    if option != 'auto':
        return option, dict(option=option, decision=option, geometries=report)
    lead, prefix = report[LEADING], report.get(CONSTANT_PREFIX)
    decision = (CONSTANT_PREFIX if prefix is not None and prefix['owners'] > lead['owners'] else LEADING)
    return decision, dict(option=option, decision=decision, geometries=report,
                          rule='constant prefix only when it reaches more owners than the leading column')


def owner_layout(sources, footers_by_rule, parts, *, option=LEADING, width=None):
    """(layout, bound sources, report) of `parts` key-range owners under the chosen key-bound rule.

    `footers_by_rule[rule]` maps each original's identity to its footer index
    under that rule. The ownership records the rule (KeyRangeOwnership.prefix_rule);
    the caller keeps `report` with the candidate (selection evidence and receipts).
    """
    from vivace.observation_exec.native_objects import key_range_manifest
    rule, report = choose({r: list(f.values()) for r, f in footers_by_rule.items()}, parts, option=option, width=width)
    geometry_of = report['geometries'][rule]
    pk = list(next(iter(sources.values()))['pk_columns'])
    spec, bound = key_range_manifest(list(sources.values()), footers_by_rule[rule],
                                     [list(c) for c in geometry_of['cuts']], columns=pk[:geometry_of['width']])
    return spec, bound, dict(report, owners=len(spec.keys), prefix_rule=spec.key_range_ownership.prefix_rule)
