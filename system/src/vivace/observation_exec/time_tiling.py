"""Refine certified native ownership so time-first reducers can complete K.

Refinement changes descriptors and plan geometry, never stored source bytes.
Each refined source retains its original object and carry objects. Readers clip
both interval history and co-located inputs to the same half-open time tile.
"""
from dataclasses import replace
from datetime import timedelta
from fractions import Fraction
from hashlib import sha256

from .algebra import NotAdmitted
from .native import to_utc
from .native_objects import validate_sources
from .planner import Tile
from .runtime_common import json_bytes
from .serde import encode


def refine_native_time(layout, sources, cuts):
    """Return (layout, sources, source_parent) for an exact time refinement.

    Cuts are rational seconds relative to the sources' common epoch. Existing
    cuts remain boundaries. Contribution-row ownership requires a separate
    piece-coverage certificate, so it is deliberately not reinterpreted here.
    """
    layout.validate()
    validate_sources(layout, sources)
    raw = tuple(cuts)
    if any(not isinstance(t, (int, Fraction)) or isinstance(t, bool) for t in raw):
        raise NotAdmitted('TIME_REFINEMENT', 'Time cuts must be exact rationals')
    cuts = tuple(Fraction(t) for t in raw)
    if (len(cuts) < 2 or any(a >= b for a, b in zip(cuts, cuts[1:]))
            or cuts[0] != layout.cuts[0] or cuts[-1] != layout.cuts[-1]
            or not set(layout.cuts) <= set(cuts)):
        raise NotAdmitted('TIME_REFINEMENT', 'Refinement must preserve all old cuts and the window')
    if layout.contribution_partition:
        raise NotAdmitted('TIME_REFINEMENT', 'Row-piece coverage needs its own refinement certificate')
    epochs = {to_utc(s['epoch']) for s in sources.values()}
    if len(epochs) != 1:
        raise NotAdmitted('TIME_REFINEMENT', 'Native sources must share one epoch')
    epoch = epochs.pop()
    if any((t * 1_000_000).denominator != 1 for t in cuts):
        raise NotAdmitted('TIME_REFINEMENT', 'Native cuts must be representable in microseconds')

    def window(source, start, end):
        if to_utc(source['epoch']) != epoch:
            raise NotAdmitted('TIME_REFINEMENT', 'Co-located source epoch differs')
        result = {**source, 'start': start, 'end': end}
        if 'join_inputs' in source:
            result['join_inputs'] = {name: window(child, start, end)
                                     for name, child in source['join_inputs'].items()}
        return result

    tiles, refined, parents = [], {}, {}
    for tile in layout.tiles:
        times = {t for _, t in tile.cells}
        if len(times) != 1:
            raise NotAdmitted('TIME_REFINEMENT', 'Native refinement needs one original time tile per source')
        old = times.pop()
        keys = {k for k, _ in tile.cells}
        for t, (a, b) in enumerate(zip(cuts, cuts[1:])):
            if not layout.cuts[old] <= a < b <= layout.cuts[old + 1]:
                continue
            name = f'{tile.name}/time/{t}'
            start = (epoch + timedelta(microseconds=int(a * 1_000_000))).isoformat()
            end = (epoch + timedelta(microseconds=int(b * 1_000_000))).isoformat()
            tiles.append(Tile(name, frozenset((k, t) for k in keys)))
            refined[name] = window(sources[tile.name], start, end)
            parents[name] = tile.name
    spec = replace(layout, cuts=cuts, tiles=tuple(tiles), snapshot='reference-v1')
    spec.validate()
    digest = sha256(json_bytes({'sources': refined, 'layout': encode(spec)})).hexdigest()
    spec = replace(spec, snapshot=digest)
    # The digest was just taken over these same objects; do not serialize them twice.
    validate_sources(spec, refined, snapshot_digest=digest)
    return spec, refined, parents


def uniform_cuts(layout, parts):
    """Split each existing atom evenly; reject precision loss in the adapter."""
    if not isinstance(parts, int) or isinstance(parts, bool) or parts < 1:
        raise NotAdmitted('TIME_REFINEMENT', 'Positive time partition count required')
    return tuple(a + (b - a) * Fraction(i, parts)
                 for a, b in zip(layout.cuts, layout.cuts[1:]) for i in range(parts)) + (layout.cuts[-1],)


def window_cuts(layout, parts, *, microseconds=False):
    """Add a window-wide grid while preserving prepared atom boundaries."""
    if type(parts) is not int or parts < 1:
        raise NotAdmitted('TIME_REFINEMENT', 'Positive time partition count required')
    a,b=layout.cuts[0],layout.cuts[-1]
    if microseconds:
        if (a*1_000_000).denominator!=1 or (b*1_000_000).denominator!=1:
            raise NotAdmitted('TIME_REFINEMENT','Native window boundaries need microsecond precision')
        start,end=int(a*1_000_000),int(b*1_000_000)
        if end-start<parts:raise NotAdmitted('TIME_REFINEMENT','Time pieces must have positive native width')
        grid={Fraction(start+(end-start)*i//parts,1_000_000) for i in range(parts+1)}
    else:
        grid={a+(b-a)*Fraction(i,parts) for i in range(parts+1)}
    return tuple(sorted(set(layout.cuts)|grid))
