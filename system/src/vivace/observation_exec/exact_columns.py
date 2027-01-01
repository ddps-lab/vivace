"""Execution-local exact scaling for finite rational result columns."""
from math import lcm
import polars as pl
from .fast import Unavailable


def scaled_fractions(table, description):
    """Use a common denominator only when every intermediate fits Int128.

    Wire descriptions stay unchanged. Large LCMs or numerators retain the
    rational fallback; no floating-point comparison or rounding is involved.
    """
    fields = dict(description['fields'])
    for index, (name, desc) in enumerate(fields.items()):
        if desc['kind'] != 'fraction':
            continue
        numerator = table[desc['numerator']].cast(pl.Int128, strict=False)
        denominator = table[desc['denominator']].cast(pl.Int128, strict=False)
        if numerator.null_count() != table[desc['numerator']].null_count():
            raise Unavailable('Rational numerator exceeds Int128')
        known = numerator.is_not_null()
        denominators = denominator.filter(known)
        if denominators.null_count() or (denominators.min() or 1) <= 0:
            raise Unavailable('Rational denominator exceeds the positive Int128 range')
        scale = 1
        for value in denominators.unique():
            scale = lcm(scale, int(value))
            if scale >= 2**126:
                raise Unavailable('Rational common denominator exceeds Int128')
        # Check before the multiplication. Python integers make this bound exact.
        bound = max(abs(int(numerator.min() or 0)), abs(int(numerator.max() or 0)))
        if bound * scale // int(denominators.min() or 1) >= 2**126:
            raise Unavailable('Rescaled rational numerator exceeds Int128')
        column = f'_rational_scaled_{index}'
        table = table.with_columns(numerator.alias(column), denominator.alias(column + '_d'))
        table = table.with_columns((pl.col(column) *
            (pl.lit(scale, dtype=pl.Int128) // pl.col(column + '_d'))).alias(column))
        fields[name] = {'kind': 'scaled', 'column': column, 'scale': str(scale)}
    return table, {**description, 'fields': fields}
