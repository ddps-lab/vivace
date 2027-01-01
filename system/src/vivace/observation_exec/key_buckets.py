"""Assign keys to disjoint buckets during a time-to-key exchange. All occurrences of a key must reach
one reducer across the full time window."""
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
import json

import polars as pl

from .algebra import NotAdmitted

KINDS = ('modulo', 'hash', 'range')
SEPARATOR = '\x1f'
FUNCTION_TEXT = {
    'modulo': 'bucket = int(canonical decimal key text) mod count',
    'hash': 'bucket = int.from_bytes(sha256(U+001F.join(key texts)).digest()[:8], "big") mod count',
    'range': 'bucket = bisect_right(cuts, native key prefix) over half-open footer ranges',
}


@dataclass(frozen=True)
class KeyBuckets:
    kind: str
    columns: tuple[str, ...]
    key_types: tuple[str, ...]
    count: int
    cuts: tuple[tuple[int | str, ...], ...] = ()

    @property
    def units(self):
        return tuple(f'b{i}' for i in range(self.count))

    def validate(self, keys=None):
        if (self.kind not in KINDS or type(self.count) is not int or self.count < 1
                or type(self.columns) is not tuple or not self.columns
                or len(set(self.columns)) != len(self.columns)
                or any(type(c) is not str or not c for c in self.columns)
                or type(self.key_types) is not tuple or len(self.key_types) != len(self.columns)
                or any(t not in ('int', 'str') for t in self.key_types)
                or type(self.cuts) is not tuple):
            raise NotAdmitted('KEY_BUCKETS', 'Invalid key-bucket routing contract')
        if keys is not None and tuple(keys) != self.units:
            raise NotAdmitted('KEY_BUCKETS', 'Bucket units must be b0..b{count-1}')
        if self.kind == 'modulo' and len(self.columns) != 1:
            raise NotAdmitted('KEY_BUCKETS', 'Modulo buckets route one integer key column')
        if self.kind in ('modulo', 'hash') and self.cuts:
            raise NotAdmitted('KEY_BUCKETS', 'Only range buckets have cuts')
        if self.kind == 'range':
            if len(self.cuts) != self.count - 1:
                raise NotAdmitted('KEY_BUCKETS', 'Range buckets need count - 1 cuts')
            width = None
            for cut in self.cuts:
                if (type(cut) is not tuple or not cut or len(cut) > len(self.columns)
                        or (width is not None and len(cut) != width)
                        or any(type(v) is not (int if kind == 'int' else str)
                               for v, kind in zip(cut, self.key_types))):
                    raise NotAdmitted('KEY_BUCKETS', 'Range cuts must be native key prefixes of one width')
                width = len(cut)
            if any(a >= b for a, b in zip(self.cuts, self.cuts[1:])):
                raise NotAdmitted('KEY_BUCKETS', 'Range cuts must be strictly increasing')

    @property
    def width(self):
        return len(self.cuts[0]) if self.cuts else len(self.columns)

    def certificate(self):
        """Why every partial state of one key reaches exactly one reducer."""
        return dict(kind=self.kind, columns=list(self.columns), key_types=list(self.key_types),
                    count=self.count, function=FUNCTION_TEXT[self.kind],
                    cuts=[list(c) for c in self.cuts] if self.kind == 'range' else None,
                    basis=('The bucket is a deterministic function of the immutable native primary key '
                           'only (not of the producing tile, row order or a runtime statistic). Every '
                           'producer routes each partial-state row with this function and every '
                           'reducer of bucket b reads exactly the b part of every producer, so all '
                           'partial states of one key meet in one reducer and the merge law there sees '
                           'the same multiset of tile states as a single global merge.'))

    def _native(self, texts):
        values = []
        for text, kind in zip(texts, self.key_types):
            if kind == 'int':
                if type(text) is int:
                    values.append(text)
                    continue
                if (type(text) is not str or not text or text.startswith('+')
                        or (text.startswith('0') and text != '0') or text.startswith('-0')):
                    raise NotAdmitted('KEY_BUCKETS', 'Integer key is not a canonical decimal')
                try:
                    values.append(int(text))
                except ValueError as error:
                    raise NotAdmitted('KEY_BUCKETS', 'Integer key is not a canonical decimal') from error
            else:
                if type(text) is not str:
                    raise NotAdmitted('KEY_BUCKETS', 'String key column expected')
                values.append(text)
        return values

    def index_of_texts(self, texts):
        """Bucket index of one key given its column texts (in `columns` order)."""
        if len(texts) != len(self.columns):
            raise NotAdmitted('KEY_BUCKETS', 'Key arity differs from the routing contract')
        if self.kind == 'hash':
            text = SEPARATOR.join(str(t) for t in texts)
            return int.from_bytes(sha256(text.encode()).digest()[:8], 'big') % self.count
        values = self._native(texts)
        if self.kind == 'modulo':
            return values[0] % self.count
        return bisect_right(self.cuts, tuple(values[:self.width]))

    def unit_of(self, key):
        try:
            fields = json.loads(key)
            texts = [fields[c] for c in self.columns]
        except (ValueError, TypeError, KeyError) as error:
            raise NotAdmitted('KEY_BUCKETS', 'Identity is outside the native key domain') from error
        return self.units[self.index_of_texts(texts)]


def _key_frame(table, description, columns):
    """Columns of native key texts (one per key column) for every row, or None for a literal key."""
    field = (description.get('fields') or {}).get('key')
    if field is None:
        raise NotAdmitted('KEY_BUCKETS', 'Partial state carries no key identity')
    kind = field.get('kind')
    if kind == 'literal':
        return None
    if kind == 'json_struct':
        column = table[field['column']]
        names = [f.name for f in column.dtype.fields]
        if set(columns) - set(names):
            raise NotAdmitted('KEY_BUCKETS', 'Key struct lacks a routing column')
        return pl.DataFrame([column.struct.field(c).cast(pl.String).alias(c) for c in columns])
    if kind == 'string':
        column = table[field['column']]
        try:
            decoded = column.str.json_decode(pl.Struct({c: pl.String for c in columns}))
        except pl.exceptions.PolarsError as error:
            raise NotAdmitted('KEY_BUCKETS', 'Key text is not a native JSON identity') from error
        return pl.DataFrame([decoded.struct.field(c).alias(c) for c in columns])
    raise NotAdmitted('KEY_BUCKETS', 'Unsupported key identity encoding')


def bucket_indices(table, description, buckets):
    """Bucket index (UInt32 series) of every row of a columnar partial state.

    Vectorized for modulo and one-column range functions; hash and composite
    ranges evaluate `index_of_texts` once per distinct key. Every path is the
    function `unit_of` applies to the same key.
    """
    if not table.height:
        return pl.Series('bucket', [], dtype=pl.UInt32)
    field = description['fields']['key']
    if field.get('kind') == 'literal':
        index = buckets.unit_of(field['value'])
        return pl.Series('bucket', [buckets.units.index(index)] * table.height, dtype=pl.UInt32)
    keys = _key_frame(table, description, buckets.columns)
    if keys.null_count().sum_horizontal().item():
        raise NotAdmitted('KEY_BUCKETS', 'Null native keys have no bucket')
    if buckets.kind == 'modulo':
        text = keys[buckets.columns[0]]
        native = text.cast(pl.Int64, strict=False)
        if native.null_count():
            native = text.cast(pl.Int128, strict=False)
        # A text that casts back to itself is the canonical decimal of its integer.
        if native.null_count() or (native.cast(pl.String) != text).any():
            raise NotAdmitted('KEY_BUCKETS', 'Integer key is not a canonical decimal')
        count = buckets.count
        # Floor modulo for either sign convention of the engine's remainder.
        return (((native % count) + count) % count).cast(pl.UInt32).alias('bucket')
    if buckets.kind == 'range' and buckets.width == 1:
        text = keys[buckets.columns[0]]
        if buckets.key_types[0] == 'int':
            native = text.cast(pl.Int64, strict=False)
            if native.null_count() or (native.cast(pl.String) != text).any():
                raise NotAdmitted('KEY_BUCKETS', 'Integer key is not a canonical decimal')
            cuts = pl.Series('cuts', [c[0] for c in buckets.cuts], dtype=pl.Int64)
        else:
            native = text
            cuts = pl.Series('cuts', [c[0] for c in buckets.cuts], dtype=pl.String)
        return cuts.search_sorted(native, side='right').cast(pl.UInt32).alias('bucket')
    distinct = keys.unique(maintain_order=True)
    mapping = distinct.with_columns(pl.Series('bucket', [
        buckets.index_of_texts(list(row)) for row in distinct.iter_rows()], dtype=pl.UInt32))
    return keys.join(mapping, on=list(buckets.columns), how='left', maintain_order='left')['bucket']


def split_buckets(table, description, buckets):
    """{unit: (frame, description)} for every bucket, empty frames included, rows in input order."""
    units = buckets.units
    if not table.height:
        return {u: (table, {**description, 'rows': 0}) for u in units}
    index = bucket_indices(table, description, buckets)
    column = '__vivace_bucket'
    if column in table.columns:
        raise NotAdmitted('KEY_BUCKETS', 'Reserved routing column in a partial state')
    groups = table.with_columns(index.alias(column)).partition_by(
        column, as_dict=True, maintain_order=True, include_key=False)
    empty = table.clear()
    result = {}
    for number, unit in enumerate(units):
        frame = groups.get((number,), empty)
        result[unit] = frame, {**description, 'rows': frame.height}
    return result
