"""Stable string-field ownership shared by materializers and join contracts."""
from dataclasses import dataclass
from hashlib import sha256

from .algebra import NotAdmitted


HASH_FUNCTION = 'sha256_utf8_first8_be_mod_v1'


def shard_of(value, modulus):
    if not isinstance(value, str):
        raise NotAdmitted('CO_PARTITION', 'Partition fields require non-null strings')
    return int.from_bytes(sha256(value.encode('utf-8')).digest()[:8], 'big') % modulus


def hash_sql(expression, modulus):
    """DuckDB's SHA256, with exactly the same unsigned first-eight-byte rule."""
    return f"(CAST('0x' || substr(sha256({expression}), 1, 16) AS UBIGINT) % {modulus})"


def scan_identity_affinity(path, footer, partition_field, *, batch_rows=131072):
    """Prove an immutable routing field over the entire original history.

    Every primary-key history must carry one non-null routing value. The scan
    groups by the primary key, so it assumes no physical order, and binds the
    result to the object's footer identity (bytes, footer digest, rows).
    """
    from pathlib import Path
    import polars as pl
    import pyarrow as pa
    import pyarrow.parquet as pq
    from .key_ranges import footer_digest, validate_footer

    path = Path(path)
    if type(batch_rows) is not int or batch_rows < 1:
        raise NotAdmitted('IDENTITY_AFFINITY', 'Positive scan batch size required')
    if not isinstance(partition_field, str) or not partition_field:
        raise NotAdmitted('IDENTITY_AFFINITY', 'A native routing column is required')
    primary = list(footer.get('key_columns', ()))
    with path.open('rb') as stream:
        identity = dict(bytes=path.stat().st_size, footer_sha256=footer_digest(stream), etag=footer.get('etag'))
    validate_footer(footer, identity, primary)
    parquet = pq.ParquetFile(path)
    columns = list(dict.fromkeys([*primary, partition_field]))
    if not set(columns) <= set(parquet.schema_arrow.names):
        raise NotAdmitted('IDENTITY_AFFINITY', 'Routing column is absent from the original object')
    field_type = parquet.schema_arrow.field(partition_field).type
    domain = ('int' if pa.types.is_integer(field_type) else
              'str' if pa.types.is_string(field_type) or pa.types.is_large_string(field_type) else None)
    if domain is None:
        raise NotAdmitted('IDENTITY_AFFINITY', 'Routing field needs an integer or string physical type')
    frame = pl.scan_parquet(path).select(columns)
    summary = frame.group_by(primary).agg(
        pl.col(partition_field).n_unique().alias('values'),
        pl.col(partition_field).null_count().alias('nulls'),
        pl.len().alias('rows')).collect(engine='streaming')
    if summary['nulls'].sum():
        raise NotAdmitted('IDENTITY_AFFINITY', 'Routing fields must be non-null native integers or strings')
    if summary.height and summary['values'].max() > 1:
        raise NotAdmitted('IDENTITY_AFFINITY', 'Routing field changes within a primary-key history')
    rows = int(summary['rows'].sum()) if summary.height else 0
    with path.open('rb') as stream:
        if path.stat().st_size != identity['bytes'] or footer_digest(stream) != identity['footer_sha256']:
            raise NotAdmitted('IDENTITY_AFFINITY', 'Original object changed during the full scan')
    if rows != footer['rows']:
        raise NotAdmitted('IDENTITY_AFFINITY', 'Routing scan rows differ from the footer')
    return dict(kind='native_identity_affinity_v1', verification='full_scan',
                bytes=identity['bytes'], footer_sha256=identity['footer_sha256'],
                primary_key=primary, partition_field=partition_field,
                partition_type=domain, rows_verified=rows,
                identities_verified=summary.height, immutable=True, null_partition_rows=0)


def validate_identity_affinity(proof, obj, footer, partition_field):
    """Check a routing proof against the immutable input object and its footer metadata."""
    from .key_ranges import validate_footer
    validate_footer(footer, obj, footer.get('key_columns', ()) if isinstance(footer, dict) else ())
    if (not isinstance(proof, dict)
            or proof.get('kind') != 'native_identity_affinity_v1'
            or proof.get('verification') != 'full_scan'
            or proof.get('immutable') is not True
            or proof.get('bytes') != obj.get('bytes')
            or ('footer_sha256' in proof and proof['footer_sha256'] != obj.get('footer_sha256'))
            or ('footer_sha256' not in proof and (not obj.get('sha256')
                                                 or proof.get('object_sha256') != obj.get('sha256')))
            or proof.get('primary_key') != footer.get('key_columns')
            or proof.get('partition_field') != partition_field
            or proof.get('partition_type') not in ('int', 'str')
            or type(proof.get('rows_verified')) is not int
            or proof['rows_verified'] != footer['rows']
            or type(proof.get('identities_verified')) is not int
            or not 0 <= proof['identities_verified'] <= proof['rows_verified']
            or (proof['identities_verified'] == 0) != (proof['rows_verified'] == 0)
            or type(proof.get('null_partition_rows')) is not int
            or proof['null_partition_rows'] != 0):
        raise NotAdmitted('IDENTITY_AFFINITY', 'Routing-field proof differs from the complete original history')


@dataclass(frozen=True)
class CoPartition:
    # Raw input name -> immutable string field. Logical key uses the native
    # JSON identity, so a foreign key and the referenced key hash identically.
    fields: tuple[tuple[str, str], ...]
    modulus: int
    function: str = HASH_FUNCTION

    def validate(self, keys, inputs):
        names = [name for name, _ in self.fields]
        if (self.function != HASH_FUNCTION or type(self.modulus) is not int
                or self.modulus < 1 or keys != tuple(f'b{i}' for i in range(self.modulus))
                or len(names) != len(set(names)) or set(names) != {'history', *inputs}
                or any(not isinstance(f, str) or not f or f.startswith(('$', '__'))
                       for _, f in self.fields)):
            raise NotAdmitted('CO_PARTITION', 'Invalid immutable-field hash contract')

    def unit_of(self, values, relation='history'):
        field = dict(self.fields).get(relation)
        if field not in values:
            raise NotAdmitted('CO_PARTITION', 'Missing partition field for ' + relation)
        return f'b{shard_of(values[field], self.modulus)}'


def certified_joins(query, contract):
    """Conservative lineage: unchanged raw fields, raw RHS, left key identity.

    Aggregation, rekeying and derived inputs end this proof. Their existing
    global completion rule remains available.
    """
    if contract is None:
        return frozenset()
    fields = dict(contract.fields)
    left = fields.get('history')
    raw = {i.name for i in query.inputs if not i.source}
    result = set()
    for i, op in enumerate(query.ops):
        if op.kind == 'select' or op.kind == 'extend':
            continue  # extend only admits fresh fields
        if op.kind == 'map' and left != 'value':
            continue
        if op.kind == 'project' and left in op.columns:
            continue
        if (op.kind == 'aligned_join' and len(op.columns) >= 4
                and op.columns[0] in raw and op.columns[1] == left
                and op.columns[2] == fields.get(op.columns[0])
                and op.columns[3] == 'key'):
            result.add(i)
            continue
        break
    return frozenset(result)


def validate_source_certificate(contract, source, units, relation='history'):
    proof = source.get('co_partition') or {}
    if (proof.get('function') != contract.function
            or proof.get('modulus') != contract.modulus
            or proof.get('field') != dict(contract.fields).get(relation)
            or type(proof.get('shard')) is not int
            or not 0 <= proof['shard'] < contract.modulus
            or units != {f"b{proof.get('shard')}"}
            or proof.get('verified_sha256') != source.get('sha256')
            or proof.get('verified_rows') != source.get('rows_before_admission')
            or proof.get('validation') != 'all_rows_and_immutable_identity_v1'
            or source.get('carry_sources')):
        raise NotAdmitted('CO_PARTITION', 'Native object differs from its verified shard contract')
