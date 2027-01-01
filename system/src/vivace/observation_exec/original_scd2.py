"""Map TPC-BiH Parquet columns to the interval representation at read time.

Plan key ranges on the physical columns before encoding the key for execution.
The adapter retains integer amounts and half-open intervals."""
from datetime import datetime, timezone
import polars as pl
from .algebra import NotAdmitted

RELATIONS = {
    'orders_state': (('orderkey',), 'totalprice_cents'),
    'customer_balance_state': (('custkey',), 'acctbal_cents'),
    'partsupp_availqty_state': (('partkey', 'suppkey'), 'availqty'),
}
OPEN_END_US = 253402214400000000
OPEN_END = datetime(9999, 12, 31, tzinfo=timezone.utc)


def adapter_relation(source):
    adapter = source.get('schema_adapter')
    if adapter is None:
        return None
    if (not isinstance(adapter, dict) or adapter.get('kind') != 'tpcbih_scd2_v1'
            or adapter.get('relation') not in RELATIONS):
        raise NotAdmitted('NATIVE_SCHEMA', 'Unsupported original SCD2 adapter')
    return adapter['relation']


def raw_key_columns(source):
    relation = adapter_relation(source)
    return list(RELATIONS[relation][0]) if relation else list(source['pk_columns'])


def interval_columns(source, route):
    """Physical bindings of the scalar-key SCD2 adapter, before text/decimal conversion.

    Keys tagged 'key' denote exactly the canonical single-component key string
    made by adapt_original. Other adapters can supply the same contract.
    """
    relation = adapter_relation(source)
    if relation is None:
        return None
    keys, amount = RELATIONS[relation]
    if len(keys) != 1:
        return None
    fields = {'key': ('key', keys[0]), 'group': ('literal', 'all'),
              'value': ('number', amount, 100 if amount.endswith('_cents') else 1)}
    if relation == 'orders_state':
        fields.update(custkey=('key', 'custkey'), status=('string', 'status'))
    if route not in fields or fields[route][0] != 'key':
        return None
    return fields


def physical_columns(source, requested):
    """Every physical column of the relation: the upper bound that memory and
    request pricing use for an adapted source, whatever the query asks for."""
    relation = adapter_relation(source)
    if not relation:
        return list(requested)
    keys, value = RELATIONS[relation]
    return list(dict.fromkeys([*keys, value, 'sys_start', 'sys_end',
                              *(['custkey', 'status'] if relation == 'orders_state' else [])]))


def projected_columns(source, requested):
    """Physical columns that the requested logical columns are computed from.

    `requested` names the adapter's outputs ('key', 'value', 'group', 'From',
    'To', 'status', 'custkey'); a physical column name passes through. Both
    endpoints are always read: every reader clips to the query window.
    """
    relation = adapter_relation(source)
    if not relation:
        return list(requested)
    keys, value = RELATIONS[relation]
    full = physical_columns(source, [])
    wanted = set(requested)
    chosen = {'sys_start', 'sys_end'} | (wanted & set(full))
    if 'key' in wanted:
        chosen.update(keys)
    if 'value' in wanted:
        chosen.add(value)
    return [c for c in full if c in chosen]


def adapt_original(frame, source, columns=None):
    """Preserve cents exactly, including negative and >2**53 integer values.

    Explicit SCD2 endpoints require no carry reconstruction or input sorting in
    _finalize_pre_materialized_intervals. No key/From ordering claim is emitted.
    Downstream ordered kernels retain their existing sort obligations.

    `columns` (logical names, as given to `projected_columns`) limits the
    outputs to those columns plus 'group', 'From' and 'To'; the frame then
    needs only their physical inputs. None builds every output.
    """
    relation = adapter_relation(source)
    if relation is None:
        return frame
    keys, value = RELATIONS[relation]
    schema = frame.collect_schema() if isinstance(frame, pl.LazyFrame) else frame.schema
    wanted = None if columns is None else set(columns)
    with_key = wanted is None or 'key' in wanted
    with_value = wanted is None or 'value' in wanted
    needed = physical_columns(source, []) if wanted is None else projected_columns(source, wanted)
    integers = [*(keys if with_key else ()), 'sys_start', 'sys_end']
    if any(c not in schema for c in needed) or any(schema[c] != pl.Int64 for c in integers):
        raise NotAdmitted('NATIVE_SCHEMA', 'Raw TPC-BiH keys and timestamps must be Int64')
    if with_value and not schema[value].is_integer():
        raise NotAdmitted('NATIVE_SCHEMA', 'Raw TPC-BiH value must be integer')
    outputs = []
    if with_key:
        outputs.append(pl.concat_str([pl.col(c).cast(pl.String) for c in keys], separator='|').alias('key'))
    if with_value:
        amount = pl.col(value)
        if value.endswith('_cents'):
            # Multiplication in Decimal avoids both binary64 and integer division.
            from decimal import Decimal
            amount = (amount.cast(pl.Decimal(38, 0)) * pl.lit(Decimal('0.01'))).cast(pl.Decimal(38, 2))
        outputs.append(amount.alias('value'))
    outputs += [pl.lit('all').alias('group'),
                pl.col('sys_start').cast(pl.Datetime('us', 'UTC')).alias('From'),
                pl.when(pl.col('sys_end') == OPEN_END_US).then(pl.lit(OPEN_END))
                .otherwise(pl.col('sys_end').cast(pl.Datetime('us', 'UTC'))).alias('To')]
    if relation == 'orders_state':
        if wanted is None or 'status' in wanted:
            outputs.append(pl.col('status'))
        if wanted is None or 'custkey' in wanted:
            outputs.append(pl.struct(pl.col('custkey').cast(pl.String).alias('key')).struct.json_encode().alias('custkey'))
    return frame.select(outputs)
