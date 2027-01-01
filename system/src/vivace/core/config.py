"""Dataset and query specifications for Vivace."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from vivace.paths import INPUT_ROOT
from vivace.core.storage import (
    get_vivace_data_mode,
    get_vivace_s3_bucket,
)

SHARED_COLD_ROOT_ENV = 'VIVACE_SHARED_COLD_ROOT'


@dataclass(frozen=True)
class DatasetSpec:
    id: str
    name: str
    dedup_data_path: str
    raw_data_path: str
    raw_file_prefix: str
    pk_columns: tuple[str, ...]
    s3_dedup_data_path: str | None = None
    time_column: str = 'Time'
    instance_type_column: str = 'InstanceType'
    region_column: str = 'Region'
    sentinel_columns: tuple[str, ...] = ()
    interval_stable_columns: tuple[str, ...] = ()
    pk_null_fill_value: str = 'N/A'
    default_query_spec_id: str = 'default'
    default_snapshot_mode: str = 'slot_grid'
    exact_snapshot_mode: str = 'slot_grid'
    raw_rows_are_full_snapshots: bool = True
    full_snapshot_baseline_note: str | None = None
    # Declared upper bounds in UTF-8 bytes for individual string values.
    column_byte_widths: tuple[tuple[str, int], ...] = ()

    def declared_byte_widths(self) -> dict[str, int]:
        return dict(self.column_byte_widths)

    def unsupported_interval_stable_columns(
        self,
        columns: list[str] | tuple[str, ...],
    ) -> tuple[str, ...]:
        stable = set(self.interval_stable_columns)
        seen: set[str] = set()
        unsupported: list[str] = []
        for column in columns:
            if column in seen:
                continue
            seen.add(column)
            if column not in stable:
                unsupported.append(column)
        return tuple(unsupported)

    def require_interval_stable_columns(
        self,
        columns: list[str] | tuple[str, ...],
        *,
        operation: str,
    ) -> None:
        unsupported = self.unsupported_interval_stable_columns(columns)
        if not unsupported:
            return

        requested = ', '.join(dict.fromkeys(columns))
        supported = ', '.join(self.interval_stable_columns) if self.interval_stable_columns else '(none)'
        raise ValueError(
            f"{operation} requires predicates on interval_stable_columns for dataset '{self.id}'. "
            f"Requested: {requested}. Unsupported: {', '.join(unsupported)}. "
            f"Supported interval_stable_columns: {supported}"
        )


@dataclass(frozen=True)
class QuerySpec:
    id: str
    dataset_id: str
    selection_column: str
    selection_threshold: float
    selection_op: str
    secondary_condition_column: str
    secondary_condition_threshold: float
    secondary_condition_op: str
    group_column: str
    aggregation_value_column: str
    aggregation_value_threshold: float
    aggregation_value_op: str
    count_threshold: int


DATASETS: dict[str, DatasetSpec] = {
    'aws': DatasetSpec(
        id='aws',
        name='AWS',
        dedup_data_path=str(INPUT_ROOT / 'aws'),
        raw_data_path=str(INPUT_ROOT / 'aws'),
        raw_file_prefix='spotlake_raw_',
        pk_columns=('InstanceType', 'Region', 'AZ'),
        s3_dedup_data_path='s3://example.invalid/inputs/aws',
        sentinel_columns=('SPS', 'IF', 'SpotPrice', 'Savings'),
        interval_stable_columns=('SPS', 'T3', 'T2', 'IF', 'OndemandPrice', 'SpotPrice', 'Savings'),
        # Observed maxima over 33 monthly files: 17, 14, 13 bytes.
        column_byte_widths=(('InstanceType', 32), ('Region', 32), ('AZ', 32)),
    ),
    'azure': DatasetSpec(
        id='azure',
        name='Azure',
        dedup_data_path=str(INPUT_ROOT / 'azure'),
        raw_data_path=str(INPUT_ROOT / 'azure'),
        raw_file_prefix='azure_raw_',
        pk_columns=('InstanceTier', 'InstanceType', 'Region', 'AZ'),
        s3_dedup_data_path='s3://example.invalid/inputs/azure',
        sentinel_columns=('IF', 'SpotPrice', 'Savings'),
        # Observed maxima over 12 monthly objects: 8, 30, 18, 6 bytes.
        column_byte_widths=(('InstanceTier', 16), ('InstanceType', 64), ('Region', 32), ('AZ', 16)),
        interval_stable_columns=('Score', 'IF', 'OndemandPrice', 'SpotPrice', 'Savings'),
        default_snapshot_mode='observed_events',
        exact_snapshot_mode='observed_events',
        raw_rows_are_full_snapshots=False,
    ),
}


def _bucket_adjusted_s3_path(path: str | None) -> str | None:
    if path is None:
        return None
    bucket = get_vivace_s3_bucket()
    suffix = path.removeprefix('s3://example.invalid')
    return f's3://{bucket}{suffix}'


def _resolve_storage_mode(spec: DatasetSpec) -> DatasetSpec:
    if get_vivace_data_mode() != 's3':
        return spec
    if spec.s3_dedup_data_path is None:
        raise ValueError(
            f"Dataset '{spec.id}' does not provide an S3 cold path for VIVACE_DATA_MODE=s3."
        )
    return replace(spec, dedup_data_path=_bucket_adjusted_s3_path(spec.s3_dedup_data_path))


def _shared_cold_root_env_name(dataset_id: str) -> str:
    return f'VIVACE_SHARED_COLD_ROOT_{dataset_id.upper().replace("-", "_")}'


def _apply_shared_cold_root_env_override(spec: DatasetSpec) -> DatasetSpec:
    dataset_env = _shared_cold_root_env_name(spec.id)
    dataset_root = os.environ.get(dataset_env, '').strip()
    if dataset_root:
        return replace(spec, dedup_data_path=dataset_root)

    shared_root = os.environ.get(SHARED_COLD_ROOT_ENV, '').strip()
    if shared_root:
        root = os.path.abspath(os.path.expanduser(shared_root))
        external = os.path.abspath(INPUT_ROOT)
        if os.path.commonpath((os.path.abspath(spec.dedup_data_path), external)) == external:
            changes = {'dedup_data_path': os.path.join(root, os.path.relpath(spec.dedup_data_path, external))}
            if os.path.commonpath((os.path.abspath(spec.raw_data_path), external)) == external:
                changes['raw_data_path'] = os.path.join(root, os.path.relpath(spec.raw_data_path, external))
            return replace(spec, **changes)
        return replace(spec, dedup_data_path=os.path.join(shared_root, spec.id))

    return spec


def apply_dedup_path_override(spec: DatasetSpec, dedup_data_path: str | None) -> DatasetSpec:
    if not dedup_data_path:
        return spec
    return replace(spec, dedup_data_path=dedup_data_path)


QUERY_SPECS: dict[str, dict[str, QuerySpec]] = {
    'aws': {
        'default': QuerySpec(
            id='default',
            dataset_id='aws',
            # Chosen as a low-cost tail filter; exploratory checks placed 0.05
            # near the lower ~10-17% of provider price distributions.
            selection_column='SpotPrice',
            selection_threshold=0.05,
            selection_op='lt',
            # AWS SPS >= 3 selects the top availability class. Combined with
            # SpotPrice < 0.05, the conjunction still has useful selectivity.
            secondary_condition_column='SPS',
            secondary_condition_threshold=3,
            secondary_condition_op='ge',
            group_column='Region',
            aggregation_value_column='SpotPrice',
            aggregation_value_threshold=0.05,
            aggregation_value_op='lt',
            # Region-level market-depth threshold; stays meaningful on AWS.
            count_threshold=100,
        ),
    },
    'azure': {
        'default': QuerySpec(
            id='default',
            dataset_id='azure',
            # Chosen as a low-cost tail filter; exploratory checks placed 0.05
            # near the lower ~10-17% of provider price distributions.
            selection_column='SpotPrice',
            selection_threshold=0.05,
            selection_op='lt',
            secondary_condition_column='Savings',
            secondary_condition_threshold=50,
            secondary_condition_op='ge',
            group_column='Region',
            aggregation_value_column='SpotPrice',
            aggregation_value_threshold=0.05,
            aggregation_value_op='lt',
            # Large-provider market-depth threshold; leave aligned with AWS.
            count_threshold=100,
        ),
    },
}


# The catalog binds the actual scale and Parquet object. The default below
# follows the h1 input directory used in the validation guide.
for _tpcbih_relation, _tpcbih_extra in (
    ('orders_state', ('status', 'custkey')),
    ('customer_balance_state', ()),
    ('partsupp_availqty_state', ()),
    ('customer_nation_app_state', ('nationkey',)),
    ('partsupp_supplycost_app_state', ('supplycost',)),
):
    _tpcbih_id = 'tpcbih_' + _tpcbih_relation
    DATASETS[_tpcbih_id] = DatasetSpec(
        id=_tpcbih_id,
        name='TPC-BiH ' + _tpcbih_relation,
        dedup_data_path=str(INPUT_ROOT / 'h1_m10' / 'state'),
        raw_data_path=str(INPUT_ROOT / 'h1_m10' / 'state'),
        raw_file_prefix=_tpcbih_relation,
        pk_columns=('key',),
        s3_dedup_data_path='s3://example.invalid/inputs/h1_m10/state',
        time_column='From', instance_type_column='key', region_column='group',
        interval_stable_columns=('group', 'value', *_tpcbih_extra),
        default_snapshot_mode='observed_events', exact_snapshot_mode='observed_events',
        raw_rows_are_full_snapshots=False,
    )
    QUERY_SPECS[_tpcbih_id] = {'default': QuerySpec(
        id='default', dataset_id=_tpcbih_id,
        selection_column='value', selection_threshold=0, selection_op='ge',
        secondary_condition_column='value', secondary_condition_threshold=0, secondary_condition_op='ge',
        group_column='group', aggregation_value_column='value',
        aggregation_value_threshold=0, aggregation_value_op='ge', count_threshold=1,
    )}


def get_registered_dataset_spec(dataset: str) -> DatasetSpec:
    dataset_id = dataset.lower()
    if dataset_id not in DATASETS:
        available = ', '.join(DATASETS.keys())
        raise ValueError(f"Unknown dataset: '{dataset}'. Available: {available}")
    return DATASETS[dataset_id]


def get_dataset_spec(dataset: str) -> DatasetSpec:
    return _apply_shared_cold_root_env_override(
        _resolve_storage_mode(get_registered_dataset_spec(dataset))
    )


def get_query_spec(dataset: str, query_spec_id: str | None = None) -> QuerySpec:
    dataset_spec = get_dataset_spec(dataset)
    spec_id = query_spec_id or dataset_spec.default_query_spec_id
    if spec_id not in QUERY_SPECS[dataset_spec.id]:
        available = ', '.join(QUERY_SPECS[dataset_spec.id].keys())
        raise ValueError(
            f"Unknown query spec: '{spec_id}' for dataset '{dataset_spec.id}'. Available: {available}"
        )
    return QUERY_SPECS[dataset_spec.id][spec_id]


def resolve_dataset_spec(dataset: str | DatasetSpec) -> DatasetSpec:
    if isinstance(dataset, DatasetSpec):
        return dataset
    return get_dataset_spec(dataset)


def resolve_dataset_spec_with_override(
    dataset: str | DatasetSpec,
    *,
    dedup_data_path: str | None = None,
) -> DatasetSpec:
    return apply_dedup_path_override(resolve_dataset_spec(dataset), dedup_data_path)


def resolve_query_spec(
    dataset: str | DatasetSpec,
    query_spec: str | QuerySpec | None = None,
) -> QuerySpec:
    dataset_spec = resolve_dataset_spec(dataset)
    if isinstance(query_spec, QuerySpec):
        return query_spec
    return get_query_spec(dataset_spec.id, query_spec)


def get_provider_config(provider: str) -> dict:
    """Legacy compatibility wrapper. Prefer DatasetSpec APIs in new code."""
    spec = get_dataset_spec(provider)
    return {
        'name': spec.name,
        'data_path': spec.dedup_data_path,
        'raw_data_path': spec.raw_data_path,
        'raw_file_prefix': spec.raw_file_prefix,
        'pk_columns': list(spec.pk_columns),
        'time_column': spec.time_column,
        'instance_type_column': spec.instance_type_column,
        'region_column': spec.region_column,
        'sentinel_columns': list(spec.sentinel_columns),
        'interval_stable_columns': list(spec.interval_stable_columns),
        'pk_null_fill_value': spec.pk_null_fill_value,
        'default_query_spec_id': spec.default_query_spec_id,
        'default_snapshot_mode': spec.default_snapshot_mode,
        'exact_snapshot_mode': spec.exact_snapshot_mode,
        'raw_rows_are_full_snapshots': spec.raw_rows_are_full_snapshots,
        'full_snapshot_baseline_note': spec.full_snapshot_baseline_note,
    }


__all__ = [
    'DatasetSpec',
    'QuerySpec',
    'DATASETS',
    'QUERY_SPECS',
    'get_registered_dataset_spec',
    'get_dataset_spec',
    'get_query_spec',
    'resolve_dataset_spec',
    'resolve_dataset_spec_with_override',
    'resolve_query_spec',
    'get_provider_config',
]
