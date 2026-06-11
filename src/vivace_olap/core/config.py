"""Dataset and query specifications for VIVACE OLAP."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from vivace_olap.paths import REPO_ROOT
from vivace_olap.core.storage import (
    get_vivace_olap_data_mode,
    get_vivace_olap_s3_bucket,
)

BASE_PATH = os.path.abspath(REPO_ROOT / 'datasets')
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


WIKI_REVISION_SIZE_FORMS_ROOT = (
    REPO_ROOT
    / 'datasets'
    / 'EXTERNAL_TEMPORAL_DATASETS'
    / 'MEDIAWIKI_HISTORY'
    / 'derived'
    / 'revision_size'
    / 'forms_enwiki_200101_200812_halfmonth'
)
WIKI_REVISION_SIZE_RAW_ROOT = (
    REPO_ROOT
    / 'datasets'
    / 'EXTERNAL_TEMPORAL_DATASETS'
    / 'MEDIAWIKI_HISTORY'
    / 'derived'
    / 'revision_size'
)
WIKI_REVISION_SIZE_S3_FORMS_ROOT = (
    's3://vivace-spotlake-data/experiments/external_temporal_datasets/'
    'mediawiki_history/revision_size/forms_enwiki_200101_200812_halfmonth'
)
WIKI_REVISION_SIZE_LATEST_FORMS_ROOT = (
    REPO_ROOT
    / 'datasets'
    / 'EXTERNAL_TEMPORAL_DATASETS'
    / 'MEDIAWIKI_HISTORY'
    / 'derived'
    / 'revision_size'
    / 'forms_enwiki_202208_202605_halfmonth'
)
WIKI_REVISION_SIZE_LATEST_S3_FORMS_ROOT = (
    's3://vivace-spotlake-data/experiments/external_temporal_datasets/'
    'mediawiki_history/revision_size/forms_enwiki_202208_202605_halfmonth'
)
WIKI_REVISION_SIZE_CAMPAIGN_FORMS_ROOT = (
    REPO_ROOT
    / 'datasets'
    / 'EXTERNAL_TEMPORAL_DATASETS'
    / 'MEDIAWIKI_HISTORY'
    / 'derived'
    / 'revision_size'
    / 'forms_enwiki_202603_202605_month'
)
WIKI_REVISION_SIZE_CAMPAIGN_S3_FORMS_ROOT = (
    's3://vivace-spotlake-data/experiments/external_temporal_datasets/'
    'mediawiki_history/revision_size/forms_enwiki_202603_202605_month'
)
WIKI_REVISION_SIZE_DATASET_IDS = (
    'wikipedia_revision_size_scd2',
    'wikipedia_revision_size_interval',
    'wikipedia_revision_size_interval_duration',
    'wikipedia_revision_size_latest_scd2',
    'wikipedia_revision_size_campaign_202603_202605_month',
)
CAISO_LMP_DAM_FORMS_ROOT = (
    REPO_ROOT
    / 'datasets'
    / 'EXTERNAL_TEMPORAL_DATASETS'
    / 'POWER_MARKETS'
    / 'caiso_oasis'
    / 'derived'
    / 'forms_prc_lmp_dam_20260302_20260604_12atom'
)
CAISO_LMP_DAM_RAW_ROOT = (
    REPO_ROOT
    / 'datasets'
    / 'EXTERNAL_TEMPORAL_DATASETS'
    / 'POWER_MARKETS'
    / 'caiso_oasis'
    / 'derived'
    / 'prc_lmp_dam_all'
)
CAISO_LMP_DAM_S3_FORMS_ROOT = (
    's3://vivace-spotlake-data/experiments/external_temporal_datasets/'
    'power_markets/caiso_oasis/forms_prc_lmp_dam_20260302_20260604_12atom'
)
NOAA_ISD_WEATHER_FORMS_ROOT = (
    REPO_ROOT
    / 'datasets'
    / 'EXTERNAL_TEMPORAL_DATASETS'
    / 'WEATHER'
    / 'noaa_isd_global_hourly'
    / 'derived'
    / 'benchmark_campaign_202504_202604'
)
NOAA_ISD_WEATHER_S3_FORMS_ROOT = (
    's3://vivace-spotlake-data/experiments/external_temporal_datasets/'
    'weather/noaa_isd_global_hourly/benchmark_campaign_202504_202604'
)


def _wikipedia_revision_size_dataset_spec(
    *,
    dataset_id: str,
    form_dir: str,
    form_label: str,
    forms_root=WIKI_REVISION_SIZE_FORMS_ROOT,
    s3_forms_root: str = WIKI_REVISION_SIZE_S3_FORMS_ROOT,
) -> DatasetSpec:
    return DatasetSpec(
        id=dataset_id,
        name=f'Wikipedia revision-size temporal history ({form_label})',
        dedup_data_path=os.path.abspath(forms_root / form_dir),
        raw_data_path=os.path.abspath(WIKI_REVISION_SIZE_RAW_ROOT),
        raw_file_prefix='',
        pk_columns=('page_id',),
        s3_dedup_data_path=f'{s3_forms_root}/{form_dir}',
        time_column='From',
        instance_type_column='page_id',
        region_column='title',
        sentinel_columns=(),
        interval_stable_columns=('title', 'size', 'is_anon', 'is_minor'),
        default_snapshot_mode='observed_events',
        exact_snapshot_mode='observed_events',
        raw_rows_are_full_snapshots=False,
        full_snapshot_baseline_note=(
            'Wikipedia revision history is an external SCD2-family temporal '
            f'corpus registered here as the {form_label} cold-root form for '
            'remote VIVACE evaluation.'
        ),
    )


DATASETS: dict[str, DatasetSpec] = {
    'aws': DatasetSpec(
        id='aws',
        name='AWS',
        dedup_data_path=os.path.join(BASE_PATH, 'SPOT_DATA/Parquet_dedup'),
        raw_data_path=os.path.join(BASE_PATH, 'SPOT_DATA/SpotLake_Parquet_Raw'),
        raw_file_prefix='spotlake_raw_',
        pk_columns=('InstanceType', 'Region', 'AZ'),
        s3_dedup_data_path='s3://vivace-spotlake-data/aws',
        sentinel_columns=('SPS', 'IF', 'SpotPrice', 'Savings'),
        interval_stable_columns=('SPS', 'T3', 'T2', 'IF', 'OndemandPrice', 'SpotPrice', 'Savings'),
    ),
    'gcp': DatasetSpec(
        id='gcp',
        name='GCP',
        dedup_data_path=os.path.join(BASE_PATH, 'GCP_DATA/GCP_Parquet_dedup'),
        raw_data_path=os.path.join(BASE_PATH, 'GCP_DATA/GCP_Parquet_Raw'),
        raw_file_prefix='gcp_raw_',
        pk_columns=('InstanceType', 'Region'),
        s3_dedup_data_path='s3://vivace-spotlake-data/gcp',
        sentinel_columns=('SpotPrice', 'Savings'),
        interval_stable_columns=('OndemandPrice', 'SpotPrice', 'Savings'),
    ),
    # Maintainer note:
    # `azure` and `azure_rebuilt` intentionally refer to different Azure cold
    # corpora. Keep them distinct in planning/analysis work.
    'azure': DatasetSpec(
        id='azure',
        name='Azure',
        dedup_data_path=os.path.join(BASE_PATH, 'AZURE_DATA/Azure_Parquet_dedup'),
        raw_data_path=os.path.join(BASE_PATH, 'AZURE_DATA/Azure_Parquet_Raw'),
        raw_file_prefix='azure_raw_',
        pk_columns=('InstanceType', 'Region', 'AZ'),
        s3_dedup_data_path='s3://vivace-spotlake-data/azure',
        sentinel_columns=('IF', 'SpotPrice', 'Savings'),
        interval_stable_columns=('Score', 'IF', 'OndemandPrice', 'SpotPrice', 'Savings'),
        default_snapshot_mode='slot_grid',
        exact_snapshot_mode='slot_grid',
        raw_rows_are_full_snapshots=False,
        full_snapshot_baseline_note=(
            'Azure raw batches are partial snapshots; active PKs can be '
            'transiently absent. Raw parquet cache is not a sound dense '
            'full-snapshot baseline for exact interval equivalence.'
        ),
    ),
    'azure_rebuilt': DatasetSpec(
        id='azure_rebuilt',
        name='Azure Rebuilt Cold',
        dedup_data_path=os.path.join(
            BASE_PATH,
            'AZURE_DATA/rebuild_cold_chain_to_2025-11_v3/cold_flat_v3',
        ),
        raw_data_path=os.path.join(BASE_PATH, 'AZURE_DATA/Azure_Parquet_Raw'),
        raw_file_prefix='azure_raw_',
        pk_columns=('InstanceTier', 'InstanceType', 'Region', 'AZ'),
        s3_dedup_data_path='s3://vivace-spotlake-data/azure_rebuilt_v3',
        sentinel_columns=('IF', 'SpotPrice', 'Savings'),
        interval_stable_columns=('Score', 'IF', 'OndemandPrice', 'SpotPrice', 'Savings'),
        default_snapshot_mode='observed_events',
        exact_snapshot_mode='observed_events',
        raw_rows_are_full_snapshots=False,
        full_snapshot_baseline_note=(
            'Historical Azure raw batches are partial snapshots. Use the rebuilt '
            'cold chain plus observed-event snapshot reconstruction for exact '
            'interval equivalence; keep fixed slot-grid reconstruction only as a '
            'stress baseline.'
        ),
    ),
    'mobilitydb_tpcds_sf1': DatasetSpec(
        id='mobilitydb_tpcds_sf1',
        name='MobilityDB-TPCDS SF1 scd_item',
        dedup_data_path=os.path.join(
            BASE_PATH,
            'MOBILITYDB_TPCDS/vivace_forms/sf1',
        ),
        raw_data_path=os.path.join(BASE_PATH, 'MOBILITYDB_TPCDS/sf1'),
        raw_file_prefix='',
        pk_columns=('i_item_id',),
        s3_dedup_data_path=(
            's3://vivace-spotlake-data/experiments/external_temporal_datasets/'
            'mobilitydb_tpcds/vivace_forms/sf1'
        ),
        time_column='From',
        instance_type_column='i_item_id',
        region_column='i_category',
        sentinel_columns=(),
        interval_stable_columns=(
            'i_category_id',
            'i_category',
            'i_brand_id',
            'i_brand',
            'i_class_id',
            'i_class',
            'i_current_price',
            'i_wholesale_cost',
            'i_manager_id',
            'i_product_name',
        ),
        default_snapshot_mode='observed_events',
        exact_snapshot_mode='observed_events',
        raw_rows_are_full_snapshots=False,
        full_snapshot_baseline_note=(
            'MobilityDB-TPCDS scd_item is a public SCD Type 2 dimension table, '
            'not a dense full-snapshot corpus. Use it as cross-domain '
            'generalization evidence for interval/CP-AP execution.'
        ),
    ),
    'mobilitydb_tpcds_sf10': DatasetSpec(
        id='mobilitydb_tpcds_sf10',
        name='MobilityDB-TPCDS SF10 scd_item',
        dedup_data_path=os.path.join(BASE_PATH, 'MOBILITYDB_TPCDS/vivace_forms/sf10'),
        raw_data_path=os.path.join(BASE_PATH, 'MOBILITYDB_TPCDS/sf10'),
        raw_file_prefix='',
        pk_columns=('i_item_id',),
        s3_dedup_data_path=(
            's3://vivace-spotlake-data/experiments/external_temporal_datasets/'
            'mobilitydb_tpcds/vivace_forms/sf10'
        ),
        time_column='From',
        instance_type_column='i_item_id',
        region_column='i_category',
        sentinel_columns=(),
        interval_stable_columns=(
            'i_category_id',
            'i_category',
            'i_brand_id',
            'i_brand',
            'i_class_id',
            'i_class',
            'i_current_price',
            'i_wholesale_cost',
            'i_manager_id',
            'i_product_name',
        ),
        default_snapshot_mode='observed_events',
        exact_snapshot_mode='observed_events',
        raw_rows_are_full_snapshots=False,
        full_snapshot_baseline_note=(
            'MobilityDB-TPCDS scd_item is a public SCD Type 2 dimension table, '
            'not a dense full-snapshot corpus. Use it as cross-domain '
            'generalization evidence for interval/CP-AP execution.'
        ),
    ),
    'mobilitydb_tpcds_sf50': DatasetSpec(
        id='mobilitydb_tpcds_sf50',
        name='MobilityDB-TPCDS SF50 scd_item',
        dedup_data_path=os.path.join(BASE_PATH, 'MOBILITYDB_TPCDS/vivace_forms/sf50'),
        raw_data_path=os.path.join(BASE_PATH, 'MOBILITYDB_TPCDS/sf50'),
        raw_file_prefix='',
        pk_columns=('i_item_id',),
        s3_dedup_data_path=(
            's3://vivace-spotlake-data/experiments/external_temporal_datasets/'
            'mobilitydb_tpcds/vivace_forms/sf50'
        ),
        time_column='From',
        instance_type_column='i_item_id',
        region_column='i_category',
        sentinel_columns=(),
        interval_stable_columns=(
            'i_category_id',
            'i_category',
            'i_brand_id',
            'i_brand',
            'i_class_id',
            'i_class',
            'i_current_price',
            'i_wholesale_cost',
            'i_manager_id',
            'i_product_name',
        ),
        default_snapshot_mode='observed_events',
        exact_snapshot_mode='observed_events',
        raw_rows_are_full_snapshots=False,
        full_snapshot_baseline_note=(
            'MobilityDB-TPCDS scd_item is a public SCD Type 2 dimension table, '
            'not a dense full-snapshot corpus. Use it as cross-domain '
            'generalization evidence for interval/CP-AP execution.'
        ),
    ),
    'mobilitydb_tpcds_sf100': DatasetSpec(
        id='mobilitydb_tpcds_sf100',
        name='MobilityDB-TPCDS SF100 scd_item',
        dedup_data_path=os.path.join(BASE_PATH, 'MOBILITYDB_TPCDS/vivace_forms/sf100'),
        raw_data_path=os.path.join(BASE_PATH, 'MOBILITYDB_TPCDS/sf100'),
        raw_file_prefix='',
        pk_columns=('i_item_id',),
        s3_dedup_data_path=(
            's3://vivace-spotlake-data/experiments/external_temporal_datasets/'
            'mobilitydb_tpcds/vivace_forms/sf100'
        ),
        time_column='From',
        instance_type_column='i_item_id',
        region_column='i_category',
        sentinel_columns=(),
        interval_stable_columns=(
            'i_category_id',
            'i_category',
            'i_brand_id',
            'i_brand',
            'i_class_id',
            'i_class',
            'i_current_price',
            'i_wholesale_cost',
            'i_manager_id',
            'i_product_name',
        ),
        default_snapshot_mode='observed_events',
        exact_snapshot_mode='observed_events',
        raw_rows_are_full_snapshots=False,
        full_snapshot_baseline_note=(
            'MobilityDB-TPCDS scd_item is a public SCD Type 2 dimension table, '
            'not a dense full-snapshot corpus. Use it as cross-domain '
            'generalization evidence for interval/CP-AP execution.'
        ),
    ),
    'motivation_dense_churn': DatasetSpec(
        id='motivation_dense_churn',
        name='Motivation dense-churn synthetic intervals',
        dedup_data_path=os.path.abspath(
            REPO_ROOT
            / 'experiments'
            / 'motivation'
            / 'source_scan_figure'
            / 'synthetic_dense_churn_warmup_storage'
            / 'scd2'
        ),
        raw_data_path=os.path.abspath(
            REPO_ROOT
            / 'experiments'
            / 'motivation'
            / 'source_scan_figure'
            / 'synthetic_dense_churn_warmup_storage'
        ),
        raw_file_prefix='',
        pk_columns=('entity_id',),
        s3_dedup_data_path=(
            's3://vivace-spotlake-data/experiments/motivation/source_scan_figure/'
            'synthetic_dense_churn_warmup_storage_scd2'
        ),
        time_column='From',
        instance_type_column='entity_id',
        region_column='Region',
        sentinel_columns=(),
        interval_stable_columns=('Region', 'SpotPrice', 'Savings'),
        default_snapshot_mode='observed_events',
        exact_snapshot_mode='observed_events',
        raw_rows_are_full_snapshots=False,
        full_snapshot_baseline_note=(
            'Synthetic dense-churn interval corpus used only for input-form '
            'motivation experiments.'
        ),
    ),
    'wikipedia_revision_size_scd2': _wikipedia_revision_size_dataset_spec(
        dataset_id='wikipedia_revision_size_scd2',
        form_dir='scd2',
        form_label='SCD2',
    ),
    'wikipedia_revision_size_interval': _wikipedia_revision_size_dataset_spec(
        dataset_id='wikipedia_revision_size_interval',
        form_dir='interval',
        form_label='ICP',
    ),
    'wikipedia_revision_size_interval_duration': _wikipedia_revision_size_dataset_spec(
        dataset_id='wikipedia_revision_size_interval_duration',
        form_dir='interval_duration',
        form_label='dICP',
    ),
    'wikipedia_revision_size_latest_scd2': _wikipedia_revision_size_dataset_spec(
        dataset_id='wikipedia_revision_size_latest_scd2',
        form_dir='scd2',
        form_label='latest 2022-08..2026-05 SCD2',
        forms_root=WIKI_REVISION_SIZE_LATEST_FORMS_ROOT,
        s3_forms_root=WIKI_REVISION_SIZE_LATEST_S3_FORMS_ROOT,
    ),
    'wikipedia_revision_size_campaign_202603_202605_month': _wikipedia_revision_size_dataset_spec(
        dataset_id='wikipedia_revision_size_campaign_202603_202605_month',
        form_dir='scd2',
        form_label='campaign 2026-03..2026-05 month SCD2',
        forms_root=WIKI_REVISION_SIZE_CAMPAIGN_FORMS_ROOT,
        s3_forms_root=WIKI_REVISION_SIZE_CAMPAIGN_S3_FORMS_ROOT,
    ),
    'caiso_lmp_dam': DatasetSpec(
        id='caiso_lmp_dam',
        name='CAISO OASIS day-ahead LMP wide intervals',
        dedup_data_path=os.path.abspath(CAISO_LMP_DAM_FORMS_ROOT / 'interval'),
        raw_data_path=os.path.abspath(CAISO_LMP_DAM_RAW_ROOT),
        raw_file_prefix='',
        pk_columns=('NODE',),
        s3_dedup_data_path=f'{CAISO_LMP_DAM_S3_FORMS_ROOT}/interval',
        time_column='From',
        instance_type_column='NODE',
        region_column='MARKET',
        sentinel_columns=(),
        interval_stable_columns=('MARKET', 'LMP', 'MCC', 'MCE', 'MCL', 'MGHG'),
        default_snapshot_mode='observed_events',
        exact_snapshot_mode='observed_events',
        raw_rows_are_full_snapshots=False,
        full_snapshot_baseline_note=(
            'CAISO OASIS PRC_LMP DAM data is a public temporal market-price '
            'stream. The registered cold root uses wide SCD2-family intervals '
            'over NODE with LMP/MCC/MCE/MCL/MGHG values.'
        ),
    ),
    'noaa_isd_weather': DatasetSpec(
        id='noaa_isd_weather',
        name='NOAA hourly weather benchmark',
        dedup_data_path=os.path.abspath(NOAA_ISD_WEATHER_FORMS_ROOT / 'interval'),
        raw_data_path=os.path.abspath(
            REPO_ROOT
            / 'datasets'
            / 'EXTERNAL_TEMPORAL_DATASETS'
            / 'WEATHER'
            / 'noaa_isd_global_hourly'
            / 'downloads'
            / 'ghcnh_by_year'
        ),
        raw_file_prefix='',
        pk_columns=('station',),
        s3_dedup_data_path=f'{NOAA_ISD_WEATHER_S3_FORMS_ROOT}/interval',
        time_column='From',
        instance_type_column='station',
        region_column='region',
        sentinel_columns=(),
        interval_stable_columns=(
            'station_name',
            'latitude',
            'longitude',
            'elevation',
            'region',
            'temp_c',
            'wind_mps',
            'dew_c',
            'station_pressure_hpa',
            'sea_pressure_hpa',
        ),
        default_snapshot_mode='observed_events',
        exact_snapshot_mode='observed_events',
        raw_rows_are_full_snapshots=False,
        full_snapshot_baseline_note=(
            'NOAA Global Hourly/ISD is registered for the benchmark campaign '
            'through a GHCNh by-year parquet successor-source materialization '
            'because the public ISD 2026 prefix is unavailable for the '
            '2025-04..2026-04 campaign window.'
        ),
    ),
    'synthetic_satom': DatasetSpec(
        id='synthetic_satom',
        name='Synthetic time-atom granularity corpus (AWS-shaped, monthly anchors)',
        dedup_data_path=os.path.abspath(
            REPO_ROOT
            / 'experiments'
            / 'eval_figures'
            / '04_time_atom_granularity_sweep'
            / 'synthetic_corpora'
            / 'matched'
            / 'dedup'
        ),
        raw_data_path=os.path.abspath(
            REPO_ROOT
            / 'experiments'
            / 'eval_figures'
            / '04_time_atom_granularity_sweep'
            / 'synthetic_corpora'
            / 'matched'
        ),
        raw_file_prefix='',
        pk_columns=('EntityId', 'Region'),
        s3_dedup_data_path=(
            's3://vivace-spotlake-data/experiments/eval_figures/'
            '04_time_atom_granularity_sweep/synthetic_satom/matched'
        ),
        time_column='Time',
        instance_type_column='EntityId',
        region_column='Region',
        sentinel_columns=(),
        interval_stable_columns=('SpotPrice', 'Savings'),
        default_snapshot_mode='slot_grid',
        exact_snapshot_mode='slot_grid',
        raw_rows_are_full_snapshots=False,
        full_snapshot_baseline_note=(
            'Synthetic CP/AP corpus for the RQ4 time-atom granularity '
            'cross-dataset validation. Churn-controllable; cold_root_override '
            'selects matched vs dense corpus variants.'
        ),
    ),
    'synthetic_satom_v2': DatasetSpec(
        id='synthetic_satom_v2',
        name='Synthetic time-atom granularity v2 (independent predicates)',
        dedup_data_path=os.path.abspath(
            REPO_ROOT
            / 'experiments'
            / 'eval_figures'
            / '04_time_atom_granularity_sweep'
            / 'synthetic_v2_corpora'
            / 'smoke_w2'
            / 'dedup'
        ),
        raw_data_path=os.path.abspath(
            REPO_ROOT
            / 'experiments'
            / 'eval_figures'
            / '04_time_atom_granularity_sweep'
            / 'synthetic_v2_corpora'
            / 'smoke_w2'
        ),
        raw_file_prefix='',
        pk_columns=('EntityId', 'Region'),
        s3_dedup_data_path=(
            's3://vivace-spotlake-data/experiments/eval_figures/'
            '04_time_atom_granularity_sweep/synthetic_satom_v2/smoke_w2'
        ),
        time_column='Time',
        instance_type_column='EntityId',
        region_column='Region',
        sentinel_columns=(),
        interval_stable_columns=(
            'SpotPrice',
            'AvailScore',
            'Pad00',
            'Pad01',
            'Pad02',
            'Pad03',
            'Pad04',
            'Pad05',
            'Pad06',
            'Pad07',
            'Pad08',
            'Pad09',
            'Pad10',
            'Pad11',
            'Pad12',
            'Pad13',
            'Pad14',
            'Pad15',
        ),
        default_snapshot_mode='slot_grid',
        exact_snapshot_mode='slot_grid',
        raw_rows_are_full_snapshots=False,
        full_snapshot_baseline_note=(
            'Controlled synthetic CP/AP corpus for RQ4 ICP granularity probes. '
            'SpotPrice and AvailScore predicates are independently generated; '
            'cold_root_override selects churn/schema/operator variants.'
        ),
    ),
}


def _bucket_adjusted_s3_path(path: str | None) -> str | None:
    if path is None:
        return None
    bucket = get_vivace_olap_s3_bucket()
    suffix = path.removeprefix('s3://vivace-spotlake-data')
    return f's3://{bucket}{suffix}'


def _resolve_storage_mode(spec: DatasetSpec) -> DatasetSpec:
    if get_vivace_olap_data_mode() != 's3':
        return spec
    if spec.s3_dedup_data_path is None:
        raise ValueError(
            f"Dataset '{spec.id}' does not provide an S3 cold path for VIVACE_OLAP_DATA_MODE=s3."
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
        return replace(spec, dedup_data_path=os.path.join(shared_root, spec.id))

    return spec


def apply_dedup_path_override(spec: DatasetSpec, dedup_data_path: str | None) -> DatasetSpec:
    if not dedup_data_path:
        return spec
    return replace(spec, dedup_data_path=dedup_data_path)


def _wikipedia_revision_size_query_spec(dataset_id: str) -> QuerySpec:
    return QuerySpec(
        id='default',
        dataset_id=dataset_id,
        selection_column='size',
        selection_threshold=100_000,
        selection_op='ge',
        secondary_condition_column='is_anon',
        secondary_condition_threshold=1,
        secondary_condition_op='ge',
        group_column='page_id',
        aggregation_value_column='size',
        aggregation_value_threshold=50_000,
        aggregation_value_op='ge',
        count_threshold=3,
    )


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
    'gcp': {
        'default': QuerySpec(
            id='default',
            dataset_id='gcp',
            # Chosen as a low-cost tail filter; exploratory checks placed 0.05
            # near the lower ~10-17% of provider price distributions.
            selection_column='SpotPrice',
            selection_threshold=0.05,
            selection_op='lt',
            # On GCP this acts more as a validity/sentinel guard than a strong
            # selective business predicate; keep it stable for operator coverage.
            secondary_condition_column='Savings',
            secondary_condition_threshold=50,
            secondary_condition_op='ge',
            group_column='Region',
            aggregation_value_column='SpotPrice',
            aggregation_value_threshold=0.05,
            aggregation_value_op='lt',
            # GCP has much smaller regional cardinality than AWS/Azure, so a
            # provider-relative threshold avoids degenerate empty Q4 outputs.
            count_threshold=30,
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
            # On Azure this mainly behaves as a validity/sentinel guard rather
            # than a highly selective secondary predicate.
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
    'azure_rebuilt': {
        'default': QuerySpec(
            id='default',
            dataset_id='azure_rebuilt',
            # Chosen as a low-cost tail filter; exploratory checks placed 0.05
            # near the lower ~10-17% of provider price distributions.
            selection_column='SpotPrice',
            selection_threshold=0.05,
            selection_op='lt',
            # On rebuilt Azure this mainly behaves as a validity/sentinel guard
            # rather than a highly selective secondary predicate.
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
    'mobilitydb_tpcds_sf1': {
        'default': QuerySpec(
            id='default',
            dataset_id='mobilitydb_tpcds_sf1',
            selection_column='i_current_price',
            selection_threshold=80,
            selection_op='gt',
            secondary_condition_column='i_brand_id',
            secondary_condition_threshold=5004001,
            secondary_condition_op='eq',
            group_column='i_category_id',
            aggregation_value_column='i_current_price',
            aggregation_value_threshold=80,
            aggregation_value_op='gt',
            count_threshold=3,
        ),
    },
    'mobilitydb_tpcds_sf10': {
        'default': QuerySpec(
            id='default',
            dataset_id='mobilitydb_tpcds_sf10',
            selection_column='i_current_price',
            selection_threshold=80,
            selection_op='gt',
            secondary_condition_column='i_brand_id',
            secondary_condition_threshold=5004001,
            secondary_condition_op='eq',
            group_column='i_category_id',
            aggregation_value_column='i_current_price',
            aggregation_value_threshold=80,
            aggregation_value_op='gt',
            count_threshold=3,
        ),
    },
    'mobilitydb_tpcds_sf50': {
        'default': QuerySpec(
            id='default',
            dataset_id='mobilitydb_tpcds_sf50',
            selection_column='i_current_price',
            selection_threshold=80,
            selection_op='gt',
            secondary_condition_column='i_brand_id',
            secondary_condition_threshold=5004001,
            secondary_condition_op='eq',
            group_column='i_category_id',
            aggregation_value_column='i_current_price',
            aggregation_value_threshold=80,
            aggregation_value_op='gt',
            count_threshold=3,
        ),
    },
    'mobilitydb_tpcds_sf100': {
        'default': QuerySpec(
            id='default',
            dataset_id='mobilitydb_tpcds_sf100',
            selection_column='i_current_price',
            selection_threshold=80,
            selection_op='gt',
            secondary_condition_column='i_brand_id',
            secondary_condition_threshold=5004001,
            secondary_condition_op='eq',
            group_column='i_category_id',
            aggregation_value_column='i_current_price',
            aggregation_value_threshold=80,
            aggregation_value_op='gt',
            count_threshold=3,
        ),
    },
    'motivation_dense_churn': {
        'default': QuerySpec(
            id='default',
            dataset_id='motivation_dense_churn',
            selection_column='SpotPrice',
            selection_threshold=0.05,
            selection_op='lt',
            secondary_condition_column='Savings',
            secondary_condition_threshold=0.5,
            secondary_condition_op='ge',
            group_column='entity_id',
            aggregation_value_column='SpotPrice',
            aggregation_value_threshold=0.05,
            aggregation_value_op='lt',
            count_threshold=1,
        ),
        'region_fair': QuerySpec(
            id='region_fair',
            dataset_id='motivation_dense_churn',
            selection_column='SpotPrice',
            selection_threshold=0.05,
            selection_op='lt',
            secondary_condition_column='Savings',
            secondary_condition_threshold=0.5,
            secondary_condition_op='ge',
            group_column='Region',
            aggregation_value_column='SpotPrice',
            aggregation_value_threshold=0.05,
            aggregation_value_op='lt',
            count_threshold=100,
        ),
    },
    'wikipedia_revision_size_scd2': {
        'default': _wikipedia_revision_size_query_spec('wikipedia_revision_size_scd2'),
    },
    'wikipedia_revision_size_interval': {
        'default': _wikipedia_revision_size_query_spec('wikipedia_revision_size_interval'),
    },
    'wikipedia_revision_size_interval_duration': {
        'default': _wikipedia_revision_size_query_spec('wikipedia_revision_size_interval_duration'),
    },
    'wikipedia_revision_size_latest_scd2': {
        'default': _wikipedia_revision_size_query_spec('wikipedia_revision_size_latest_scd2'),
    },
    'wikipedia_revision_size_campaign_202603_202605_month': {
        'default': _wikipedia_revision_size_query_spec('wikipedia_revision_size_campaign_202603_202605_month'),
    },
    'caiso_lmp_dam': {
        'default': QuerySpec(
            id='default',
            dataset_id='caiso_lmp_dam',
            selection_column='LMP',
            selection_threshold=36.390697,
            selection_op='ge',
            secondary_condition_column='MCC',
            secondary_condition_threshold=5.292158,
            secondary_condition_op='ge',
            group_column='MARKET',
            aggregation_value_column='LMP',
            aggregation_value_threshold=36.390697,
            aggregation_value_op='ge',
            count_threshold=2000,
        ),
    },
    'noaa_isd_weather': {
        'default': QuerySpec(
            id='default',
            dataset_id='noaa_isd_weather',
            selection_column='temp_c',
            selection_threshold=0.0,
            selection_op='le',
            secondary_condition_column='wind_mps',
            secondary_condition_threshold=10.0,
            secondary_condition_op='ge',
            group_column='region',
            aggregation_value_column='temp_c',
            aggregation_value_threshold=0.0,
            aggregation_value_op='le',
            count_threshold=10,
        ),
    },
    'synthetic_satom': {
        'default': QuerySpec(
            id='default',
            dataset_id='synthetic_satom',
            selection_column='SpotPrice',
            selection_threshold=0.05,
            selection_op='lt',
            secondary_condition_column='Savings',
            secondary_condition_threshold=50.0,
            secondary_condition_op='ge',
            group_column='Region',
            aggregation_value_column='SpotPrice',
            aggregation_value_threshold=0.05,
            aggregation_value_op='lt',
            count_threshold=4000,
        ),
    },
    'synthetic_satom_v2': {
        'default': QuerySpec(
            id='default',
            dataset_id='synthetic_satom_v2',
            selection_column='SpotPrice',
            selection_threshold=0.05,
            selection_op='lt',
            secondary_condition_column='AvailScore',
            secondary_condition_threshold=0.70,
            secondary_condition_op='ge',
            group_column='Region',
            aggregation_value_column='SpotPrice',
            aggregation_value_threshold=0.05,
            aggregation_value_op='lt',
            count_threshold=4000,
        ),
    },
}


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
