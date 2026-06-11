from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import polars as pl

from vivace_olap.core.config import (
    DatasetSpec,
    DATASETS,
    QuerySpec,
    get_registered_dataset_spec,
    get_dataset_spec,
    get_query_spec,
    resolve_dataset_spec,
    resolve_dataset_spec_with_override,
    resolve_query_spec,
)
from vivace_olap.baselines.full_snapshot_baseline import build_full_snapshot_intervals, get_raw_parquet_files
from vivace_olap.core.cold_layout import ColdLayout
from vivace_olap.core.interval import build_intervals
from vivace_olap.core.file_utils import get_cp_only_carry_in_files, get_required_files


class TemporalOlapSpecTests(unittest.TestCase):
    def test_registered_datasets_have_required_spec_fields(self) -> None:
        for dataset_id, spec in DATASETS.items():
            self.assertEqual(spec.id, dataset_id)
            self.assertTrue(spec.name)
            self.assertTrue(spec.dedup_data_path)
            self.assertTrue(spec.raw_data_path)
            if spec.raw_rows_are_full_snapshots:
                self.assertTrue(spec.raw_file_prefix)
            else:
                self.assertIsNotNone(spec.full_snapshot_baseline_note)
            self.assertTrue(spec.pk_columns)
            self.assertTrue(spec.time_column)
            self.assertTrue(spec.default_query_spec_id)

    def test_query_spec_resolves_from_dataset_default(self) -> None:
        aws_spec = get_dataset_spec('aws')
        query_spec = resolve_query_spec(aws_spec)
        default_spec = get_query_spec('aws')

        self.assertEqual(query_spec.id, aws_spec.default_query_spec_id)
        self.assertEqual(query_spec.dataset_id, aws_spec.id)
        self.assertEqual(query_spec.selection_column, 'SpotPrice')
        self.assertEqual(default_spec, query_spec)

    def test_default_q6_thresholds_are_provider_relative(self) -> None:
        aws_query = get_query_spec('aws')
        gcp_query = get_query_spec('gcp')
        azure_query = get_query_spec('azure')

        self.assertEqual(aws_query.count_threshold, 100)
        self.assertEqual(gcp_query.count_threshold, 30)
        self.assertEqual(azure_query.count_threshold, 100)

    def test_dataset_spec_reports_unsupported_interval_stable_columns(self) -> None:
        aws_spec = get_dataset_spec('aws')

        self.assertEqual(
            aws_spec.unsupported_interval_stable_columns(['SpotPrice', 'T3', 'DesiredCount', 'DesiredCount']),
            ('DesiredCount',),
        )

    def test_dataset_spec_requires_interval_stable_columns_for_same_base_ops(self) -> None:
        azure_spec = get_dataset_spec('azure')

        with self.assertRaisesRegex(ValueError, "interval_stable_columns"):
            azure_spec.require_interval_stable_columns(
                ['DesiredCount', 'SpotPrice'],
                operation='intersect_windows',
            )

        azure_spec.require_interval_stable_columns(
            ['SpotPrice', 'Score'],
            operation='intersect_windows',
        )

    def test_azure_raw_rows_are_not_marked_as_full_snapshots(self) -> None:
        azure_spec = get_dataset_spec('azure')

        self.assertFalse(azure_spec.raw_rows_are_full_snapshots)
        self.assertIsNotNone(azure_spec.full_snapshot_baseline_note)
        self.assertIn('SpotPrice', azure_spec.interval_stable_columns)
        self.assertIn('Savings', azure_spec.interval_stable_columns)
        self.assertNotIn('DesiredCount', azure_spec.interval_stable_columns)
        self.assertNotIn('T2', azure_spec.interval_stable_columns)
        self.assertNotIn('T3', azure_spec.interval_stable_columns)
        self.assertEqual(azure_spec.default_snapshot_mode, 'slot_grid')
        self.assertEqual(azure_spec.exact_snapshot_mode, 'slot_grid')

    def test_rebuilt_azure_uses_observed_events_as_default_exact_baseline(self) -> None:
        azure_rebuilt_spec = get_dataset_spec('azure_rebuilt')
        azure_rebuilt_query = get_query_spec('azure_rebuilt')

        self.assertEqual(
            azure_rebuilt_spec.dedup_data_path,
            os.path.abspath('datasets/AZURE_DATA/rebuild_cold_chain_to_2025-11_v3/cold_flat_v3'),
        )
        self.assertEqual(
            azure_rebuilt_spec.pk_columns,
            ('InstanceTier', 'InstanceType', 'Region', 'AZ'),
        )
        self.assertEqual(azure_rebuilt_spec.default_snapshot_mode, 'observed_events')
        self.assertEqual(azure_rebuilt_spec.exact_snapshot_mode, 'observed_events')
        self.assertFalse(azure_rebuilt_spec.raw_rows_are_full_snapshots)
        self.assertEqual(
            azure_rebuilt_spec.s3_dedup_data_path,
            's3://vivace-spotlake-data/azure_rebuilt_v3',
        )
        self.assertEqual(azure_rebuilt_query.dataset_id, 'azure_rebuilt')

    def test_registered_dataset_spec_bypasses_storage_mode_rewrite(self) -> None:
        with patch.dict(
            os.environ,
            {
                'VIVACE_OLAP_DATA_MODE': 's3',
                'VIVACE_OLAP_S3_BUCKET': 'custom-bucket',
            },
            clear=False,
        ):
            spec = get_registered_dataset_spec('azure_rebuilt')

        self.assertEqual(
            spec.s3_dedup_data_path,
            's3://vivace-spotlake-data/azure_rebuilt_v3',
        )
        self.assertEqual(
            spec.dedup_data_path,
            os.path.abspath('datasets/AZURE_DATA/rebuild_cold_chain_to_2025-11_v3/cold_flat_v3'),
        )

    def test_can_resolve_explicit_query_spec_instance(self) -> None:
        query_spec = QuerySpec(
            id='custom',
            dataset_id='aws',
            selection_column='price',
            selection_threshold=1.0,
            selection_op='lt',
            secondary_condition_column='score',
            secondary_condition_threshold=2.0,
            secondary_condition_op='ge',
            group_column='zone',
            aggregation_value_column='price',
            aggregation_value_threshold=1.0,
            aggregation_value_op='lt',
            count_threshold=3,
        )

        resolved = resolve_query_spec('aws', query_spec)
        self.assertIs(resolved, query_spec)

    def test_builtin_dataset_switches_to_s3_path_in_s3_mode(self) -> None:
        with patch.dict(
            os.environ,
            {
                'VIVACE_OLAP_DATA_MODE': 's3',
                'VIVACE_OLAP_S3_BUCKET': 'custom-bucket',
            },
            clear=False,
        ):
            spec = get_dataset_spec('aws')

        self.assertEqual(spec.dedup_data_path, 's3://custom-bucket/aws')

    def test_builtin_dataset_uses_shared_cold_root_base_env(self) -> None:
        with patch.dict(
            os.environ,
            {
                'VIVACE_SHARED_COLD_ROOT': '/data/vivace/cold_cache',
            },
            clear=False,
        ):
            spec = get_dataset_spec('aws')

        self.assertEqual(spec.dedup_data_path, '/data/vivace/cold_cache/aws')

    def test_provider_specific_shared_cold_root_env_beats_base_env(self) -> None:
        with patch.dict(
            os.environ,
            {
                'VIVACE_SHARED_COLD_ROOT': '/data/vivace/cold_cache',
                'VIVACE_SHARED_COLD_ROOT_AZURE_REBUILT': '/srv/shared/azure_rebuilt_flat',
            },
            clear=False,
        ):
            spec = get_dataset_spec('azure_rebuilt')

        self.assertEqual(spec.dedup_data_path, '/srv/shared/azure_rebuilt_flat')

    def test_explicit_dataset_spec_remains_usable_in_s3_mode(self) -> None:
        custom = DatasetSpec(
            id='synthetic',
            name='Synthetic',
            dedup_data_path='/tmp/data',
            raw_data_path='/tmp/raw',
            raw_file_prefix='raw_',
            pk_columns=('InstanceId',),
        )

        with patch.dict(os.environ, {'VIVACE_OLAP_DATA_MODE': 's3'}, clear=False):
            resolved = resolve_dataset_spec(custom)

        self.assertEqual(resolved.dedup_data_path, '/tmp/data')

    def test_required_files_render_s3_uris_in_s3_mode(self) -> None:
        with patch.dict(
            os.environ,
            {
                'VIVACE_OLAP_DATA_MODE': 's3',
                'VIVACE_OLAP_S3_BUCKET': 'custom-bucket',
            },
            clear=False,
        ):
            spec = get_dataset_spec('aws')
            with (
                patch('vivace_olap.core.file_utils.path_exists', return_value=True),
                patch(
                    'vivace_olap.core.file_utils.load_cold_layout',
                    return_value=ColdLayout(),
                ),
            ):
                anchor_file, carry_in_cp, in_range_cps = get_required_files(
                    '2024-06-01',
                    '2024-08-01',
                    spec.dedup_data_path,
                )

        self.assertEqual(anchor_file, 's3://custom-bucket/aws/2024-06_AP.parquet')
        self.assertEqual(carry_in_cp, 's3://custom-bucket/aws/2024-06.parquet')
        self.assertEqual(
            in_range_cps,
            [
                's3://custom-bucket/aws/2024-06.parquet',
                's3://custom-bucket/aws/2024-07.parquet',
                's3://custom-bucket/aws/2024-08.parquet',
            ],
        )

    def test_resolve_dataset_spec_with_override_replaces_cold_root(self) -> None:
        spec = resolve_dataset_spec_with_override(
            "aws",
            dedup_data_path="s3://vivace-spotlake-data/experiments/aws_weekly_v1",
        )

        self.assertEqual(spec.id, "aws")
        self.assertEqual(
            spec.dedup_data_path,
            "s3://vivace-spotlake-data/experiments/aws_weekly_v1",
        )

    def test_resolve_dataset_spec_with_override_beats_shared_cold_root_env(self) -> None:
        with patch.dict(
            os.environ,
            {
                'VIVACE_SHARED_COLD_ROOT': '/data/vivace/cold_cache',
            },
            clear=False,
        ):
            spec = resolve_dataset_spec_with_override(
                'aws',
                dedup_data_path='/tmp/explicit-cold-root',
            )

        self.assertEqual(spec.dedup_data_path, '/tmp/explicit-cold-root')

    def test_resolve_dataset_spec_preserves_explicit_dataset_spec_path(self) -> None:
        spec = DatasetSpec(
            id="aws",
            name="AWS Override",
            dedup_data_path="s3://vivace-spotlake-data/experiments/aws_weekly_v1",
            raw_data_path="/tmp/raw",
            raw_file_prefix="raw_",
            pk_columns=("InstanceType", "Region", "AZ"),
            s3_dedup_data_path="s3://vivace-spotlake-data/aws",
        )

        with patch.dict(
            os.environ,
            {
                "VIVACE_OLAP_DATA_MODE": "s3",
                "VIVACE_OLAP_S3_BUCKET": "custom-bucket",
            },
            clear=False,
        ):
            resolved = resolve_dataset_spec(spec)

        self.assertEqual(
            resolved.dedup_data_path,
            "s3://vivace-spotlake-data/experiments/aws_weekly_v1",
        )

    def test_required_files_support_weekly_layout_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            (tmp_path / "vivace_cold_layout.json").write_text(
                '{"layout_version":"1","period_type":"weekly","week_anchor":"monday"}',
                encoding="utf-8",
            )
            for name in (
                "2024-06-03.parquet",
                "2024-06-03_AP.parquet",
                "2024-06-10.parquet",
                "2024-06-10_AP.parquet",
                "2024-06-17.parquet",
            ):
                (tmp_path / name).write_bytes(b"x")

            anchor_file, carry_in_cp, in_range_cps = get_required_files(
                "2024-06-12",
                "2024-06-18",
                str(tmp_path),
            )
            carry_in_files = get_cp_only_carry_in_files("2024-06-12", str(tmp_path))

        self.assertEqual(anchor_file, str(tmp_path / "2024-06-10_AP.parquet"))
        self.assertEqual(carry_in_cp, str(tmp_path / "2024-06-10.parquet"))
        self.assertEqual(
            in_range_cps,
            [
                str(tmp_path / "2024-06-10.parquet"),
                str(tmp_path / "2024-06-17.parquet"),
            ],
        )
        self.assertEqual(
            carry_in_files,
            [
                str(tmp_path / "2024-06-03.parquet"),
                str(tmp_path / "2024-06-10.parquet"),
            ],
        )

    def test_build_intervals_uses_dataset_time_column(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            start = '2024-06-01'
            end = '2024-06-02'
            event_time = 'EventTime'

            ap = pl.DataFrame(
                {
                    'InstanceId': ['vm-1'],
                    event_time: [datetime(2024, 5, 31, 23, 50, tzinfo=timezone.utc)],
                    'Price': [0.4],
                }
            )
            cp = pl.DataFrame(
                {
                    'InstanceId': ['vm-1'],
                    event_time: [datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc)],
                    'Price': [0.2],
                }
            )
            ap.write_parquet(tmp_path / '2024-06_AP.parquet')
            cp.write_parquet(tmp_path / '2024-06.parquet')

            spec = DatasetSpec(
                id='synthetic',
                name='Synthetic',
                dedup_data_path=str(tmp_path),
                raw_data_path=str(tmp_path),
                raw_file_prefix='raw_',
                pk_columns=('InstanceId',),
                time_column=event_time,
                instance_type_column='InstanceId',
                region_column='Region',
            )

            result = build_intervals(dataset=spec, start=start, end=end)

            self.assertEqual(result.height, 2)
            self.assertEqual(result['Price'].to_list(), [0.4, 0.2])
            self.assertEqual(
                result['From'].to_list(),
                [
                    datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
                    datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc),
                ],
            )
            self.assertEqual(
                result['To'].to_list(),
                [
                    datetime(2024, 6, 1, 12, 0, tzinfo=timezone.utc),
                    datetime(2024, 6, 2, 0, 0, tzinfo=timezone.utc),
                ],
            )

    def test_raw_parquet_discovery_uses_dataset_spec_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for name in ['custom_raw_2024-05.parquet', 'custom_raw_2024-06.parquet', 'ignore.txt']:
                (tmp_path / name).touch()

            spec = DatasetSpec(
                id='synthetic',
                name='Synthetic',
                dedup_data_path=str(tmp_path),
                raw_data_path=str(tmp_path),
                raw_file_prefix='custom_raw_',
                pk_columns=('InstanceId',),
            )

            files = get_raw_parquet_files(spec, '2024-06-01', '2024-06-15')

            self.assertEqual(
                files,
                [
                    str(tmp_path / 'custom_raw_2024-05.parquet'),
                    str(tmp_path / 'custom_raw_2024-06.parquet'),
                ],
            )

    def test_non_full_snapshot_dataset_rejects_full_snapshot_baseline_before_raw_prefix_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            spec = DatasetSpec(
                id='scd_without_dense_raw',
                name='SCD Without Dense Raw',
                dedup_data_path=str(tmp_path),
                raw_data_path=str(tmp_path / 'missing_raw_dir'),
                raw_file_prefix='',
                pk_columns=('ItemId',),
                raw_rows_are_full_snapshots=False,
                full_snapshot_baseline_note='raw rows are SCD updates, not dense snapshots',
            )

            with self.assertRaisesRegex(ValueError, 'raw rows are SCD updates'):
                build_full_snapshot_intervals(spec, '2024-06-01', '2024-06-15')


if __name__ == '__main__':
    unittest.main()
