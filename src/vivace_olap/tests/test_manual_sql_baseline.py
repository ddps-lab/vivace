from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from vivace_olap.core.comparison import (
    compare_q2_aggregates,
    compare_q4_threshold_results,
    dataframes_equal_exact,
)
from vivace_olap.core.config import DatasetSpec, QuerySpec
from vivace_olap.core.interval import build_intervals
from vivace_olap.baselines.manual_sql_baseline import (
    build_manual_sql_context,
    build_manual_sql_intervals,
    execute_materialized_manual_sql_queries,
    execute_materialized_manual_sql_query,
    execute_manual_sql_query,
)
from vivace_olap.core.queries import (
    q1_predicate_windows,
    q2_duration_weighted_aggregation,
    q3_u_union_windows,
    q4_count_timeline,
)


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


class ManualSqlBaselineExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(self.tmpdir.name)

        ap = pl.DataFrame(
            {
                'Time': [_utc(2024, 6, 1)] * 5,
                'InstanceType': ['A', 'B', 'C', 'D', 'E'],
                'Region': ['us', 'us', 'eu', 'us', 'us'],
                'SpotPrice': [0.04, 0.06, 0.03, -1.0, 0.04],
                'Score': [1, 0, 1, 1, 0],
                'Ceased': [False, False, False, False, False],
            }
        )
        cp = pl.DataFrame(
            {
                'Time': [
                    _utc(2024, 6, 15, 3),
                    _utc(2024, 6, 15, 6),
                    _utc(2024, 6, 15, 9),
                    _utc(2024, 6, 15, 10),
                    _utc(2024, 6, 15, 12),
                    _utc(2024, 6, 15, 18),
                    _utc(2024, 6, 15, 21),
                ],
                'InstanceType': ['C', 'B', 'B', 'E', 'A', 'A', 'B'],
                'Region': ['eu', 'us', 'us', 'us', 'us', 'us', 'us'],
                'SpotPrice': [0.02, 0.04, 0.04, 0.0, 0.07, 0.04, 0.06],
                'Score': [0, 0, 1, 0, 1, 1, 1],
                'Ceased': [False, False, False, True, False, False, False],
            }
        )

        ap.write_parquet(tmp / '2024-06_AP.parquet')
        cp.write_parquet(tmp / '2024-06.parquet')

        self.spec = DatasetSpec(
            id='synthetic',
            name='Synthetic',
            dedup_data_path=str(tmp),
            raw_data_path=str(tmp),
            raw_file_prefix='raw_',
            pk_columns=('InstanceType', 'Region'),
            instance_type_column='InstanceType',
            region_column='Region',
            sentinel_columns=('SpotPrice',),
        )
        self.query = QuerySpec(
            id='default',
            dataset_id='synthetic',
            selection_column='SpotPrice',
            selection_threshold=0.05,
            selection_op='lt',
            secondary_condition_column='Score',
            secondary_condition_threshold=1,
            secondary_condition_op='ge',
            group_column='Region',
            aggregation_value_column='SpotPrice',
            aggregation_value_threshold=0.05,
            aggregation_value_op='lt',
            count_threshold=1,
        )
        self.context = build_manual_sql_context(
            dataset=self.spec,
            start='2024-06-15',
            end='2024-06-16',
            query_spec=self.query,
        )
        self.intervals = build_intervals(
            dataset=self.spec,
            start='2024-06-15',
            end='2024-06-16',
            filter_sentinels=True,
            include_ceased=False,
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _assert_interval_rows_equal(self, actual: pl.DataFrame) -> None:
        self.assertTrue(
            dataframes_equal_exact(
                actual,
                self.intervals,
                list(self.spec.pk_columns) + ['From', 'To'],
            )
        )

    def _assert_q1_equal(self, actual: pl.DataFrame) -> None:
        expected = q1_predicate_windows(
            self.intervals,
            self.query.selection_column,
            self.query.selection_threshold,
            self.query.selection_op,
        ).select(list(self.spec.pk_columns) + ['From', 'To'])

        self.assertTrue(
            dataframes_equal_exact(
                actual,
                expected,
                list(self.spec.pk_columns) + ['From', 'To'],
            )
        )

    def _assert_q2_equal(self, actual: pl.DataFrame) -> None:
        expected = q2_duration_weighted_aggregation(
            self.intervals,
            self.query.aggregation_value_column,
            [self.query.group_column],
        )

        comparison = compare_q2_aggregates(
            actual,
            expected,
            group_columns=[self.query.group_column],
            value_column=self.query.aggregation_value_column,
        )
        self.assertTrue(comparison['equivalent'])

    def _assert_q4_equal(self, actual: pl.DataFrame) -> None:
        expected = q3_u_union_windows(
            self.intervals,
            list(self.spec.pk_columns),
            self.query.selection_column,
            self.query.selection_threshold,
            self.query.selection_op,
            self.query.secondary_condition_column,
            self.query.secondary_condition_threshold,
            self.query.secondary_condition_op,
        ).select(list(self.spec.pk_columns) + ['From', 'To'])

        self.assertTrue(
            dataframes_equal_exact(
                actual,
                expected,
                list(self.spec.pk_columns) + ['From', 'To'],
            )
        )

    def _assert_q6_equal(self, actual: pl.DataFrame) -> None:
        expected = q4_count_timeline(
            self.intervals,
            list(self.spec.pk_columns),
            self.query.group_column,
            self.query.aggregation_value_column,
            self.query.aggregation_value_threshold,
            self.query.aggregation_value_op,
            self.query.count_threshold,
        )

        comparison = compare_q4_threshold_results(
            actual,
            expected,
            group_column=self.query.group_column,
        )
        self.assertTrue(comparison['equivalent'])

    def test_manual_sql_interval_reconstruction_matches_interval_path(self) -> None:
        actual = build_manual_sql_intervals(self.context)
        self._assert_interval_rows_equal(actual)

    def test_manual_sql_q1_matches_interval_path(self) -> None:
        actual = execute_manual_sql_query(self.context, 'q1')
        self._assert_q1_equal(actual)

    def test_manual_sql_q2_matches_interval_path(self) -> None:
        actual = execute_manual_sql_query(self.context, 'q2')
        self._assert_q2_equal(actual)

    def test_manual_sql_q4_matches_interval_path(self) -> None:
        actual = execute_manual_sql_query(self.context, 'q3_u')
        self._assert_q4_equal(actual)

    def test_manual_sql_q6_matches_interval_path(self) -> None:
        actual = execute_manual_sql_query(self.context, 'q4')
        self._assert_q6_equal(actual)

    def test_materialized_manual_sql_interval_reconstruction_matches_interval_path(self) -> None:
        actual = execute_materialized_manual_sql_query(self.context, 'intervals')
        self._assert_interval_rows_equal(actual)

    def test_materialized_manual_sql_queries_match_interval_path(self) -> None:
        results = execute_materialized_manual_sql_queries(
            self.context,
            ('q1', 'q2', 'q3_u', 'q4'),
        )

        self._assert_q1_equal(results['q1'])
        self._assert_q2_equal(results['q2'])
        self._assert_q4_equal(results['q3_u'])
        self._assert_q6_equal(results['q4'])

    def test_manual_sql_interval_reconstruction_uses_interior_anchor_points(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            base = {
                'InstanceType': ['A'],
                'Region': ['us'],
                'Score': [1],
            }
            pl.DataFrame(
                {
                    **base,
                    'Time': [_utc(2024, 6, 1)],
                    'SpotPrice': [0.10],
                }
            ).write_parquet(root / '2024-06_AP.parquet')
            pl.DataFrame(
                {
                    **base,
                    'Time': [_utc(2024, 6, 10)],
                    'SpotPrice': [0.03],
                }
            ).write_parquet(root / '2024-06.parquet')
            pl.DataFrame(
                {
                    **base,
                    'Time': [_utc(2024, 7, 15)],
                    'SpotPrice': [0.20],
                }
            ).write_parquet(root / '2024-07_AP.parquet')
            pl.DataFrame(
                {
                    **base,
                    'Time': [_utc(2024, 7, 1)],
                    'SpotPrice': [0.02],
                }
            ).write_parquet(root / '2024-07.parquet')
            spec = DatasetSpec(
                id='synthetic-interior-ap',
                name='Synthetic Interior AP',
                dedup_data_path=str(root),
                raw_data_path=str(root),
                raw_file_prefix='raw_',
                pk_columns=('InstanceType', 'Region'),
                instance_type_column='InstanceType',
                region_column='Region',
            )
            query = QuerySpec(
                id='default',
                dataset_id='synthetic-interior-ap',
                selection_column='SpotPrice',
                selection_threshold=0.05,
                selection_op='lt',
                secondary_condition_column='Score',
                secondary_condition_threshold=1,
                secondary_condition_op='ge',
                group_column='Region',
                aggregation_value_column='SpotPrice',
                aggregation_value_threshold=0.05,
                aggregation_value_op='lt',
                count_threshold=0,
            )
            context = build_manual_sql_context(
                dataset=spec,
                start='2024-06-01',
                end='2024-08-01',
                query_spec=query,
            )
            actual = build_manual_sql_intervals(context)
            expected = build_intervals(
                dataset=spec,
                start='2024-06-01',
                end='2024-08-01',
                required_columns=['SpotPrice', 'Score'],
            )

        self.assertTrue(context.in_range_anchor_files[0].endswith('2024-07_AP.parquet'))
        self.assertTrue(
            dataframes_equal_exact(
                actual,
                expected,
                ['InstanceType', 'Region', 'From', 'To', 'SpotPrice', 'Score'],
            )
        )


if __name__ == '__main__':
    unittest.main()
