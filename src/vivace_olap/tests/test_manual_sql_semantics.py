from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import polars as pl

from vivace_olap.core.config import DatasetSpec, QuerySpec
from vivace_olap.baselines.manual_sql_baseline import (
    ManualSqlMutationConfig,
    build_manual_sql_context,
    build_contract_notes,
    materialize_manual_sql_intervals,
    render_base_ctes,
)


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=timezone.utc)



def _requires_local_corpus(dataset_id):
    import unittest as _unittest
    from pathlib import Path as _Path

    try:
        from vivace_olap.core.config import resolve_dataset_spec as _resolve

        _present = _Path(_resolve(dataset_id).dedup_data_path).exists()
    except Exception:
        _present = False
    return _unittest.skipUnless(_present, f"local corpus for {dataset_id!r} not staged")


class ManualSqlSemanticsTests(unittest.TestCase):
    def test_manual_sql_context_uses_same_cp_ap_file_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / '2024-06_AP.parquet').touch()
            (tmp / '2024-06.parquet').touch()
            (tmp / '2024-07.parquet').touch()
            spec = DatasetSpec(
                id='synthetic',
                name='Synthetic',
                dedup_data_path=str(tmp),
                raw_data_path=str(tmp),
                raw_file_prefix='raw_',
                pk_columns=('EntityId',),
                instance_type_column='EntityId',
                region_column='Zone',
            )
            query = QuerySpec(
                id='default',
                dataset_id='synthetic',
                selection_column='Price',
                selection_threshold=1.0,
                selection_op='lt',
                secondary_condition_column='Score',
                secondary_condition_threshold=1.0,
                secondary_condition_op='ge',
                group_column='Zone',
                aggregation_value_column='Price',
                aggregation_value_threshold=1.0,
                aggregation_value_op='lt',
                count_threshold=1,
            )

            context = build_manual_sql_context(
                dataset=spec,
                start='2024-06-01',
                end='2024-07-01',
                query_spec=query,
            )

            self.assertTrue(context.anchor_file.endswith('2024-06_AP.parquet'))
            self.assertTrue(context.carry_in_cp_file.endswith('2024-06.parquet'))
            self.assertTrue(all(path.endswith('.parquet') for path in context.in_range_cp_files))

    @_requires_local_corpus("gcp")
    def test_render_base_ctes_exposes_mutation_toggles(self) -> None:
        context = build_manual_sql_context(
            dataset='gcp',
            start='2024-06-01',
            end='2024-06-30',
            query_spec='default',
        )
        ctes = render_base_ctes(
            context,
            mutations=ManualSqlMutationConfig(
                include_carry_in=False,
                boundary_mode='closed',
                coalesce_union=False,
                duration_weighted=False,
            ),
        )

        self.assertEqual(ctes['carry_in_enabled'], 'FALSE')
        self.assertEqual(ctes['coalesce_union'], 'FALSE')
        self.assertEqual(ctes['duration_weighted'], 'FALSE')
        self.assertIn("Time >=", ctes['boundary_predicate'])
        self.assertIn("Time <=", ctes['boundary_predicate'])

    def test_contract_notes_capture_manual_sql_obligations(self) -> None:
        notes = build_contract_notes()

        self.assertIn('AP-bounded carry-in reconstruction', notes)
        self.assertIn('timezone normalization to UTC when source timestamps are naive', notes)
        self.assertIn('sentinel filtering consistent with the dataset spec', notes)

    def test_materialized_manual_sql_intervals_supports_custom_temp_table_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pl.DataFrame(
                {
                    'Time': [_utc(2024, 6, 1)],
                    'EntityId': ['A'],
                    'Zone': ['zone-1'],
                    'Price': [1.0],
                }
            ).write_parquet(tmp / '2024-06_AP.parquet')
            pl.DataFrame(
                {
                    'Time': [_utc(2024, 6, 15)],
                    'EntityId': ['A'],
                    'Zone': ['zone-1'],
                    'Price': [2.0],
                }
            ).write_parquet(tmp / '2024-06.parquet')

            spec = DatasetSpec(
                id='synthetic',
                name='Synthetic',
                dedup_data_path=str(tmp),
                raw_data_path=str(tmp),
                raw_file_prefix='raw_',
                pk_columns=('EntityId',),
                instance_type_column='EntityId',
                region_column='Zone',
            )
            query = QuerySpec(
                id='default',
                dataset_id='synthetic',
                selection_column='Price',
                selection_threshold=3.0,
                selection_op='lt',
                secondary_condition_column='Price',
                secondary_condition_threshold=0.0,
                secondary_condition_op='gt',
                group_column='Zone',
                aggregation_value_column='Price',
                aggregation_value_threshold=3.0,
                aggregation_value_op='lt',
                count_threshold=0,
            )
            context = build_manual_sql_context(
                dataset=spec,
                start='2024-06-10',
                end='2024-06-20',
                query_spec=query,
            )

            con = duckdb.connect()
            try:
                relation_name = 'manual intervals'
                materialize_manual_sql_intervals(con, context, relation_name=relation_name)
                count = con.execute(
                    f'SELECT COUNT(*) FROM "{relation_name}"'
                ).fetchone()[0]
            finally:
                con.close()

            self.assertEqual(count, 2)


if __name__ == '__main__':
    unittest.main()
