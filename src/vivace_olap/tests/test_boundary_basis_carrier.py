from __future__ import annotations

import unittest
from datetime import datetime, timezone

import polars as pl

from vivace_olap.carriers.boundary_basis import boundary_basis_lazy
from vivace_olap.core.comparison import coalesce_interval_results, dataframes_equal_exact


def _dt(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


class BoundaryBasisCarrierTests(unittest.TestCase):
    def test_boundary_basis_matches_full_timeline_predicate_windows(self) -> None:
        events = pl.DataFrame(
            {
                "EntityId": ["a", "a", "a", "a", "b", "b", "b"],
                "Time": [
                    _dt("2024-01-01"),
                    _dt("2024-02-01"),
                    _dt("2024-03-01"),
                    _dt("2024-04-01"),
                    _dt("2024-01-01"),
                    _dt("2024-02-15"),
                    _dt("2024-03-15"),
                ],
                "SpotPrice": [0.04, 0.03, 0.20, 0.01, 0.10, 0.02, 0.03],
            }
        )
        pk_columns = ["EntityId"]
        end_dt = _dt("2024-05-01")

        full_windows = (
            events.lazy()
            .with_columns(pl.col("Time").shift(-1).over(pk_columns).fill_null(end_dt).alias("To"))
            .rename({"Time": "From"})
            .filter((pl.col("From") < pl.col("To")) & (pl.col("SpotPrice") < 0.05))
            .select([*pk_columns, "From", "To"])
            .collect()
        )
        full_windows = coalesce_interval_results(full_windows, pk_columns)

        basis = boundary_basis_lazy(
            events.lazy(),
            pk_columns=pk_columns,
            time_column="Time",
            end_dt=end_dt,
            valid_expr=pl.lit(True),
            observer_exprs=(pl.col("SpotPrice").lt(0.05).alias("_cheap"),),
            observer_columns=("_tr_valid", "_cheap"),
            carry_columns=(*pk_columns, "Time", "_cheap"),
        ).collect()
        basis_windows = basis.filter(pl.col("_cheap")).select([*pk_columns, "From", "To"])

        self.assertLess(basis.height, events.height)
        self.assertTrue(
            dataframes_equal_exact(
                basis_windows,
                full_windows,
                [*pk_columns, "From", "To"],
            ),
            f"Basis:\n{basis_windows}\n\nFull:\n{full_windows}",
        )

    def test_boundary_basis_collapses_cp_burst_without_observer_change(self) -> None:
        events = pl.DataFrame(
            {
                "EntityId": ["a", "a", "a", "a", "a"],
                "Time": [
                    _dt("2024-01-01"),
                    _dt("2024-01-02"),
                    _dt("2024-01-03"),
                    _dt("2024-01-04"),
                    _dt("2024-01-05"),
                ],
                "SpotPrice": [0.01, 0.02, 0.03, 0.04, 0.20],
            }
        )
        pk_columns = ["EntityId"]
        end_dt = _dt("2024-02-01")

        basis = boundary_basis_lazy(
            events.lazy(),
            pk_columns=pk_columns,
            time_column="Time",
            end_dt=end_dt,
            valid_expr=pl.lit(True),
            observer_exprs=(pl.col("SpotPrice").lt(0.05).alias("_cheap"),),
            observer_columns=("_tr_valid", "_cheap"),
            carry_columns=(*pk_columns, "Time", "_cheap"),
        ).collect()
        cheap_windows = basis.filter(pl.col("_cheap")).select([*pk_columns, "From", "To"])
        expected = pl.DataFrame(
            {
                "EntityId": ["a"],
                "From": [_dt("2024-01-01")],
                "To": [_dt("2024-01-05")],
            }
        )

        self.assertEqual(basis.height, 2)
        self.assertTrue(
            dataframes_equal_exact(
                cheap_windows,
                expected,
                [*pk_columns, "From", "To"],
            ),
            f"Basis:\n{basis}\n\nCheap:\n{cheap_windows}\n\nExpected:\n{expected}",
        )

    def test_boundary_basis_handles_ceased_and_resurrected_state(self) -> None:
        events = pl.DataFrame(
            {
                "EntityId": ["a", "a", "a", "a"],
                "Time": [
                    _dt("2024-01-01"),
                    _dt("2024-01-10"),
                    _dt("2024-01-20"),
                    _dt("2024-01-25"),
                ],
                "SpotPrice": [0.03, 0.03, 0.02, 0.20],
                "Ceased": [False, True, False, False],
            }
        )
        pk_columns = ["EntityId"]
        end_dt = _dt("2024-02-01")

        basis = boundary_basis_lazy(
            events.lazy(),
            pk_columns=pk_columns,
            time_column="Time",
            end_dt=end_dt,
            valid_expr=pl.col("Ceased").is_null() | ~pl.col("Ceased"),
            observer_exprs=(pl.col("SpotPrice").lt(0.05).alias("_cheap"),),
            observer_columns=("_tr_valid", "_cheap"),
            carry_columns=(*pk_columns, "Time", "_cheap", "Ceased"),
        ).collect()
        cheap_windows = basis.filter(pl.col("_cheap")).select([*pk_columns, "From", "To"])
        expected = pl.DataFrame(
            {
                "EntityId": ["a", "a"],
                "From": [_dt("2024-01-01"), _dt("2024-01-20")],
                "To": [_dt("2024-01-10"), _dt("2024-01-25")],
            }
        )

        self.assertTrue(
            dataframes_equal_exact(
                cheap_windows,
                expected,
                [*pk_columns, "From", "To"],
            ),
            f"Basis:\n{basis}\n\nCheap:\n{cheap_windows}\n\nExpected:\n{expected}",
        )

    def test_boundary_basis_filters_null_and_sentinel_then_resumes(self) -> None:
        events = pl.DataFrame(
            {
                "EntityId": ["a", "a", "a", "a", "a"],
                "Time": [
                    _dt("2024-01-01"),
                    _dt("2024-01-10"),
                    _dt("2024-01-15"),
                    _dt("2024-01-20"),
                    _dt("2024-01-25"),
                ],
                "SpotPrice": [0.03, -1.0, None, 0.02, 0.20],
            }
        )
        pk_columns = ["EntityId"]
        end_dt = _dt("2024-02-01")

        valid_price = pl.col("SpotPrice").is_not_null() & (pl.col("SpotPrice") != -1.0)
        basis = boundary_basis_lazy(
            events.lazy(),
            pk_columns=pk_columns,
            time_column="Time",
            end_dt=end_dt,
            valid_expr=valid_price,
            observer_exprs=(pl.col("SpotPrice").lt(0.05).alias("_cheap"),),
            observer_columns=("_tr_valid", "_cheap"),
            carry_columns=(*pk_columns, "Time", "_cheap", "SpotPrice"),
        ).collect()
        cheap_windows = basis.filter(pl.col("_cheap")).select([*pk_columns, "From", "To"])
        expected = pl.DataFrame(
            {
                "EntityId": ["a", "a"],
                "From": [_dt("2024-01-01"), _dt("2024-01-20")],
                "To": [_dt("2024-01-10"), _dt("2024-01-25")],
            }
        )

        self.assertTrue(
            dataframes_equal_exact(
                cheap_windows,
                expected,
                [*pk_columns, "From", "To"],
            ),
            f"Basis:\n{basis}\n\nCheap:\n{cheap_windows}\n\nExpected:\n{expected}",
        )


if __name__ == "__main__":
    unittest.main()
