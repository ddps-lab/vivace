from __future__ import annotations

import unittest
from datetime import datetime, timezone

import polars as pl

from vivace_olap.carriers.count_delta import count_step_timeline_lazy
from vivace_olap.core.comparison import dataframes_equal_exact


def _dt(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def _sweepline_oracle(
    windows: pl.DataFrame,
    *,
    group_column: str,
    count_threshold: int | None = None,
) -> pl.DataFrame:
    events: dict[str, dict[datetime, int]] = {}
    for row in windows.iter_rows(named=True):
        group = row[group_column]
        events.setdefault(group, {})
        events[group][row["From"]] = events[group].get(row["From"], 0) + 1
        events[group][row["To"]] = events[group].get(row["To"], 0) - 1

    rows = []
    for group, group_events in sorted(events.items()):
        running = 0
        times = sorted(group_events)
        for index, time in enumerate(times):
            running += group_events[time]
            if index + 1 >= len(times):
                continue
            next_time = times[index + 1]
            if time >= next_time:
                continue
            if count_threshold is not None and running <= count_threshold:
                continue
            rows.append({group_column: group, "From": time, "To": next_time, "count": running})

    return pl.DataFrame(
        rows,
        schema={
            group_column: pl.String,
            "From": pl.Datetime("us", "UTC"),
            "To": pl.Datetime("us", "UTC"),
            "count": pl.Int64,
        },
        orient="row",
    )


class CountDeltaCarrierTests(unittest.TestCase):
    def test_count_delta_timeline_handles_entity_group_change(self) -> None:
        windows = pl.DataFrame(
            {
                "EntityId": ["e1", "e1", "e2"],
                "Region": ["us", "eu", "us"],
                "From": [_dt("2024-01-01"), _dt("2024-02-01"), _dt("2024-01-15")],
                "To": [_dt("2024-02-01"), _dt("2024-03-01"), _dt("2024-03-01")],
            }
        )

        actual = count_step_timeline_lazy(windows.lazy(), "Region").collect()
        expected = pl.DataFrame(
            {
                "Region": ["eu", "us", "us", "us"],
                "From": [_dt("2024-02-01"), _dt("2024-01-01"), _dt("2024-01-15"), _dt("2024-02-01")],
                "To": [_dt("2024-03-01"), _dt("2024-01-15"), _dt("2024-02-01"), _dt("2024-03-01")],
                "count": [1, 1, 2, 1],
            }
        )

        self.assertTrue(
            dataframes_equal_exact(
                actual,
                expected,
                ["Region", "From", "To", "count"],
            ),
            f"Actual:\n{actual}\n\nExpected:\n{expected}",
        )

    def test_count_delta_timeline_matches_independent_sweepline_oracle(self) -> None:
        windows = pl.DataFrame(
            {
                "EntityId": ["e1", "e2", "e3", "e4", "e5"],
                "Region": ["us", "us", "us", "eu", "eu"],
                "From": [
                    _dt("2024-01-01"),
                    _dt("2024-01-10"),
                    _dt("2024-01-20"),
                    _dt("2024-01-05"),
                    _dt("2024-01-15"),
                ],
                "To": [
                    _dt("2024-01-20"),
                    _dt("2024-01-30"),
                    _dt("2024-02-05"),
                    _dt("2024-01-25"),
                    _dt("2024-01-25"),
                ],
            }
        )

        for threshold in (None, 1):
            with self.subTest(threshold=threshold):
                actual = count_step_timeline_lazy(
                    windows.lazy(),
                    "Region",
                    count_threshold=threshold,
                ).collect()
                expected = _sweepline_oracle(
                    windows,
                    group_column="Region",
                    count_threshold=threshold,
                )

                self.assertTrue(
                    dataframes_equal_exact(
                        actual,
                        expected,
                        ["Region", "From", "To", "count"],
                    ),
                    f"Threshold: {threshold}\nActual:\n{actual}\n\nExpected:\n{expected}",
                )


if __name__ == "__main__":
    unittest.main()
