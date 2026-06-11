"""Tests for temporal bucket splitting and Q2 bucketed aggregation."""

from datetime import datetime, timezone

import polars as pl
import pytest

from vivace_olap.core.temporal_buckets import (
    add_temporal_bucket_columns,
    split_intervals_hourly,
)
from vivace_olap.core.queries import q2_bucketed_duration_weighted_aggregation, q2_duration_weighted_aggregation


def _utc(year, month, day, hour=0, minute=0):
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


# ── split_intervals_hourly ──────────────────────────────────────────────


class TestSplitIntervalsHourly:
    def test_short_interval_within_one_hour(self):
        """Interval fully within one clock-hour passes through unchanged."""
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 10, 15)],
            'To': [_utc(2024, 8, 5, 10, 45)],
            'T3': [2],
        })
        result = split_intervals_hourly(df)
        assert result.height == 1
        assert result['From'][0] == _utc(2024, 8, 5, 10, 15)
        assert result['To'][0] == _utc(2024, 8, 5, 10, 45)

    def test_interval_exactly_one_hour(self):
        """Interval exactly one clock-hour → single row."""
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 10, 0)],
            'To': [_utc(2024, 8, 5, 11, 0)],
            'T3': [3],
        })
        result = split_intervals_hourly(df)
        assert result.height == 1

    def test_cross_hour_boundary(self):
        """Interval crossing one hour boundary splits into 2."""
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 10, 30)],
            'To': [_utc(2024, 8, 5, 11, 30)],
            'T3': [2],
        })
        result = split_intervals_hourly(df)
        assert result.height == 2
        # First sub-interval: 10:30 → 11:00
        assert result['From'][0] == _utc(2024, 8, 5, 10, 30)
        assert result['To'][0] == _utc(2024, 8, 5, 11, 0)
        # Second sub-interval: 11:00 → 11:30
        assert result['From'][1] == _utc(2024, 8, 5, 11, 0)
        assert result['To'][1] == _utc(2024, 8, 5, 11, 30)
        # Value preserved
        assert result['T3'].to_list() == [2, 2]

    def test_multi_hour_span(self):
        """Interval spanning 5 hours splits into 5 sub-intervals."""
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 22, 0)],
            'To': [_utc(2024, 8, 6, 3, 0)],
            'T3': [1],
        })
        result = split_intervals_hourly(df)
        assert result.height == 5
        # Check first and last
        assert result['From'][0] == _utc(2024, 8, 5, 22, 0)
        assert result['To'][0] == _utc(2024, 8, 5, 23, 0)
        assert result['From'][-1] == _utc(2024, 8, 6, 2, 0)
        assert result['To'][-1] == _utc(2024, 8, 6, 3, 0)

    def test_duration_preservation(self):
        """Sum of sub-interval durations equals original duration."""
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 10, 17)],
            'To': [_utc(2024, 8, 5, 14, 43)],
            'T3': [2],
        })
        original_seconds = (
            _utc(2024, 8, 5, 14, 43) - _utc(2024, 8, 5, 10, 17)
        ).total_seconds()

        result = split_intervals_hourly(df)
        split_seconds = (
            result
            .with_columns(
                (pl.col('To') - pl.col('From')).dt.total_seconds().alias('dur')
            )['dur']
            .sum()
        )
        assert split_seconds == pytest.approx(original_seconds)

    def test_empty_input(self):
        df = pl.DataFrame({
            'From': pl.Series([], dtype=pl.Datetime('us', 'UTC')),
            'To': pl.Series([], dtype=pl.Datetime('us', 'UTC')),
            'T3': pl.Series([], dtype=pl.Int64),
        })
        result = split_intervals_hourly(df)
        assert result.height == 0

    def test_multiple_intervals(self):
        """Multiple intervals are all split correctly."""
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 10, 0), _utc(2024, 8, 5, 14, 30)],
            'To': [_utc(2024, 8, 5, 12, 0), _utc(2024, 8, 5, 16, 0)],
            'T3': [1, 3],
        })
        result = split_intervals_hourly(df)
        # First: 10-12 → 2 sub-intervals, second: 14:30-16:00 → 2 sub-intervals
        assert result.height == 4

    def test_half_hour_offset_timezone(self):
        """UTC+05:30 (Asia/Kolkata): local hour boundaries are at UTC :30.

        [00:20, 01:20) UTC = [05:50, 06:50) IST
        Local hour boundary at 06:00 IST = 00:30 UTC.
        Expected split:
          [00:20, 00:30) UTC → hour=5 in IST, 600s
          [00:30, 01:20) UTC → hour=6 in IST, 3000s
        """
        df = pl.DataFrame({
            'From': [_utc(2024, 6, 1, 0, 20)],
            'To': [_utc(2024, 6, 1, 1, 20)],
            'T3': [2],
        })
        result = split_intervals_hourly(df, timezone='Asia/Kolkata')
        assert result.height == 2

        durations = (
            result
            .with_columns(
                (pl.col('To') - pl.col('From')).dt.total_seconds().alias('dur')
            )['dur']
            .to_list()
        )
        assert durations == [600.0, 3000.0]
        # Total preserved
        assert sum(durations) == pytest.approx(3600.0)

    def test_half_hour_offset_duration_preservation(self):
        """Duration preservation for UTC+05:30 split."""
        df = pl.DataFrame({
            'From': [_utc(2024, 6, 1, 0, 0)],
            'To': [_utc(2024, 6, 1, 3, 0)],
            'T3': [1],
        })
        result = split_intervals_hourly(df, timezone='Asia/Kolkata')
        total = (
            result
            .with_columns(
                (pl.col('To') - pl.col('From')).dt.total_seconds().alias('dur')
            )['dur']
            .sum()
        )
        assert total == pytest.approx(10800.0)  # 3 hours

    def test_utc_split_unchanged_for_integer_offset(self):
        """For integer-hour offsets, local split == UTC split in terms of count."""
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 10, 0)],
            'To': [_utc(2024, 8, 5, 12, 0)],
            'T3': [2],
        })
        utc_result = split_intervals_hourly(df)
        local_result = split_intervals_hourly(df, timezone='Asia/Tokyo')
        assert utc_result.height == local_result.height


# ── add_temporal_bucket_columns ─────────────────────────────────────────


class TestAddTemporalBucketColumns:
    def test_utc_default(self):
        """Without timezone, dow/hour are in UTC."""
        # 2024-08-05 is Monday
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 14, 0)],
            'To': [_utc(2024, 8, 5, 15, 0)],
        })
        result = add_temporal_bucket_columns(df)
        assert result['dow'][0] == 1  # Monday = 1 (ISO)
        assert result['hour'][0] == 14

    def test_fixed_timezone(self):
        """Fixed timezone converts UTC to local time."""
        # 2024-08-05 14:00 UTC = 2024-08-05 23:00 JST (UTC+9)
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 14, 0)],
            'To': [_utc(2024, 8, 5, 15, 0)],
        })
        result = add_temporal_bucket_columns(df, timezone='Asia/Tokyo')
        assert result['hour'][0] == 23
        assert result['dow'][0] == 1  # Still Monday in JST

    def test_timezone_crossing_midnight(self):
        """Timezone conversion that crosses midnight changes dow."""
        # 2024-08-05 (Mon) 22:00 UTC = 2024-08-06 (Tue) 07:00 JST
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 22, 0)],
            'To': [_utc(2024, 8, 5, 23, 0)],
        })
        result = add_temporal_bucket_columns(df, timezone='Asia/Tokyo')
        assert result['dow'][0] == 2  # Tuesday
        assert result['hour'][0] == 7

    def test_per_region_timezone(self):
        """Region-based timezone lookup applies different offsets per row."""
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 12, 0), _utc(2024, 8, 5, 12, 0)],
            'To': [_utc(2024, 8, 5, 13, 0), _utc(2024, 8, 5, 13, 0)],
            'Region': ['us-east-1', 'ap-northeast-1'],
        })
        result = add_temporal_bucket_columns(
            df, region_column='Region', provider='aws'
        )
        # us-east-1 (EDT, UTC-4): 12:00 UTC → 08:00 local
        # ap-northeast-1 (JST, UTC+9): 12:00 UTC → 21:00 local
        us_row = result.filter(pl.col('Region') == 'us-east-1')
        jp_row = result.filter(pl.col('Region') == 'ap-northeast-1')
        assert us_row['hour'][0] == 8
        assert jp_row['hour'][0] == 21


# ── q2_bucketed_duration_weighted_aggregation (integration) ─────────────────────────────────


class TestQ2TimeBucketedAvg:
    def test_basic_bucketed_aggregation(self):
        """Bucketed TWA produces (dow, hour) grouped results."""
        # Create intervals spanning Monday 10:00-12:00 and Tuesday 10:00-12:00
        # with different T3 values
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 10, 0), _utc(2024, 8, 6, 10, 0)],
            'To': [_utc(2024, 8, 5, 12, 0), _utc(2024, 8, 6, 12, 0)],
            'Region': ['us-east-1', 'us-east-1'],
            'T3': [2, 3],
        })
        result = q2_bucketed_duration_weighted_aggregation(df, value_column='T3')
        # Should have 4 rows: Mon×10, Mon×11, Tue×10, Tue×11
        assert result.height == 4
        assert 'dow' in result.columns
        assert 'hour' in result.columns
        assert 'twa_T3' in result.columns

    def test_bucketed_with_region_group(self):
        """Bucketed TWA with Region grouping."""
        df = pl.DataFrame({
            'From': [
                _utc(2024, 8, 5, 10, 0),
                _utc(2024, 8, 5, 10, 0),
            ],
            'To': [
                _utc(2024, 8, 5, 11, 0),
                _utc(2024, 8, 5, 11, 0),
            ],
            'Region': ['us-east-1', 'eu-west-1'],
            'T3': [2, 3],
        })
        result = q2_bucketed_duration_weighted_aggregation(
            df, value_column='T3', group_columns=['Region']
        )
        # 2 regions × 1 hour slot = 2 rows
        assert result.height == 2
        us = result.filter(pl.col('Region') == 'us-east-1')
        eu = result.filter(pl.col('Region') == 'eu-west-1')
        assert us['twa_T3'][0] == pytest.approx(2.0)
        assert eu['twa_T3'][0] == pytest.approx(3.0)

    def test_bucketed_twa_correctness(self):
        """Verify TWA correctness: 30min at T3=2 + 30min at T3=4 → TWA=3."""
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 10, 0), _utc(2024, 8, 5, 10, 30)],
            'To': [_utc(2024, 8, 5, 10, 30), _utc(2024, 8, 5, 11, 0)],
            'T3': [2, 4],
        })
        result = q2_bucketed_duration_weighted_aggregation(df, value_column='T3')
        # Both sub-intervals fall in Mon×10 → TWA = (2*1800 + 4*1800) / 3600 = 3
        mon_10 = result.filter((pl.col('dow') == 1) & (pl.col('hour') == 10))
        assert mon_10.height == 1
        assert mon_10['twa_T3'][0] == pytest.approx(3.0)

    def test_bucketed_with_timezone(self):
        """Timezone conversion affects which (dow, hour) bucket gets the value."""
        # 2024-08-05 (Mon) 22:30 UTC → split into:
        #   22:30-23:00 UTC, 23:00-23:30 UTC
        # In Asia/Tokyo (UTC+9):
        #   Tue 07:30-08:00, Tue 08:00-08:30
        df = pl.DataFrame({
            'From': [_utc(2024, 8, 5, 22, 30)],
            'To': [_utc(2024, 8, 5, 23, 30)],
            'T3': [5],
        })
        result = q2_bucketed_duration_weighted_aggregation(
            df, value_column='T3', timezone='Asia/Tokyo'
        )
        assert result.height == 2
        # Both should be Tuesday (dow=2) in JST
        assert result['dow'].to_list() == [2, 2]
        assert sorted(result['hour'].to_list()) == [7, 8]

    def test_bucketed_half_hour_offset(self):
        """UTC+05:30 (ap-south-1): local split gives correct hour durations.

        [00:20, 01:20) UTC = [05:50, 06:50) IST
        Expected: hour=5 gets 600s, hour=6 gets 3000s.
        """
        df = pl.DataFrame({
            'From': [_utc(2024, 6, 1, 0, 20)],
            'To': [_utc(2024, 6, 1, 1, 20)],
            'Region': ['ap-south-1'],
            'T3': [10],
        })
        result = q2_bucketed_duration_weighted_aggregation(
            df, value_column='T3',
            group_columns=['Region'],
            region_column='Region', provider='aws',
        )
        assert result.height == 2
        h5 = result.filter(pl.col('hour') == 5)
        h6 = result.filter(pl.col('hour') == 6)
        assert h5.height == 1
        assert h6.height == 1
        assert h5['total_duration_s'][0] == 600
        assert h6['total_duration_s'][0] == 3000
        # TWA should be 10.0 in both buckets (same value)
        assert h5['twa_T3'][0] == pytest.approx(10.0)
        assert h6['twa_T3'][0] == pytest.approx(10.0)
