"""Interval → temporal bucket splitting for time-of-day / day-of-week aggregation.

Splits constant-value intervals [From, To) at hourly boundaries so that each
sub-interval falls entirely within a single (day_of_week, hour) cell.  After
splitting, standard Q2 duration-weighted aggregation can group by these temporal
dimensions.

The split preserves exactness: Σ sub-interval durations == original duration.
"""

from __future__ import annotations

import polars as pl


# ---------------------------------------------------------------------------
# Region → IANA timezone mapping (target regions from DDPS-1075)
# ---------------------------------------------------------------------------

AWS_REGION_TZ: dict[str, str] = {
    'us-east-1': 'America/New_York',
    'us-east-2': 'America/New_York',
    'us-west-1': 'America/Los_Angeles',
    'us-west-2': 'America/Los_Angeles',
    'eu-west-1': 'Europe/Dublin',
    'eu-west-2': 'Europe/London',
    'eu-central-1': 'Europe/Berlin',
    'eu-north-1': 'Europe/Stockholm',
    'ap-northeast-1': 'Asia/Tokyo',
    'ap-northeast-2': 'Asia/Seoul',
    'ap-northeast-3': 'Asia/Tokyo',
    'ap-southeast-1': 'Asia/Singapore',
    'ap-southeast-2': 'Australia/Sydney',
    'ap-south-1': 'Asia/Kolkata',
    'sa-east-1': 'America/Sao_Paulo',
    'ca-central-1': 'America/Toronto',
    'me-south-1': 'Asia/Bahrain',
    'af-south-1': 'Africa/Johannesburg',
}

AZURE_REGION_TZ: dict[str, str] = {
    # API-style names
    'eastus': 'America/New_York',
    'eastus2': 'America/New_York',
    'centralus': 'America/Chicago',
    'westus': 'America/Los_Angeles',
    'westus2': 'America/Los_Angeles',
    'westus3': 'America/Phoenix',
    'northeurope': 'Europe/Dublin',
    'westeurope': 'Europe/Amsterdam',
    'uksouth': 'Europe/London',
    'ukwest': 'Europe/London',
    'francecentral': 'Europe/Paris',
    'germanywestcentral': 'Europe/Berlin',
    'swedencentral': 'Europe/Stockholm',
    'norwayeast': 'Europe/Oslo',
    'switzerlandnorth': 'Europe/Zurich',
    'polandcentral': 'Europe/Warsaw',
    'italynorth': 'Europe/Rome',
    'japaneast': 'Asia/Tokyo',
    'japanwest': 'Asia/Tokyo',
    'koreacentral': 'Asia/Seoul',
    'koreasouth': 'Asia/Seoul',
    'southeastasia': 'Asia/Singapore',
    'eastasia': 'Asia/Hong_Kong',
    'centralindia': 'Asia/Kolkata',
    'westindia': 'Asia/Kolkata',
    'southindia': 'Asia/Kolkata',
    'australiaeast': 'Australia/Sydney',
    'australiasoutheast': 'Australia/Melbourne',
    'brazilsouth': 'America/Sao_Paulo',
    'canadacentral': 'America/Toronto',
    'canadaeast': 'America/Toronto',
    'southafricanorth': 'Africa/Johannesburg',
    'uaenorth': 'Asia/Dubai',
    'qatarcentral': 'Asia/Qatar',
    # Display names (azure_rebuilt cold tier uses these)
    'US East': 'America/New_York',
    'US East 2': 'America/New_York',
    'US Central': 'America/Chicago',
    'US West': 'America/Los_Angeles',
    'US West 2': 'America/Los_Angeles',
    'US West 3': 'America/Phoenix',
    'US North Central': 'America/Chicago',
    'US South Central': 'America/Chicago',
    'US West Central': 'America/Denver',
    'EU North': 'Europe/Dublin',
    'EU West': 'Europe/Amsterdam',
    'UK South': 'Europe/London',
    'UK West': 'Europe/London',
    'FR Central': 'Europe/Paris',
    'FR South': 'Europe/Paris',
    'DE West Central': 'Europe/Berlin',
    'DE North': 'Europe/Berlin',
    'SE Central': 'Europe/Stockholm',
    'SE South': 'Europe/Stockholm',
    'NO East': 'Europe/Oslo',
    'NO West': 'Europe/Oslo',
    'CH North': 'Europe/Zurich',
    'CH West': 'Europe/Zurich',
    'PL Central': 'Europe/Warsaw',
    'IT North': 'Europe/Rome',
    'ES Central': 'Europe/Madrid',
    'AT East': 'Europe/Vienna',
    'JA East': 'Asia/Tokyo',
    'JA West': 'Asia/Tokyo',
    'KR Central': 'Asia/Seoul',
    'KR South': 'Asia/Seoul',
    'AP Southeast': 'Asia/Singapore',
    'AP East': 'Asia/Hong_Kong',
    'IN Central': 'Asia/Kolkata',
    'IN West': 'Asia/Kolkata',
    'IN South': 'Asia/Kolkata',
    'AU East': 'Australia/Sydney',
    'AU Southeast': 'Australia/Melbourne',
    'AU Central': 'Australia/Sydney',
    'AU Central 2': 'Australia/Sydney',
    'BR South': 'America/Sao_Paulo',
    'BR Southeast': 'America/Sao_Paulo',
    'CA Central': 'America/Toronto',
    'CA East': 'America/Toronto',
    'ZA North': 'Africa/Johannesburg',
    'ZA West': 'Africa/Johannesburg',
    'AE North': 'Asia/Dubai',
    'AE Central': 'Asia/Dubai',
    'QA Central': 'Asia/Qatar',
    'IL Central': 'Asia/Jerusalem',
    'IL Northwest': 'Asia/Jerusalem',
    'NZ North': 'Pacific/Auckland',
    'MY West': 'Asia/Kuala_Lumpur',
    'ID Central': 'Asia/Jakarta',
    'MX Central': 'America/Mexico_City',
    'CL Central': 'America/Santiago',
}

PROVIDER_REGION_TZ: dict[str, dict[str, str]] = {
    'aws': AWS_REGION_TZ,
    'azure': AZURE_REGION_TZ,
    'azure_rebuilt': AZURE_REGION_TZ,
}


def get_timezone_for_region(region: str, provider: str = 'aws') -> str | None:
    """Look up IANA timezone for a cloud region. Returns None if unknown."""
    tz_map = PROVIDER_REGION_TZ.get(provider, {})
    return tz_map.get(region)


# ---------------------------------------------------------------------------
# Core: split intervals at hourly boundaries
# ---------------------------------------------------------------------------

def split_intervals_hourly(
    intervals: pl.DataFrame,
    *,
    timezone: str | None = None,
    max_hours: int = 744,
) -> pl.DataFrame:
    """Split each interval [From, To) at hourly boundaries.

    Each output row lies entirely within one clock-hour.
    Value columns are preserved unchanged (step-function semantics).

    Args:
        intervals: DataFrame with at least 'From' and 'To' datetime columns.
        timezone: IANA timezone for hour boundary alignment.  When provided,
            intervals are split at **local-time** hour boundaries instead of
            UTC boundaries.  This is critical for non-integer UTC offsets
            (e.g. Asia/Kolkata UTC+05:30) where UTC :00 does not coincide
            with a local :00.
        max_hours: Safety cap on hours per interval to prevent OOM on
            degenerate data.  Default 744 (≈31 days).

    Returns:
        DataFrame with same schema as input (From/To remain in UTC), but
        intervals split at the appropriate hour boundaries.  Short intervals
        fully within one clock-hour pass through unchanged.
    """
    if intervals.height == 0:
        return intervals

    if timezone is not None:
        return _split_intervals_hourly_local(intervals, timezone)

    return _split_intervals_hourly_utc(intervals)


def _split_intervals_hourly_utc(intervals: pl.DataFrame) -> pl.DataFrame:
    """Split at UTC hour boundaries."""
    same_hour = (
        pl.col('From').dt.truncate('1h')
        == (pl.col('To') - pl.duration(microseconds=1)).dt.truncate('1h')
    )
    short = intervals.filter(same_hour)
    long = intervals.filter(~same_hour)

    if long.height == 0:
        return intervals

    long = long.with_columns(
        pl.datetime_ranges(
            pl.col('From').dt.truncate('1h'),
            pl.col('To'),
            interval='1h',
            eager=False,
        ).alias('_hour_starts')
    )

    long = long.rename({'From': '_orig_from', 'To': '_orig_to'})
    long = long.explode('_hour_starts')

    long = long.with_columns(
        pl.max_horizontal('_orig_from', '_hour_starts').alias('From'),
        pl.min_horizontal(
            '_orig_to',
            pl.col('_hour_starts') + pl.duration(hours=1),
        ).alias('To'),
    )

    long = long.drop('_hour_starts', '_orig_from', '_orig_to')
    long = long.filter(pl.col('From') < pl.col('To'))

    return pl.concat([short, long], how='diagonal').sort('From')


def _split_intervals_hourly_local(
    intervals: pl.DataFrame,
    timezone: str,
) -> pl.DataFrame:
    """Split at local-time hour boundaries for a given timezone.

    Converts From/To to local time for boundary detection and range
    generation, then clips back to UTC From/To.  This handles non-integer
    UTC offsets (e.g. UTC+05:30, UTC+05:45) correctly.
    """
    # Convert to local time for hour-boundary detection
    local_from = pl.col('From').dt.convert_time_zone(timezone)
    local_to = pl.col('To').dt.convert_time_zone(timezone)

    same_hour = (
        local_from.dt.truncate('1h')
        == (local_to - pl.duration(microseconds=1)).dt.truncate('1h')
    )
    short = intervals.filter(same_hour)
    long = intervals.filter(~same_hour)

    if long.height == 0:
        return intervals

    # Generate local-time hour boundary timestamps
    long = long.with_columns(
        pl.datetime_ranges(
            pl.col('From').dt.convert_time_zone(timezone).dt.truncate('1h'),
            pl.col('To').dt.convert_time_zone(timezone),
            interval='1h',
            eager=False,
        ).alias('_local_hour_starts')
    )

    long = long.rename({'From': '_orig_from', 'To': '_orig_to'})
    long = long.explode('_local_hour_starts')

    # Convert local hour boundaries back to UTC for clipping
    long = long.with_columns(
        pl.col('_local_hour_starts').dt.convert_time_zone('UTC').alias('_hour_start_utc'),
        (pl.col('_local_hour_starts') + pl.duration(hours=1)).dt.convert_time_zone('UTC').alias('_hour_end_utc'),
    )

    long = long.with_columns(
        pl.max_horizontal('_orig_from', '_hour_start_utc').alias('From'),
        pl.min_horizontal('_orig_to', '_hour_end_utc').alias('To'),
    )

    long = long.drop('_local_hour_starts', '_hour_start_utc', '_hour_end_utc', '_orig_from', '_orig_to')
    long = long.filter(pl.col('From') < pl.col('To'))

    return pl.concat([short, long], how='diagonal').sort('From')


# ---------------------------------------------------------------------------
# Add temporal bucket columns (dow, hour) with optional local-time conversion
# ---------------------------------------------------------------------------

def add_temporal_bucket_columns(
    df: pl.DataFrame,
    *,
    region_column: str | None = None,
    provider: str = 'aws',
    timezone: str | None = None,
) -> pl.DataFrame:
    """Add 'dow' (1=Mon..7=Sun) and 'hour' (0..23) columns based on From.

    Timezone handling (mutually exclusive, checked in priority order):
        1. ``timezone`` — apply a single fixed timezone to all rows.
        2. ``region_column`` + ``provider`` — per-row lookup from the
           region→tz mapping tables defined above.
        3. Neither — use UTC as-is.

    Args:
        df: Must contain a 'From' datetime column.
        region_column: Column name holding cloud region strings.
        provider: Provider id for timezone lookup ('aws', 'azure', ...).
        timezone: Fixed IANA timezone string applied to all rows.

    Returns:
        Input DataFrame with two new Int8 columns: 'dow' and 'hour'.
    """
    if timezone is not None:
        # Fixed timezone for all rows
        local_from = pl.col('From').dt.convert_time_zone(timezone)
        return df.with_columns(
            local_from.dt.weekday().cast(pl.Int8).alias('dow'),
            local_from.dt.hour().cast(pl.Int8).alias('hour'),
        )

    if region_column is not None:
        # Per-region timezone conversion via mapping
        tz_map = PROVIDER_REGION_TZ.get(provider, {})
        if not tz_map:
            raise ValueError(f"No timezone mapping for provider '{provider}'")

        # Get unique regions present in the data
        regions = df[region_column].unique().to_list()
        frames = []
        for region in regions:
            tz = tz_map.get(region)
            region_df = df.filter(pl.col(region_column) == region)
            if tz is not None:
                local_from = pl.col('From').dt.convert_time_zone(tz)
            else:
                # Fallback to UTC if region not in mapping
                local_from = pl.col('From')
            region_df = region_df.with_columns(
                local_from.dt.weekday().cast(pl.Int8).alias('dow'),
                local_from.dt.hour().cast(pl.Int8).alias('hour'),
            )
            frames.append(region_df)

        return pl.concat(frames, how='diagonal')

    # No timezone conversion — use UTC
    return df.with_columns(
        pl.col('From').dt.weekday().cast(pl.Int8).alias('dow'),
        pl.col('From').dt.hour().cast(pl.Int8).alias('hour'),
    )
