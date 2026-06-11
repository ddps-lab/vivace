"""Cold-layout metadata and period-aware filename helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from functools import lru_cache
from typing import Any

from dateutil.relativedelta import relativedelta

from vivace_olap.core.storage import join_data_path, path_exists, path_read_text


MANIFEST_NAME = "vivace_cold_layout.json"


@dataclass(frozen=True)
class ColdLayoutPeriod:
    """One explicit cold-layout AP unit.

    `start` and `end` are half-open UTC boundaries. `ap_file` contains the
    full state at `start`; `cp_files` contain CP events inside `(start, end]`.
    """

    period_id: str
    start: datetime
    end: datetime
    ap_file: str
    cp_files: tuple[str, ...]
    pressure: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"ColdLayoutPeriod '{self.period_id}' has end <= start.")
        if not self.ap_file:
            raise ValueError(f"ColdLayoutPeriod '{self.period_id}' is missing ap_file.")
        if not self.cp_files:
            raise ValueError(f"ColdLayoutPeriod '{self.period_id}' is missing cp_files.")


@dataclass(frozen=True)
class ColdLayout:
    period_type: str = "monthly"
    week_anchor: str = "monday"
    periods: tuple[ColdLayoutPeriod, ...] = ()
    pressure_model: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.period_type not in {"monthly", "weekly", "daily", "pressure_bounded"}:
            raise ValueError(
                f"Unsupported cold period_type '{self.period_type}'. "
                "Expected one of: monthly, weekly, daily, pressure_bounded."
            )
        if self.period_type == "weekly" and self.week_anchor != "monday":
            raise ValueError("Only week_anchor='monday' is currently supported.")
        if self.period_type == "pressure_bounded":
            if not self.periods:
                raise ValueError("pressure_bounded cold layout requires explicit periods.")
            previous_end: datetime | None = None
            for period in self.periods:
                if previous_end is not None and period.start < previous_end:
                    raise ValueError("pressure_bounded cold layout periods overlap.")
                previous_end = period.end
        elif self.periods:
            raise ValueError("Explicit periods are only valid for pressure_bounded layouts.")

    @property
    def token_format(self) -> str:
        return "%Y-%m" if self.period_type == "monthly" else "%Y-%m-%d"

    @property
    def uses_daily_tokens(self) -> bool:
        return self.period_type in {"weekly", "daily"}

    @property
    def is_explicit(self) -> bool:
        return self.period_type == "pressure_bounded"


def default_cold_layout() -> ColdLayout:
    return ColdLayout()


def manifest_path(data_path: str) -> str:
    return join_data_path(data_path, MANIFEST_NAME)


@lru_cache(maxsize=64)
def load_cold_layout(data_path: str) -> ColdLayout:
    """Load the cold-layout manifest for ``data_path``.

    The manifest is immutable for the lifetime of a query, so the result is
    cached per data path: a query touches this from file selection, pk-bucket
    layout, and planner pressure estimation, and each uncached call costs an
    S3 HEAD+GET. Materialization paths that (re)write a manifest must call
    ``invalidate_cold_layout_cache()`` before re-reading in the same process.
    """
    manifest = manifest_path(data_path)
    if not path_exists(manifest):
        return default_cold_layout()
    payload = json.loads(path_read_text(manifest))
    periods_payload = payload.get("periods") or []
    periods = tuple(_parse_period(item) for item in periods_payload)
    return ColdLayout(
        period_type=str(payload.get("period_type", "monthly")),
        week_anchor=str(payload.get("week_anchor", "monday")),
        periods=periods,
        pressure_model=dict(payload.get("pressure_model") or {}),
    )


def invalidate_cold_layout_cache() -> None:
    """Drop cached manifests after a writer (re)materializes a cold layout."""
    load_cold_layout.cache_clear()


def dump_cold_layout(layout: ColdLayout) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "layout_version": "1",
        "period_type": layout.period_type,
        "week_anchor": layout.week_anchor,
    }
    if layout.is_explicit:
        payload["layout_version"] = "2"
        payload["pressure_model"] = layout.pressure_model
        payload["periods"] = [
            {
                "period_id": period.period_id,
                "start": _format_dt(period.start),
                "end": _format_dt(period.end),
                "ap_file": period.ap_file,
                "cp_files": list(period.cp_files),
                "pressure": period.pressure,
            }
            for period in layout.periods
        ]
    return payload


def period_start_for(dt: datetime, layout: ColdLayout) -> datetime:
    if layout.is_explicit:
        return period_for_datetime(dt, layout).start
    if layout.period_type == "monthly":
        return dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if layout.period_type == "weekly":
        day_start = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        return day_start - timedelta(days=day_start.weekday())
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)


def next_period_start(period_start: datetime, layout: ColdLayout) -> datetime:
    if layout.is_explicit:
        for period in layout.periods:
            if period.start == _as_utc(period_start):
                return period.end
        raise ValueError(f"Unknown pressure_bounded period start: {period_start}")
    if layout.period_type == "monthly":
        return period_start + relativedelta(months=1)
    if layout.period_type == "weekly":
        return period_start + timedelta(days=7)
    return period_start + timedelta(days=1)


def iter_period_starts(start: datetime, end: datetime, layout: ColdLayout) -> list[datetime]:
    if layout.is_explicit:
        return [period.start for period in periods_intersecting(start, end, layout, include_end_start=True)]
    starts: list[datetime] = []
    current = period_start_for(start, layout)
    last = period_start_for(end, layout)
    while current <= last:
        starts.append(current)
        current = next_period_start(current, layout)
    return starts


def token_for_period_start(period_start: datetime, layout: ColdLayout) -> str:
    if layout.is_explicit:
        for period in layout.periods:
            if period.start == _as_utc(period_start):
                return period.period_id
        raise ValueError(f"Unknown pressure_bounded period start: {period_start}")
    return period_start.strftime(layout.token_format)


def cp_filename(period_start: datetime, layout: ColdLayout) -> str:
    if layout.is_explicit:
        period = period_for_start(period_start, layout)
        if len(period.cp_files) != 1:
            raise ValueError(
                "pressure_bounded layout has multiple CP files for this period; "
                "use get_required_file_groups instead of cp_filename."
            )
        return period.cp_files[0]
    return f"{token_for_period_start(period_start, layout)}.parquet"


def ap_filename(period_start: datetime, layout: ColdLayout) -> str:
    if layout.is_explicit:
        return period_for_start(period_start, layout).ap_file
    return f"{token_for_period_start(period_start, layout)}_AP.parquet"


def interval_filename(period_start: datetime, layout: ColdLayout) -> str:
    """Atom-closed materialized INTERVAL parquet filename for one period."""
    if layout.is_explicit:
        period = period_for_start(period_start, layout)
        override = period.pressure.get("interval_file") if isinstance(period.pressure, dict) else None
        if override:
            return str(override)
    return f"{token_for_period_start(period_start, layout)}_INTERVAL.parquet"


def interval_duration_filename(period_start: datetime, layout: ColdLayout) -> str:
    """Atom-closed duration-encoded INTERVAL parquet filename for one period."""
    if layout.is_explicit:
        period = period_for_start(period_start, layout)
        override = period.pressure.get("interval_duration_file") if isinstance(period.pressure, dict) else None
        if override:
            return str(override)
    return f"{token_for_period_start(period_start, layout)}_INTERVAL_DURATION_US.parquet"


def open_interval_filename(period_start: datetime, layout: ColdLayout) -> str:
    """Open INTERVAL parquet filename for one period (changed PKs only)."""
    return f"{token_for_period_start(period_start, layout)}_INTERVAL_OPEN.parquet"


def parse_period_token(token: str, layout: ColdLayout) -> datetime:
    if layout.is_explicit:
        for period in layout.periods:
            if period.period_id == token:
                return period.start
        raise ValueError(f"Unknown pressure_bounded period token: {token}")
    return datetime.strptime(token, layout.token_format).replace(tzinfo=timezone.utc)


def period_for_start(period_start: datetime, layout: ColdLayout) -> ColdLayoutPeriod:
    if not layout.is_explicit:
        raise ValueError("period_for_start requires a pressure_bounded layout.")
    normalized = _as_utc(period_start)
    for period in layout.periods:
        if period.start == normalized:
            return period
    raise ValueError(f"No pressure_bounded period starts at {period_start}.")


def period_for_datetime(dt: datetime, layout: ColdLayout) -> ColdLayoutPeriod:
    if not layout.is_explicit:
        raise ValueError("period_for_datetime requires a pressure_bounded layout.")
    normalized = _as_utc(dt)
    for period in layout.periods:
        if period.start <= normalized < period.end:
            return period
    raise ValueError(f"No pressure_bounded period contains {dt}.")


def periods_intersecting(
    start: datetime,
    end: datetime,
    layout: ColdLayout,
    *,
    include_end_start: bool = False,
) -> list[ColdLayoutPeriod]:
    if not layout.is_explicit:
        raise ValueError("periods_intersecting requires a pressure_bounded layout.")
    start_utc = _as_utc(start)
    end_utc = _as_utc(end)
    periods: list[ColdLayoutPeriod] = []
    for period in layout.periods:
        if include_end_start:
            intersects = period.start <= end_utc and period.end > start_utc
        else:
            intersects = period.start < end_utc and period.end > start_utc
        if intersects:
            periods.append(period)
    return periods


def _parse_period(payload: dict[str, Any]) -> ColdLayoutPeriod:
    cp_files = payload.get("cp_files")
    if cp_files is None and payload.get("cp_file"):
        cp_files = [payload["cp_file"]]
    return ColdLayoutPeriod(
        period_id=str(payload["period_id"]),
        start=_parse_dt(str(payload["start"])),
        end=_parse_dt(str(payload["end"])),
        ap_file=str(payload["ap_file"]),
        cp_files=tuple(str(item) for item in (cp_files or [])),
        pressure=dict(payload.get("pressure") or {}),
    )


def _parse_dt(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return _as_utc(parsed)


def _format_dt(value: datetime) -> str:
    return _as_utc(value).isoformat().replace("+00:00", "Z")


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
