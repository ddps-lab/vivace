from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from vivace_olap.core.config import DatasetSpec
from vivace_olap.core.file_utils import get_interval_files, get_scd2_source_files
from vivace_olap.core.interval import (
    read_duration_encoded_scd2_intervals,
    read_materialized_intervals,
    read_scd2_intervals,
)


def _dt(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def _write_parquet(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(path)


def _spec(root: Path, *, sentinel_columns: tuple[str, ...] = ()) -> DatasetSpec:
    return DatasetSpec(
        id="unit_scd2",
        name="unit_scd2",
        dedup_data_path=str(root),
        raw_data_path=str(root),
        raw_file_prefix="",
        pk_columns=("entity_id",),
        time_column="From",
        instance_type_column="entity_id",
        region_column="entity_id",
        sentinel_columns=sentinel_columns,
        interval_stable_columns=("value",),
    )


def test_scd2_source_files_include_prior_source_months() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        row = {
            "entity_id": 1,
            "From": _dt("2025-03-01T00:00:00"),
            "To": _dt("2025-06-01T00:00:00"),
            "value": 1.0,
        }
        _write_parquet(root / "source_month=2025-03" / "data.parquet", [row])
        _write_parquet(root / "source_month=2025-04" / "data.parquet", [row])
        _write_parquet(root / "source_month=2025-05" / "data.parquet", [row])

        files = get_scd2_source_files("2025-04-01", "2025-05-01", str(root))

    assert [Path(path).parent.name for path in files] == [
        "source_month=2025-03",
        "source_month=2025-04",
    ]


def test_read_scd2_intervals_clips_overlapping_rows() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_parquet(
            root / "source_month=2025-03" / "data.parquet",
            [
                {
                    "entity_id": 1,
                    "From": _dt("2025-03-15T00:00:00"),
                    "To": _dt("2025-05-15T00:00:00"),
                    "value": 10.0,
                },
                {
                    "entity_id": 2,
                    "From": _dt("2025-03-01T00:00:00"),
                    "To": _dt("2025-03-31T00:00:00"),
                    "value": 20.0,
                },
            ],
        )
        _write_parquet(
            root / "source_month=2025-04" / "data.parquet",
            [
                {
                    "entity_id": 3,
                    "From": _dt("2025-04-10T00:00:00"),
                    "To": _dt("2025-04-20T00:00:00"),
                    "value": 30.0,
                },
            ],
        )

        intervals, stats = read_scd2_intervals(
            dataset=_spec(root),
            start="2025-04-01",
            end="2025-05-01",
            required_columns=["value"],
        )

    assert intervals.select("entity_id").to_series().to_list() == [1, 3]
    clipped = intervals.sort("entity_id")
    assert clipped.row(0, named=True) == {
        "entity_id": 1,
        "From": _dt("2025-04-01T00:00:00"),
        "To": _dt("2025-05-01T00:00:00"),
        "value": 10.0,
    }
    assert stats["build_intervals"]["form"] == "scd2"
    assert stats["build_intervals"]["source_partitions_touched"] == 2


def test_hive_icp_layout_is_read_as_interval_form() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_parquet(
            root / "icp_month=2025-04" / "data.parquet",
            [
                {
                    "entity_id": 1,
                    "From": _dt("2025-04-01T00:00:00"),
                    "To": _dt("2025-05-01T00:00:00"),
                    "value": 10.0,
                },
            ],
        )
        assert len(get_interval_files("2025-04-01", "2025-05-01", str(root))) == 1

        intervals, stats = read_materialized_intervals(
            dataset=_spec(root),
            start="2025-04-01",
            end="2025-05-01",
            required_columns=["value"],
        )

    assert intervals.height == 1
    assert stats["build_intervals"]["form"] == "interval"


def test_interval_reader_filters_explicit_entity_keys() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_parquet(
            root / "icp_month=2025-04" / "data.parquet",
            [
                {
                    "entity_id": 1,
                    "From": _dt("2025-04-01T00:00:00"),
                    "To": _dt("2025-05-01T00:00:00"),
                    "value": 10.0,
                },
                {
                    "entity_id": 2,
                    "From": _dt("2025-04-01T00:00:00"),
                    "To": _dt("2025-05-01T00:00:00"),
                    "value": 20.0,
                },
            ],
        )

        intervals, stats = read_materialized_intervals(
            dataset=_spec(root),
            start="2025-04-01",
            end="2025-05-01",
            required_columns=["value"],
            entity_keys=[{"entity_id": 2}],
        )

    assert intervals.select("entity_id").to_series().to_list() == [2]
    assert intervals.select("value").to_series().to_list() == [20.0]
    assert stats["build_intervals"]["entity_key_filter_count"] == 1


def test_interval_reader_preserves_ceased_filter_across_sparse_schema_files() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_parquet(
            root / "icp_month=2025-04" / "a.parquet",
            [
                {
                    "entity_id": 1,
                    "From": _dt("2025-04-01T00:00:00"),
                    "To": _dt("2025-05-01T00:00:00"),
                    "value": 10.0,
                },
            ],
        )
        _write_parquet(
            root / "icp_month=2025-04" / "b.parquet",
            [
                {
                    "entity_id": 2,
                    "From": _dt("2025-04-01T00:00:00"),
                    "To": _dt("2025-05-01T00:00:00"),
                    "value": 20.0,
                    "Ceased": True,
                },
                {
                    "entity_id": 3,
                    "From": _dt("2025-04-01T00:00:00"),
                    "To": _dt("2025-05-01T00:00:00"),
                    "value": 30.0,
                    "Ceased": False,
                },
            ],
        )

        intervals, stats = read_materialized_intervals(
            dataset=_spec(root),
            start="2025-04-01",
            end="2025-05-01",
            required_columns=["value"],
        )

    assert intervals.sort("entity_id").select("entity_id").to_series().to_list() == [1, 3]
    assert stats["build_intervals"]["form"] == "interval"


def test_scd2_reader_preserves_sentinel_filter_when_projecting_payload() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_parquet(
            root / "source_month=2025-04" / "data.parquet",
            [
                {
                    "entity_id": 1,
                    "From": _dt("2025-04-01T00:00:00"),
                    "To": _dt("2025-05-01T00:00:00"),
                    "value": 10.0,
                    "guard": 1.0,
                },
                {
                    "entity_id": 2,
                    "From": _dt("2025-04-01T00:00:00"),
                    "To": _dt("2025-05-01T00:00:00"),
                    "value": 20.0,
                    "guard": -1.0,
                },
            ],
        )

        intervals, stats = read_scd2_intervals(
            dataset=_spec(root, sentinel_columns=("guard",)),
            start="2025-04-01",
            end="2025-05-01",
            required_columns=["value"],
        )

    assert intervals.select("entity_id").to_series().to_list() == [1]
    assert intervals.columns == ["entity_id", "From", "To", "value"]
    assert stats["build_intervals"]["form"] == "scd2"


def test_duration_scd2_reader_preserves_sentinel_filter_when_projecting_payload() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_parquet(
            root / "source_month=2025-04" / "data.parquet",
            [
                {
                    "entity_id": 1,
                    "From": _dt("2025-04-01T00:00:00"),
                    "duration_us": 2_592_000_000_000,
                    "value": 10.0,
                    "guard": 1.0,
                },
                {
                    "entity_id": 2,
                    "From": _dt("2025-04-01T00:00:00"),
                    "duration_us": 2_592_000_000_000,
                    "value": 20.0,
                    "guard": -1.0,
                },
            ],
        )

        intervals, stats = read_duration_encoded_scd2_intervals(
            dataset=_spec(root, sentinel_columns=("guard",)),
            start="2025-04-01",
            end="2025-05-01",
            required_columns=["value"],
        )

    assert intervals.select("entity_id").to_series().to_list() == [1]
    assert intervals.columns == ["entity_id", "From", "To", "value"]
    assert stats["build_intervals"]["form"] == "scd2_duration"


def test_scd2_reader_filters_explicit_entity_keys_before_clip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_parquet(
            root / "source_month=2025-03" / "data.parquet",
            [
                {
                    "entity_id": 1,
                    "From": _dt("2025-03-01T00:00:00"),
                    "To": _dt("2025-06-01T00:00:00"),
                    "value": 10.0,
                },
                {
                    "entity_id": 2,
                    "From": _dt("2025-03-01T00:00:00"),
                    "To": _dt("2025-06-01T00:00:00"),
                    "value": 20.0,
                },
            ],
        )

        intervals, stats = read_scd2_intervals(
            dataset=_spec(root),
            start="2025-04-01",
            end="2025-05-01",
            required_columns=["value"],
            entity_keys=[{"entity_id": 1}],
        )

    assert intervals.select("entity_id").to_series().to_list() == [1]
    assert intervals.row(0, named=True)["From"] == _dt("2025-04-01T00:00:00")
    assert intervals.row(0, named=True)["To"] == _dt("2025-05-01T00:00:00")
    assert stats["build_intervals"]["entity_key_filter_count"] == 1
