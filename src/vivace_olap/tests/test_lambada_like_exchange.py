from __future__ import annotations

from datetime import datetime, timezone

import polars as pl
from polars.testing import assert_frame_equal

from vivace_olap.core.aligned import coalesce_aligned_timeline, winner_timeline_intervals
from vivace_olap.core.config import resolve_dataset_spec, resolve_query_spec
from vivace_olap.core.q2_partials import finalize_interval_q2_partials, interval_q2_partials
from vivace_olap.core.queries import count_timeline_from_intervals, threshold_count_timeline
from vivace_olap.lambda_exec.lambada_like import (
    add_exchange_group,
    add_shuffle_bucket,
    add_time_range_bucket,
    bucketed_frames,
    lambda_handler as lambada_like_handler,
    prepared_rows_for_query,
    q2_group_columns,
    q2_value_column,
    read_combined_frame_ref,
    read_frame_ref,
    reduce_prepared_rows,
    shuffle_key_columns_for_query,
    stitch_winner_timelines,
    write_combined_frame_ref,
    write_frame_ref,
)
from vivace_olap.lambda_exec.worker_handler import lambda_handler as worker_handler


def _ts(hour: int) -> datetime:
    return datetime(2025, 1, 1, hour, tzinfo=timezone.utc)


def _query_spec():
    dataset = resolve_dataset_spec("motivation_dense_churn")
    return resolve_query_spec(dataset, "default")


def _region_query_spec():
    dataset = resolve_dataset_spec("motivation_dense_churn")
    return resolve_query_spec(dataset, "region_fair")


def test_lambada_like_q2_shuffle_reduce_matches_direct_partial_merge() -> None:
    query_spec = _query_spec()
    intervals = pl.DataFrame(
        {
            "entity_id": ["a", "a", "b", "b", "c"],
            "From": [_ts(0), _ts(2), _ts(0), _ts(1), _ts(0)],
            "To": [_ts(2), _ts(4), _ts(1), _ts(4), _ts(4)],
            "SpotPrice": [1.0, 3.0, 10.0, 20.0, 7.0],
        }
    )

    prepared = prepared_rows_for_query(intervals, "q2", query_spec)
    buckets = bucketed_frames(
        prepared,
        bucket_columns=shuffle_key_columns_for_query("q2", query_spec),
        reducer_count=3,
    )
    actual = pl.concat(
        [reduce_prepared_rows("q2", frame, query_spec) for frame in buckets.values()],
        how="diagonal_relaxed",
    ).sort("entity_id")

    group_columns = q2_group_columns(query_spec)
    value_column = q2_value_column(query_spec)
    expected = finalize_interval_q2_partials(
        interval_q2_partials(prepared, value_column, group_columns),
        value_column,
        group_columns,
    ).with_columns(pl.col("interval_count").cast(pl.Int64)).sort("entity_id")
    assert_frame_equal(actual, expected)


def test_lambada_like_q2_partial_prepare_matches_raw_region_result() -> None:
    query_spec = _region_query_spec()
    raw_options = {"group_column": "Region", "prepare_mode": "raw"}
    partial_options = {"group_column": "Region", "prepare_mode": "partials"}
    intervals = pl.DataFrame(
        {
            "entity_id": [1, 2, 3, 4, 5, 6],
            "Region": ["r0", "r0", "r1", "r1", "r1", "r0"],
            "From": [_ts(0), _ts(1), _ts(0), _ts(2), _ts(3), _ts(4)],
            "To": [_ts(3), _ts(4), _ts(2), _ts(5), _ts(6), _ts(6)],
            "SpotPrice": [1.0, 2.0, 4.0, 8.0, 10.0, 3.0],
        }
    )

    raw_prepared = prepared_rows_for_query(intervals, "q2", query_spec, raw_options)
    partial_prepared = prepared_rows_for_query(intervals, "q2", query_spec, partial_options)

    actual = reduce_prepared_rows("q2", partial_prepared, query_spec, partial_options).sort("Region")
    expected = reduce_prepared_rows("q2", raw_prepared, query_spec, raw_options).sort("Region")
    assert_frame_equal(actual, expected)


def test_lambada_like_q2_interval_state_exchange_keeps_entity_key() -> None:
    query_spec = _region_query_spec()
    options = {
        "group_column": "Region",
        "prepare_mode": "raw",
        "exchange_payload_mode": "interval_state",
        "state_key_columns": ["entity_id"],
    }
    intervals = pl.DataFrame(
        {
            "entity_id": [1, 2, 3],
            "Region": ["r0", "r0", "r1"],
            "From": [_ts(0), _ts(1), _ts(0)],
            "To": [_ts(2), _ts(4), _ts(3)],
            "SpotPrice": [1.0, 2.0, 4.0],
        }
    )

    prepared = prepared_rows_for_query(intervals, "q2", query_spec, options)

    assert "entity_id" in prepared.columns
    actual = reduce_prepared_rows("q2", prepared, query_spec, options).sort("Region")
    expected = reduce_prepared_rows(
        "q2",
        prepared.drop("entity_id"),
        query_spec,
        {"group_column": "Region", "prepare_mode": "raw"},
    ).sort("Region")
    assert_frame_equal(actual, expected)


def test_lambada_like_q4_global_group_shuffle_reduce_matches_direct_timeline() -> None:
    query_spec = _query_spec()
    options = {
        "global_group": True,
        "value_threshold": 0.05,
        "value_op": "lt",
        "count_threshold": 1,
    }
    intervals = pl.DataFrame(
        {
            "entity_id": ["a", "b", "c", "d"],
            "From": [_ts(0), _ts(1), _ts(3), _ts(5)],
            "To": [_ts(4), _ts(5), _ts(6), _ts(7)],
            "SpotPrice": [0.04, 0.03, 0.06, 0.02],
        }
    )

    prepared = prepared_rows_for_query(intervals, "q4", query_spec, options)
    buckets = bucketed_frames(
        prepared,
        bucket_columns=shuffle_key_columns_for_query("q4", query_spec, options),
        reducer_count=4,
    )
    actual = pl.concat(
        [reduce_prepared_rows("q4", frame, query_spec, options) for frame in buckets.values()],
        how="diagonal_relaxed",
    ).sort(["lambada_group", "From"])

    timeline = count_timeline_from_intervals(prepared, "lambada_group")
    expected = threshold_count_timeline(timeline, 1, "lambada_group").sort(["lambada_group", "From"])
    assert_frame_equal(actual, expected)


def test_lambada_like_q4_delta_prepare_matches_interval_prepare() -> None:
    query_spec = _region_query_spec()
    interval_options = {
        "group_column": "Region",
        "value_threshold": 0.05,
        "value_op": "lt",
        "count_threshold": 1,
        "prepare_mode": "intervals",
    }
    delta_options = {**interval_options, "prepare_mode": "deltas"}
    intervals = pl.DataFrame(
        {
            "entity_id": [1, 2, 3, 4, 5],
            "Region": ["r0", "r0", "r0", "r1", "r1"],
            "From": [_ts(0), _ts(1), _ts(2), _ts(0), _ts(3)],
            "To": [_ts(5), _ts(4), _ts(6), _ts(4), _ts(6)],
            "SpotPrice": [0.04, 0.03, 0.02, 0.01, 0.06],
        }
    )

    interval_prepared = prepared_rows_for_query(intervals, "q4", query_spec, interval_options)
    delta_prepared = prepared_rows_for_query(intervals, "q4", query_spec, delta_options)

    actual = reduce_prepared_rows("q4", delta_prepared, query_spec, delta_options).sort(["Region", "From"])
    expected = reduce_prepared_rows("q4", interval_prepared, query_spec, interval_options).sort(["Region", "From"])
    assert_frame_equal(actual, expected)


def test_lambada_like_prepare_reads_direct_interval_input_files(tmp_path) -> None:
    path = tmp_path / "object-split.parquet"
    intervals = pl.DataFrame(
        {
            "entity_id": [1, 2, 3],
            "Region": ["r0", "r0", "r1"],
            "From": [_ts(0), _ts(1), _ts(0)],
            "To": [_ts(5), _ts(4), _ts(3)],
            "SpotPrice": [0.04, 0.06, 0.03],
        }
    )
    intervals.write_parquet(path)

    response = lambada_like_handler(
        {
            "lambada_like_action": "prepare",
            "query_id": "unit-object-split",
            "query_name": "q4",
            "dataset": "motivation_dense_churn",
            "query_spec": "region_fair",
            "start": "2025-01-01",
            "end": "2025-01-02",
            "task_id": "prepare-0000",
            "cold_tier_form": "interval",
            "input_split": "object",
            "input_files": [str(path)],
            "local_exchange_dir": str(tmp_path / "exchange"),
            "exchange_prefix": "unit",
            "exchange_strategy": "write_combined",
            "reducer_count": 2,
            "query_options": {
                "q4": {
                    "group_column": "Region",
                    "value_threshold": 0.05,
                    "value_op": "lt",
                    "count_threshold": 1,
                    "prepare_mode": "intervals",
                }
            },
        },
        None,
    )

    assert response["status"] == "ok"
    assert response["metrics"]["input_interval_rows"] == 3
    assert response["metrics"]["prepared_rows"] == 2
    assert response["metrics"]["build_stats"]["build_intervals"]["input_split"] == "object"


def test_lambada_like_reduce_action_round_trips_local_exchange(tmp_path) -> None:
    query_spec = _query_spec()
    prepared = pl.DataFrame(
        {
            "entity_id": ["a", "a"],
            "From": [_ts(0), _ts(1)],
            "To": [_ts(1), _ts(3)],
            "SpotPrice": [2.0, 5.0],
        }
    )
    event_base = {
        "lambada_like_action": "reduce",
        "query_id": "unit-lambada-like",
        "query_name": "q2",
        "dataset": "motivation_dense_churn",
        "local_exchange_dir": str(tmp_path),
        "exchange_prefix": "unit",
        "task_id": "reduce-0",
    }
    ref = write_frame_ref(
        prepared,
        event_base,
        task_id="prepare-0",
        query_name="q2",
        stage="prepare",
        bucket=0,
    )

    response = lambada_like_handler({**event_base, "inputs": [ref], "reducer_index": 0}, None)

    assert response["status"] == "ok"
    assert response["metrics"]["input_exchange_refs"] == 1
    assert response["metrics"]["input_rows"] == 2
    assert response["final_ref"]["rows"] == 1


def test_write_combined_exchange_reads_reducer_byte_ranges(tmp_path) -> None:
    query_spec = _query_spec()
    prepared = pl.DataFrame(
        {
            "entity_id": ["a", "b", "c", "d"],
            "From": [_ts(0), _ts(0), _ts(1), _ts(1)],
            "To": [_ts(2), _ts(3), _ts(4), _ts(5)],
            "SpotPrice": [1.0, 2.0, 3.0, 4.0],
        }
    )
    buckets = bucketed_frames(
        prepared,
        bucket_columns=shuffle_key_columns_for_query("q2", query_spec),
        reducer_count=3,
    )
    event_base = {
        "query_id": "unit-write-combined",
        "query_name": "q2",
        "dataset": "motivation_dense_churn",
        "local_exchange_dir": str(tmp_path),
        "exchange_prefix": "unit",
    }

    ref = write_combined_frame_ref(
        buckets,
        event_base,
        task_id="prepare-0",
        query_name="q2",
        stage="prepare",
        partition_field="bucket",
    )

    assert ref is not None
    assert ref["exchange_strategy"] == "write_combined"
    for bucket in range(3):
        actual = read_combined_frame_ref(ref, partition_field="bucket", partition_index=bucket).sort("entity_id")
        expected = buckets[bucket].sort("entity_id")
        assert_frame_equal(actual, expected)


def test_two_level_write_combined_exchange_preserves_q2_result(tmp_path) -> None:
    query_spec = _query_spec()
    prepared = pl.DataFrame(
        {
            "entity_id": ["a", "a", "b", "c", "d", "e"],
            "From": [_ts(0), _ts(2), _ts(0), _ts(1), _ts(1), _ts(2)],
            "To": [_ts(2), _ts(5), _ts(3), _ts(4), _ts(5), _ts(5)],
            "SpotPrice": [1.0, 2.0, 4.0, 5.0, 8.0, 9.0],
        }
    )
    reducer_count = 4
    group_count = 2
    with_bucket = add_shuffle_bucket(
        prepared,
        bucket_columns=shuffle_key_columns_for_query("q2", query_spec),
        reducer_count=reducer_count,
    )
    with_group = add_exchange_group(with_bucket, exchange_group_count=group_count)
    group_frames = {
        group: with_group.filter(pl.col("exchange_group") == group).drop("exchange_group")
        for group in range(group_count)
    }
    event_base = {
        "query_id": "unit-two-level-write-combined",
        "query_name": "q2",
        "dataset": "motivation_dense_churn",
        "local_exchange_dir": str(tmp_path),
        "exchange_prefix": "unit",
        "reducer_count": reducer_count,
        "exchange_strategy": "two_level_write_combined",
        "exchange_group_count": group_count,
    }
    prepare_ref = write_combined_frame_ref(
        group_frames,
        event_base,
        task_id="prepare-0",
        query_name="q2",
        stage="prepare",
        partition_field="exchange_group",
    )
    assert prepare_ref is not None

    combine_refs = []
    for group in range(group_count):
        response = lambada_like_handler(
            {
                **event_base,
                "lambada_like_action": "combine",
                "task_id": f"combine-{group}",
                "exchange_group_index": group,
                "inputs": [prepare_ref],
            },
            None,
        )
        assert response["status"] == "ok"
        combine_refs.extend(response["refs"])

    reduced_frames = []
    for bucket in range(reducer_count):
        response = lambada_like_handler(
            {
                **event_base,
                "lambada_like_action": "reduce",
                "task_id": f"reduce-{bucket}",
                "reducer_index": bucket,
                "inputs": combine_refs,
            },
            None,
        )
        assert response["status"] == "ok"
        reduced_frames.append(read_frame_ref(response["final_ref"]))

    actual = pl.concat(reduced_frames, how="diagonal_relaxed").sort("entity_id")
    group_columns = q2_group_columns(query_spec)
    value_column = q2_value_column(query_spec)
    expected = finalize_interval_q2_partials(
        interval_q2_partials(prepared, value_column, group_columns),
        value_column,
        group_columns,
    ).with_columns(pl.col("interval_count").cast(pl.Int64)).sort("entity_id")
    assert_frame_equal(actual, expected)


def test_lambada_like_prepare_reads_materialized_interval_root(tmp_path) -> None:
    interval_root = tmp_path / "icp"
    month_dir = interval_root / "icp_month=2025-01"
    month_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "entity_id": [1, 2, 3],
            "Region": ["r0", "r0", "r1"],
            "From": [_ts(0), _ts(1), _ts(0)],
            "To": [_ts(2), _ts(4), _ts(3)],
            "SpotPrice": [1.0, 2.0, 4.0],
        }
    ).write_parquet(month_dir / "data_0.parquet")

    response = lambada_like_handler(
        {
            "lambada_like_action": "prepare",
            "query_id": "interval-root-unit",
            "query_name": "q2",
            "dataset": "motivation_dense_churn",
            "query_spec": "region_fair",
            "cold_tier_form": "interval",
            "cold_root_override": str(interval_root),
            "start": "2025-01-01",
            "end": "2025-02-01",
            "local_exchange_dir": str(tmp_path / "exchange"),
            "exchange_prefix": "unit",
            "task_id": "prepare-0",
            "reducer_count": 2,
            "exchange_strategy": "write_combined",
            "query_options": {
                "q2": {
                    "group_column": "Region",
                    "prepare_mode": "raw",
                    "exchange_payload_mode": "interval_state",
                }
            },
        },
        None,
    )

    assert response["status"] == "ok"
    assert response["cold_tier_form"] == "interval"
    assert response["exchange_payload_mode"] == "interval_state"
    assert response["metrics"]["input_interval_rows"] == 3
    assert response["metrics"]["prepared_rows"] == 3
    assert response["refs"]


def _aq_winner_intervals() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "entity_id": ["a", "a", "b", "b", "c"],
            "From": [_ts(0), _ts(3), _ts(0), _ts(2), _ts(1)],
            "To": [_ts(3), _ts(6), _ts(2), _ts(6), _ts(4)],
            "SpotPrice": [1.0, 5.0, 2.0, 0.5, 0.7],
        }
    )


def _aq_winner_options(plan: str) -> dict:
    return {
        "plan": plan,
        "pk_columns": ["entity_id"],
        "candidate_keys": [{"entity_id": "a"}, {"entity_id": "b"}, {"entity_id": "c"}],
        "comparator": "lt",
    }


def _aq_winner_oracle(intervals: pl.DataFrame) -> pl.DataFrame:
    candidate_keys = [{"entity_id": "a"}, {"entity_id": "b"}, {"entity_id": "c"}]
    candidates = [
        intervals.filter(pl.col("entity_id") == key["entity_id"]).sort("From")
        for key in candidate_keys
    ]
    return winner_timeline_intervals(
        candidates,
        pk_columns=["entity_id"],
        candidate_keys=candidate_keys,
        value_column="SpotPrice",
        comparator="lt",
    )


def test_lambada_like_aq_winner_cohort_hash_collapses_to_single_partition() -> None:
    query_spec = _region_query_spec()
    options = _aq_winner_options("cohort_hash")
    intervals = _aq_winner_intervals()

    prepared = prepared_rows_for_query(intervals, "aq_winner", query_spec, options)
    buckets = bucketed_frames(
        prepared,
        bucket_columns=shuffle_key_columns_for_query("aq_winner", query_spec, options),
        reducer_count=4,
    )

    assert buckets[0].height == prepared.height
    assert all(buckets[bucket].height == 0 for bucket in range(1, 4))

    actual = reduce_prepared_rows("aq_winner", buckets[0], query_spec, options)
    assert_frame_equal(actual, _aq_winner_oracle(intervals))


def test_lambada_like_aq_winner_time_range_replicates_and_stitches_to_oracle() -> None:
    query_spec = _region_query_spec()
    options = _aq_winner_options("time_range")
    intervals = _aq_winner_intervals()
    reducer_count = 3

    prepared = prepared_rows_for_query(intervals, "aq_winner", query_spec, options)
    with_bucket = add_time_range_bucket(
        prepared,
        window_start=_ts(0),
        window_end=_ts(6),
        reducer_count=reducer_count,
    )
    assert with_bucket.height > prepared.height

    reducer_outputs = []
    for bucket in range(reducer_count):
        frame = with_bucket.filter(pl.col("_lambada_bucket") == bucket).drop("_lambada_bucket")
        reducer_outputs.append(reduce_prepared_rows("aq_winner", frame, query_spec, options))

    actual = stitch_winner_timelines(reducer_outputs, pk_columns=["entity_id"])
    expected = coalesce_aligned_timeline(
        _aq_winner_oracle(intervals),
        value_columns=["entity_id", "winner_value"],
    )
    assert_frame_equal(actual, expected)


def test_lambada_like_aq_winner_time_range_buckets_partition_each_row_exactly() -> None:
    prepared = pl.DataFrame(
        {
            "entity_id": ["a", "b"],
            "From": [_ts(0), _ts(2)],
            "To": [_ts(6), _ts(3)],
            "SpotPrice": [1.0, 2.0],
        }
    )
    with_bucket = add_time_range_bucket(
        prepared,
        window_start=_ts(0),
        window_end=_ts(6),
        reducer_count=3,
    )

    spanning = with_bucket.filter(pl.col("entity_id") == "a").sort("_lambada_bucket")
    assert spanning.get_column("_lambada_bucket").to_list() == [0, 1, 2]
    assert spanning.get_column("From").to_list() == [_ts(0), _ts(2), _ts(4)]
    assert spanning.get_column("To").to_list() == [_ts(2), _ts(4), _ts(6)]

    contained = with_bucket.filter(pl.col("entity_id") == "b")
    assert contained.get_column("_lambada_bucket").to_list() == [1]
    assert contained.get_column("From").to_list() == [_ts(2)]
    assert contained.get_column("To").to_list() == [_ts(3)]


def test_lambada_like_aq_winner_prepare_rejects_two_level_strategy(tmp_path) -> None:
    response = lambada_like_handler(
        {
            "lambada_like_action": "prepare",
            "query_id": "unit-aq-winner-two-level",
            "query_name": "aq_winner",
            "dataset": "motivation_dense_churn",
            "query_spec": "region_fair",
            "start": "2025-01-01",
            "end": "2025-01-02",
            "task_id": "prepare-0",
            "cold_tier_form": "interval",
            "input_files": ["unused.parquet"],
            "local_exchange_dir": str(tmp_path),
            "exchange_prefix": "unit",
            "exchange_strategy": "two_level_write_combined",
            "reducer_count": 4,
            "query_options": {"aq_winner": _aq_winner_options("time_range")},
        },
        None,
    )

    assert response["status"] == "error"
    assert "exchange strategies" in response["error"]["message"]


def test_lambada_like_aq_winner_prepare_action_round_trips_local_exchange(tmp_path) -> None:
    path = tmp_path / "cohort-input.parquet"
    _aq_winner_intervals().write_parquet(path)
    reducer_count = 3
    event_base = {
        "query_id": "unit-aq-winner-prepare",
        "query_name": "aq_winner",
        "dataset": "motivation_dense_churn",
        "query_spec": "region_fair",
        "start": "2025-01-01T00:00:00",
        "end": "2025-01-01T06:00:00",
        "cold_tier_form": "interval",
        "input_split": "object",
        "local_exchange_dir": str(tmp_path / "exchange"),
        "exchange_prefix": "unit",
        "exchange_strategy": "write_combined",
        "reducer_count": reducer_count,
        "query_options": {"aq_winner": _aq_winner_options("time_range")},
    }

    prepare_response = lambada_like_handler(
        {
            **event_base,
            "lambada_like_action": "prepare",
            "task_id": "prepare-0",
            "input_files": [str(path)],
        },
        None,
    )
    assert prepare_response["status"] == "ok"
    assert prepare_response["prepare_mode"] == "time_range"
    metrics = prepare_response["metrics"]
    assert metrics["partitioned_rows"] > metrics["prepared_rows"]

    reducer_outputs = []
    for bucket in range(reducer_count):
        reduce_response = lambada_like_handler(
            {
                **event_base,
                "lambada_like_action": "reduce",
                "task_id": f"reduce-{bucket}",
                "reducer_index": bucket,
                "inputs": prepare_response["refs"],
            },
            None,
        )
        assert reduce_response["status"] == "ok"
        reducer_outputs.append(read_frame_ref(reduce_response["final_ref"]))

    actual = stitch_winner_timelines(reducer_outputs, pk_columns=["entity_id"])
    expected = coalesce_aligned_timeline(
        _aq_winner_oracle(_aq_winner_intervals()),
        value_columns=["entity_id", "winner_value"],
    )
    assert_frame_equal(actual, expected)


def test_worker_handler_dispatches_lambada_like_action(tmp_path) -> None:
    event = {
        "lambada_like_action": "reduce",
        "query_id": "dispatch-lambada-like",
        "query_name": "q2",
        "dataset": "motivation_dense_churn",
        "local_exchange_dir": str(tmp_path),
        "exchange_prefix": "unit",
        "task_id": "reduce-empty",
        "inputs": [],
    }

    response = worker_handler(event, None)

    assert response["status"] == "ok"
    assert response["prototype"] == "lambada_like_exchange"
    assert response["kind"] == "reduce"
