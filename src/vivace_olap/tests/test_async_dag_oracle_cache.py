from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import polars as pl

from vivace_olap.cli.run_async_dag_lambda_matrix import (
    MatrixCase,
    _compare_reference,
    _oracle_cache_key,
)
from vivace_olap.core.config import resolve_dataset_spec_with_override, resolve_query_spec
from vivace_olap.lambda_exec.io import schema_hash, serialize_dataframe
from vivace_olap.lambda_exec.protocol import OlapQueryRequest


class AsyncDagOracleCacheTests(unittest.TestCase):
    def test_oracle_cache_key_ignores_transport_and_query_id(self) -> None:
        base = OlapQueryRequest(
            query_id="run-a",
            dataset="aws",
            start="2025-03-01T00:00:00Z",
            end="2025-04-01T00:00:00Z",
            queries=("q1",),
            mode="single",
            exchange_bucket="bucket-a",
            exchange_prefix="prefix-a",
            cold_root_override="s3://bucket/layout-a",
            query_options={"q1": {"threshold": 0.05}},
            cold_tier_form="interval",
        )
        same_payload = base.to_dict()
        same_payload.update(
            {
                "query_id": "run-b",
                "exchange_bucket": "bucket-b",
                "exchange_prefix": "prefix-b",
            }
        )
        same_oracle = OlapQueryRequest.from_dict(same_payload)
        different_payload = base.to_dict()
        different_payload["cold_root_override"] = "s3://bucket/layout-b"
        different_layout = OlapQueryRequest.from_dict(different_payload)

        self.assertEqual(_oracle_cache_key(base), _oracle_cache_key(same_oracle))
        self.assertNotEqual(_oracle_cache_key(base), _oracle_cache_key(different_layout))

    def test_compare_reference_reuses_cached_oracle_result(self) -> None:
        frame = pl.DataFrame(
            {
                "InstanceType": ["m5.large"],
                "Region": ["us-west-2"],
                "AZ": ["us-west-2a"],
                "From": ["2025-03-01T00:00:00Z"],
                "To": ["2025-03-02T00:00:00Z"],
                "SpotPrice": [0.01],
            }
        )
        dataset_spec = resolve_dataset_spec_with_override("aws", dedup_data_path="s3://vivace-spotlake-data/aws-test")
        query_spec = resolve_query_spec(dataset_spec)
        case = MatrixCase(
            case_id="aws_q1",
            dataset="aws",
            start="2025-03-01T00:00:00Z",
            end="2025-04-01T00:00:00Z",
            queries=("q1",),
            chunking_strategy="explicit",
            max_workers=1,
            memory_mb=1024,
            compare_reference=True,
            cold_root_override="s3://vivace-spotlake-data/layouts/aws_q1",
            query_options={"q1": {"threshold": 0.05}},
            cold_tier_form="interval",
        )
        request = OlapQueryRequest(
            query_id="remote-run",
            dataset="aws",
            start=case.start,
            end=case.end,
            queries=case.queries,
            mode="coordinator",
            cold_root_override=case.cold_root_override,
            query_options=case.query_options,
            cold_tier_form=case.cold_tier_form,
        )

        with tempfile.TemporaryDirectory() as tmp:
            actual_path = Path(tmp) / "actual.parquet"
            payload = serialize_dataframe(frame)
            actual_path.write_bytes(payload)
            final_results = {
                "q1": {
                    "s3_uri": "local://actual.parquet",
                    "local_uri": str(actual_path),
                    "rows": frame.height,
                    "bytes": len(payload),
                    "schema_hash": schema_hash(frame),
                    "format": "parquet",
                }
            }
            cache_dir = str(Path(tmp) / "oracle-cache")

            with patch(
                "vivace_olap.cli.run_async_dag_lambda_matrix.compute_query_results",
                return_value=(dataset_spec, query_spec, SimpleNamespace(height=frame.height), {"source": "compute"}, {"q1": frame}, {"q1": {"rows": frame.height}}),
            ) as compute, patch(
                "vivace_olap.cli.run_async_dag_lambda_matrix.compare_result_sets",
                return_value={"q1": {"equivalent": True}},
            ):
                first = _compare_reference(
                    case,
                    request=request,
                    final_results=final_results,
                    bucket="vivace-spotlake-data",
                    exchange_prefix="serverless_olap/test",
                    reference_cold_root=None,
                    oracle_cache_dir=cache_dir,
                )
            self.assertEqual(first["oracle_cache_status"], "miss_written")
            self.assertEqual(compute.call_count, 1)

            with patch(
                "vivace_olap.cli.run_async_dag_lambda_matrix.compute_query_results",
                side_effect=AssertionError("cache hit must not rebuild oracle"),
            ), patch(
                "vivace_olap.cli.run_async_dag_lambda_matrix.compare_result_sets",
                return_value={"q1": {"equivalent": True}},
            ):
                second = _compare_reference(
                    case,
                    request=request,
                    final_results=final_results,
                    bucket="vivace-spotlake-data",
                    exchange_prefix="serverless_olap/test",
                    reference_cold_root=None,
                    oracle_cache_dir=cache_dir,
                )

            self.assertEqual(second["all_equivalent"], True)
            self.assertEqual(second["oracle_cache_status"], "hit")
            self.assertEqual(second["oracle_compute_elapsed_s"], 0.0)
            self.assertEqual(second["oracle_cache_key"], first["oracle_cache_key"])


if __name__ == "__main__":
    unittest.main()
