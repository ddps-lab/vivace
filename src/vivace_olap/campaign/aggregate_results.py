"""Aggregate and verify benchmark campaign measurement artifacts."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from vivace_olap.campaign.execution_plan import DATASET_RUNTIME_IDS
from vivace_olap.campaign.spec import CampaignSpec, DatasetSpec, load_campaign_spec
from vivace_olap.lambda_exec.engine import compute_query_results
from vivace_olap.lambda_exec.io import read_final_dataframe
from vivace_olap.lambda_exec.protocol import ExecutionRequest
from vivace_olap.paths import REPO_ROOT
from vivace_olap.serverless_lab.contracts import compare_result_sets


def _utc_now_z() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _resolve_path(path: str | Path) -> Path:
    raw = Path(path)
    return raw if raw.is_absolute() else REPO_ROOT / raw


def _read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path | str, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _iso_date(value: str) -> str:
    return value.replace("T00:00:00Z", "").replace("T00:00:00+00:00", "")


def _load_query_options(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    payload = _read_json(_resolve_path(path))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: query options must be a JSON object")
    return payload


def _load_bundle_manifest(dataset: DatasetSpec) -> dict[str, Any]:
    path = _resolve_path(dataset.bundle_path) / "manifest.json"
    return _read_json(path)


def _form_root(campaign_dataset: DatasetSpec, manifest: dict[str, Any], form_id: str) -> Path:
    form_roots = campaign_dataset.extra.get("form_roots") if isinstance(campaign_dataset.extra, dict) else None
    if isinstance(form_roots, dict):
        override = form_roots.get(form_id)
        if isinstance(override, dict) and override.get("local_storage_manifest"):
            storage_manifest = _read_json(_resolve_path(str(override["local_storage_manifest"])))
            return _resolve_path(str(storage_manifest["root"]))
    root = manifest["forms"][form_id]["root"]
    return _resolve_path(root)


def _final_ref(raw_artifact: Path | str, query_name: str, *, result_index: int = 0) -> dict[str, Any]:
    payload = _read_json(raw_artifact)
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError(f"{raw_artifact} does not contain a results list")
    if result_index > 0:
        try:
            return results[result_index]["final_results"][query_name]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"{raw_artifact} does not contain results[{result_index}].final_results.{query_name}") from exc
    for result in results:
        final_results = result.get("final_results") if isinstance(result, dict) else None
        if isinstance(final_results, dict) and query_name in final_results:
            return final_results[query_name]
    raise ValueError(f"{raw_artifact} does not contain final_results.{query_name}")


def _query_spec_for_contract(base_query_spec: Any, query_name: str, query_options: dict[str, Any]) -> Any:
    query_spec = base_query_spec
    if query_name == "q2":
        options = query_options.get("q2") if isinstance(query_options.get("q2"), dict) else {}
        groups = options.get("group_columns") if isinstance(options.get("group_columns"), list) else []
        value_column = options.get("value_column")
        if groups or value_column:
            query_spec = replace(
                query_spec,
                group_column=str(groups[0]) if groups else query_spec.group_column,
                aggregation_value_column=str(value_column) if value_column else query_spec.aggregation_value_column,
            )
    elif query_name == "q4":
        options = query_options.get("q4") if isinstance(query_options.get("q4"), dict) else {}
        group_column = options.get("group_column")
        if group_column:
            query_spec = replace(query_spec, group_column=str(group_column))
    return query_spec


def _normalize_for_contract(frame: pl.DataFrame, *, key_columns: tuple[str, ...]) -> pl.DataFrame:
    exprs: list[pl.Expr] = []
    for column in key_columns:
        if column in frame.columns:
            exprs.append(pl.col(column).cast(pl.Utf8).alias(column))
    for column, dtype in frame.schema.items():
        if not isinstance(dtype, pl.Datetime):
            continue
        expr = pl.col(column)
        if dtype.time_zone is not None:
            expr = expr.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
        exprs.append(expr.cast(pl.Datetime("us")).alias(column))
    return frame.with_columns(exprs) if exprs else frame


def _comparison_status(comparison: dict[str, Any]) -> str:
    return "equivalent" if bool(comparison.get("equivalent")) else "not_equivalent"


def _compute_scd2_oracle(
    *,
    campaign_dataset: DatasetSpec,
    spec: CampaignSpec,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    runtime_dataset = DATASET_RUNTIME_IDS[campaign_dataset.id]
    query_options = _load_query_options(campaign_dataset.query_options_path)
    request = ExecutionRequest(
        query_id=f"{spec.campaign_id}-{campaign_dataset.id}-scd2-oracle",
        dataset=runtime_dataset,
        start=_iso_date(campaign_dataset.window.start),
        end=_iso_date(campaign_dataset.window.end),
        mode="single",
        return_mode="handle",
        queries=tuple(spec.queries),
        query_options=query_options,
        cold_root_override=str(_form_root(campaign_dataset, manifest, "scd2")),
        cold_tier_form="scd2",
    )
    dataset_spec, query_spec, intervals, build_stats, results, query_metrics = compute_query_results(
        request,
        partial_mode=False,
    )
    return {
        "runtime_dataset": runtime_dataset,
        "query_options": query_options,
        "dataset_spec": dataset_spec,
        "query_spec": query_spec,
        "interval_rows": intervals.height,
        "build_stats": build_stats,
        "query_metrics": query_metrics,
        "results": results,
    }


def _read_vivace_tables(plan: dict[str, Any], run_dir: Path) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for command in plan["vivace_async_commands"]:
        stamp = command["stamp"]
        csv_path = run_dir / "raw" / "vivace_async_dag" / "tables" / f"serverless_olap_matrix_{stamp}.csv"
        if not csv_path.exists():
            issues.append({"severity": "error", "artifact": str(csv_path), "message": "missing VIVACE table CSV"})
            continue
        frame = pl.read_csv(csv_path, infer_schema_length=0).with_columns(
            pl.lit(command["dataset_id"]).alias("campaign_dataset_id"),
            pl.lit(command["form_id"]).alias("form_id"),
            pl.lit(command["attempt_kind"]).alias("attempt_kind"),
            pl.lit(command["runtime_mode"]).alias("runtime_mode"),
            pl.lit(stamp).alias("stamp"),
            pl.lit(str(csv_path)).alias("source_csv"),
        )
        rows.extend(frame.to_dicts())
    if not rows:
        return pl.DataFrame(), issues
    return pl.DataFrame(rows), issues


def _read_athena_runs(plan: dict[str, Any], run_dir: Path) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    issues: list[dict[str, Any]] = []
    metrics_path = run_dir / "tables" / "athena_runs.parquet"
    if not metrics_path.exists():
        return pl.DataFrame(), [{"severity": "error", "artifact": str(metrics_path), "message": "missing Athena runs parquet"}]

    metrics = pl.read_parquet(metrics_path).with_row_index("command_index")
    command_rows = [
        {
            "command_index": index,
            "campaign_dataset_id": command["dataset_id"],
            "runtime_dataset_id": command["runtime_dataset_id"],
            "form_id": command["form_id"],
            "query_id": command["query_id"],
            "attempt_kind": command["attempt_kind"],
            "attempt_index": command["attempt_index"],
            "output": command["output"],
            "s3_root": command["s3_root"],
            "table_name": command["table_name"],
        }
        for index, command in enumerate(plan["athena_commands"])
    ]
    commands = pl.DataFrame(command_rows)
    if metrics.height != commands.height:
        issues.append(
            {
                "severity": "error",
                "artifact": str(metrics_path),
                "message": f"Athena row count {metrics.height} does not match command count {commands.height}",
            }
        )
    joined = metrics.join(commands, on="command_index", how="left")
    return joined, issues


def _numeric_expr(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Float64, strict=False)


def _summarize_vivace(frame: pl.DataFrame) -> pl.DataFrame:
    if frame.is_empty():
        return pl.DataFrame()
    return (
        frame.filter(pl.col("attempt_kind") == "measured")
        .with_columns(
            _numeric_expr("client_e2e_wall_s").alias("latency_s"),
            _numeric_expr("query_e2e_cost_usd_estimate").alias("cost_usd"),
        )
        .group_by(["campaign_dataset_id", "form_id", "queries"])
        .agg(
            pl.len().alias("measured_runs"),
            (pl.col("status") == "complete").sum().alias("complete_runs"),
            pl.col("latency_s").median().alias("median_latency_s"),
            pl.col("latency_s").mean().alias("mean_latency_s"),
            pl.col("cost_usd").median().alias("median_cost_usd"),
            pl.col("cost_usd").sum().alias("sum_cost_usd"),
        )
        .rename({"queries": "query_id"})
        .with_columns(pl.lit("vivace_async_dag_remote").alias("engine_id"))
        .select(
            [
                "engine_id",
                "campaign_dataset_id",
                "form_id",
                "query_id",
                "measured_runs",
                "complete_runs",
                "median_latency_s",
                "mean_latency_s",
                "median_cost_usd",
                "sum_cost_usd",
            ]
        )
    )


def _summarize_athena(frame: pl.DataFrame) -> pl.DataFrame:
    if frame.is_empty():
        return pl.DataFrame()
    return (
        frame.filter(pl.col("attempt_kind") == "measured")
        .with_columns(
            (pl.col("wall_ms").cast(pl.Float64, strict=False) / 1000.0).alias("latency_s"),
            pl.col("billed_usd").cast(pl.Float64, strict=False).alias("cost_usd"),
        )
        .group_by(["campaign_dataset_id", "form_id", "query_id"])
        .agg(
            pl.len().alias("measured_runs"),
            pl.col("error").is_null().sum().alias("complete_runs"),
            pl.col("latency_s").median().alias("median_latency_s"),
            pl.col("latency_s").mean().alias("mean_latency_s"),
            pl.col("cost_usd").median().alias("median_cost_usd"),
            pl.col("cost_usd").sum().alias("sum_cost_usd"),
            pl.col("bytes_scanned").median().alias("median_bytes_scanned"),
        )
        .with_columns(pl.lit("athena").alias("engine_id"))
        .select(
            [
                "engine_id",
                "campaign_dataset_id",
                "form_id",
                "query_id",
                "measured_runs",
                "complete_runs",
                "median_latency_s",
                "mean_latency_s",
                "median_cost_usd",
                "sum_cost_usd",
                "median_bytes_scanned",
            ]
        )
    )


def _raw_vivace_artifact(run_dir: Path, command: dict[str, Any]) -> Path:
    return run_dir / "raw" / "vivace_async_dag" / "raw" / f"serverless_olap_matrix_{command['stamp']}.json"


def _athena_measured_one(plan: dict[str, Any], dataset_id: str, form_id: str, query_id: str) -> dict[str, Any] | None:
    for command in _athena_measured_commands(plan, dataset_id, form_id, query_id):
        return command
    return None


def _athena_measured_commands(plan: dict[str, Any], dataset_id: str, form_id: str, query_id: str) -> list[dict[str, Any]]:
    commands = []
    for command in plan["athena_commands"]:
        if (
            command["dataset_id"] == dataset_id
            and command["form_id"] == form_id
            and command["query_id"] == query_id
            and command["attempt_kind"] == "measured"
        ):
            commands.append(command)
    return sorted(commands, key=lambda item: int(item["attempt_index"]))


def _athena_measured_for_verification(
    plan: dict[str, Any],
    *,
    run_dir: Path,
    dataset_id: str,
    form_id: str,
    query_id: str,
) -> dict[str, Any] | None:
    commands = _athena_measured_commands(plan, dataset_id, form_id, query_id)
    for command in commands:
        output = _resolve_artifact_path(command["output"], run_dir=run_dir)
        if output.exists():
            return command
    return commands[0] if commands else None


def _resolve_artifact_path(path: str | Path, *, run_dir: Path) -> Path:
    raw = Path(path)
    if raw.is_absolute():
        return raw
    candidate = run_dir / raw
    if candidate.exists():
        return candidate
    return REPO_ROOT / raw


def _athena_error_lookup(athena: pl.DataFrame) -> dict[tuple[str, str, str, str, int], str | None]:
    if athena.is_empty() or "error" not in athena.columns:
        return {}
    rows = {}
    for row in athena.select(
        [
            "campaign_dataset_id",
            "form_id",
            "query_id",
            "attempt_kind",
            "attempt_index",
            "error",
        ]
    ).to_dicts():
        rows[
            (
                str(row["campaign_dataset_id"]),
                str(row["form_id"]),
                str(row["query_id"]),
                str(row["attempt_kind"]),
                int(row["attempt_index"]),
            )
        ] = row.get("error")
    return rows


def _no_output_status_from_error(error: str | None) -> tuple[str, dict[str, Any]]:
    if not error:
        return "no_output", {"reason": "missing_athena_output"}
    lowered = error.lower()
    if "timeout" in lowered or "exceeded timeout" in lowered:
        return "no_output(timeout)", {"reason": "timeout", "message": error}
    return "no_output(error)", {"reason": "error", "message": error}


def _vivace_measured_command(plan: dict[str, Any], dataset_id: str, form_id: str) -> dict[str, Any] | None:
    for command in plan["vivace_async_commands"]:
        if command["dataset_id"] == dataset_id and command["form_id"] == form_id and command["attempt_kind"] == "measured":
            return command
    return None


def _engine_read_forms(spec: CampaignSpec, engine_id: str) -> tuple[str, ...]:
    for engine in spec.engines:
        if engine.id == engine_id:
            return tuple(engine.reads_forms)
    return ()


def _compare_to_reference(
    *,
    actual: pl.DataFrame,
    reference: pl.DataFrame,
    query_name: str,
    oracle: dict[str, Any],
) -> dict[str, Any]:
    dataset_spec = oracle["dataset_spec"]
    query_spec = _query_spec_for_contract(oracle["query_spec"], query_name, oracle["query_options"])
    actual = _normalize_for_contract(actual, key_columns=dataset_spec.pk_columns)
    reference = _normalize_for_contract(reference, key_columns=dataset_spec.pk_columns)
    return compare_result_sets(
        {query_name: actual},
        {query_name: reference},
        dataset_spec=dataset_spec,
        query_spec=query_spec,
        queries=(query_name,),
    )[query_name]


def _run_oracle_verification(
    *,
    spec: CampaignSpec,
    plan: dict[str, Any],
    run_dir: Path,
    athena: pl.DataFrame,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    started_at = _utc_now_z()
    athena_errors = _athena_error_lookup(athena)
    for dataset in spec.datasets:
        manifest = _load_bundle_manifest(dataset)
        oracle = _compute_scd2_oracle(campaign_dataset=dataset, spec=spec, manifest=manifest)
        oracle_meta = {
            "campaign_dataset_id": dataset.id,
            "runtime_dataset_id": oracle["runtime_dataset"],
            "interval_rows": oracle["interval_rows"],
            "build_stats": oracle["build_stats"],
            "query_metrics": oracle["query_metrics"],
        }
        for form_id in _engine_read_forms(spec, "vivace_async_dag_remote"):
            vivace_command = _vivace_measured_command(plan, dataset.id, form_id)
            vivace_raw = _raw_vivace_artifact(run_dir, vivace_command) if vivace_command else None
            for query in spec.queries:
                reference = oracle["results"][query]
                if vivace_raw is None or not vivace_raw.exists():
                    status = "no_output"
                    comparison: dict[str, Any] = {"reason": "missing_vivace_raw"}
                    actual_rows = None
                else:
                    try:
                        actual = read_final_dataframe(_final_ref(vivace_raw, query))
                        comparison = _compare_to_reference(
                            actual=actual,
                            reference=reference,
                            query_name=query,
                            oracle=oracle,
                        )
                        status = _comparison_status(comparison)
                        actual_rows = actual.height
                    except Exception as exc:
                        status = "no_output"
                        comparison = {"reason": "vivace_compare_error", "type": type(exc).__name__, "message": str(exc)}
                        actual_rows = None
                row = {
                    "engine_id": "vivace_async_dag_remote",
                    "campaign_dataset_id": dataset.id,
                    "runtime_dataset_id": oracle["runtime_dataset"],
                    "form_id": form_id,
                    "query_id": query,
                    "verification_status": status,
                    "equivalent": status == "equivalent",
                    "actual_rows": actual_rows,
                    "reference_rows": reference.height,
                    "artifact": str(vivace_raw) if vivace_raw else None,
                }
                rows.append(row)
                details.append({**row, "comparison": comparison, "oracle": oracle_meta})

        for form_id in _engine_read_forms(spec, "athena"):
            for query in spec.queries:
                reference = oracle["results"][query]
                athena_command = _athena_measured_for_verification(
                    plan,
                    run_dir=run_dir,
                    dataset_id=dataset.id,
                    form_id=form_id,
                    query_id=query,
                )
                athena_output = (
                    _resolve_artifact_path(athena_command["output"], run_dir=run_dir) if athena_command else None
                )
                if athena_output is None or not athena_output.exists():
                    error_key = None
                    if athena_command:
                        error_key = (
                            dataset.id,
                            form_id,
                            query,
                            str(athena_command["attempt_kind"]),
                            int(athena_command["attempt_index"]),
                        )
                    status, comparison = _no_output_status_from_error(
                        athena_errors.get(error_key) if error_key else None
                    )
                    actual_rows = None
                else:
                    try:
                        actual = pl.read_parquet(athena_output)
                        comparison = _compare_to_reference(
                            actual=actual,
                            reference=reference,
                            query_name=query,
                            oracle=oracle,
                        )
                        status = _comparison_status(comparison)
                        actual_rows = actual.height
                    except Exception as exc:
                        status = "no_output"
                        comparison = {"reason": "athena_compare_error", "type": type(exc).__name__, "message": str(exc)}
                        actual_rows = None
                row = {
                    "engine_id": "athena",
                    "campaign_dataset_id": dataset.id,
                    "runtime_dataset_id": oracle["runtime_dataset"],
                    "form_id": form_id,
                    "query_id": query,
                    "verification_status": status,
                    "equivalent": status == "equivalent",
                    "actual_rows": actual_rows,
                    "reference_rows": reference.height,
                    "artifact": str(athena_output) if athena_output else None,
                }
                rows.append(row)
                details.append({**row, "comparison": comparison, "oracle": oracle_meta})

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["verification_status"]] = counts.get(row["verification_status"], 0) + 1
    documented_no_output = counts.get("no_output(timeout)", 0) + counts.get("no_output(error)", 0)
    undocumented_no_output = counts.get("no_output", 0)
    not_equivalent = counts.get("not_equivalent", 0)
    return {
        "schema_version": 1,
        "created_at": _utc_now_z(),
        "started_at": started_at,
        "run_dir": str(run_dir),
        "oracle_kind": "single_process_scd2",
        "verification_counts": counts,
        "all_equivalent_outputs": not_equivalent == 0 and undocumented_no_output == 0 and documented_no_output == 0,
        "all_verified_or_documented_no_output": not_equivalent == 0 and undocumented_no_output == 0,
        "rows": rows,
        "details": details,
    }


def aggregate_campaign_results(
    *,
    spec: CampaignSpec,
    run_dir: Path,
    plan_path: Path,
    verify: bool,
) -> dict[str, Any]:
    plan = _read_json(plan_path)
    tables_dir = run_dir / "tables"
    verification_dir = run_dir / "verification"
    tables_dir.mkdir(parents=True, exist_ok=True)
    verification_dir.mkdir(parents=True, exist_ok=True)

    vivace, vivace_issues = _read_vivace_tables(plan, run_dir)
    athena, athena_issues = _read_athena_runs(plan, run_dir)
    issues = [*vivace_issues, *athena_issues]
    athena_timeout_s = next(
        (
            engine.timeout_s
            for engine in spec.engines
            if engine.id == "athena" and engine.timeout_s is not None
        ),
        spec.execution.timeout_s,
    )
    athena_plan_has_timeout = all("--timeout-s" in command["command"] for command in plan["athena_commands"])
    if not athena_plan_has_timeout:
        issues.append(
            {
                "severity": "warning",
                "artifact": str(plan_path),
                "message": f"Athena commands do not pass configured timeout_s={athena_timeout_s}; this run is uncapped.",
            }
        )
    if (
        not athena.is_empty()
        and athena_plan_has_timeout
        and "error" in athena.columns
        and athena.filter(pl.col("error").is_null()).get_column("wall_ms").max() > athena_timeout_s * 1000
    ):
        issues.append(
            {
                "severity": "warning",
                "artifact": str(run_dir / "tables" / "athena_runs.parquet"),
                "message": f"At least one successful Athena query exceeded configured timeout_s={athena_timeout_s}.",
            }
        )
    elif not athena.is_empty() and not athena_plan_has_timeout and athena.get_column("wall_ms").max() > athena_timeout_s * 1000:
        issues.append(
            {
                "severity": "warning",
                "artifact": str(run_dir / "tables" / "athena_runs.parquet"),
                "message": f"At least one Athena query exceeded configured timeout_s={athena_timeout_s}.",
            }
        )
    if not vivace.is_empty():
        vivace.write_parquet(tables_dir / "vivace_runs.parquet")
    if not athena.is_empty():
        athena.write_parquet(tables_dir / "athena_runs_joined.parquet")

    summaries = []
    vivace_summary = _summarize_vivace(vivace)
    athena_summary = _summarize_athena(athena)
    if not vivace_summary.is_empty():
        summaries.append(vivace_summary)
    if not athena_summary.is_empty():
        summaries.append(athena_summary)
    if summaries:
        query_summary = pl.concat(summaries, how="diagonal_relaxed").sort(
            ["engine_id", "campaign_dataset_id", "form_id", "query_id"]
        )
        query_summary.write_parquet(tables_dir / "engine_query_summary.parquet")
        query_summary.write_csv(tables_dir / "engine_query_summary.csv")
    else:
        query_summary = pl.DataFrame()

    verification_payload = None
    if verify:
        verification_payload = _run_oracle_verification(spec=spec, plan=plan, run_dir=run_dir, athena=athena)
        _write_json(verification_dir / "campaign_remote_oracle_verification.json", verification_payload)
        pl.DataFrame(verification_payload["rows"]).write_parquet(tables_dir / "verification_summary.parquet")
        pl.DataFrame(verification_payload["rows"]).write_csv(tables_dir / "verification_summary.csv")

    expected_vivace_rows = sum(int(command["repeats"]) * int(command["query_count"]) for command in plan["vivace_async_commands"])
    expected_athena_rows = len(plan["athena_commands"])
    expected_verification_rows = len(spec.datasets) * len(spec.queries) * (
        len(_engine_read_forms(spec, "vivace_async_dag_remote")) + len(_engine_read_forms(spec, "athena"))
    )
    vivace_status_counts = vivace.get_column("status").value_counts().to_dict(as_series=False) if not vivace.is_empty() else {}
    athena_error_count = int(athena.get_column("error").is_not_null().sum()) if not athena.is_empty() else None
    blocking_issue_count = sum(1 for issue in issues if issue.get("severity") == "error")
    summary = {
        "schema_version": 1,
        "created_at": _utc_now_z(),
        "run_id": plan["run_id"],
        "run_dir": str(run_dir),
        "campaign_id": plan["campaign_id"],
        "config_source_path": str(spec.source_path) if spec.source_path else None,
        "config_hash": spec.config_hash(),
        "measured_only": True,
        "runtime_modes": ["async_dag_remote", "athena_remote"],
        "forms": [form.id for form in spec.forms],
        "queries": list(spec.queries),
        "expected": {
            "vivace_rows": expected_vivace_rows,
            "athena_rows": expected_athena_rows,
            "verification_rows": expected_verification_rows,
        },
        "observed": {
            "vivace_rows": vivace.height,
            "athena_rows": athena.height,
            "query_summary_rows": query_summary.height,
            "athena_raw_parquet_files": len(list((run_dir / "raw" / "athena").glob("*.parquet"))),
            "vivace_raw_json_files": len(list((run_dir / "raw" / "vivace_async_dag" / "raw").glob("*.json"))),
            "vivace_status_counts": vivace_status_counts,
            "athena_error_count": athena_error_count,
        },
        "timeout_policy": {
            "configured_athena_timeout_s": athena_timeout_s,
            "athena_plan_has_timeout_argument": athena_plan_has_timeout,
            "max_observed_athena_wall_s": None
            if athena.is_empty()
            else float(athena.get_column("wall_ms").max() / 1000.0),
        },
        "verification": None
        if verification_payload is None
        else {
            "artifact": str(verification_dir / "campaign_remote_oracle_verification.json"),
            "counts": verification_payload["verification_counts"],
            "all_equivalent_outputs": verification_payload["all_equivalent_outputs"],
            "all_verified_or_documented_no_output": verification_payload[
                "all_verified_or_documented_no_output"
            ],
        },
        "artifacts": {
            "vivace_runs": str(tables_dir / "vivace_runs.parquet"),
            "athena_runs_joined": str(tables_dir / "athena_runs_joined.parquet"),
            "engine_query_summary": str(tables_dir / "engine_query_summary.parquet"),
            "verification_summary": str(tables_dir / "verification_summary.parquet"),
        },
        "issues": issues,
    }
    summary["status"] = (
        "complete"
        if vivace.height == expected_vivace_rows
        and athena.height == expected_athena_rows
        and blocking_issue_count == 0
        and (verification_payload is None or verification_payload["all_verified_or_documented_no_output"])
        else "incomplete"
    )
    _write_json(run_dir / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/benchmark_campaign/final_3dataset_2system.yaml")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--plan", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--skip-verification", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.profile:
        os.environ["AWS_PROFILE"] = args.profile
    spec = load_campaign_spec(args.config)
    run_dir = _resolve_path(args.run_dir)
    plan_path = _resolve_path(args.plan) if args.plan else run_dir / "command_plan.json"
    summary = aggregate_campaign_results(
        spec=spec,
        run_dir=run_dir,
        plan_path=plan_path,
        verify=not args.skip_verification,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    else:
        print(f"status={summary['status']}")
        print(f"vivace_rows={summary['observed']['vivace_rows']}/{summary['expected']['vivace_rows']}")
        print(f"athena_rows={summary['observed']['athena_rows']}/{summary['expected']['athena_rows']}")
        if summary["verification"]:
            print(f"verification={summary['verification']['counts']}")
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
