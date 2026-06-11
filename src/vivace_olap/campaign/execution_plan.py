"""Executable command plan for the benchmark campaign run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vivace_olap.campaign.bundles import validate_campaign_bundles
from vivace_olap.campaign.spec import CampaignSpec, DatasetSpec, FormSpec
from vivace_olap.paths import REPO_ROOT


ALIGNED_QUERIES = frozenset({"aq_compare", "aq_count", "aq_winner", "aq_topk"})

DATASET_RUNTIME_IDS = {
    "spotlake_aws": "aws",
    "wiki_enwiki_revision_size": "wikipedia_revision_size_campaign_202603_202605_month",
    "caiso_dam_lmp": "caiso_lmp_dam",
    "noaa_isd_weather": "noaa_isd_weather",
}

ATHENA_TABLES = {
    "spotlake_aws": {
        "icp": "bc_spotlake_aws_interval",
        "scd2": "bc_spotlake_aws_scd2",
    },
    "wiki_enwiki_revision_size": {
        "icp": "bc_wiki_revision_size_interval",
        "scd2": "bc_wiki_revision_size_scd2",
    },
    "caiso_dam_lmp": {
        "icp": "bc_caiso_dam_lmp_interval",
        "scd2": "bc_caiso_dam_lmp_scd2",
    },
    "noaa_isd_weather": {
        "icp": "bc_noaa_isd_weather_interval",
        "scd2": "bc_noaa_isd_weather_scd2",
    },
}

ATHENA_SCD2_ROOT_OVERRIDES = {
    "spotlake_aws": (
        "s3://vivace-spotlake-data/experiments/benchmark_campaign/"
        "spotlake_aws/scd2_hive_202503_202603"
    ),
}

ATHENA_COLUMNS = {
    "spotlake_aws": [
        ("InstanceType", "string"),
        ("Region", "string"),
        ("AZ", "string"),
        ("From", "timestamp"),
        ("SPS", "bigint"),
        ("T3", "bigint"),
        ("T2", "bigint"),
        ("IF", "double"),
        ("OndemandPrice", "double"),
        ("SpotPrice", "double"),
        ("Savings", "bigint"),
        ("Ceased", "boolean"),
        ("To", "timestamp"),
    ],
    "wiki_enwiki_revision_size": [
        ("page_id", "string"),
        ("title", "string"),
        ("From", "timestamp"),
        ("To", "timestamp"),
        ("size", "double"),
        ("is_anon", "integer"),
        ("is_minor", "integer"),
    ],
    "caiso_dam_lmp": [
        ("NODE", "string"),
        ("MARKET", "string"),
        ("From", "timestamp"),
        ("To", "timestamp"),
        ("LMP", "double"),
        ("MCC", "double"),
        ("MCE", "double"),
        ("MCL", "double"),
        ("MGHG", "double"),
    ],
    "noaa_isd_weather": [
        ("station", "string"),
        ("From", "timestamp"),
        ("station_name", "string"),
        ("latitude", "double"),
        ("longitude", "double"),
        ("elevation", "double"),
        ("region", "string"),
        ("temp_c", "double"),
        ("wind_mps", "double"),
        ("dew_c", "double"),
        ("station_pressure_hpa", "double"),
        ("sea_pressure_hpa", "double"),
        ("To", "timestamp"),
    ],
}


@dataclass(frozen=True)
class CampaignCommandPlan:
    created_at: str
    campaign_id: str
    run_id: str
    run_dir: str
    vivace_async_commands: tuple[dict[str, Any], ...]
    athena_commands: tuple[dict[str, Any], ...]
    athena_ddl: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "created_at": self.created_at,
            "campaign_id": self.campaign_id,
            "run_id": self.run_id,
            "run_dir": self.run_dir,
            "vivace_async_commands": list(self.vivace_async_commands),
            "athena_commands": list(self.athena_commands),
            "athena_ddl": self.athena_ddl,
            "summary": {
                "vivace_async_command_count": len(self.vivace_async_commands),
                "athena_command_count": len(self.athena_commands),
                "remote_invocations_planned": (
                    sum(int(command["repeats"]) * int(command["query_count"]) for command in self.vivace_async_commands)
                    + len(self.athena_commands)
                ),
            },
        }


def _utc_now_z() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _resolve_repo_path(path: str | Path) -> Path:
    raw = Path(path)
    return raw if raw.is_absolute() else REPO_ROOT / raw


def _shlex_join(parts: list[str]) -> str:
    import shlex

    return shlex.join(parts)


def _load_bundle_manifest(dataset: DatasetSpec) -> dict[str, Any]:
    path = _resolve_repo_path(dataset.bundle_path) / "manifest.json"
    return json.loads(path.read_text())


def _runtime_dataset_id(dataset: DatasetSpec) -> str:
    return str(dataset.extra.get("runtime_dataset_id") or DATASET_RUNTIME_IDS[dataset.id])


def _dataset_mapping(dataset: DatasetSpec, key: str) -> dict[str, Any]:
    value = dataset.extra.get(key)
    return value if isinstance(value, dict) else {}


def _athena_table_name(dataset: DatasetSpec, form: FormSpec) -> str:
    tables = _dataset_mapping(dataset, "athena_tables")
    if form.id in tables:
        return str(tables[form.id])
    return ATHENA_TABLES[dataset.id][form.id]


def _query_family(query: str) -> str:
    return "aligned" if query in ALIGNED_QUERIES else "same_base"


def _query_options_path(dataset: DatasetSpec, *, engine_id: str, query: str | None = None) -> str | None:
    paths = _dataset_mapping(dataset, "query_options_paths")
    if engine_id == "vivace_async_dag_remote":
        return paths.get("vivace") or dataset.query_options_path
    if engine_id == "athena":
        if query is not None:
            family = _query_family(query)
            if family == "aligned":
                return paths.get("athena_aligned") or paths.get("athena") or dataset.query_options_path
            return paths.get("athena_same_base") or paths.get("athena") or dataset.query_options_path
        return paths.get("athena") or dataset.query_options_path
    return dataset.query_options_path


def _form_s3_root(manifest: dict[str, Any], form: FormSpec, *, athena: bool = False) -> str:
    dataset_extra = manifest.get("_campaign_dataset_extra") if isinstance(manifest, dict) else None
    form_roots = dataset_extra.get("form_roots") if isinstance(dataset_extra, dict) else None
    form_root = form_roots.get(form.id) if isinstance(form_roots, dict) else None
    if isinstance(form_root, dict):
        key = "athena_s3_root" if athena else "s3_root"
        if form_root.get(key):
            return str(form_root[key]).rstrip("/")
        if form_root.get("s3_root"):
            return str(form_root["s3_root"]).rstrip("/")
    form_manifest = manifest["forms"][form.id]
    if athena and form.id == "scd2":
        override = ATHENA_SCD2_ROOT_OVERRIDES.get(str(manifest["dataset_id"]))
        if override:
            return override
        if form_manifest.get("athena_s3_root"):
            return str(form_manifest["athena_s3_root"])
    return str(form_manifest["s3_root"]).rstrip("/")


def _iso_date(value: str) -> str:
    return value.replace("T00:00:00Z", "").replace("T00:00:00+00:00", "")


def _safe_token(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in value)


def _attempts(spec: CampaignSpec) -> tuple[tuple[str, int], ...]:
    return (("warmup", spec.execution.warmup_repeats), ("measured", spec.execution.repeats))


def _vivace_command(
    *,
    spec: CampaignSpec,
    run_id: str,
    dataset: DatasetSpec,
    form: FormSpec,
    manifest: dict[str, Any],
    attempt_kind: str,
    repeats: int,
    run_dir: Path,
) -> dict[str, Any]:
    runtime_dataset = _runtime_dataset_id(dataset)
    root = _form_s3_root(manifest, form)
    queries = ",".join(spec.queries)
    query_options_path = _query_options_path(dataset, engine_id="vivace_async_dag_remote")
    stamp = f"{spec.campaign_id}_{_safe_token(run_id)}_{attempt_kind}_{dataset.id}_{form.id}"
    case = (
        f"{runtime_dataset}:{_iso_date(dataset.window.start)}:{_iso_date(dataset.window.end)}:"
        f"monthly:12:{spec.execution.memory_tier_mb}:{queries}:{root}"
    )
    parts = [
        "uv",
        "run",
        "python",
        "-m",
        "vivace_olap.cli.run_async_dag_lambda_matrix",
        "--artifact-root",
        str(run_dir / "raw" / "vivace_async_dag"),
        "--stamp",
        stamp,
        "--region",
        spec.execution.region,
        "--queries",
        queries,
        "--query-options-file",
        query_options_path or "",
        "--cold-tier-form",
        form.cold_tier_form,
        "--repeats",
        str(repeats),
        "--poll-timeout-s",
        str(max(spec.execution.timeout_s, 1800)),
        "--client-read-timeout",
        "180",
        "--async-worker-memory-mb",
        str(spec.execution.memory_tier_mb),
        "--case",
        case,
    ]
    parts = [part for part in parts if part != ""]
    return {
        "engine_id": "vivace_async_dag_remote",
        "runtime_mode": "async_dag_remote",
        "attempt_kind": attempt_kind,
        "repeats": repeats,
        "query_count": len(spec.queries),
        "dataset_id": dataset.id,
        "runtime_dataset_id": runtime_dataset,
        "form_id": form.id,
        "cold_tier_form": form.cold_tier_form,
        "s3_root": root,
        "query_options_path": query_options_path,
        "stamp": stamp,
        "case": case,
        "command": _shlex_join(parts),
    }


def _athena_command(
    *,
    spec: CampaignSpec,
    dataset: DatasetSpec,
    form: FormSpec,
    manifest: dict[str, Any],
    query: str,
    attempt_kind: str,
    attempt_index: int,
    run_dir: Path,
) -> dict[str, Any]:
    runtime_dataset = _runtime_dataset_id(dataset)
    s3_root = _form_s3_root(manifest, form, athena=True)
    table_name = _athena_table_name(dataset, form)
    query_options_path = _query_options_path(dataset, engine_id="athena", query=query)
    athena_timeout_s = next(
        (
            engine.timeout_s
            for engine in spec.engines
            if engine.id == "athena" and engine.timeout_s is not None
        ),
        spec.execution.timeout_s,
    )
    output = (
        run_dir
        / "raw"
        / "athena"
        / f"{_safe_token(dataset.id)}__{form.id}__{query}__{attempt_kind}_{attempt_index:02d}.parquet"
    )
    parts = [
        "uv",
        "run",
        "python",
        "src/serverless_sql_baselines/athena/runner.py",
        "--dataset",
        runtime_dataset,
        "--start",
        _iso_date(dataset.window.start),
        "--end",
        _iso_date(dataset.window.end),
        "--query",
        query,
        "--cold-tier-form",
        "interval" if form.id == "icp" else "scd2",
        "--query-options-file",
        query_options_path or "",
        "--output",
        str(output),
        "--sql-output",
        str(run_dir / "sql" / "athena" / f"{_safe_token(dataset.id)}__{form.id}__{query}__{attempt_kind}_{attempt_index:02d}.sql"),
        "--runs-output",
        str(run_dir / "tables" / "athena_runs.parquet"),
        "--timeout-s",
        str(athena_timeout_s),
        "--continue-on-error",
    ]
    if form.id == "icp":
        parts.extend(["--s3-prefix", s3_root, "--interval-table", table_name])
    else:
        parts.extend(["--scd2-table", table_name])
    parts = [part for part in parts if part != ""]
    return {
        "engine_id": "athena",
        "runtime_mode": "athena_remote",
        "attempt_kind": attempt_kind,
        "attempt_index": attempt_index,
        "dataset_id": dataset.id,
        "runtime_dataset_id": runtime_dataset,
        "form_id": form.id,
        "query_id": query,
        "query_family": _query_family(query),
        "s3_root": s3_root,
        "table_name": table_name,
        "query_options_path": query_options_path,
        "output": str(output),
        "sql_output": str(
            run_dir
            / "sql"
            / "athena"
            / f"{_safe_token(dataset.id)}__{form.id}__{query}__{attempt_kind}_{attempt_index:02d}.sql"
        ),
        "command": _shlex_join(parts),
    }


def _column_ddl(columns: list[tuple[str, str]]) -> str:
    return ",\n  ".join(f"`{name}` {type_name}" for name, type_name in columns)


def _athena_table_ddl(spec: CampaignSpec) -> str:
    statements: list[str] = ["CREATE DATABASE IF NOT EXISTS vivace_baseline;"]
    forms_by_id = {form.id: form for form in spec.forms}
    athena_form_ids = {
        form_id
        for engine in spec.engines
        if engine.id == "athena"
        for form_id in engine.reads_forms
    }
    for dataset in spec.datasets:
        manifest = _load_bundle_manifest(dataset)
        manifest["_campaign_dataset_extra"] = dataset.extra
        columns = ATHENA_COLUMNS[dataset.id]
        for form_id in ("icp", "scd2"):
            if form_id not in athena_form_ids:
                continue
            form = forms_by_id[form_id]
            table = _athena_table_name(dataset, form)
            root = _form_s3_root(manifest, form, athena=True)
            statements.append(f"DROP TABLE IF EXISTS vivace_baseline.{table};")
            if form_id == "scd2":
                statements.append(
                    "CREATE EXTERNAL TABLE vivace_baseline.{table} (\n"
                    "  {columns}\n"
                    ")\n"
                    "PARTITIONED BY (`source_month` string)\n"
                    "STORED AS PARQUET\n"
                    "LOCATION '{root}/';\n"
                    "MSCK REPAIR TABLE vivace_baseline.{table};".format(
                        table=table,
                        columns=_column_ddl(columns),
                        root=root.rstrip("/"),
                    )
                )
            else:
                statements.append(
                    "CREATE EXTERNAL TABLE vivace_baseline.{table} (\n"
                    "  {columns}\n"
                    ")\n"
                    "STORED AS PARQUET\n"
                    "LOCATION '{root}/';".format(
                        table=table,
                        columns=_column_ddl(columns),
                        root=root.rstrip("/"),
                    )
                )
    return "\n\n".join(statements) + "\n"


def build_campaign_command_plan(
    spec: CampaignSpec,
    *,
    run_id: str | None = None,
    output_root: str | Path | None = None,
) -> CampaignCommandPlan:
    validation = validate_campaign_bundles(spec, require_complete=True)
    if not validation.ok:
        messages = "; ".join(issue.message for issue in validation.issues)
        raise ValueError(f"Campaign bundles are not complete: {messages}")
    created_at = _utc_now_z()
    safe_created_at = created_at.replace(":", "").replace("-", "")
    resolved_run_id = run_id or f"{spec.campaign_id}_{safe_created_at}"
    root = _resolve_repo_path(output_root or spec.output_root)
    run_dir = root / resolved_run_id
    forms_by_id = {form.id: form for form in spec.forms}
    engines_by_id = {engine.id: engine for engine in spec.engines}
    vivace_commands: list[dict[str, Any]] = []
    athena_commands: list[dict[str, Any]] = []
    for dataset in spec.datasets:
        manifest = _load_bundle_manifest(dataset)
        manifest["_campaign_dataset_extra"] = dataset.extra
        vivace_engine = engines_by_id.get("vivace_async_dag_remote")
        if vivace_engine is not None:
            for form_id in vivace_engine.reads_forms:
                form = forms_by_id[form_id]
                for attempt_kind, repeats in _attempts(spec):
                    if repeats:
                        vivace_commands.append(
                            _vivace_command(
                                spec=spec,
                                run_id=resolved_run_id,
                                dataset=dataset,
                                form=form,
                                manifest=manifest,
                                attempt_kind=attempt_kind,
                                repeats=repeats,
                                run_dir=run_dir,
                            )
                        )
        athena_engine = engines_by_id.get("athena")
        if athena_engine is None:
            continue
        for form_id in athena_engine.reads_forms:
            form = forms_by_id[form_id]
            for attempt_kind, repeats in _attempts(spec):
                for query in spec.queries:
                    for attempt_index in range(1, repeats + 1):
                        if repeats:
                            athena_commands.append(
                                _athena_command(
                                    spec=spec,
                                    dataset=dataset,
                                    form=form,
                                    manifest=manifest,
                                    query=query,
                                    attempt_kind=attempt_kind,
                                    attempt_index=attempt_index,
                                    run_dir=run_dir,
                                )
                        )
    return CampaignCommandPlan(
        created_at=created_at,
        campaign_id=spec.campaign_id,
        run_id=resolved_run_id,
        run_dir=str(run_dir),
        vivace_async_commands=tuple(vivace_commands),
        athena_commands=tuple(athena_commands),
        athena_ddl=_athena_table_ddl(spec),
    )


def write_campaign_command_plan(plan: CampaignCommandPlan, *, output_dir: Path | str) -> dict[str, str]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    command_plan_json = root / "command_plan.json"
    plan_json = root / "command_plan.json"
    athena_ddl = root / "athena_campaign_tables.sql"
    vivace_shell = root / "run_vivace_async_dag.sh"
    athena_shell = root / "run_athena.sh"
    payload = plan.to_dict()
    command_plan_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    plan_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    athena_ddl.write_text(plan.athena_ddl)
    vivace_shell.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n\n"
        + "\n".join(command["command"] for command in plan.vivace_async_commands)
        + "\n"
    )
    athena_shell.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n\n"
        + "\n".join(command["command"] for command in plan.athena_commands)
        + "\n"
    )
    return {
        "command_plan_json": str(command_plan_json),
        "plan_json": str(plan_json),
        "athena_ddl": str(athena_ddl),
        "vivace_shell": str(vivace_shell),
        "athena_shell": str(athena_shell),
    }
