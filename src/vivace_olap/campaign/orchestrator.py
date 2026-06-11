"""Campaign orchestrator skeleton and dry-run planner."""

from __future__ import annotations

import csv
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from vivace_olap.campaign.bundles import validate_campaign_bundles
from vivace_olap.campaign.costs import estimate_cell_cost_floor
from vivace_olap.campaign.spec import CampaignSpec, DatasetSpec, EngineSpec, FormSpec
from vivace_olap.paths import REPO_ROOT


STAGE_NAMES = ("build", "run", "verify", "aggregate")


@dataclass(frozen=True)
class CampaignRunResult:
    run_id: str
    run_dir: Path
    registry_path: Path
    summary_path: Path
    cell_count: int
    measured_cell_count: int
    warmup_cell_count: int
    remote_invocations_executed: int
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "registry_path": str(self.registry_path),
            "summary_path": str(self.summary_path),
            "cell_count": self.cell_count,
            "measured_cell_count": self.measured_cell_count,
            "warmup_cell_count": self.warmup_cell_count,
            "remote_invocations_executed": self.remote_invocations_executed,
            "status": self.status,
        }


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _isoformat_z(value: datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def _resolve_repo_path(path: Path | str, *, repo_root: Path = REPO_ROOT) -> Path:
    raw = Path(path)
    return raw if raw.is_absolute() else repo_root / raw


def _git_output(args: list[str]) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except Exception:
        return None
    return result.stdout.strip()


def _git_provenance() -> dict[str, Any]:
    status = _git_output(["status", "--short"]) or ""
    return {
        "git_commit": _git_output(["rev-parse", "HEAD"]),
        "git_branch": _git_output(["branch", "--show-current"]),
        "git_dirty": bool(status),
        "git_status_short": status.splitlines(),
    }


def _make_run_id(spec: CampaignSpec, *, created_at: datetime, config_hash: str, run_id: str | None = None) -> str:
    if run_id:
        return run_id
    stamp = created_at.strftime("%Y%m%dT%H%M%SZ")
    return f"{spec.campaign_id}_{stamp}_{config_hash[:8]}"


def _ensure_run_dirs(run_dir: Path) -> None:
    for relative in ("layouts", "raw", "verification", "tables"):
        (run_dir / relative).mkdir(parents=True, exist_ok=True)


def _attempts_for_cell(spec: CampaignSpec) -> Iterable[tuple[str, int, bool]]:
    for index in range(1, spec.execution.warmup_repeats + 1):
        yield "warmup", index, False
    for index in range(1, spec.execution.repeats + 1):
        yield "measurement", index, True


def _cell_id(
    dataset: DatasetSpec,
    form: FormSpec,
    engine: EngineSpec,
    query: str,
    *,
    attempt_kind: str,
    attempt_index: int,
) -> str:
    prefix = "w" if attempt_kind == "warmup" else "r"
    return f"{dataset.id}__{form.id}__{engine.id}__{query}__{prefix}{attempt_index:02d}"


def enumerate_dry_run_cells(spec: CampaignSpec) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    forms_by_id = {form.id: form for form in spec.forms}
    for dataset in spec.datasets:
        for engine in spec.engines:
            for form_id in engine.reads_forms:
                form = forms_by_id[form_id]
                for query in spec.queries:
                    for attempt_kind, attempt_index, counted in _attempts_for_cell(spec):
                        cost = estimate_cell_cost_floor(spec, engine)
                        cells.append(
                            {
                                "cell_id": _cell_id(
                                    dataset,
                                    form,
                                    engine,
                                    query,
                                    attempt_kind=attempt_kind,
                                    attempt_index=attempt_index,
                                ),
                                "dataset_id": dataset.id,
                                "dataset_title": dataset.title,
                                "window": {
                                    "start": dataset.window.start,
                                    "end": dataset.window.end,
                                },
                                "form_id": form.id,
                                "cold_tier_form": form.cold_tier_form,
                                "engine_id": engine.id,
                                "runtime_mode": engine.runtime_mode,
                                "entrypoint": engine.entrypoint,
                                "query_id": query,
                                "attempt_kind": attempt_kind,
                                "attempt_index": attempt_index,
                                "counted_for_summary": counted,
                                "region": spec.execution.region,
                                "memory_tier_mb": spec.execution.memory_tier_mb,
                                "bfit_mib": spec.execution.bfit_mib,
                                "timeout_s": engine.timeout_s or spec.execution.timeout_s,
                                "query_options_path": dataset.query_options_path,
                                "query_options_status": dataset.query_options_status,
                                "bundle_path": dataset.bundle_path,
                                "status": "planned",
                                "would_invoke_remote": True,
                                "remote_invocation_executed": False,
                                "cost_floor": cost,
                            }
                        )
    return cells


def _stage_plan(stages: tuple[str, ...], *, dry_run: bool) -> list[dict[str, Any]]:
    stage_details: dict[str, str] = {
        "build": "Resolve dataset bundles, materialize SCD2/ICP layouts, upload manifests, and skip by content hash.",
        "run": "Dispatch planned VIVACE async DAG and Athena cells through existing runners.",
        "verify": "Compute SCD2 single-process oracle and canonical comparison artifacts.",
        "aggregate": "Aggregate raw measurements and verification artifacts into summary tables.",
    }
    return [
        {
            "stage": stage,
            "status": "planned" if dry_run else "not_implemented_p0_guard",
            "dry_run_only": dry_run,
            "description": stage_details[stage],
        }
        for stage in stages
    ]


def _cost_totals(cells: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {
        "estimate_only": True,
        "estimated_execution_service_usd_floor": 0.0,
        "by_engine": {},
        "by_dataset": {},
    }
    for cell in cells:
        value = float(cell["cost_floor"]["estimated_execution_service_usd_floor"])
        totals["estimated_execution_service_usd_floor"] += value
        for key_name, group_key in (("by_engine", cell["engine_id"]), ("by_dataset", cell["dataset_id"])):
            group = totals[key_name].setdefault(
                group_key,
                {
                    "cell_count": 0,
                    "measured_cell_count": 0,
                    "warmup_cell_count": 0,
                    "estimated_execution_service_usd_floor": 0.0,
                },
            )
            group["cell_count"] += 1
            if cell["counted_for_summary"]:
                group["measured_cell_count"] += 1
            else:
                group["warmup_cell_count"] += 1
            group["estimated_execution_service_usd_floor"] += value
    return totals


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def _write_cell_csv(path: Path, cells: list[dict[str, Any]]) -> None:
    fields = [
        "cell_id",
        "dataset_id",
        "form_id",
        "engine_id",
        "runtime_mode",
        "query_id",
        "attempt_kind",
        "attempt_index",
        "counted_for_summary",
        "region",
        "memory_tier_mb",
        "bfit_mib",
        "timeout_s",
        "status",
        "remote_invocation_executed",
        "estimated_execution_service_usd_floor",
        "estimate_kind",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for cell in cells:
            row = {field: cell.get(field) for field in fields}
            row["estimated_execution_service_usd_floor"] = cell["cost_floor"][
                "estimated_execution_service_usd_floor"
            ]
            row["estimate_kind"] = cell["cost_floor"]["estimate_kind"]
            writer.writerow(row)


def _load_registry(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": 1, "runs": []}
    return json.loads(path.read_text())


def _update_registry(path: Path, entry: dict[str, Any]) -> None:
    registry = _load_registry(path)
    runs = [run for run in registry.get("runs", []) if run.get("run_id") != entry["run_id"]]
    runs.append(entry)
    registry["runs"] = runs
    _write_json(path, registry)


def run_campaign(
    spec: CampaignSpec,
    *,
    dry_run: bool,
    stages: Iterable[str] | None = None,
    run_id: str | None = None,
    output_root: Path | str | None = None,
    registry_path: Path | str | None = None,
) -> CampaignRunResult:
    selected_stages = tuple(stages or STAGE_NAMES)
    unknown = set(selected_stages) - set(STAGE_NAMES)
    if unknown:
        raise ValueError(f"Unknown campaign stages: {sorted(unknown)}")
    if not dry_run:
        raise NotImplementedError(
            "This driver plans without remote calls: --dry-run writes the stage plan, "
            "--emit-execution-plan writes the runnable per-cell command scripts."
        )

    created_at = _utc_now()
    config_hash = spec.config_hash()
    run_id_value = _make_run_id(spec, created_at=created_at, config_hash=config_hash, run_id=run_id)
    root = _resolve_repo_path(output_root or spec.relative_or_absolute_output_root())
    registry = _resolve_repo_path(registry_path or spec.relative_or_absolute_registry_path())
    run_dir = root / run_id_value
    _ensure_run_dirs(run_dir)

    provenance = {
        "created_at_utc": _isoformat_z(created_at),
        "config_hash": config_hash,
        "config_source_path": str(spec.source_path) if spec.source_path else None,
        "runtime_mode_policy": "dry_run_remote_zero",
        **_git_provenance(),
    }
    resolved = {
        "campaign": spec.resolved_dict(),
        "provenance": provenance,
        "run_id": run_id_value,
        "run_dir": str(run_dir),
    }
    cells = enumerate_dry_run_cells(spec)
    measured_count = sum(1 for cell in cells if cell["counted_for_summary"])
    warmup_count = len(cells) - measured_count
    remote_invocations = sum(1 for cell in cells if cell["remote_invocation_executed"])
    stage_plan = _stage_plan(selected_stages, dry_run=dry_run)
    bundle_validation = validate_campaign_bundles(spec).to_dict()
    summary = {
        "run_id": run_id_value,
        "status": "dry_run_planned",
        "dry_run": True,
        "remote_invocations_executed": remote_invocations,
        "cell_count": len(cells),
        "measured_cell_count": measured_count,
        "warmup_cell_count": warmup_count,
        "expected_measured_cell_count": spec.measured_attempt_count,
        "expected_warmup_cell_count": spec.warmup_attempt_count,
        "expected_total_cell_count": spec.total_attempt_count,
        "stages": stage_plan,
        "bundle_validation": {
            "ok": bundle_validation["ok"],
            "bundle_count": bundle_validation["bundle_count"],
            "issues": bundle_validation["issues"],
        },
        "cost_totals": _cost_totals(cells),
        "provenance": provenance,
        "artifacts": {
            "campaign_resolved": str(run_dir / "campaign.resolved.json"),
            "dry_run_plan": str(run_dir / "dry_run_plan.json"),
            "dry_run_cells_jsonl": str(run_dir / "raw" / "dry_run_cells.jsonl"),
            "dry_run_cells_csv": str(run_dir / "tables" / "dry_run_cells.csv"),
            "summary": str(run_dir / "summary.json"),
        },
        "guardrails": {
            "measured_only": "dry-run estimates are marked estimate_only and are not performance results",
            "remote_zero": remote_invocations == 0,
            "engines": [engine.id for engine in spec.engines],
            "forms": [form.id for form in spec.forms],
        },
    }

    _write_json(run_dir / "campaign.resolved.json", resolved)
    _write_json(run_dir / "dry_run_plan.json", {"summary": summary, "cells": cells})
    _write_jsonl(run_dir / "raw" / "dry_run_cells.jsonl", cells)
    _write_cell_csv(run_dir / "tables" / "dry_run_cells.csv", cells)
    _write_json(run_dir / "summary.json", summary)

    registry_entry = {
        "run_id": run_id_value,
        "campaign_id": spec.campaign_id,
        "status": "dry_run_planned",
        "dry_run": True,
        "created_at_utc": provenance["created_at_utc"],
        "config_hash": config_hash,
        "git_commit": provenance["git_commit"],
        "git_dirty": provenance["git_dirty"],
        "run_dir": str(run_dir),
        "summary_path": str(run_dir / "summary.json"),
        "remote_invocations_executed": remote_invocations,
        "cell_count": len(cells),
        "measured_cell_count": measured_count,
        "warmup_cell_count": warmup_count,
    }
    _update_registry(registry, registry_entry)

    return CampaignRunResult(
        run_id=run_id_value,
        run_dir=run_dir,
        registry_path=registry,
        summary_path=run_dir / "summary.json",
        cell_count=len(cells),
        measured_cell_count=measured_count,
        warmup_cell_count=warmup_count,
        remote_invocations_executed=remote_invocations,
        status="dry_run_planned",
    )
