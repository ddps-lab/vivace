from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from vivace_olap.campaign.bundles import validate_campaign_bundles
from vivace_olap.campaign.execution_plan import build_campaign_command_plan, write_campaign_command_plan
from vivace_olap.campaign.orchestrator import STAGE_NAMES, run_campaign
from vivace_olap.campaign.spec import load_campaign_spec
from vivace_olap.campaign.verification import (
    verify_sql_against_remote_output,
    verify_interval_window_output_pair,
    write_verification_result,
)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or dry-run the VIVACE benchmark campaign orchestrator")
    parser.add_argument(
        "--config",
        default="experiments/benchmark_campaign/final_3dataset_2system.yaml",
        help="Campaign YAML path",
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan all stages without remote calls")
    parser.add_argument("--run-id", default=None, help="Optional run id override for reproducible tests")
    parser.add_argument("--output-root", default=None, help="Override output root")
    parser.add_argument("--registry-path", default=None, help="Override campaign registry path")
    parser.add_argument(
        "--validate-bundles",
        action="store_true",
        help="Validate dataset bundle SOURCE/build/manifest files and exit.",
    )
    parser.add_argument(
        "--require-complete-bundles",
        action="store_true",
        help="Treat scaffolded bundle manifests as errors during validation.",
    )
    parser.add_argument(
        "--stage",
        action="append",
        choices=STAGE_NAMES,
        help="Stage to plan. May be repeated. Defaults to build/run/verify/aggregate.",
    )
    parser.add_argument(
        "--verify-output-pair",
        action="store_true",
        help="Compare two remote interval-window output artifacts and exit.",
    )
    parser.add_argument(
        "--verify-sql-against-remote",
        action="store_true",
        help="Compare one SQL parquet output against one VIVACE remote raw artifact and exit.",
    )
    parser.add_argument(
        "--emit-execution-plan",
        action="store_true",
        help="Write command, shell, and Athena DDL artifacts without remote calls.",
    )
    parser.add_argument(
        "--execution-plan-output-dir",
        default=None,
        help="Output directory for --emit-execution-plan. Defaults to the planned run directory.",
    )
    parser.add_argument("--left-raw", default=None, help="Left raw runner artifact for --verify-output-pair")
    parser.add_argument("--right-raw", default=None, help="Right raw runner artifact for --verify-output-pair")
    parser.add_argument("--sql-artifact", default=None, help="SQL parquet artifact for --verify-sql-against-remote")
    parser.add_argument("--remote-raw", default=None, help="VIVACE raw runner artifact for --verify-sql-against-remote")
    parser.add_argument("--dataset", default=None, help="Runtime dataset id for verification")
    parser.add_argument("--query", default="q1", help="Query name for verification")
    parser.add_argument("--profile", default=None, help="AWS profile for S3-backed verification reads")
    parser.add_argument("--verification-output", default=None, help="Optional JSON output path for verification result")
    parser.add_argument(
        "--tolerance-s",
        type=float,
        default=0.0,
        help="Allowed symmetric-difference duration in seconds for --verify-output-pair",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable result")
    args = parser.parse_args()

    if args.verify_sql_against_remote:
        missing = [
            name
            for name, value in (
                ("--sql-artifact", args.sql_artifact),
                ("--remote-raw", args.remote_raw),
                ("--dataset", args.dataset),
            )
            if not value
        ]
        if missing:
            parser.error(f"--verify-sql-against-remote requires {', '.join(missing)}")
        if args.profile:
            os.environ["AWS_PROFILE"] = args.profile
        result = verify_sql_against_remote_output(
            dataset=args.dataset,
            query_name=args.query,
            sql_artifact=args.sql_artifact,
            remote_artifact=args.remote_raw,
        )
        if args.verification_output:
            write_verification_result(args.verification_output, result)
        payload = result.to_dict()
        if args.json:
            print(json.dumps(payload, indent=2, default=_json_default))
        else:
            print(f"equivalent={result.equivalent}")
            print(f"rows sql={result.sql_rows} remote={result.remote_rows}")
            print(f"comparison={json.dumps(result.comparison, sort_keys=True, default=_json_default)}")
        if not result.equivalent:
            raise SystemExit(1)
        return

    if args.verify_output_pair:
        missing = [
            name
            for name, value in (
                ("--left-raw", args.left_raw),
                ("--right-raw", args.right_raw),
                ("--dataset", args.dataset),
            )
            if not value
        ]
        if missing:
            parser.error(f"--verify-output-pair requires {', '.join(missing)}")
        if args.profile:
            os.environ["AWS_PROFILE"] = args.profile
        result = verify_interval_window_output_pair(
            dataset=args.dataset,
            query_name=args.query,
            left_artifact=args.left_raw,
            right_artifact=args.right_raw,
            tolerance_s=args.tolerance_s,
        )
        if args.verification_output:
            write_verification_result(args.verification_output, result)
        payload = result.to_dict()
        if args.json:
            print(json.dumps(payload, indent=2, default=_json_default))
        else:
            print(f"equivalent={result.equivalent}")
            print(f"coverage_jaccard={result.coverage_jaccard}")
            print(f"symmetric_difference_duration_s={result.symmetric_difference_duration_s}")
            print(f"rows left={result.left_rows} right={result.right_rows} delta={result.row_delta}")
        if not result.equivalent:
            raise SystemExit(1)
        return

    spec = load_campaign_spec(args.config)
    if args.emit_execution_plan:
        plan = build_campaign_command_plan(
            spec,
            run_id=args.run_id,
            output_root=args.output_root,
        )
        output_dir = Path(args.execution_plan_output_dir) if args.execution_plan_output_dir else Path(plan.run_dir)
        paths = write_campaign_command_plan(plan, output_dir=output_dir)
        payload = {"plan": plan.to_dict(), "paths": paths}
        if args.json:
            print(json.dumps(payload, indent=2, default=_json_default))
        else:
            print(f"run_id={plan.run_id}")
            print(f"plan_json={paths['plan_json']}")
            print(f"athena_ddl={paths['athena_ddl']}")
            print(f"vivace_shell={paths['vivace_shell']}")
            print(f"athena_shell={paths['athena_shell']}")
        return

    if args.validate_bundles:
        result = validate_campaign_bundles(spec, require_complete=args.require_complete_bundles)
        payload = result.to_dict()
        if args.json:
            print(json.dumps(payload, indent=2, default=_json_default))
        else:
            print(f"ok={result.ok}")
            print(f"bundle_count={result.bundle_count}")
            for issue in result.issues:
                print(f"{issue.severity}: {issue.dataset_id}: {issue.message}")
        if not result.ok:
            raise SystemExit(1)
        return
    result = run_campaign(
        spec,
        dry_run=args.dry_run,
        stages=tuple(args.stage) if args.stage else None,
        run_id=args.run_id,
        output_root=args.output_root,
        registry_path=args.registry_path,
    )
    payload = result.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2, default=_json_default))
        return
    print(f"run_id={result.run_id}")
    print(f"status={result.status}")
    print(f"run_dir={result.run_dir}")
    print(f"summary={result.summary_path}")
    print(f"registry={result.registry_path}")
    print(f"cells={result.cell_count} measured={result.measured_cell_count} warmup={result.warmup_cell_count}")
    print(f"remote_invocations_executed={result.remote_invocations_executed}")


if __name__ == "__main__":
    main()
