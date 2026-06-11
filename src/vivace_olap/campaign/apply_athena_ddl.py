"""Apply campaign Athena DDL and record execution provenance."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_REGION = "us-west-2"
DEFAULT_PROFILE = None
DEFAULT_WORKGROUP = "vivace_baseline"
DEFAULT_DATABASE = "vivace_baseline"


def _utc_now_z() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def split_sql_statements(sql: str) -> list[str]:
    statements: list[str] = []
    current: list[str] = []
    in_single = False
    in_double = False
    i = 0
    while i < len(sql):
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < len(sql) else ""
        if not in_single and not in_double and ch == "-" and nxt == "-":
            i += 2
            while i < len(sql) and sql[i] not in {"\n", "\r"}:
                i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        if ch == ";" and not in_single and not in_double:
            statement = "".join(current).strip()
            if statement:
                statements.append(statement)
            current = []
        else:
            current.append(ch)
        i += 1
    statement = "".join(current).strip()
    if statement:
        statements.append(statement)
    return statements


def wait_athena(client: Any, qid: str, *, timeout_s: float, poll_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while True:
        execution = client.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
        state = execution.get("Status", {}).get("State")
        if state in {"SUCCEEDED", "FAILED", "CANCELLED"}:
            return execution
        if time.monotonic() > deadline:
            client.stop_query_execution(QueryExecutionId=qid)
            execution = client.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
            execution.setdefault("Status", {})["StateChangeReason"] = (
                f"DDL statement exceeded timeout_s={timeout_s}"
            )
            return execution
        time.sleep(poll_s)


def run_statement(
    client: Any,
    statement: str,
    *,
    workgroup: str,
    output_location: str,
    timeout_s: float,
    poll_s: float,
) -> dict[str, Any]:
    start = client.start_query_execution(
        QueryString=statement,
        WorkGroup=workgroup,
        ResultConfiguration={"OutputLocation": output_location},
        ResultReuseConfiguration={"ResultReuseByAgeConfiguration": {"Enabled": False}},
    )
    qid = start["QueryExecutionId"]
    execution = wait_athena(client, qid, timeout_s=timeout_s, poll_s=poll_s)
    stats = execution.get("Statistics", {})
    status = execution.get("Status", {})
    return {
        "query_execution_id": qid,
        "state": status.get("State"),
        "state_change_reason": status.get("StateChangeReason"),
        "data_scanned_bytes": int(stats.get("DataScannedInBytes") or 0),
        "engine_execution_time_ms": stats.get("EngineExecutionTimeInMillis"),
        "total_execution_time_ms": stats.get("TotalExecutionTimeInMillis"),
        "statement": statement,
    }


def _extract_table_names(statements: list[str], *, database: str) -> list[str]:
    tables: list[str] = []
    prefix = f"CREATE EXTERNAL TABLE {database}."
    for statement in statements:
        upper = statement.upper()
        if not upper.startswith(prefix.upper()):
            continue
        tail = statement[len(prefix) :].lstrip()
        table = tail.split(None, 1)[0].strip("`")
        if table:
            tables.append(table)
    return tables


def _partition_count(glue: Any, *, database: str, table: str) -> int | None:
    try:
        total = 0
        paginator = glue.get_paginator("get_partitions")
        for page in paginator.paginate(DatabaseName=database, TableName=table):
            total += len(page.get("Partitions", []))
        return total
    except Exception:
        return None


def apply_ddl(
    *,
    ddl_path: Path,
    output_path: Path,
    profile: str,
    region: str,
    workgroup: str,
    output_location: str,
    database: str,
    timeout_s: float,
    poll_s: float,
    dry_run: bool,
) -> dict[str, Any]:
    import boto3

    sql = ddl_path.read_text()
    statements = split_sql_statements(sql)
    result: dict[str, Any] = {
        "created_at": _utc_now_z(),
        "ddl_path": str(ddl_path),
        "profile": profile,
        "region": region,
        "workgroup": workgroup,
        "output_location": output_location,
        "database": database,
        "dry_run": dry_run,
        "statement_count": len(statements),
        "statements": [],
        "partition_counts": {},
        "ok": False,
    }
    if dry_run:
        result["statements"] = [
            {"state": "DRY_RUN", "statement": statement} for statement in statements
        ]
        result["ok"] = True
    else:
        session = boto3.Session(profile_name=profile, region_name=region)
        athena = session.client("athena")
        glue = session.client("glue")
        for index, statement in enumerate(statements, start=1):
            record = run_statement(
                athena,
                statement,
                workgroup=workgroup,
                output_location=output_location,
                timeout_s=timeout_s,
                poll_s=poll_s,
            )
            record["index"] = index
            result["statements"].append(record)
            if record["state"] != "SUCCEEDED":
                result["ok"] = False
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(json.dumps(result, indent=2, default=str))
                return result
        for table in _extract_table_names(statements, database=database):
            result["partition_counts"][table] = _partition_count(
                glue, database=database, table=table
            )
        result["ok"] = True
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, default=str))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ddl-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--workgroup", default=DEFAULT_WORKGROUP)
    parser.add_argument("--output-location", required=True, help="s3://<bucket>/athena-results/")
    parser.add_argument("--database", default=DEFAULT_DATABASE)
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--poll-s", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = apply_ddl(
        ddl_path=args.ddl_path,
        output_path=args.output,
        profile=args.profile,
        region=args.region,
        workgroup=args.workgroup,
        output_location=args.output_location,
        database=args.database,
        timeout_s=args.timeout_s,
        poll_s=args.poll_s,
        dry_run=args.dry_run,
    )
    print(json.dumps({"ok": result["ok"], "output": str(args.output)}, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
