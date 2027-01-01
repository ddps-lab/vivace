"""Generate histories, export Parquet and compare answers on a small sample or one study scale."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def run(out, scale=None):
    if "'" in str(out):
        raise ValueError("Choose a path without a single quote for DuckDB's COPY statement.")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output directory for the sample")
    out.mkdir(parents=True, exist_ok=True)

    def call(name, *args):
        with (out / (name + ".log")).open("a", encoding="utf-8") as f:
            subprocess.run(
                [sys.executable, "-B", str(HERE / (name + ".py")), *args], check=True, stdout=f, cwd=out
            )

    extra = []
    if scale is None:
        print("Generating a small database and applying 10,000 scenarios...", flush=True)
        h, m, threads, memory = "0.01", "0.01", "1", "1GB"
        workers = "1"
    else:
        print(
            f"Generating h{scale} with {scale * 10} million scenarios. This is a full-size run.", flush=True
        )
        h, m, threads, memory = str(scale), str(10 * scale), "4", "6GB"
        workers = "3"
        extra.extend(("--progress-every", "1000000"))
        if scale >= 2:
            extra.append("--compact")
        if scale >= 8:
            extra.append("--bounded-logs")
    call(
        "tpcbih_generate",
        "--h",
        h,
        "--m",
        m,
        "--seed",
        "20131010",
        "--threads",
        threads,
        "--memory-limit",
        memory,
        "--out",
        str(out),
        *extra,
    )
    print("Checking version invariants and snapshot counts...", flush=True)
    call("check_data", str(out), "--threads", workers)
    report = json.loads((out / "check.json").read_text())["invariants"]
    for table in ("orders", "lineitem", "part", "supplier", "customer", "partsupp"):
        for key, value in report[table].items():
            if (
                key
                in (
                    "empty_periods",
                    "non_contiguous_successors",
                    "keys_with_several_current_rows",
                    "overlapping_application_periods_at_one_system_time",
                )
                and value
            ):
                raise ValueError((table, key, value))
    if not report["current_vs_manifest"]["match"]:
        raise ValueError("Final snapshot and manifest disagree")
    print("Writing five state histories...", flush=True)
    call("export_state_history", str(out), "--threads", workers)
    for relation in ("customer_nation_app_state", "partsupp_supplycost_app_state"):
        call(
            "export_state_history", str(out), "--threads", workers, "--application", "--relation", relation
        )
    if scale is not None:
        arguments = ["--state", str(out / "state"), "--scale", str(scale)]
        subprocess.run(
            [sys.executable, "-B", str(HERE.parent / "checks/tpc_check.py"), *arguments], cwd=out, check=True
        )
        return
    print("Checking the SQL on generated histories and synthetic cloud prices...", flush=True)
    subprocess.run(
        [sys.executable, "-B", str(HERE.parent / "checks/compare_sql.py"), "--state", str(out / "state")],
        cwd=out,
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Keep the sample and logs in this empty directory")
    parser.add_argument(
        "--scale",
        type=int,
        choices=(1, 2, 4, 8, 16),
        help="Generate millions of scenarios and check archived answers",
    )
    args = parser.parse_args()
    if args.scale is not None and args.out is None:
        parser.error("Supply --out to retain a full-size run")
    if args.out is None:
        with TemporaryDirectory(prefix="vivace-sample-") as tmp:
            run(Path(tmp).resolve())
    else:
        run(args.out.resolve(), args.scale)
