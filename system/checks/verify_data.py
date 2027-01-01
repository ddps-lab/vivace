"""Verify the archived answers on a directory of study inputs, using local engines."""

if not __package__:
    import _bootstrap  # Make system/ importable when running this file directly.

import argparse
import csv
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from support.offline import BASE, install

install()

from reproduction.common import read, require

from evaluation.scope import workload
from support.locations import azure_directory, input_file

CASES = workload()
GROUPS = ("h1", "h2", "h4", "h8", "h16", "aws33", "azure")
ORDER_LINE = re.compile(r"^(q[0-9]+)-(base|time) (R\w+) +([\d,]+) result rows +matched$")
MARKET_LINE = re.compile(r"^(q[0-9]+) (S[1-9]) (base|time) +[\d,]+ rows +([\d,]+) canonical +matched$")


def group_for(case):
    if case["source"] == "AWS":
        return "aws33"
    if case["source"] == "Azure":
        return "azure"
    return case["source"]


def folder_for(root, g):
    if g.startswith("h"):
        return root / (g + "_m" + str(10 * int(g[1:])))
    return azure_directory(root) if g == "azure" else root / "aws"


def preflight(root, groups):
    """Report missing inputs together, before starting any long scan."""
    missing = []
    for row in read("inventory"):
        name = row["name"]
        prefix = name.split("/", 1)[0]
        if prefix.startswith("h"):
            if prefix.split("_")[0] not in groups or row["scope"] != "original":
                continue
        elif ("aws33" if prefix == "aws" else "azure") not in groups:
            continue
        path = input_file(root, name)
        if not path.is_file():
            missing.append(str(path.relative_to(root)))
    if missing:
        raise SystemExit(
            f"Missing {len(missing)} inputs. See queries/README.md. First missing files: "
            + ", ".join(missing[:4])
        )


def commands(root, g):
    src = folder_for(root, g)
    if g.startswith("h"):
        common = ["--scale", g[1:], "--state", str(src / "state")]
        yield ["input_stats.py", str(root), "--scales", g]
        yield ["tpc_check.py", *common]
    else:
        common = [
            "--source",
            "Azure" if g == "azure" else "AWS",
            "--folder",
            str(src),
            "--months",
            "33" if g == "aws33" else "12",
        ]
        yield ["market_stats.py", *common]
        yield ["spot_check.py", *common, "--all"]


def parse_result(line):
    match = ORDER_LINE.fullmatch(line)
    if match:
        key, form, query, count = match.groups()
    else:
        match = MARKET_LINE.fullmatch(line)
        if not match:
            return None
        key, query, form, count = match.groups()
    require(CASES[key]["query"] == query, key)
    return dict(case=key, form=form, query=query, rows=int(count.replace(",", "")))


def verify_group(root, g):
    results = []
    for name, *args in commands(root, g):
        print(f"[{g}] {name}", flush=True)
        cmd = [sys.executable, "-B", str(BASE / "checks" / name), *args]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, encoding="utf-8") as proc:
            for line in proc.stdout:
                print(f"[{g}] {line.rstrip()}", flush=True)
                row = parse_result(line.rstrip())
                if row is not None:
                    results.append(row)
            status = proc.wait()
        if status:
            raise RuntimeError(f"{g}: {name} exited with {status}")
    expected = {
        p.stem
        for p in (BASE.parent / "queries/athena").glob("q*.sql")
        if p.stem.split("-")[0] in CASES and group_for(CASES[p.stem.split("-")[0]]) == g
    }
    found = Counter(r["case"] + "-" + r["form"] for r in results)
    require(found == Counter(expected), (g, "answer coverage", sorted(expected - found.keys())))
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path, help="Root with the directories listed in queries/README.md")
    cli.add_argument("--only", nargs="+", choices=GROUPS, help="Check just these histories")
    cli.add_argument(
        "--jobs", type=int, choices=(1, 2), default=1, help="Simultaneous input groups (default 1)"
    )
    cli.add_argument("--save", type=Path, help="Save a new CSV of the successful checks")
    opt = cli.parse_args()
    groups = list(dict.fromkeys(opt.only or GROUPS))
    if opt.save and (opt.save.exists() or not opt.save.parent.is_dir()):
        cli.error("--save requires a new file in an existing directory")
    root = opt.inputs.resolve()
    preflight(root, groups)
    from reproduce import check_inputs

    check_inputs()
    with ThreadPoolExecutor(max_workers=opt.jobs) as workers:
        batches = workers.map(lambda g: verify_group(root, g), groups)
        results = sorted((r for batch in batches for r in batch), key=lambda x: (x["case"], x["form"]))
    reference = [
        r for r in read("local-checks") if r["case"] in CASES and group_for(CASES[r["case"]]) in groups
    ]
    converted = [{k: str(v) for k, v in r.items()} for r in results]
    require(reference == converted, "different result counts from records/local-checks.csv")
    if opt.save:
        with opt.save.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
    print(f"Verified {len(results)} statement results on {len({r['case'] for r in results})} configurations.")


if __name__ == "__main__":
    main()
