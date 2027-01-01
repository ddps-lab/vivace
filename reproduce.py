"""Recompute the numerical results of the Vivace paper from the recorded measurements."""

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True

from evaluation.inventory import check_inputs
from evaluation.study import calculate
from evaluation.validate import validate
from reproduction.common import ROOT, EvidenceError, require, save


def output_directory(dest, snapshot="paper"):
    """Never overwrite unrelated work, including through a symlink."""
    dest = dest.absolute()
    require(not dest.is_symlink(), "Choose a directory without links")
    dest = dest.resolve()
    require(
        (dest != ROOT and ROOT not in dest.parents) or dest == ROOT / "results" / snapshot,
        "Use the default results directory or a separate path outside this package",
    )
    marker = dest / ".vivace-results"
    token = f"vivace-offline-{snapshot}\n".encode()
    if dest.exists() and any(dest.iterdir()):
        require(
            marker.is_file() and marker.read_bytes() == token,
            f"Choose an empty output directory. {dest} contains unrelated files.",
        )
        require(
            all(not p.is_symlink() and (p.is_dir() or p.stat().st_nlink == 1) for p in dest.rglob("*")),
            "Unexpected link in output directory",
        )
    dest.mkdir(exist_ok=True, parents=True)
    marker.write_bytes(token)
    return dest


# Each figure and table has a stable, paper-facing name. The same computation
# supplies optional per-case data for inspecting a particular result.
PRIMARY = {
    "headlines": "headlines.csv",
    **{f"table{i}": f"tables/table{i}.csv" for i in range(3, 7)},
    **{f"fig{i}": f"figures/fig{i}.csv" for i in
       ("2-cost", "2-latency", "6", "7", "8", "10a", "10b", "11a", "11b", "12ab", "12c", "12d")},
    "spotlake": "figures/fig9.csv",
}


def exports(tables, details):
    for key, filename in PRIMARY.items():
        yield key, filename
    if details:
        for key in sorted(tables.keys() - PRIMARY.keys()):
            yield key, f"details/{key}.csv"


def rebuild(out=None, check_only=False, figures=False, details=False):
    check_inputs()
    tables = calculate()
    tables["checks"] = validate(tables)
    if check_only:
        print("Published results verified.")
        return
    print("Vivace compared with Athena Best across 58 configurations")
    for name in ("TPC-BiH", "SpotLake"):
        rows = [r for r in tables["headlines"] if r["workload"] == name]
        print(
            f"{name:<9} "
            + "   ".join(
                f"{r['goal']} {r['speedup']:.2f}× speedup, {r['savings_pct']:.0f}% savings" for r in rows
            )
        )
    dest = output_directory(out or ROOT / "results" / "paper")
    for name, filename in exports(tables, details):
        rows = tables[name]
        if name in {"fig10a", "fig10b", "removal-pairs"}:
            rows = [{k: v for k, v in row.items() if k != "arm"} for row in rows]
        path = dest / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path, rows)
    print(f"Results in {dest.resolve()} (start with headlines.csv)")
    if figures:
        from evaluation.plots import render

        paths = render(tables, dest / "figures")
        print(f"Wrote {len(paths)} paper figure files to {dest.resolve() / 'figures'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    parser.add_argument("--out", type=Path, help="Empty directory outside the artifact")
    group.add_argument(
        "--check-only",
        action="store_true",
        help="Validate the inputs and recomputed results without writing files",
    )
    group.add_argument(
        "--figures", action="store_true", help="Also render the paper figures as PDFs with Matplotlib"
    )
    parser.add_argument("--details", action="store_true", help="Include per-case results and intermediate tables")
    args = parser.parse_args()
    if args.check_only and args.details:
        parser.error("--details writes tables and cannot be combined with --check-only")
    try:
        rebuild(args.out, args.check_only, args.figures, args.details)
    except ModuleNotFoundError as e:
        if e.name not in {"matplotlib", "numpy"}:
            raise
        sys.exit("Install the plotting dependencies with ./run.sh figures.")
    except (OSError, EvidenceError) as e:
        sys.exit(f"Reproduction stopped. {e}")


if __name__ == "__main__":
    main()
