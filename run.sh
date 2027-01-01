#!/bin/sh
# All commands are local. Only the first dependency installation needs a network.
set -eu
usage() {
    cat <<'HELP'
Usage  ./run.sh [command]

  ./run.sh demo          Explore Query Q on four orders and plan from offline metadata
  ./run.sh               Reproduce the main tables and figure data
  ./run.sh --details     Also write per-configuration results
  ./run.sh figures       Render the paper figures
  ./run.sh engine        Run the small SQL and execution examples
  ./run.sh plan ID ...   Show the two plans for a query, e.g. h16/R3b
  ./run.sh all           Check SQL, selections for all 58 configurations and three submission examples
  ./run.sh all --deep    Also build the candidate graphs and run experimental controls and tests

Additional experiments
  calibration [DIR]      Fit on one workload and rank the other
  placements [ID ...]    Compare operator placement strategies
  memory [ID ...]        Compare memory estimates with and without histograms
  removals               Replan with each technique disabled
  execute DIR ID ...     Run selected plans on matching Parquet files
  data DIR [--only h1]   Check input histories and SQL answers

See REPRODUCING.md for the experiments and queries/README.md for full inputs.
HELP
}
root=$(CDPATH= cd "$(dirname "$0")" && pwd)
command=${1:-results}
if [ "$#" -gt 0 ]; then shift; fi
case "$command" in
    -h|--help|help) usage; exit 0 ;;
    --details) exec python3 -B "$root/reproduce.py" --details "$@" ;;
    results) exec python3 -B "$root/reproduce.py" "$@" ;;
    figures|placements|memory) : ;;
    data|plan|execute) [ "$#" -ge 1 ] || { usage >&2; exit 2; } ;;
    calibration) [ "$#" -le 1 ] || { usage >&2; exit 2; } ;;
    all)
        if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != --deep ]; }; then
            usage >&2
            exit 2
        fi
        ;;
    demo|engine|removals) [ "$#" -eq 0 ] || { usage >&2; exit 2; } ;;
    *) usage >&2; exit 2 ;;
esac
if ! command -v uv >/dev/null; then
    printf '%s\n' 'Install uv for this command. To recompute the tables with Python 3.10 or later, run ./run.sh.' >&2
    exit 1
fi
if [ "$command" = figures ]; then
    exec uv run --isolated --no-project --python 3.12 --with-requirements "$root/evaluation/plots/requirements.txt" \
        python -B "$root/reproduce.py" --figures "$@"
fi
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1
: "${POLARS_MAX_THREADS:=3}"
export POLARS_MAX_THREADS OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
vivace_python() {
    uv run --project "$root/system" --frozen python -B "$@"
}
if [ "$command" = calibration ] && [ "$#" -eq 1 ]; then
    python3 -B "$root/reproduce.py" --check-only
    vivace_python "$root/system/checks/transfer.py" --out "$1"
    exit
fi
if [ "$command" = execute ]; then
    vivace_python "$root/system/execute.py" "$@"
    exit
fi
if [ "$command" = data ]; then
    vivace_python "$root/system/checks/verify_data.py" "$@"
    exit
fi
cd "$root"
if [ "$command" = demo ]; then
    vivace_python examples/walkthrough.py
    exit
fi
python3 -B reproduce.py --check-only
case "$command" in
    plan) vivace_python system/plan.py --cases "$@"; exit ;;
    calibration) vivace_python system/checks/transfer.py; exit ;;
    placements)
        if [ "$#" -gt 0 ]; then
            vivace_python system/checks/placement_audit.py --cases "$@"
        else
            vivace_python system/checks/placement_audit.py --all
        fi
        exit ;;
    memory)
        if [ "$#" -gt 0 ]; then
            vivace_python system/checks/instant_check.py --cases "$@"
        else
            vivace_python system/checks/instant_check.py
        fi
        exit ;;
    removals) vivace_python system/checks/removal_check.py; vivace_python system/checks/controlled_plans.py; exit ;;
esac
vivace_python system/checks/check.py
vivace_python system/checks/compare_sql.py
if [ "$command" = engine ]; then
    vivace_python system/plan.py --cases h16/R3b h16/R6 Azure/S6
    exit
fi
if [ "$#" -eq 0 ]; then
    vivace_python system/plan.py --all --controls --summary
else
    printf '%s\n' 'Deep checks include the complete candidate graphs, experiments and regression tests.'
    python3 -B -m unittest discover -s tests -p 'test_paper*.py'
    vivace_python -m pytest -q -p no:cacheprovider system/tests
    vivace_python system/plan.py --all --deep --experiments --summary
    vivace_python system/checks/transfer.py
    vivace_python system/checks/removal_check.py
    vivace_python system/checks/controlled_plans.py
fi
vivace_python system/checks/preview_submission.py --cases h16/R3b h16/R6 Azure/S6 --summary
printf '%s\n' 'Vivace checks passed.'
