#!/usr/bin/env bash
# Reproduce every paper figure from the recorded measurements (no cloud
# access required) and verify the manuscript's evaluation numbers.
# Outputs land in results/figures/.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

uv run python figures/render_break_even.py
uv run python figures/render_aq_winner.py
uv run python figures/render_input_form_q1.py
uv run python figures/render_final_3dataset_groups.py
uv run python figures/render_final_3dataset_panels.py
uv run python figures/render_window_average.py
uv run python figures/verify_figures.py

echo
echo "figures written to results/figures/"
