#!/usr/bin/env bash
# Figures and tables of the paper from an evaluation directory.
# usage: scripts/04_make_figures.sh [eval dir] [training run dir] [output dir]
set -euo pipefail
cd "$(dirname "$0")/.."
EVAL=${1:-runs/eval}; RUN=${2:-checkpoints/training_history}; OUT=${3:-results}
mkdir -p "$OUT/Figures"
python src/make_paper_results.py "$EVAL" "$OUT"                        # Figs. 3-5, Extended Data Tables 4-6
python src/plot_optionC_dvm_overview.py "$OUT/Figures/dvm_overview_ex123" # Extended Data Fig. 2
python src/plot_closure_loss.py "$RUN" "$OUT/Figures/closure_loss_history.pdf"  # Extended Data Fig. 1
echo "done: $OUT"
