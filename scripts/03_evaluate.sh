#!/usr/bin/env bash
# DG1 simulations of Experiments 1-3 on a 50x50 mesh to T = 0.5 with the HN closure and the P3, P7, P15 truncations.
# All runs are sequential on one GPU so that the wall-clock times are comparable (output is excluded from the timing).
# usage: scripts/03_evaluate.sh [checkpoint] [output dir] [gpu]
set -uo pipefail
cd "$(dirname "$0")/.."
CKPT=${1:-checkpoints/hn_closure_n3.pt}; OUT=${2:-runs/eval}; GPU=${3:-0}
export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$OUT"
T=data/optionC/test_p15
TIMES="0.1 0.2 0.3 0.4 0.5"
run() { # name data sigma closure order
  local name=$1 data=$2 sigma=$3 closure=$4 order=$5
  python -u src/run_hnc_path_dg_2d_snapshots.py --checkpoint "$CKPT" --data "$T/$data/solution_snapshots.npz" --sigma "$sigma" \
    --size 50 --degree 1 --cfl 0.15 --closure "$closure" --order "$order" --times $TIMES --output-dir "$OUT/$name" > "$OUT/$name.log" 2>&1 \
    && echo "[$(date)] ok $name" || echo "[$(date)] FAILED $name (see $OUT/$name.log)"
}
run ex1_hn ex1_mixture 2 hnc 3
run ex2_hn ex2_blob 10 hnc 3
run ex3_hn ex3_ring 8 hnc 3
for N in 3 7 15; do
  run ex1_p$N ex1_mixture 2 pn $N
  run ex2_p$N ex2_blob 10 pn $N
  run ex3_p$N ex3_ring 8 pn $N
done
python src/summarize_dg.py "$OUT"/ex*/ > "$OUT/summary.txt" 2>&1
echo "[$(date)] done: $OUT/summary.txt"
