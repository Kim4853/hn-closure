#!/usr/bin/env bash
# Train the HN closure on data/optionC/manifest_v3.json in two stages (a priori loss only; no solver in the loop).
# usage: scripts/02_train.sh [run name] [gpu]
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=${1:-hn_closure}; GPU=${2:-0}
export CUDA_VISIBLE_DEVICES=$GPU
MANIFEST=${MANIFEST:-data/optionC/manifest_v3.json}
COMMON=(--data-manifest "$MANIFEST" --split-mode sample --train-fraction 0.8 --max-samples-per-trajectory 300000 --batch-size 4096
        --separate-direction-heads --time-snapshot-normalization --target-kind unresolved_gradient
        --speed-penalty-weight 0 --dg-augment --device cuda --hard-speed-cap 3.889724897869782 --width 512
        --plot-every 20 --checkpoint-every 40)
S1=runs/$NAME/stage1; S2=runs/$NAME/stage2
mkdir -p "$S1" "$S2"
echo "[$(date)] stage 1: $NAME (gpu $GPU)"
python -u src/train_linear_bte_hnc_2d_n3.py "${COMMON[@]}" --output-dir "$S1" --epochs 160 --learning-rate 1e-3 \
  --lr-step-epochs 40 --lr-decay 0.35 > "$S1/train.log" 2>&1 || { echo "stage 1 failed, see $S1/train.log"; exit 1; }
echo "[$(date)] stage 2"
python -u src/train_linear_bte_hnc_2d_n3.py "${COMMON[@]}" --output-dir "$S2" --epochs 160 --learning-rate 3e-4 \
  --lr-step-epochs 40 --lr-decay 0.4 --resume "$S1/checkpoints/hnc_2d_n3_final.pt" > "$S2/train.log" 2>&1 || { echo "stage 2 failed, see $S2/train.log"; exit 1; }
echo "[$(date)] done: $S2/checkpoints/hnc_2d_n3_final.pt"
