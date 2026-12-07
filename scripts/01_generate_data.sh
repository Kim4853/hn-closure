#!/usr/bin/env bash
# Kinetic (DVM) reference data and the training manifest used in the paper.
#   1. 48 randomized trajectories (16 per family) + initial experiment references -> data/optionC/manifest.json
#   2. 16 extra mixture trajectories and the experiment training windows       -> data/optionC/manifest_v2.json
#   3. Experiment references with Hermite moments through degree 15 (T = 0.5)   -> data/optionC/test_p15/
#   4. Final manifest (Experiment 3 with sigma = 8)                             -> data/optionC/manifest_v3.json
# usage: scripts/01_generate_data.sh [workers]
set -euo pipefail
cd "$(dirname "$0")/.."
WORKERS=${1:-12}
python -u src/generate_family_dataset.py --workers "$WORKERS"
python -u src/make_manifest_v2.py --workers "$WORKERS"
for ex in ex1_mixture ex2_blob ex3_ring; do
  python -u src/make_test_refs_p15.py "$ex"
done
python -u src/make_manifest_v3.py
