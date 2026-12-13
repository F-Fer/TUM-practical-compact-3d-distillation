#!/bin/bash
# The same latent / explicit optimisation as run_latent_why_tum1.sh with the occlusion test of the output-space TTO in the loss (occ=0.05):
# removing it from the TTO costs 12 AUC@3 points (72.7 -> 60.5, abl_noocc). Waits for run_latent_long_tum1.sh.
# tmux new -d -s solv3r_occ "cd ~/dev/TUM-dvlt-antonin && scripts/run_latent_occ_tum1.sh 2>&1 | tee workspace/study/occ.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while ! grep -q "== done" workspace/study/long.log 2>/dev/null; do sleep 20; done
for n in 25 100; do
    echo "== occ iters $n $(date)"
    $PY scripts/solv3r_latent_why.py workspace/evaluation/solv3r_C8 workspace/study/occ_$n.jsonl datasets=hiroom variants=pose_k_s_g tto=false latent=true occ=0.05 iters=$n lat_iters=$n
done
echo "== done $(date)"
