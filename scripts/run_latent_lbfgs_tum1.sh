#!/bin/bash
# Second-order-like optimiser in my own loss: L-BFGS (full batch, 10 neighbours, occlusion test) on the explicit parametrisation; if it reaches the TTO's
# poses, try it on the latent state. Adam without LM in the TTO: 57.6 / 62.8 / 68.1 / 72.9 at 25 / 100 / 400 / 1000 iterations per level.
# tmux new -d -s solv3r_lbfgs "cd ~/dev/TUM-dvlt-antonin && scripts/run_latent_lbfgs_tum1.sh 2>&1 | tee workspace/study/lbfgs.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 20; done
for n in 20 60; do
    echo "== explicit lbfgs iters $n $(date)"
    $PY scripts/solv3r_latent_why.py workspace/evaluation/solv3r_C8 workspace/study/lbfgs_exp_$n.jsonl datasets=hiroom variants=pose_k_s_g tto=false latent=false occ=0.05 nbrs=10 opt=lbfgs iters=$n
done
echo "== done $(date)"
