#!/bin/bash
# Does the latent optimisation keep improving with many more Adam steps (the output-space TTO without LM does: AUC@3 57.6 / 62.8 / 68.1 at 25 / 100 / 400 iterations per level)?
# Latent (all tokens, feature-metric) and, as control, the explicit pose+focal+depth-grid parametrisation, same step counts; 10 HiRoom dev scenes, C=8 start.
# tmux new -d -s solv3r_long "cd ~/dev/TUM-dvlt-antonin && scripts/run_latent_long_tum1.sh 2>&1 | tee workspace/study/long.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f run_tto_pba.py >/dev/null || [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 20; done
for n in 100 300; do
    echo "== iters $n $(date)"
    $PY scripts/solv3r_latent_why.py workspace/evaluation/solv3r_C8 workspace/study/long_$n.jsonl datasets=hiroom variants=pose_k_s_g tto=false latent=true iters=$n lat_iters=$n
done
echo "== done $(date)"
