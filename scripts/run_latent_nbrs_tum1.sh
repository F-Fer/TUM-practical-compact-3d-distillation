#!/bin/bash
# Does the number of neighbours per frame explain the gap to the TTO (10 neighbours, all frames per step, spread over the covisibility ranking)?
# Explicit parametrisation with 10 neighbours (spread, all frames: combos) and latent with 10 spread neighbours; occlusion test on. 10 HiRoom dev scenes, C=8.
# tmux new -d -s solv3r_nbrs "cd ~/dev/TUM-dvlt-antonin && scripts/run_latent_nbrs_tum1.sh 2>&1 | tee workspace/study/nbrs.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 20; done
echo "== nbrs10 $(date)"
$PY scripts/solv3r_latent_why.py workspace/evaluation/solv3r_C8 workspace/study/nbrs10.jsonl datasets=hiroom variants=pose_k_s_g tto=false latent=false occ=0.05 nbrs=10 combos=spread:1,near:1 latent_modes=spread sources=4
echo "== done $(date)"
