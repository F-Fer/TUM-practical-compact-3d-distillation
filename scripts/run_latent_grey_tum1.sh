#!/bin/bash
# Explicit parametrisation with the TTO's default loss (grey intensities, blur sigma 8,4,2,1) instead of VGG features from sigma 4: is it the loss, not the optimiser?
# The stages' "loss" column stays the VGG loss at sigma 1 only for feat=vgg; with feat=grey it is the grey loss.
# tmux new -d -s solv3r_grey "cd ~/dev/TUM-dvlt-antonin && scripts/run_latent_grey_tum1.sh 2>&1 | tee workspace/study/grey.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 20; done
echo "== grey 8421 $(date)"
$PY scripts/solv3r_latent_why.py workspace/evaluation/solv3r_C8 workspace/study/grey_8421.jsonl datasets=hiroom variants=pose_k_s_g tto=false latent=false occ=0.05 nbrs=10 feat=grey sigmas=8,4,2,1 iters=30 combos=near:1
echo "== vgg 8421 $(date)"
$PY scripts/solv3r_latent_why.py workspace/evaluation/solv3r_C8 workspace/study/vgg_8421.jsonl datasets=hiroom variants=pose_k_s_g tto=false latent=false occ=0.05 nbrs=10 feat=vgg sigmas=8,4,2,1 iters=30 combos=near:1
echo "== done $(date)"
