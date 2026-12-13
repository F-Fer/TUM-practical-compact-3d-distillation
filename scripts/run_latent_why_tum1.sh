#!/bin/bash
# Why does latent optimisation stall? Explicit-parameter ladder vs latent vs TTO on the 10 HiRoom dev scenes (C=8 start).
# tmux new -d -s solv3r_why "cd ~/dev/TUM-dvlt-antonin && scripts/run_latent_why_tum1.sh 2>&1 | tee workspace/study/why.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 30; done
echo "== why $(date)"
$PY scripts/solv3r_latent_why.py workspace/evaluation/solv3r_C8 workspace/study/why_hiroom.jsonl datasets=hiroom "$@"
echo "== done $(date)"
