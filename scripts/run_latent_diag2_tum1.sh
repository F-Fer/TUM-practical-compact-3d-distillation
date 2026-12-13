#!/bin/bash
# Round 2 of the latent-state optimisation study on tum1: variants of the feature-metric (VGG) loss that gave +4 to +6 AUC@3 on the 10 HiRoom
# dev scenes (C=8 start). Each variant: its own jsonl, steps/lrs as named. Every step waits for a free GPU (< 1.5 GB used).
# tmux new -d -s solv3r_diag2 "cd ~/dev/TUM-dvlt-antonin && scripts/run_latent_diag2_tum1.sh 2>&1 | tee workspace/study/diag2.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SRC=workspace/evaluation/solv3r_C8
run() {
    name=$1; shift
    while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 30; done
    echo "== $name $(date)"
    $PY scripts/solv3r_latent_study.py diag $SRC workspace/study/diag_$name.jsonl datasets=hiroom calls=8 losses=vgg "$@" 2>&1 | grep -E "Traceback|Error|FAILED" | cut -c1-200 | head -3
}
run v_fixed  lrs=3e-4,1e-3 fixed=true
run v_it50   lrs=3e-4 iters=50 eval_every=30
run v_reg1   lrs=3e-4,1e-3 reg_depth=1
run v_reg3   lrs=3e-4,1e-3 reg_depth=3
run v_cams   lrs=3e-4,1e-3 target=cams
run v_big    lrs=3e-4 sources=12 nbrs=5
echo "== done $(date)"
