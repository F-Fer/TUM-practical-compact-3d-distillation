#!/bin/bash
# Round 3 of the latent-state optimisation study on tum1 (feature-metric loss, 10 HiRoom dev scenes, C=8 start): longer camera-only runs,
# updates restricted to the camera and register tokens of the state, and the fixed / bigger batch reruns with batches that fit in 10 GB.
# tmux new -d -s solv3r_diag3 "cd ~/dev/TUM-dvlt-antonin && scripts/run_latent_diag3_tum1.sh 2>&1 | tee workspace/study/diag3.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SRC=workspace/evaluation/solv3r_C8
run() {
    name=$1; shift
    while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 30; done
    echo "== $name $(date)"
    rm -f workspace/study/diag_$name.jsonl
    $PY scripts/solv3r_latent_study.py diag $SRC workspace/study/diag_$name.jsonl datasets=hiroom calls=8 losses=vgg "$@" 2>&1 | grep -E "Traceback|Error|FAILED" | cut -c1-200 | head -3
}
run v_cams_long target=cams lrs=3e-4,1e-3 iters=100 eval_every=60
run v_tok_cams  target=cams tokens=special lrs=1e-3,3e-3,1e-2
run v_tok_both  tokens=special lrs=1e-3,3e-3
run v_fixed6    lrs=3e-4 fixed=true
run v_big       lrs=3e-4 sources=8 nbrs=4
echo "== done $(date)"
