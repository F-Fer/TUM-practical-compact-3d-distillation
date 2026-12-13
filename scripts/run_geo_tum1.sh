#!/bin/bash
# Latent camera optimisation with a multi-view depth-consistency term (geo) on top of the feature-metric loss: the probe showed that the photometric /
# feature-metric loss reaches the TTO's loss value with far worse poses, and the TTO has this term. 10 HiRoom dev scenes, C = 8 start, frozen depth.
# tmux new -d -s solv3r_geo "cd ~/dev/TUM-dvlt-antonin && scripts/run_geo_tum1.sh 2>&1 | tee workspace/study/geo.log"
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
    $PY scripts/solv3r_latent_study.py diag $SRC workspace/study/diag_$name.jsonl datasets=hiroom calls=8 losses=vgg target=cams iters=50 eval_every=30 "$@" 2>&1 | grep -E "Traceback|Error|FAILED" | cut -c1-200 | head -3
}
run g_geo1  lrs=3e-4,1e-3 geo=1
run g_geo5  lrs=3e-4,1e-3 geo=5
run g_geo20 lrs=3e-4,1e-3 geo=20
echo "== done $(date)"
