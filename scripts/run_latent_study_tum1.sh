#!/bin/bash
# Overnight queue of the Solv3R state experiments on tum1 (scripts/solv3r_latent_study.py). Every step waits until the GPU holds less than
# 4.5 GB (our own DTU run uses ~3 GB; the other users' trainings 9 GB), so it never starts next to a big job. Results: workspace/study/*.jsonl.
# tmux new -d -s solv3r_study "cd ~/dev/TUM-dvlt-antonin && scripts/run_latent_study_tum1.sh 2>&1 | tee workspace/study/queue.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SRC=workspace/evaluation/solv3r_C8
OUT=workspace/study
DS=hiroom,dtu64,eth3d
wait_gpu() {
    while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 4500 ]; do sleep 60; done
}
run() {
    name=$1; shift
    wait_gpu; echo "== $name $(date)"
    $PY scripts/solv3r_latent_study.py "$@" 2>&1 | grep -E "^\[(interleave|diag)\]|Traceback|Error" | cut -c1-260
}
# interleave: calls and one TTO per round, against the same total calls without interleaving
run il_c4_4      interleave $SRC $OUT/il_c4_4.jsonl      datasets=$DS c1=4 c2=4 rounds=1
run il_c6_2      interleave $SRC $OUT/il_c6_2.jsonl      datasets=$DS c1=6 c2=2 rounds=1
run il_c4_1x4    interleave $SRC $OUT/il_c4_1x4.jsonl    datasets=$DS c1=4 c2=1 rounds=4
run il_c8_4      interleave $SRC $OUT/il_c8_4.jsonl      datasets=$DS c1=8 c2=4 rounds=1
run il_c4_4_fmh  interleave $SRC $OUT/il_c4_4_fmh.jsonl  datasets=$DS c1=4 c2=4 rounds=1 tto=fmh
# diag: does optimising the state lower the loss on a fixed batch, and does the pose follow? grey against feature-metric loss
run diag_hiroom  diag       $SRC $OUT/diag_hiroom.jsonl  datasets=hiroom calls=8 losses=grey,vgg lrs=1e-4,3e-4,1e-3
echo "== done $(date)"
