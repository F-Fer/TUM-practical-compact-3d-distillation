#!/bin/bash
# Solver calls interleaved with latent feature-metric steps (solv3r_latent_study.py alt) on the 17 dev scenes of HiRoom, DTU-64, ETH3D.
# The reference of each config: the same total calls, then all latent steps at the end. Files il_alt_*.jsonl (read by the same aggregator).
# tmux new -d -s solv3r_alt "cd ~/dev/TUM-dvlt-antonin && scripts/run_alt_tum1.sh 2>&1 | tee workspace/study/alt.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SRC=workspace/evaluation/solv3r_C8
DS=hiroom,dtu64,eth3d
run() {
    name=$1; shift
    while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 30; done
    echo "== $name $(date)"
    $PY scripts/solv3r_latent_study.py alt $SRC workspace/study/il_alt_$name.jsonl datasets=$DS "$@" 2>&1 | grep -E "Traceback|Error|FAILED|^\[alt\]" | cut -c1-230 | head -${HEAD:-4}
}
run a_6_1x4_cams  c1=6 c2=1 rounds=4 lat_steps=20 lat_lr=3e-4 target=cams
run a_4_1x4_cams  c1=4 c2=1 rounds=4 lat_steps=20 lat_lr=3e-4 target=cams
run a_8_post_cams c1=8 c2=0 rounds=1 lat_steps=80 lat_lr=3e-4 target=cams
run a_6_1x4_both  c1=6 c2=1 rounds=4 lat_steps=20 lat_lr=3e-4 target=both
echo "== done $(date)"
