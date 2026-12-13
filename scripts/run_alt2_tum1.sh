#!/bin/bash
# Round 2 of the interleaving study on tum1: `alt` with neighbours and frozen depth refreshed every round (round 1 took them from the first,
# poor decode), then the fit-based interleave configs (solv3r_latent_study.py interleave) for ALL 17 dev scenes (finished scenes are skipped,
# so the partial il_c4_4 and il_c6_2 are completed). Files il_alt2_*.jsonl and il_*.jsonl in workspace/study.
# tmux new -d -s solv3r_alt2 "cd ~/dev/TUM-dvlt-antonin && scripts/run_alt2_tum1.sh 2>&1 | tee workspace/study/alt2.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SRC=workspace/evaluation/solv3r_C8
DS=hiroom,dtu64,eth3d
run() {
    name=$1; mode=$2; shift; shift
    while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 30; done
    echo "== $name $(date)"
    $PY scripts/solv3r_latent_study.py $mode $SRC workspace/study/$name.jsonl datasets=$DS "$@" 2>&1 | grep -E "Traceback|Error|FAILED" | cut -c1-200 | head -4
}
run il_alt2_a_4_1x4_cams alt c1=4 c2=1 rounds=4 lat_steps=20 lat_lr=3e-4 target=cams
run il_alt2_a_6_1x4_cams alt c1=6 c2=1 rounds=4 lat_steps=20 lat_lr=3e-4 target=cams
run il_alt2_a_4_2x4_both alt c1=4 c2=2 rounds=2 lat_steps=40 lat_lr=3e-4 target=both
run il_c4_4      interleave c1=4 c2=4 rounds=1
run il_c6_2      interleave c1=6 c2=2 rounds=1
run il_c4_1x4    interleave c1=4 c2=1 rounds=4
run il_c8_4      interleave c1=8 c2=4 rounds=1
run il_c4_4_fmh  interleave c1=4 c2=4 rounds=1 tto=fmh
echo "== done $(date)"
