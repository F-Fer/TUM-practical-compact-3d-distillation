#!/bin/bash
# Feature-metric TTO (features=vgg) on the 100-frame dev scenes that ran out of memory on the 3080: 7-Scenes chess, fire and
# ScanNet++ (3 scenes). Same settings as before, only expandable_segments against fragmentation. Finished scenes are skipped.
# tmux new -d -s solv3r_fmh "cd ~/dev/TUM-dvlt-antonin && scripts/run_fmh_missing_tum1.sh 2>&1 | tee workspace/solv3r_fmh.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for c in 16 8 4 3 2; do
    out=workspace/tto/solv3r_C$c/fmh_it25
    echo "== fmh C=$c $(date)"
    $PY scripts/run_tto_pba.py workspace/evaluation/solv3r_C$c "$out" datasets=7scenes,scannetpp scenes=chess,fire,09c1414f1b,1ada7a0617,21d970d8de iters=25 features=vgg 2>&1 \
        | tee -a "$out.log" | grep -E "^\[run_tto_pba\] (7scenes|scannetpp) [0-9]|Traceback|Error"
done
echo "== done $(date)"
