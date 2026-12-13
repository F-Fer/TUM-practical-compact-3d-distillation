#!/bin/bash
# Latent-state optimisation diagnostic on tum1: grey against feature-metric (VGG) loss, three learning rates, on the 10 HiRoom dev scenes,
# from C=8. First on random batches as before, then on one fixed batch (is the optimiser at fault, or the batch noise?). Loss on a fixed
# evaluation batch and the pose AUC against GT every 15 steps. Waits for the DTU-49 run (it needs 7 GB) and for a free GPU.
# tmux new -d -s solv3r_diag "cd ~/dev/TUM-dvlt-antonin && scripts/run_latent_diag_tum1.sh 2>&1 | tee workspace/study/diag.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SRC=workspace/evaluation/solv3r_C8
while ! grep -q "== done" workspace/solv3r_dtu49.log 2>/dev/null; do sleep 30; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 30; done
for fixed in false true; do
    echo "== diag fixed=$fixed $(date)"
    $PY scripts/solv3r_latent_study.py diag $SRC workspace/study/diag_hiroom_fixed$fixed.jsonl datasets=hiroom calls=8 losses=grey,vgg lrs=1e-4,3e-4,1e-3 fixed=$fixed 2>&1 \
        | grep -E "^\[diag\]|Traceback|Error" | cut -c1-260
done
echo "== done $(date)"
