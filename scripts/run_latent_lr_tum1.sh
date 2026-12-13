#!/bin/bash
# Latent TTO learning-rate sweep on tum1 (dev scenes of HiRoom, DTU-64, ETH3D), after lr=3e-3 destroyed the poses.
# tmux new -d -s solv3r_lat "cd ~/dev/TUM-dvlt-antonin && scripts/run_latent_lr_tum1.sh 2>&1 | tee workspace/solv3r_lat2.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
for c in 4 8; do
    for lr in 1e-4 3e-4; do
        out=workspace/tto/solv3r_C$c/lat_it25_lr$lr; mkdir -p "$out"
        echo "== latent C=$c lr=$lr $(date)"
        $PY scripts/run_tto_latent.py workspace/evaluation/solv3r_C$c "$out" calls=$c iters=25 lr=$lr subset=dev datasets=hiroom,dtu64,eth3d 2>&1 \
            | tee -a "$out.log" | grep -E "^\[run_tto_latent\]|Traceback|Error"
    done
done
echo "== done $(date)"
