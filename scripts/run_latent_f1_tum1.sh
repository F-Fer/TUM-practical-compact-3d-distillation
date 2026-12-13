#!/bin/bash
# Pose AUC and recon F1 (and DTU-49 Chamfer) of two latent variants from the Solv3R C=8 predictions, on all dev scenes (22 pose, 18 F1, 4 DTU-49):
#   lat_vgg     latent optimisation of the state, feature-metric (VGG) loss, lr 3e-4, 25 steps x 3 blur levels (the diag setting), own cameras and depth
#   latdepth    cameras fixed to the output-space photometric TTO (T=25), only the depth (via the state) optimised: feature-metric loss + occlusion test
# Memory-capped scoring steps (ETH3D fusion needs up to 58 GB without cap). Waits for a free GPU.
# tmux new -d -s solv3r_f1 "cd ~/dev/TUM-dvlt-antonin && scripts/run_latent_f1_tum1.sh 2>&1 | tee workspace/study/f1.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
CAP=${CAP:-40G}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
capped() { systemd-run --user --scope -q -p MemoryMax=$CAP -p MemorySwapMax=0 "$@"; }
wait_gpu() { while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 30; done; }
SRC=workspace/evaluation/solv3r_C8
run() {
    name=$1; shift
    out=workspace/tto/solv3r_C8/$name
    wait_gpu; echo "== [$name] pose scenes $(date)"
    capped $PY scripts/run_tto_latent.py $SRC $out calls=8 subset=dev "$@" 2>&1 | grep -E "run_tto_latent|Traceback|Error" | cut -c1-260
    wait_gpu; echo "== [$name] DTU-49 $(date)"
    capped $PY scripts/run_tto_latent.py $SRC $out calls=8 datasets=dtu max_scenes=4 "$@" 2>&1 | grep -E "run_tto_latent|Traceback|Error" | cut -c1-260
    echo "== [$name] recon $(date)"
    capped $PY scripts/eval_tto.py $SRC $out hiroom,7scenes,scannetpp,dtu recon_unposed --workers 1 2>&1 | tail -n 12
    capped $PY scripts/eval_tto.py $SRC $out eth3d recon_unposed --workers 1 2>&1 | tail -n 6
}
run lat_vgg features=vgg lr=3e-4 iters=25
run latdepth features=vgg lr=3e-4 iters=25 tto_cams=true occ=0.05
echo "== done $(date)"
