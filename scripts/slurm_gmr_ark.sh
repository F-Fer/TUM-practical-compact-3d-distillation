#!/bin/bash
# GMR refiner trained on ARKitScenes only (the `ark` checkpoint of 2026-11-25, knowledge/ideas/guided-match-refinement.md):
# 400 windows (200 Training videos x 2, 16 frames every 8th, scripts/lpba_prep_arkit_pose.py + gmr_arkit_interp.py),
# DA3-SMALL states on all of them and B′ on the first 150, 3k steps; then dev + held-out from SMALL's B′ (bp25 of
# scripts/slurm_gmr_p0.sh, waited for).
# Usage: sbatch scripts/slurm_gmr_ark.sh [name=ark] [gmr_train overrides]
#SBATCH --job-name=gmr_ark
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log
set -uo pipefail
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=workspace/tto
L=$T/DA3-SMALL/gmr/logs
FT=$T/DA3-SMALL/gmr/ft
ARK=$T/DA3-SMALL/gmr/arkit
name=${1:-ark}; shift || true
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
waitfor() { while [ ! -e "$1" ] && [ $SECONDS -lt 7200 ]; do sleep 60; done; [ -e "$1" ] || { echo "$1 missing after 2 h"; exit 1; }; }
echo "== $(hostname) $name $*"; date; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
waitfor "$ARK/INTERP_DONE"
echo "[ark] $(ls -d $ARK/*_[0-9] | wc -l) windows"
if [ ! -e "$FT/$name.3000.pt" ]; then
    $PY scripts/gmr_train.py "$FT/$name.pt" datasets= "arkit=$ARK" "$@" 2>&1 | filt > "$L/train_$name.log"
    echo "[ark] trained: $(grep 'step 3000' "$L/train_$name.log")"; date
fi
waitfor "$T/DA3-SMALL/bp25/DONE"
for sub in dev held-out; do
    r=t_${name}_${sub/held-out/ho}
    $PY scripts/gmr_ba.py "$T/DA3-SMALL/bp25" "$T/DA3-SMALL/gmr/$r" pts=1024 stages=4@2,4,4,2,1 "refiner_ckpt=$FT/$name.pt" \
        "subset=$sub" 2>&1 | filt > "$L/DA3-SMALL_$r.log"
    echo "[ark] $r: $(grep -c '^\[gmr\]' "$L/DA3-SMALL_$r.log") scenes"
done
date
