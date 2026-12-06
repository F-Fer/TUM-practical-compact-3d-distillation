#!/bin/bash
# Recon F1 (recon_unposed, 4 sets: HiRoom, 7-Scenes, ScanNet++, ETH3D) of RoMa + BA runs (roma_settings.sh, saved
# predictions in workspace/tto/<model>/roma/<run>) for the compute plot; skips runs that are already scored. CPU only.
# Run as: sbatch --job-name=roma_f1 --partition=rtx_5090 --gres=gpu:0 --cpus-per-task=16 --mem=48G --time=03:00:00 \
#   --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log --wrap "bash scripts/gmr_jobs/roma_f1.sh <model> <run> ..."
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export CUDA_VISIBLE_DEVICES="" TMPDIR=/tmp
m=$1; shift
R=workspace/tto/$m/roma
echo "== $(hostname) roma_f1 $m $*"; date
for r in "$@"; do
    [ -e $R/$r/metric_results/eth3d_recon_unposed.json ] || $PY scripts/eval_tto.py workspace/evaluation/$m $R/$r \
        hiroom,7scenes,scannetpp,eth3d recon_unposed --workers 1 > $R/logs/${r}_f1.log 2>&1
    $PY scripts/sba_f1.py $R/$r | sed "s/^/$m /"
done
date
