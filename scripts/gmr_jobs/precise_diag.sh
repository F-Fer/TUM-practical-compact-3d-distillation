#!/bin/bash
# Why does GMR precise not beat base (DéjàView, all 81 pose scenes; it loses only on HiRoom)? Two parts:
# 1. per-match diagnosis (scripts/gmr_diag.py: every match the BA uses vs the GT correspondence, cameras per round) for
#    base and precise, seed 0 -> workspace/tto/dvlt/gmr_diag/{base,precise} (metrics must equal gmrv_all/k_m384, k_w2);
# 2. seed noise: base and precise with the point-sampling seeds 1 and 2 -> workspace/tto/dvlt/gmrv_all/{k_m384,k_w2}_s<n>
#    (seed 0 = k_m384, k_w2), pose only, no saved predictions.
# Run as: sbatch --job-name=gmr_prec --partition=rtx_5090 --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=03:00:00 \
#   --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log scripts/gmr_jobs/precise_diag.sh
# knowledge: guided-match-refinement ("precise vs base").
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
G=workspace/tto/dvlt
mkdir -p $G/gmr_diag/logs
echo "== $(hostname) precise_diag"; nvidia-smi --query-gpu=name --format=csv,noheader; date
# the versions as of 2026-12-11 (since 12-13 "precise" is one round and the depth grid is the default): w2, depth_fit=frame
for v in base precise; do
    vv=$v; [ $v = precise ] && vv=w2
    $PY scripts/gmr_diag.py workspace/evaluation/dvlt $G/gmr_diag/$v version=$vv depth_fit=frame subset=all save=0 < /dev/null 2>&1 |
        filt > $G/gmr_diag/logs/$v.log
    grep -E "Traceback|Error" -A3 $G/gmr_diag/logs/$v.log | head -20
    $PY scripts/sba_sum.py $G/gmr_diag/$v | sed "s/^/diag $v /"
    date
done
for s in 1 2; do
    SKIP_F1=1 bash scripts/gmr_jobs/versions_all.sh dvlt k_m384_s$s version=base depth_fit=frame seed=$s save=0
    SKIP_F1=1 bash scripts/gmr_jobs/versions_all.sh dvlt k_w2_s$s version=w2 depth_fit=frame seed=$s save=0
done
date
