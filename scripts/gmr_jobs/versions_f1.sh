#!/bin/bash
# Recon F1 (recon_unposed: HiRoom, 7-Scenes, ScanNet++, ETH3D) of finished runs with saved predictions, after
# optionally adding depth-only PBA at the end (run name with a trailing "+pd": <run>_pd = run_tto_pba.py iters=25
# poses=false focal=none radial=false, as a_d3_w2_pd; needs a GPU). Skips what is already scored. Never calls gmr_ba.py
# (a call without the run's options would overwrite its gmr_config.json).
# Usage: bash versions_f1.sh <model> <dir under workspace/tto/<model>> <run>[+pd] ...
#   e.g. bash versions_f1.sh dvlt gmrv_all k_e2s3_288 k_m288 k_m384 k_w2+pd;  bash versions_f1.sh dvlt roma turbo_q8k
# Run as: sbatch --job-name=gmrv_f1 --partition=rtx_5090 --gres=gpu:1 (gpu:0 without +pd) --cpus-per-task=16 --mem=48G \
#   --time=06:00:00 --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log --wrap "bash scripts/gmr_jobs/versions_f1.sh ..."
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
m=$1; G=workspace/tto/$m/$2; shift 2
mkdir -p $G/logs
echo "== $(hostname) versions_f1 $m $G $*"; date
runs=()
for a in "$@"; do
    r=${a%+pd}
    runs+=("$r")
    if [ "$a" != "$r" ]; then
        [ -e $G/${r}_pd/metric_results/eth3d_pba.json ] || $PY scripts/run_tto_pba.py $G/$r $G/${r}_pd iters=25 poses=false \
            focal=none radial=false datasets=hiroom,7scenes,scannetpp,dtu64,eth3d < /dev/null 2>&1 | filt > $G/logs/${r}_pd.log
        runs+=("${r}_pd")
    fi
done
for x in "${runs[@]}"; do
    [ -e $G/$x/metric_results/eth3d_recon_unposed.json ] || $PY scripts/eval_tto.py workspace/evaluation/$m $G/$x \
        hiroom,7scenes,scannetpp,eth3d recon_unposed --workers 1 > $G/logs/${x}_f1.log 2>&1
    $PY scripts/sba_f1.py $G/$x | sed "s/^/$m /"
done
date
