#!/bin/bash
# The chosen GMR versions (tuned on the dev set, scripts/gmr_jobs/dev/) on all 81 benchmark pose scenes, for the
# time-vs-performance plot next to RoMa v2 + BA (plot_roma.py): pose (saved predictions, save=1), then optionally
# depth-only PBA at the end (_pd), then recon F1 (recon_unposed, 4 sets) unless SKIP_F1=1.
# Runs go to workspace/tto/<model>/gmrv_all/<name>; they resume per scene.
# Usage: bash versions_all.sh <model> <name> [gmr_ba options ...]   (PD=1: also the _pd variant)
# Run as: sbatch --job-name=gmrv_all --partition=rtx_5090 --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=06:00:00 \
#   --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log --wrap "bash scripts/gmr_jobs/versions_all.sh <model> <name> <opts>"
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
m=$1; name=$2; shift 2
G=workspace/tto/$m/gmrv_all; D=$G/$name
mkdir -p $G/logs
echo "== $(hostname) versions_all $m $name $*"; date
$PY scripts/gmr_ba.py workspace/evaluation/$m $D subset=all save=1 "$@" < /dev/null 2>&1 | filt > $G/logs/${name}.log
grep -E "Traceback|Error" $G/logs/${name}.log | head -5
$PY scripts/sba_sum.py $D | sed "s/^/$m /"
runs="$name"
if [ "${PD:-0}" = 1 ]; then
    # depth-only PBA at the end (poses, focal and radial fixed), as a_d3_w2_pd
    [ -e ${D}_pd/metric_results/eth3d_pba.json ] || $PY scripts/run_tto_pba.py $D ${D}_pd iters=25 poses=false focal=none radial=false \
        datasets=hiroom,7scenes,scannetpp,dtu64,eth3d < /dev/null 2>&1 | filt > $G/logs/${name}_pd.log
    runs="$runs ${name}_pd"
fi
if [ "${SKIP_F1:-0}" != 1 ]; then
    for x in $runs; do
        [ -e $G/$x/metric_results/eth3d_recon_unposed.json ] || $PY scripts/eval_tto.py workspace/evaluation/$m $G/$x \
            hiroom,7scenes,scannetpp,eth3d recon_unposed --workers 1 > $G/logs/${x}_f1.log 2>&1
    done
    $PY scripts/sba_f1.py $(for x in $runs; do echo $G/$x; done) | sed "s/^/$m /"
fi
date
