#!/bin/bash
# GMR W2 (refiner d3) on all 81 pose scenes, as the reference next to RoMa + BA (roma_settings.sh, all scenes):
# a_d3_w2 = a copy of the held-out run h_d3_w2 (59 scenes) completed with the 22 old-dev scenes in the same
# configuration; then depth-only PBA at the end (_pd) and recon F1 of both (4 sets, all scenes).
# Run as: sbatch --job-name=gmr_w2all <options, 48G> --wrap "bash scripts/gmr_jobs/w2_all.sh <model> ..."
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
echo "== $(hostname) w2_all $*"; date
for m in "$@"; do
    G=workspace/tto/$m/gmr; S=$G/h_d3_w2; D=$G/a_d3_w2
    mkdir -p $G/logs
    if [ ! -d $D ]; then
        mkdir -p $D/metric_results && cp -r $S/model_results $D/ && cp $S/metric_results/*_pba.json $D/metric_results/
    fi
    $PY scripts/gmr_ba.py workspace/evaluation/$m $D subset=all pts=1024 rounds=2 refiner_ckpt=workspace/tto/DA3-SMALL/gmr/ft/d3.pt \
        "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 \
        loss_rounds=2,0.5 2>&1 | filt > $G/logs/${m}_a_d3_w2.log
    SUF=pd OPTS="iters=25 poses=false focal=none radial=false" bash scripts/gmr_jobs/w2p.sh $m:a_d3_w2 | grep -v "^20[0-9][0-9]-"
    for x in a_d3_w2 a_d3_w2_pd; do
        [ -e $G/$x/metric_results/eth3d_recon_unposed.json ] || $PY scripts/eval_tto.py workspace/evaluation/$m $G/$x \
            hiroom,7scenes,scannetpp,eth3d recon_unposed --workers 1 > $G/logs/${m}_${x}_f1.log 2>&1
    done
    $PY scripts/sba_sum.py $D | sed "s/^/$m /"
    $PY scripts/sba_f1.py $D ${D}_pd | sed "s/^/$m /"
done
date
