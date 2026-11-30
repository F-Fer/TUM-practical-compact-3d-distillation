#!/bin/bash
# GMR scale-up, W3: why the wide stage helps the match benchmark but not BA on HiRoom. W2 on SMALL dev HiRoom with
# eval_matches=1 (error of BA's own sampled matches vs GT, binned by the initial error, per round) for D3 (no wide
# stage) and W3F (wide stage in both rounds). knowledge: W3.
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
G=workspace/tto/DA3-SMALL/gmr; L=$G/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
R="round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 loss_rounds=2,0.5"
echo "== $(hostname) w3diag"; date
$PY scripts/gmr_ba.py workspace/evaluation/DA3-SMALL $G/x_d3_w2_me pts=1024 rounds=2 "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" $R \
    refiner_ckpt=$G/ft/d3.pt datasets=hiroom,scannetpp,eth3d eval_matches=1 save=0 2>&1 | filt > $L/x_d3_w2_me.log
$PY scripts/gmr_ba.py workspace/evaluation/DA3-SMALL $G/x_w3f_w2w_me pts=1024 rounds=2 "stages=w,4@2,4,4,2;w,4@2,4,4,2,1" $R \
    refiner_ckpt=$G/ft/w3f.pt datasets=hiroom,scannetpp,eth3d eval_matches=1 save=0 2>&1 | filt > $L/x_w3f_w2w_me.log
$PY scripts/sba_sum.py $G/x_d3_w2_me $G/x_w3f_w2w_me | tail -n 3
date
