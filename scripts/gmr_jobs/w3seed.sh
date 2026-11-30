#!/bin/bash
# GMR scale-up, W3: seed variance of W2 on SMALL dev (the point sampling), D3 (no wide stage) vs W3F (wide stage in both
# rounds): is W3F's HiRoom loss real? knowledge: W3.
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
G=workspace/tto/DA3-SMALL/gmr; L=$G/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
R="round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 loss_rounds=2,0.5"
echo "== $(hostname) w3seed"; date
for sd in 1 2; do
    $PY scripts/gmr_ba.py workspace/evaluation/DA3-SMALL $G/t_d3_w2_s$sd pts=1024 rounds=2 "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" $R \
        refiner_ckpt=$G/ft/d3.pt seed=$sd save=0 2>&1 | filt > $L/DA3-SMALL_t_d3_w2_s$sd.log
    $PY scripts/gmr_ba.py workspace/evaluation/DA3-SMALL $G/t_w3f_w2w_s$sd pts=1024 rounds=2 "stages=w,4@2,4,4,2;w,4@2,4,4,2,1" $R \
        refiner_ckpt=$G/ft/w3f.pt seed=$sd save=0 2>&1 | filt > $L/DA3-SMALL_t_w3f_w2w_s$sd.log
done
$PY scripts/sba_sum.py $G/t_d3_w2 $G/t_d3_w2_s1 $G/t_d3_w2_s2 $G/t_w3f_w2w $G/t_w3f_w2w_s1 $G/t_w3f_w2w_s2 | tail -n 7
date
