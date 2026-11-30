#!/bin/bash
# GMR scale-up, W3: W2 schedules for refiners fine-tuned behind the wide stage (w3f) and for w3d3, SMALL dev from raw:
# the wide stage in both rounds (the fine-tuned refiners expect its warp and confidence). knowledge: W3.
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
G=workspace/tto/DA3-SMALL/gmr; L=$G/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
R="round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 loss_rounds=2,0.5"
echo "== $(hostname) w3var"; date
for ck in w3f w3d3; do
    $PY scripts/gmr_ba.py workspace/evaluation/DA3-SMALL $G/t_${ck}_w2w pts=1024 rounds=2 "stages=w,4@2,4,4,2;w,4@2,4,4,2,1" $R \
        refiner_ckpt=$G/ft/$ck.pt save=0 2>&1 | filt > $L/DA3-SMALL_t_${ck}_w2w.log
done
$PY scripts/gmr_ba.py workspace/evaluation/DA3-SMALL $G/t_w3f_w2c pts=1024 rounds=2 "stages=w,4@2,4,4,2;w,4@2,4,4,2,1" \
    round_res=384x512,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 loss_rounds=2,0.5 refiner_ckpt=$G/ft/w3f.pt save=0 2>&1 | filt > $L/DA3-SMALL_t_w3f_w2c.log
$PY scripts/sba_sum.py $G/t_d3_w2 $G/t_w3d3_w2 $G/t_w3d3_w2w $G/t_w3f_raw $G/t_w3f_w2 $G/t_w3f_w2w $G/t_w3f_w2c | tail -n 8
date
