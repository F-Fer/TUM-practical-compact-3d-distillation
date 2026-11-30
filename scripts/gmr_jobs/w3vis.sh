#!/bin/bash
# GMR scale-up, W3: W3F keeps more matches than D3 on HiRoom, also ~15 % more wrong ones; a stricter observation
# threshold (vis_thresh, default 0.5) for W3F and D3, SMALL dev W2. knowledge: W3.
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
G=workspace/tto/DA3-SMALL/gmr; L=$G/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
R="round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 loss_rounds=2,0.5"
echo "== $(hostname) w3vis"; date
for v in 0.7 0.85; do
    $PY scripts/gmr_ba.py workspace/evaluation/DA3-SMALL $G/t_w3f_w2w_v$v pts=1024 rounds=2 "stages=w,4@2,4,4,2;w,4@2,4,4,2,1" $R \
        refiner_ckpt=$G/ft/w3f.pt vis_thresh=$v save=0 2>&1 | filt > $L/DA3-SMALL_t_w3f_w2w_v$v.log
    $PY scripts/gmr_ba.py workspace/evaluation/DA3-SMALL $G/t_d3_w2_v$v pts=1024 rounds=2 "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" $R \
        refiner_ckpt=$G/ft/d3.pt vis_thresh=$v save=0 2>&1 | filt > $L/DA3-SMALL_t_d3_w2_v$v.log
done
$PY scripts/sba_sum.py $G/t_d3_w2 $G/t_d3_w2_v0.7 $G/t_d3_w2_v0.85 $G/t_w3f_w2w $G/t_w3f_w2w_v0.7 $G/t_w3f_w2w_v0.85 | tail -n 7
date
