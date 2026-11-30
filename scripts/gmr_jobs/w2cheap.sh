#!/bin/bash
# GMR scale-up, matched compute: cheaper W2 schedules (SMALL dev from raw, refiner d3); the full round without the 1/1
# stage, with fewer neighbours / points, or both rounds at 240 x 320. knowledge: guided-match-refinement (W2 cost).
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
G=workspace/tto/DA3-SMALL/gmr; L=$G/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
run() { n=$1; shift; [ -e $G/t_d3_$n/metric_results/eth3d_pba.json ] || $PY scripts/gmr_ba.py workspace/evaluation/DA3-SMALL $G/t_d3_$n pts=1024 rounds=2 \
    refiner_ckpt=$G/ft/d3.pt loss_rounds=2,0.5 save=0 "$@" 2>&1 | filt > $L/DA3-SMALL_t_d3_$n.log; }
echo "== $(hostname) w2cheap"; date
# no 1/1 stage in the full round
run c1 "stages=4@4,4@2,4,4,2;4@2,4,4,2" round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25
# + 6 neighbours, 512 points in the full round
run c2 "stages=4@4,4@2,4,4,2;4@2,4,4,2" round_res=240x320,384x512 round_nbr=6,6 round_pts=512,512 round_iters=15,25
# both rounds at 240 x 320
run c3 "stages=4@4,4@2,4,4,2;4@2,4,4,2" round_res=240x320,240x320 round_nbr=6,6 round_pts=512,512 round_iters=15,25
# both rounds at 240 x 320 with the 1/1 stage in the second
run c4 "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" round_res=240x320,240x320 round_nbr=6,10 round_pts=512,1024 round_iters=15,25
$PY scripts/sba_sum.py $G/t_d3_w2 $G/t_d3_c1 $G/t_d3_c2 $G/t_d3_c3 $G/t_d3_c4 | tail -n 6
date
