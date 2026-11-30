#!/bin/bash
# GMR scale-up, matched compute: the dev cost frontier (w2cheap.sh, w2cheap2.sh) on held-out, SMALL, D3. b1: B′ + one
# cheap round; c2: W2 without 1/1, 6 nbr, 512 pts; c1: W2 without 1/1. References: h_d3_bp (B′ + full round), h_d3_w2.
# knowledge: guided-match-refinement (W2 cost).
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
G=workspace/tto/DA3-SMALL/gmr; L=$G/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
run() { n=$1; src=$2; shift 2; [ -e $G/h_d3_$n/metric_results/eth3d_pba.json ] || $PY scripts/gmr_ba.py $src $G/h_d3_$n \
    refiner_ckpt=$G/ft/d3.pt subset=held-out save=0 "$@" 2>&1 | filt > $L/DA3-SMALL_h_d3_$n.log; }
R="rounds=2 round_res=240x320,384x512 round_iters=15,25 loss_rounds=2,0.5 stages=4@4,4@2,4,4,2;4@2,4,4,2"
echo "== $(hostname) ho_cost"; date
run b1 workspace/tto/DA3-SMALL/bp25 stages=4@2,4,4,2 res=240x320 nbr=6 pts=1024 iters=15
run c2 workspace/evaluation/DA3-SMALL pts=1024 $R round_nbr=6,6 round_pts=512,512
run c1 workspace/evaluation/DA3-SMALL pts=1024 $R round_nbr=6,10 round_pts=512,1024
$PY scripts/sba_sum.py $G/h_d3_b1 $G/h_d3_bp $G/h_d3_c2 $G/h_d3_c1 $G/h_d3_w2 | tail -n 6
date
