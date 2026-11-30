#!/bin/bash
# GMR scale-up, matched compute (after w2cheap.sh): the low-budget end with D3, SMALL dev. b1: from B′, one cheap round
# (the configuration of t_a_cheap: 240 x 320, 6 nbr, no 1/1, 15 it.); r1: from raw, only W2's cheap first round.
# knowledge: guided-match-refinement (W2 cost).
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
G=workspace/tto/DA3-SMALL/gmr; L=$G/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
run() { n=$1; src=$2; shift 2; [ -e $G/t_d3_$n/metric_results/eth3d_pba.json ] || $PY scripts/gmr_ba.py $src $G/t_d3_$n \
    refiner_ckpt=$G/ft/d3.pt save=0 "$@" 2>&1 | filt > $L/DA3-SMALL_t_d3_$n.log; }
echo "== $(hostname) w2cheap2"; date
run b1 workspace/tto/DA3-SMALL/bp25 stages=4@2,4,4,2 res=240x320 nbr=6 pts=1024 iters=15
run r1 workspace/evaluation/DA3-SMALL stages=4@4,4@2,4,4,2 res=240x320 nbr=6 pts=512 iters=15 loss_scale=2
$PY scripts/sba_sum.py $G/t_d3_bp25 $G/t_d3_b1 $G/t_d3_r1 $G/t_d3_c3 $G/t_d3_w2 | tail -n 6
date
