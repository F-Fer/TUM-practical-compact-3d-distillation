#!/bin/bash
# GMR with DA3's own features (gmr_ffeat.py), SMALL dev. F1c (DA3 maps next to VGG) has a better match benchmark than D3
# but its seed-0 W2 (68.2) lost all of its gap to D3 (72.8; seeds 71.4 / 70.8) on HiRoom (47.9 vs 64.8-71.5).
# 1. seed variance of F1c's W2 (seeds 1, 2); 2. W2 split into its rounds, crossed: the cheap round (from raw, saved) of
# D3 / F1c, then the full round of D3 / F1c from each, so the loss can be pinned on one round.
# knowledge: guided-match-refinement.md, "own features".
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
G=workspace/tto/DA3-SMALL/gmr; L=$G/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
R="round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 loss_rounds=2,0.5"
CHEAP="stages=4@4,4@2,4,4,2 res=240x320 nbr=6 pts=512 iters=15 loss_scale=2"
FULL="stages=4@2,4,4,2,1 res=384x512 nbr=10 pts=1024 iters=25 loss_scale=0.5"
run() { out=$1; src=$2; ck=$3; shift 3; [ -e $G/$out/metric_results/eth3d_pba.json ] || $PY scripts/gmr_ba.py $src $G/$out \
    refiner_ckpt=$G/ft/$ck.pt "$@" 2>&1 | filt > $L/DA3-SMALL_$out.log; }
echo "== $(hostname) ffseed"; date
for sd in 1 2; do
    run t_f1c_w2_s$sd workspace/evaluation/DA3-SMALL f1c pts=1024 rounds=2 "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" $R seed=$sd save=0
done
$PY scripts/sba_sum.py $G/t_d3_w2 $G/t_d3_w2_s1 $G/t_d3_w2_s2 $G/t_f1c_w2 $G/t_f1c_w2_s1 $G/t_f1c_w2_s2 | tail -n 7
for c in d3 f1c; do run x_${c}_r1s workspace/evaluation/DA3-SMALL $c $CHEAP save=1; done
for c in d3 f1c; do for f in d3 f1c; do run x_${c}_r1s_${f} $G/x_${c}_r1s $f $FULL save=0; done; done
$PY scripts/sba_sum.py $G/t_d3_r1 $G/x_d3_r1s $G/x_f1c_r1s $G/x_d3_r1s_d3 $G/x_d3_r1s_f1c $G/x_f1c_r1s_d3 $G/x_f1c_r1s_f1c | tail -n 8
rm -rf $G/x_d3_r1s/model_results $G/x_f1c_r1s/model_results  # 1.5 GB each, only the start of the full rounds
date
