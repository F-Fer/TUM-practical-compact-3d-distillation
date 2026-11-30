#!/bin/bash
# Last step of scripts/slurm_gmr_p0.sh:
#   1. match-quality baselines on dev (scripts/gmr_eval.py) from the raw and B′ states: RoMa v2's refiners (its own
#      schedule and ours) and checkpoint a
#   2. smoke test of the scaled pipeline (gmr_states.py on 4 ARKit windows, gmr_train2.py for 30 steps)
#   4. W0 (wider lookup, step 2): where the initial error comes from, cameras vs depth (swap=gtcam / gtdepth)
#   3. D0: the ARKit-only recipe of `ark` (3k steps, 1 source x 4 neighbours, the same 400 windows) through
#      gmr_states.py + gmr_train2.py, scored like `ark` (SMALL dev from B′)
PY=.venv/bin/python
T=workspace/tto
FT=$T/DA3-SMALL/gmr/ft
E=$T/DA3-SMALL/gmr/eval
L=$T/DA3-SMALL/gmr/logs
S=workspace/gmr_data/states
A200=$T/DA3-SMALL/gmr/arkit
mkdir -p "$E" "$S"
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
ev() { local n=$1; shift; [ -e "$E/$n.json" ] || $PY scripts/gmr_eval.py "$E/$n.json" "$@" 2>&1 | filt > "$L/eval_$n.log"; tail -n 14 "$L/eval_$n.log"; }

ev dev_romav2_421 stages=4,2,1
ev dev_romav2 stages=4@2,4,4,2,1
ev dev_a "refiner_ckpt=$FT/a.pt" affine=1
date

# 4. W0: initial error with the GT cameras / the GT depth put into each state (and how checkpoint a does there)
ev w0_gtcam "refiner_ckpt=$FT/a.pt" swap=gtcam affine=1
ev w0_gtdepth "refiner_ckpt=$FT/a.pt" swap=gtdepth affine=1
date

# 5. W2 prototype (no training): GMR from SMALL's raw prediction on dev with the ARKit-only refiner, one round / two full
#    rounds / a cheap wide first round (240 x 320, 6 neighbours, 512 points, 4@4 first, Cauchy 2 px) + the full round
GR() { local r=$1; shift; [ -e "$T/DA3-SMALL/gmr/$r/metric_results/eth3d_pba.json" ] || $PY scripts/gmr_ba.py workspace/evaluation/DA3-SMALL \
    "$T/DA3-SMALL/gmr/$r" pts=1024 "refiner_ckpt=$FT/ark.pt" "$@" 2>&1 | filt > "$L/DA3-SMALL_$r.log"; }
GR t_ark_raw stages=4@2,4,4,2,1
GR t_ark_raw_r2 stages=4@2,4,4,2,1 rounds=2
GR t_ark_raw_w2 rounds=2 "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 \
    round_iters=15,25 loss_rounds=2,0.5
$PY scripts/sba_sum.py $T/DA3-SMALL/gmr/t_ark_raw $T/DA3-SMALL/gmr/t_ark_raw_r2 $T/DA3-SMALL/gmr/t_ark_raw_w2 $T/DA3-SMALL/gmr/t_ark_dev | tail -n 5
date
