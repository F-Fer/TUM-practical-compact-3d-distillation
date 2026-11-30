#!/bin/bash
# GMR scale-up, step 2 first tests on the 400 small ARKit windows (states from gmr_jobs/d0.sh): trained from raw
# feed-forward starts only (SMALL / BASE / LARGE-1.1 / DéjàView), scored from SMALL's raw prediction on dev.
#   d0raw  standard stages 4@2,4,4,2,1 (control)
#   w1a    4@4,4@2,4,4,2,1 with separate copies of the 1/4 refiner for the two coarse scales (W1)
#   w1b    the same stages, one shared 1/4 refiner (as with RoMa's weights on 11-25)
#   w3s    smoke test of the wide recurrent refiner (stage w, scripts/gmr_wide.py), 300 steps
#   *_A    no training: the coarse stage's correction snapped to one affine field per pair (stage A) before the
#          local stages (W0: the raw initial error is mostly affine per pair)
# Run as: sbatch --job-name=gmr_w1a <options> --wrap "bash scripts/gmr_jobs/w1a.sh"
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=workspace/tto
FT=$T/DA3-SMALL/gmr/ft
E=$T/DA3-SMALL/gmr/eval
L=$T/DA3-SMALL/gmr/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
RAW=S_raw,B_raw,L_raw,D_raw
echo "== $(hostname) w1a"; date
train() { local n=$1; shift; [ -e "$FT/$n.$(echo "$@" | grep -o 'steps=[0-9]*' | cut -d= -f2).pt" ] || $PY scripts/gmr_train2.py "$FT/$n.pt" data=arkit200:1 \
    "states=$RAW" sources=1 pairs=4 "$@" 2>&1 | filt > "$L/train2_$n.log"; echo "[w1a] $n: $(grep -E 'step [0-9]+ ' "$L/train2_$n.log" | tail -n 1 | cut -c1-200)"; }
ev() { local lab=$1 n=$2 st=$3; shift 3  # ev <run label> <checkpoint> <stages>
    $PY scripts/gmr_ba.py workspace/evaluation/DA3-SMALL "$T/DA3-SMALL/gmr/t_${lab}_raw" pts=1024 "stages=$st" "refiner_ckpt=$FT/$n.pt" "$@" 2>&1 | filt > "$L/DA3-SMALL_t_${lab}_raw.log"
    [ -e "$E/dev_$lab.json" ] || $PY scripts/gmr_eval.py "$E/dev_$lab.json" "refiner_ckpt=$FT/$n.pt" "stages=$st" 2>&1 | filt > "$L/eval_dev_$lab.log"
    echo "[w1a] $lab: $(grep -A 6 'captured / false_keep' "$L/eval_dev_$lab.log" | tr '\n' ' ' | cut -c1-400)"; }
train d0raw steps=3000
train w1a steps=3000 stages=4@4,4@2,4,4,2,1 separate=4@4,4@2 train=4,4@4,4@2
train w1b steps=3000 stages=4@4,4@2,4,4,2,1
train w3s steps=300 log=20 save_every=300 stages=w,4,4,2,1 train=w,4 wide=levels=4,radius=4,iters=6 sources=2
date
ev d0raw d0raw 4@2,4,4,2,1
ev w1a w1a 4@4,4@2,4,4,2,1
ev w1b w1b 4@4,4@2,4,4,2,1
ev ark_A ark 4@4,A,4@2,4,4,2,1
ev d0raw_A d0raw 4@4,A,4@2,4,4,2,1
ev w1a_A w1a 4@4,A,4@2,4,4,2,1
ev w1a_A2 w1a 4@4,A,4@2,A,4,4,2,1
ev w3s w3s w,4,4,2,1
$PY scripts/sba_sum.py $T/DA3-SMALL/gmr/t_{d0raw,w1a,w1b,ark_A,d0raw_A,w1a_A,w1a_A2,w3s}_raw $T/DA3-SMALL/gmr/t_ark_raw $T/DA3-SMALL/gmr/t_ark_dev | tail -n 11
date
