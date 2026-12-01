#!/bin/bash
# GMR with the feed-forward model's own features (scripts/gmr_ffeat.py): smoke test of the new code paths. cat with lr 0
# must reproduce D3's match benchmark exactly; 40 steps of cat / rep train; gmr_ba runs with an ffeat checkpoint.
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
G=workspace/tto/DA3-SMALL/gmr; FT=$G/ft; L=$G/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]|\[INFO|\[0m$"; }
D3="init=$FT/d3.pt data=hypersim:1,tartanair:1 states=S_raw,S_bp,B_raw,B_bp,L_raw,D_raw sources=4 pairs=4 stages=4@2,4,4,2,1 train=4 workers=6 eval_every=0 resume=0"
FF="ffeat=rn1,rn2,tok0,tok1"
echo "== $(hostname) ff_smoke"; date; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
rm -f $FT/ffs_*.pt
$PY scripts/gmr_train2.py $FT/ffs_cat0.pt $D3 $FF ffeat_mode=cat steps=1 lr=0.0 log=1 save_every=1 2>&1 | filt
EV="datasets=hiroom src_frames=2 states=S_raw=workspace/evaluation/DA3-SMALL stages=4@2,4,4,2,1"
for c in d3 ffs_cat0; do
    $PY scripts/gmr_eval.py $G/eval/smoke_$c.json $EV refiner_ckpt=$FT/$c.pt 2>&1 | filt | grep -E "S_raw|Trace|Error" | head -3
done
$PY scripts/gmr_train2.py $FT/ffs_cat.pt $D3 $FF ffeat_mode=cat steps=40 log=10 save_every=40 2>&1 | filt | tail -n 8
$PY scripts/gmr_train2.py $FT/ffs_rep.pt $D3 $FF ffeat_mode=rep steps=40 log=10 save_every=40 2>&1 | filt | tail -n 8
for c in ffs_cat ffs_rep; do
    $PY scripts/gmr_ba.py workspace/evaluation/DA3-SMALL $G/smoke_$c datasets=hiroom,eth3d pts=1024 rounds=2 \
        "stages=4@4,4@2,4,4,2;4@2,4,4,2" round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 \
        loss_rounds=2,0.5 refiner_ckpt=$FT/$c.pt save=0 2>&1 | filt | tail -n 4
    $PY scripts/sba_sum.py $G/smoke_$c | tail -n 2
    grep -h -o '"ff_s": [0-9.]*' $G/smoke_$c/metric_results/hiroom_pba.json | head -3
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader
date
