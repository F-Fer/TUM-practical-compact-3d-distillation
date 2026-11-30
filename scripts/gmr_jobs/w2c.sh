#!/bin/bash
# GMR scale-up, step 2, W2 follow-up (no training; refiner `ark`): BASE's raw HiRoom starts have 6-23 % focal error,
# which B′ removes and W2 doesn't (BASE HiRoom W2 51.8). Controls and the focal hypothesis:
#   ark_bp   B′ + one round for BASE / LARGE-1.1 (the like-for-like reference of W2 with the same refiner)
#   w2_fbp   W2 from the raw prediction with B′'s focal only (focal_from=bp25)
#   w2_gnc   W2 with graduated Cauchy scales 8, 4, 2 px before each round's own scale (BASE)
#   w2_ho    W2 held-out for BASE / LARGE-1.1
# Run as: sbatch --job-name=gmr_w2c <options> --wrap "bash scripts/gmr_jobs/w2c.sh"
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=workspace/tto
FT=$T/DA3-SMALL/gmr/ft
L=$T/DA3-SMALL/gmr/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
echo "== $(hostname) w2c"; date
W2="rounds=2 stages=4@4,4@2,4,4,2;4@2,4,4,2,1 round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 loss_rounds=2,0.5"
G() { local m=$1 src=$2 r=$3; shift 3
    [ -e "$T/$m/gmr/$r/metric_results/eth3d_pba.json" ] || $PY scripts/gmr_ba.py "$src" "$T/$m/gmr/$r" pts=1024 "refiner_ckpt=$FT/ark.pt" "$@" 2>&1 \
        | filt > "$L/${m}_$r.log"; echo "[w2c] $m $r done"; }
for m in DA3-BASE DA3-LARGE-1.1; do G $m $T/$m/bp25 ark_bp stages=4@2,4,4,2,1; done
for m in DA3-SMALL DA3-BASE DA3-LARGE-1.1; do G $m workspace/evaluation/$m w2_fbp $W2 "focal_from=$T/$m/bp25"; done
G DA3-BASE workspace/evaluation/DA3-BASE w2_gnc $W2 gnc=8,4,2
for m in DA3-SMALL DA3-BASE DA3-LARGE-1.1; do $PY scripts/sba_sum.py $T/$m/gmr/{ark_bp,t_ark_dev,r1,t_ark_raw,w2,t_ark_raw_w2,w2_fbp,w2_gnc} 2>/dev/null | tail -n +2; done
date
for m in DA3-BASE DA3-LARGE-1.1; do G $m workspace/evaluation/$m w2_ho $W2 subset=held-out; done
$PY scripts/sba_sum.py $T/DA3-BASE/gmr/w2_ho $T/DA3-BASE/gmr/t_cv_ho $T/DA3-LARGE-1.1/gmr/w2_ho $T/DA3-LARGE-1.1/gmr/t_cv_ho | tail -n 4
date
