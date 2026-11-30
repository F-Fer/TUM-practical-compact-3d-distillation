#!/bin/bash
# GMR scale-up, step 2, W2 ablations (no training; refiner `ark`, ARKit only). W2 = a cheap wide first round + the full
# round from the raw prediction: SMALL dev 69.9 vs 65.2 from B′ (+ one round) and 61.3 from raw with one round.
#   w2_std    round 1 with the standard stages (is it the wide 4@4 stage or the extra cheap round?)
#   w2_l05    round 1 with Cauchy 0.5 px (is it the looser robust scale?)
#   w2_full   round 1 at full resolution / 10 neighbours / 1,024 points
#   w2_A      round 1 with the affine snap after the 4@4 stage
#   w2_r3     three rounds: cheap wide, full, full
#   w2_bp     W2 from B′ instead of from the raw prediction
#   w2 for BASE / LARGE-1.1 / DéjàView from their raw prediction; held-out for SMALL
# Run as: sbatch --job-name=gmr_w2b <options> --wrap "bash scripts/gmr_jobs/w2b.sh"
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=workspace/tto
FT=$T/DA3-SMALL/gmr/ft
L=$T/DA3-SMALL/gmr/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
echo "== $(hostname) w2b"; date
W2="round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25"
G() { local m=$1 src=$2 r=$3; shift 3
    [ -e "$T/$m/gmr/$r/metric_results/eth3d_pba.json" ] || $PY scripts/gmr_ba.py "$src" "$T/$m/gmr/$r" pts=1024 "refiner_ckpt=$FT/ark.pt" rounds=2 "$@" 2>&1 \
        | filt > "$L/${m}_$r.log"; echo "[w2b] $m $r done"; }
S=workspace/evaluation/DA3-SMALL
G DA3-SMALL $S w2_std "stages=4@2,4,4,2;4@2,4,4,2,1" $W2 loss_rounds=2,0.5
G DA3-SMALL $S w2_l05 "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" $W2 loss_rounds=0.5
G DA3-SMALL $S w2_full "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" loss_rounds=2,0.5
G DA3-SMALL $S w2_A "stages=4@4,A,4@2,4,4,2;4@2,4,4,2,1" $W2 loss_rounds=2,0.5
G DA3-SMALL $S w2_r3 "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 loss_rounds=2,0.5 rounds=3
G DA3-SMALL $T/DA3-SMALL/bp25 w2_bp "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" $W2 loss_rounds=2,0.5
$PY scripts/sba_sum.py $T/DA3-SMALL/gmr/{t_ark_raw,t_ark_raw_w2,w2_std,w2_l05,w2_full,w2_A,w2_r3,w2_bp,t_ark_dev} | tail -n 10
date
for m in DA3-BASE DA3-LARGE-1.1 dvlt; do
    G $m workspace/evaluation/$m w2 "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" $W2 loss_rounds=2,0.5
    G $m workspace/evaluation/$m r1 stages=4@2,4,4,2,1 rounds=1
done
$PY scripts/sba_sum.py $T/{DA3-BASE,DA3-LARGE-1.1,dvlt}/gmr/{w2,r1} | tail -n 7
G DA3-SMALL $S w2_ho "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" $W2 loss_rounds=2,0.5 subset=held-out
$PY scripts/sba_sum.py $T/DA3-SMALL/gmr/{w2_ho,t_ark_ho} | tail -n 3
date
