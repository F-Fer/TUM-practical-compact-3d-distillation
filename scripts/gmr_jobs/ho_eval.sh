#!/bin/bash
# Held-out scoring of a GMR refiner (knowledge/ideas/guided-match-refinement.md, scale-up): per model, B′ + one round
# and W2 from the raw prediction (a cheap wide round + the full round), plus the match benchmark on held-out.
# Run as: sbatch --job-name=gmr_ho_<name> <options> --wrap "bash scripts/gmr_jobs/ho_eval.sh <name> [model ...]"
#   (models default DA3-SMALL; dirs workspace/tto/<model>/gmr/h_<name>_{bp,w2})
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
T=workspace/tto
FT=$T/DA3-SMALL/gmr/ft
L=$T/DA3-SMALL/gmr/logs
E=$T/DA3-SMALL/gmr/eval
name=$1; shift
models=${*:-DA3-SMALL}
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
echo "== $(hostname) held-out $name: $models"; date
st=$($PY -c "import torch; print(torch.load('$FT/$name.pt', map_location='cpu').get('cfg', {}).get('stages', '4@2,4,4,2,1'))")
# the refiner's own schedule in the full round; W2's cheap round always starts with the wide 4@4 stage
full=${st#4@4,}; bp=$full; cheap=4@4,4@2,4,4,2
# with the wide refiner (a merged checkpoint, stages w,...): the cheap round is its schedule without the 1/1 stage,
# the full round the same without w, and from B′ the whole schedule (as slurm_gmr_train.sh)
[ "${st%%,*}" = w ] && { full=${st#w,}; bp=$st; cheap=${st%,1}; }
W2="rounds=2 stages=$cheap;$full round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 loss_rounds=2,0.5"
for m in $models; do
    src=$m; [ $m = dvlt ] && src=dvlt
    $PY scripts/gmr_ba.py $T/$m/bp25 $T/$m/gmr/h_${name}_bp pts=1024 "stages=$bp" "refiner_ckpt=$FT/$name.pt" subset=held-out save=0 2>&1 | filt > $L/${m}_h_${name}_bp.log
    $PY scripts/gmr_ba.py workspace/evaluation/$src $T/$m/gmr/h_${name}_w2 pts=1024 $W2 "refiner_ckpt=$FT/$name.pt" subset=held-out 2>&1 | filt > $L/${m}_h_${name}_w2.log
    $PY scripts/sba_sum.py $T/$m/gmr/h_${name}_bp $T/$m/gmr/h_${name}_w2 | tail -n 2 | sed "s/^/$m /"
done
[ -e $E/ho_$name.json ] || $PY scripts/gmr_eval.py $E/ho_$name.json "refiner_ckpt=$FT/$name.pt" "stages=$bp" subset=held-out \
    "states=S_raw=workspace/evaluation/DA3-SMALL,S_bp=$T/DA3-SMALL/bp25" 2>&1 | filt > $L/eval_ho_$name.log
grep -A 3 "captured / false_keep" $L/eval_ho_$name.log
date
