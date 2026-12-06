#!/bin/bash
# Train a GMR refiner with scripts/gmr_train2.py (resumes from its checkpoint, stops after 5.5 h: resubmit the same
# line), then score it: the match benchmark on dev (scripts/gmr_eval.py) and DA3-SMALL dev from B′ (one round) and
# W2 from the raw prediction (scripts/gmr_ba.py). knowledge/ideas/guided-match-refinement.md.
# Usage: sbatch --job-name=gmr_<name> scripts/slurm_gmr_train.sh <name> [gmr_train2 overrides]
#   e.g. sbatch --job-name=gmr_d1 scripts/slurm_gmr_train.sh d1 data=arkit:1 steps=20000 sources=4
#   A merged checkpoint (gmr_wide.py merge <refiners.pt> <wide.pt> ft/<name>.pt) is scored without training.
#SBATCH --job-name=gmr_train
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log
set -uo pipefail
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=/tmp  # DataLoader workers: a temp dir on NFS fails to clean up at exit (EBUSY on .nfs files)
T=workspace/tto
FT=$T/DA3-SMALL/gmr/ft
L=$T/DA3-SMALL/gmr/logs
E=$T/DA3-SMALL/gmr/eval
name=$1; shift
mkdir -p "$FT" "$L" "$E"
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
echo "== $(hostname) $name $*"; date; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
# a checkpoint made by gmr_wide.py merge (cfg "merged") is only scored
merged=$($PY -c "import os, torch; p = '$FT/$name.pt'; print(int(os.path.exists(p) and 'merged' in torch.load(p, map_location='cpu').get('cfg', {})))")
if [ "$merged" = 1 ]; then
    echo "[train] $name is a merged checkpoint: scoring only"
else
    $PY scripts/gmr_train2.py "$FT/$name.pt" hours=5.3 eval_every=2000 "$@" 2>&1 | filt >> "$L/train2_$name.log"
    tail -n 3 "$L/train2_$name.log"
    steps=$($PY -c "import torch; c = torch.load('$FT/$name.pt', map_location='cpu'); print(c['step'], c['cfg']['steps'])")
    echo "[train] $name at step $steps"; date
    set -- $steps
    [ "$1" -lt "$2" ] && { echo "[train] not finished: resubmit"; exit 0; }
fi
stages=$($PY -c "import torch; print(torch.load('$FT/$name.pt', map_location='cpu')['cfg']['stages'])")
# a wide refiner trained alone (stages=w) is merged into a refiner checkpoint before it is scored (gmr_wide.py merge)
[ "$stages" = w ] && { echo "[train] wide refiner only: merge it with gmr_wide.py merge, then score"; exit 0; }
[ -e "$E/dev_$name.json" ] || $PY scripts/gmr_eval.py "$E/dev_$name.json" "refiner_ckpt=$FT/$name.pt" "stages=$stages" 2>&1 | filt > "$L/eval_dev_$name.log"
tail -n 12 "$L/eval_dev_$name.log"
# from B′ (one round) and W2 from the raw prediction (a cheap wide round + the full round; knowledge: W2). With the wide
# refiner (stages w,...) W2's cheap round is its own schedule without the 1/1 stage, the full round the same without w,
# and one round from the raw prediction is scored as well (raw).
W2="rounds=2 stages=4@4,4@2,4,4,2;$stages round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 loss_rounds=2,0.5"
srcs="bp25 w2"
if [ "${stages%%,*}" = w ]; then
    W2="rounds=2 stages=${stages%,1};${stages#w,} round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 loss_rounds=2,0.5"
    srcs="raw w2 bp25"
fi
for src in $srcs; do
    # predictions are kept only for W2 (the start of a photometric BA at the end, gmr_jobs/w2p.sh): 1.5 GB per dev run
    s=$T/DA3-SMALL/bp25; opts="stages=$stages save=0"
    [ $src = w2 ] && { s=workspace/evaluation/DA3-SMALL; opts=$W2; }
    [ $src = raw ] && s=workspace/evaluation/DA3-SMALL
    $PY scripts/gmr_ba.py "$s" "$T/DA3-SMALL/gmr/t_${name}_$src" pts=1024 $opts "refiner_ckpt=$FT/$name.pt" 2>&1 \
        | filt > "$L/DA3-SMALL_t_${name}_$src.log"
    echo "[train] t_${name}_$src: $(grep -c '^\[gmr\]' "$L/DA3-SMALL_t_${name}_$src.log") scenes"
done
.venv/bin/python scripts/sba_sum.py $(for src in $srcs; do echo "$T/DA3-SMALL/gmr/t_${name}_$src"; done) 2>/dev/null | tail -n 5
date
