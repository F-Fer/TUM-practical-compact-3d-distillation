#!/bin/bash
# GMR presets (gmr_ba.py preset=turbo|fast|base|precise), smoke test on 3 held-out benchmark scenes from DéjàView raw:
# (1) regression: W2 as in dvlt/gmr/h_d3_w2 after the per-round feature change (references: HiRoom
#     20241230/828769/cam_sampled_11 0.9826, ScanNet++ 286b55a2bf 0.9312, ETH3D facade 0.9805 AUC@3; BA is not
#     bit-identical on the GPU); (2) every preset runs, its time and peak memory (precise: 768 x 1024 on 1280 px images).
# Run as: sbatch --job-name=gmr_psmoke <options> --wrap "bash scripts/gmr_jobs/preset_smoke.sh"
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
G=workspace/tto/dvlt/gmr/smoke
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
S="datasets=hiroom,scannetpp,eth3d scenes=20241230/828769/cam_sampled_11,286b55a2bf,facade subset=all save=0"
echo "== $(hostname) preset smoke"; date
$PY scripts/gmr_ba.py workspace/evaluation/dvlt $G/w2 $S pts=1024 rounds=2 refiner_ckpt=workspace/tto/DA3-SMALL/gmr/ft/d3.pt \
  "stages=4@4,4@2,4,4,2;4@2,4,4,2,1" round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 \
  loss_rounds=2,0.5 2>&1 | filt
for p in turbo fast base precise; do
  $PY scripts/gmr_ba.py workspace/evaluation/dvlt $G/$p $S preset=$p 2>&1 | filt
done
$PY scripts/sba_sum.py $G/w2 $G/turbo $G/fast $G/base $G/precise
date
