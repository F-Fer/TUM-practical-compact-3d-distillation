#!/bin/bash
# The GMR versions chosen on the dev set (2026-12-05, all with the camera model radial=2 refine_pp=1), pose on all 81
# benchmark scenes with saved predictions (F1 later: versions_all.sh with the runs present only scores them):
#   k_e2s3_288  every 2nd frame a source, 288x384, stages 4@2,4,2, 512 points  (dev DéjàView 69.0 / AUC@1 48.7, 0.90 s)
#   k_m288      every frame a source, 288x384, stages 4@2,4,2, 512 points       (69.7 / 51.5, 1.66 s)
#   k_m384      as k_m288 at 384x512                                           (69.8 / 54.2, 2.88 s)
#   k_w2        W2 (refiner d3) + the camera model                             (69.8 / 56.0, 11.0 s)
# Run as: sbatch --job-name=gmrv_all <options> --wrap "bash scripts/gmr_jobs/versions_k.sh <model> ..."
cd ~/TUM-practical-compact-3d-distillation
K="radial=2 refine_pp=1"
W2="pts=1024 rounds=2 refiner_ckpt=workspace/tto/DA3-SMALL/gmr/ft/d3.pt stages=4@4,4@2,4,4,2;4@2,4,4,2,1 round_res=240x320,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25 loss_rounds=2,0.5"
for m in "$@"; do
    SKIP_F1=1 bash scripts/gmr_jobs/versions_all.sh $m k_e2s3_288 preset=turbo res=288x384 stages=4@2,4,2 pts=512 src_every=2 $K
    SKIP_F1=1 bash scripts/gmr_jobs/versions_all.sh $m k_m288 preset=turbo res=288x384 stages=4@2,4,2 pts=512 $K
    SKIP_F1=1 bash scripts/gmr_jobs/versions_all.sh $m k_m384 preset=turbo res=384x512 stages=4@2,4,2 pts=512 $K
    SKIP_F1=1 bash scripts/gmr_jobs/versions_all.sh $m k_w2 $W2 $K
done
