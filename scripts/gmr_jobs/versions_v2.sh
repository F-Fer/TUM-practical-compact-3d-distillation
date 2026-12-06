#!/bin/bash
# The wide family of GMR versions (2026-12-06), the versions of DA3-SMALL (DéjàView keeps versions_k.sh: its dev ranks
# the one-round family first, and on its benchmark the wide turbo lost HiRoom 82.8 -> 71.9), on all 81 benchmark pose
# scenes, pose (saved predictions) + recon F1.
# The first choice (versions_k.sh: one 3-stage round without the 1/4-resolution stage) was tuned on DéjàView dev only and
# lost 8-14 AUC@3 on DA3-SMALL's benchmark against W2; DA3-SMALL dev (gmr_jobs/dev/small.txt) showed that the wide
# stage (refiner 4 at 1/4 resolution first) is what SMALL's larger errors need, at the same time on DéjàView.
# All with the camera model (radial=2 refine_pp=1) and refiner d3 (preset=turbo sets it); dev AUC@3 / AUC@1 (DéjàView)
# and AUC@3 / AUC@30 (DA3-SMALL), TTO s:
#   v_wide288_e2  turbo:   one round 288x384, stages 4@4,4@2,4,2, every 2nd frame a source  68.8 / 47.0, 56.0 / 72.5, 0.95 s
#   v_wide288     fast:    the same with every frame a source                               69.7 / 51.3, 57.8 / 74.0, 1.76 s
#   v_lite384     base:    W2-lite: the wide round at 240x320, then 4@2,4,2 at 384x512       69.6 / 54.9, 60.8 / 75.9, 4.26 s
#   k_w2          precise: W2 (versions_k.sh)                                               69.8 / 56.0, 60.4 / 75.3, 10.5 s
# Usage: bash versions_v2.sh <model> [names ...]   (default: the three above; F1 unless SKIP_F1=1)
# Run as: sbatch --job-name=gmrv_v2 --partition=rtx_5090 --gres=gpu:1 --cpus-per-task=16 --mem=48G --time=06:00:00 \
#   --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log --wrap "bash scripts/gmr_jobs/versions_v2.sh <model>"
cd ~/TUM-practical-compact-3d-distillation
K="radial=2 refine_pp=1"
WIDE="preset=turbo res=288x384 stages=4@4,4@2,4,2 pts=512"
LITE="preset=turbo rounds=2 stages=4@4,4@2,4,2;4@2,4,2 round_nbr=6,6 round_pts=512,512 round_iters=15,15 loss_rounds=2,0.5"
m=$1; shift
names=${*:-v_wide288_e2 v_wide288 v_lite384}
for n in $names; do
    case $n in
        v_wide288_e2) bash scripts/gmr_jobs/versions_all.sh $m $n $WIDE src_every=2 $K ;;
        v_wide288) bash scripts/gmr_jobs/versions_all.sh $m $n $WIDE $K ;;
        v_lite384) bash scripts/gmr_jobs/versions_all.sh $m $n $LITE round_res=240x320,384x512 $K ;;
        # camera-model ablation of base (pose only): no second coefficient / principal point, and k2 without the principal point
        v_lite384_nok) SKIP_F1=1 bash scripts/gmr_jobs/versions_all.sh $m $n $LITE round_res=240x320,384x512 ;;
        v_lite384_k2) SKIP_F1=1 bash scripts/gmr_jobs/versions_all.sh $m $n $LITE round_res=240x320,384x512 radial=2 ;;
        *) echo "unknown version $n" ;;
    esac
done
