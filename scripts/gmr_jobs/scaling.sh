#!/bin/bash
# One scaling recipe for the GMR versions (DéjàView, all 81 pose scenes; knowledge: guided-match-refinement, "precise
# vs base"). The diagnosis of 2026-12-11 showed precise's 240x320 first round hurts HiRoom while its bigger 384x512
# round (10 neighbours, 1024 points, 25 iterations) gives +2.8 AUC@1 on ScanNet++ / ETH3D. Candidates for a precise
# that only adds budget on top of base (base = one round at 384x512, nbr 6, 512 points, 15 iterations, stages 4@2,4,2):
#   b1big: base's single round with precise's budget (nbr 10, 1024 points, 25 iterations)
#   b2s:   base, then a second round with the same stages and precise's budget
#   b2p:   base, then precise's own second round (stages 4@2,4,4,2,1)
# plus the depth-grid fit to the BA points for F1 (part DEPTH: base with depth_fit=grid:4 / grid:8; pose = base).
# Usage: bash scaling.sh <part: A | B | DEPTH>   (A = seed 0 of the three, saved for F1; B = seeds 1 and 2, pose only)
# Run as: sbatch --job-name=gmr_scale --partition=rtx_5090 --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=06:00:00 \
#   --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log scripts/gmr_jobs/scaling.sh A
cd ~/TUM-practical-compact-3d-distillation
V=scripts/gmr_jobs/versions_all.sh
B1BIG="version=base nbr=10 pts=1024 iters=25"
R2="version=base rounds=2 round_res=384x512,384x512 round_nbr=6,10 round_pts=512,1024 round_iters=15,25"
B2S="$R2"
B2P="$R2 stages=4@2,4,2;4@2,4,4,2,1"
echo "== $(hostname) scaling $1"; nvidia-smi --query-gpu=name --format=csv,noheader; date
case $1 in
A)
    SKIP_F1=1 bash $V dvlt s_b1big $B1BIG
    SKIP_F1=1 bash $V dvlt s_b2s $B2S
    SKIP_F1=1 bash $V dvlt s_b2p $B2P
    ;;
B)
    for s in 1 2; do
        SKIP_F1=1 bash $V dvlt s_b1big_s$s $B1BIG seed=$s save=0
        SKIP_F1=1 bash $V dvlt s_b2s_s$s $B2S seed=$s save=0
        SKIP_F1=1 bash $V dvlt s_b2p_s$s $B2P seed=$s save=0
    done
    ;;
DEPTH)
    SKIP_F1=1 bash $V dvlt s_dg4 version=base depth_fit=grid:4
    SKIP_F1=1 bash $V dvlt s_dg8 version=base depth_fit=grid:8
    ;;
esac
date
