#!/bin/bash
# Does DA3-SMALL need the coarse first round, or only a second warp? (2026-12-14; knowledge: guided-match-refinement)
# base_wide = round 1 at 240x320 with a 2 px Cauchy and stages 4@4,4@2,4,2, round 2 at 384x512 with 0.5 px and 4@2,4,2
# (75.3 +- 0.5 AUC@3, 3 seeds). Variants, same budget (6 nbr, 512 pts, 15 iters per round), 81 scenes, seeds 0-2:
#   A  = two 384x512 rounds, base_wide's stages, 0.5 px in both     (resolution of round 1 only)
#   B  = A with 2 px in round 1                                     (A + the wide loss)
#   C  = two 384x512 rounds, DéjàView's stages 4@2,4,2 in both, 0.5 px (the one-round family, iterated)
# Seed 0 saved (F1 later with versions_f1.sh if worth it), seeds 1 / 2 pose only.
# Run as: sbatch --job-name=gmr_rounds --partition=rtx_5090 --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=06:00:00 \
#   --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log scripts/gmr_jobs/rounds.sh
cd ~/TUM-practical-compact-3d-distillation
V="bash scripts/gmr_jobs/versions_all.sh"
export SKIP_F1=1
R="version=base_wide round_res=384x512,384x512"
A="$R loss_rounds=0.5,0.5"
B="$R loss_rounds=2,0.5"
C="$R loss_rounds=0.5,0.5 stages=4@2,4,2;4@2,4,2"
echo "== $(hostname) rounds"; date
for s in 0 1 2; do
    sfx=$([ $s = 0 ] && echo "" || echo "_s$s"); sv=$([ $s = 0 ] && echo 1 || echo 0)
    $V DA3-SMALL r2_A$sfx $A seed=$s save=$sv
    $V DA3-SMALL r2_B$sfx $B seed=$s save=$sv
    $V DA3-SMALL r2_C$sfx $C seed=$s save=$sv
done
date
