#!/bin/bash
# The GMR versions after the one-recipe revision of 2026-12-13 (gmr_ba.py VERSIONS: depth grid by default, precise =
# base + budget), all 81 pose scenes; knowledge: guided-match-refinement ("Answer after the one recipe"). Before = the runs of
# 2026-12-06 (k_*, v_*), the DéjàView base after = s_dg8, the DéjàView precise seeds 1 / 2 = s_b1big_s1 / _s2 (one-round
# versions: the depth grid leaves the pose unchanged).
# Parts: DV  = DéjàView turbo / fast / precise, seed 0, saved for F1;
#        SM  = DA3-SMALL seed 0, saved: all four wide versions + p1w (one wide round at 384x512 with precise's budget:
#              can a weak start do without the coarse round?);
#        SMS = DA3-SMALL seeds 1 / 2, pose only: base_wide, precise_wide, p1w and the old base_wide / w2 for the noise.
# F1 afterwards with versions_f1.sh (CPU job).
# Run as: sbatch --job-name=gmr_recipe --partition=rtx_5090 --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=06:00:00 \
#   --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log scripts/gmr_jobs/recipe.sh <DV | SM | SMS>
cd ~/TUM-practical-compact-3d-distillation
V="bash scripts/gmr_jobs/versions_all.sh"
export SKIP_F1=1
P1W="version=fast_wide res=384x512 nbr=10 pts=1024 iters=25"
echo "== $(hostname) recipe $1"; date
case $1 in
DV)
    for v in turbo fast precise; do $V dvlt r_$v version=$v; done
    ;;
SM)
    for v in turbo_wide fast_wide base_wide precise_wide; do $V DA3-SMALL r_$v version=$v; done
    $V DA3-SMALL r_p1w $P1W
    ;;
SMS)
    for s in 1 2; do
        $V DA3-SMALL r_base_wide_s$s version=base_wide seed=$s save=0
        $V DA3-SMALL r_precise_wide_s$s version=precise_wide seed=$s save=0
        $V DA3-SMALL r_p1w_s$s $P1W seed=$s save=0
        $V DA3-SMALL v_lite384_s$s version=base_wide depth_fit=frame seed=$s save=0
        $V DA3-SMALL k_w2_s$s version=w2 depth_fit=frame seed=$s save=0
    done
    ;;
esac
date
