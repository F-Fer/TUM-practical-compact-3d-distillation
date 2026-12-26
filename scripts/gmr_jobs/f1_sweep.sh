#!/bin/bash
# F1 threshold sweep + camera / depth oracles on saved predictions (phase 1, step 2; CPU only).
# Part A: variant=ours on the Solv3R runs (start, photometric TTO, GMR versions) and two DéjàView references.
# Part B: GT cameras + our depth (gtcam), GT cameras + GT depth (gtall).  Part C: our cameras + GT depth (gtdepth).
#   sbatch --gres=gpu:0 --cpus-per-task=8 --mem=32G --time=06:00:00 -o $SCRATCH/jobs/gmr/f1sweep_%x_%j.log \
#          -J A scripts/gmr_jobs/f1_sweep.sh A        (B, C alike)
# Table: .venv/bin/python scripts/f1_sweep.py --table <run>[:variant] ...
cd ~/TUM-practical-compact-3d-distillation
export CUDA_VISIBLE_DEVICES="" TMPDIR=/tmp
S=workspace/evaluation/solv3r_C16
G=workspace/tto/solv3r_C16/gmrv_all
sweep() { echo "== $1 $2"; .venv/bin/python scripts/f1_sweep.py "$1" variant=$2 2>&1 | grep -E "^\[sweep\]|Error|Traceback|assert"; }
case $1 in
  A) for r in $S ${S}_pba $G/r_turbo $G/r_fast $G/r_base $G/r_precise workspace/tto/dvlt/gmrv_all/s_dg8 \
              workspace/tto/dvlt/roma/turbo_q8k; do sweep $r ours; done ;;
  B) sweep $S gtcam; sweep $G/r_base gtcam; sweep $S gtall ;;
  C) sweep $S gtdepth; sweep $G/r_base gtdepth ;;
esac
