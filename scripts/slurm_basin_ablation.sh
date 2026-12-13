#!/bin/bash
# What sets the ~5 degree basin of the photometric TTO? Recovery curve (tto_init_error.py, 22 dev scenes, 2 seeds) for variants of the TTO on one model.
# Usage: sbatch scripts/slurm_basin_ablation.sh <model> <variant> [variant ...]   variants: base nodepth prior10 coarse16 long100 lmcoarse
#   base      defaults, iters=25                       nodepth  depth fixed (pose + focal only)
#   prior10   w_prior=10: depth cannot bend            coarse16 an extra coarser blur level (sigma 16)
#   long100   iters=100 (more Adam steps)              lmcoarse LM also on the blur levels 2 and 3
# Output: workspace/study/basin_<model>_<variant>.jsonl (same format as init_<model>.jsonl)
#SBATCH --job-name=basin
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PY=${PY:-.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
model=$1; shift
case $model in solv3r_C*) src=workspace/time5090/$model ;; *) src=workspace/evaluation/$model ;; esac
mkdir -p workspace/study
for v in "$@"; do
  case $v in
    base) o="iters=25" ;;
    nodepth) o="iters=25 depth_grid=0" ;;
    prior10) o="iters=25 w_prior=10" ;;
    coarse16) o="iters=25 levels=16,8,4,2,1" ;;
    long100) o="iters=100" ;;
    lmcoarse) o="iters=25 lm_levels=2,3,4" ;;
    *) echo "unknown variant $v"; continue ;;
  esac
  echo "== $model $v ($o) $(date)"
  $PY scripts/tto_init_error.py $src workspace/study/basin_${model}_$v.jsonl angles=0,5,10,20 seeds=2 "opts=$o" 2>&1 | grep -E "FAILED|Error|Traceback" | cut -c1-200
done
echo "== done $(date)"
