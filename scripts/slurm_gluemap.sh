#!/bin/bash
# GLUEMAP (scripts/gluemap_run.py, env from scripts/setup_gluemap.sh) on benchmark pose scenes, then the pose metrics
# (scripts/colmap_score.py, main .venv). Resumable per scene: resubmit the same line after the 6 h limit.
# Usage: sbatch [--job-name=gluemap_<x>] scripts/slurm_gluemap.sh <datasets, comma-separated> [gluemap_run options]
#   e.g. sbatch --job-name=gluemap_spp scripts/slurm_gluemap.sh scannetpp
# Output: workspace/tto/gluemap/<model> (model=pi3 unless given): scenes/, metric_results/<ds>_pba.json, work/ (GLUEMAP's
# caches and sparse models), gluemap_<job>.log (its full output). knowledge: gluemap-baseline.
#SBATCH --job-name=gluemap
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/vc17/pr26rb00/jobs/gluemap/%x_%j.log
cd ~/TUM-practical-compact-3d-distillation
S=/scratch/vc17/pr26rb00
export TMPDIR=/tmp MAMBA_ROOT_PREFIX=$S/micromamba GLUEMAP_ENV=$S/envs/gluemap HF_HOME=$S/.cache/huggingface TORCH_HOME=$S/.cache/torch
eval "$($MAMBA_ROOT_PREFIX/bin/micromamba shell hook -s bash)"
micromamba activate $GLUEMAP_ENV
DS=$1; shift
M=$(printf '%s\n' "$@" | sed -n 's/^model=//p' | tail -1)
O=${GLUEMAP_OUT:-workspace/tto/gluemap/${M:-pi3}}
mkdir -p $O
echo "== $(hostname) gluemap $DS $* -> $O"; date
python scripts/gluemap_run.py workspace/evaluation/dvlt $O datasets=$DS "$@" 2>&1 | tee -a $O/gluemap_${SLURM_JOB_ID:-local}.log |
    grep --line-buffered "^\[gluemap\]\|Traceback\|Error\|CUDA out of memory"
micromamba deactivate
.venv/bin/python scripts/colmap_score.py $O
date
