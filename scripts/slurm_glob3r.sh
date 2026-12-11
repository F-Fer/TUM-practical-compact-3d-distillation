#!/bin/bash
# Glob3R (scripts/glob3r_run.py) on benchmark datasets, then its pose scores (scripts/colmap_score.py: metric_results/
# <ds>_pba.json). Resumable: finished scenes are skipped, so a job that hits the 6 h limit is continued by the same
# command. Recon F1 afterwards on a CPU job: scripts/slurm_glob3r_f1.sh.
# Usage: sbatch [--dependency=afterany:<id>] scripts/slurm_glob3r.sh <run name> <datasets> [glob3r_run.py options]
#   e.g. sbatch scripts/slurm_glob3r.sh default hiroom,7scenes,dtu64,eth3d
# Output: workspace/tto/glob3r/<run name>. knowledge: glob3r-baseline.
#SBATCH --job-name=glob3r
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=58G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/vc17/pr26rb00/jobs/glob3r/%x_%j.log
cd ~/TUM-practical-compact-3d-distillation
RUN=$1; DS=$2; shift 2
D=workspace/tto/glob3r/$RUN
echo "== $(hostname) glob3r $RUN $DS $*"; nvidia-smi --query-gpu=name --format=csv,noheader; date
(source scripts/glob3r_env.sh && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp &&
 $GLOB3R_ENV/bin/python scripts/glob3r_run.py workspace/evaluation/dvlt $D datasets=$DS "$@") 2>&1 |
    grep --line-buffered -v -i -E "it/s\]|s/it\]"
# the main .venv (torch with its own CUDA libraries: no conda paths)
/usr/bin/env -u LD_LIBRARY_PATH .venv/bin/python scripts/colmap_score.py $D
date
