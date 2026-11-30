#!/bin/bash
# Feed-forward states of GMR training windows (scripts/gmr_states.py), one shard per job; resumable (rerun the same
# line until the log says all windows are done).
# Usage: sbatch scripts/slurm_gmr_states.sh <shard i/n> <name=window root> ... [-- gmr_states options]
#   e.g. sbatch scripts/slurm_gmr_states.sh 0/2 arkit=/cluster/vc17/pr26rb00/gmr_data/arkit
#SBATCH --job-name=gmr_states
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log
set -uo pipefail
cd ~/TUM-practical-compact-3d-distillation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
shard=$1; shift
echo "== $(hostname) shard $shard: $*"; date
.venv/bin/python scripts/gmr_states.py workspace/gmr_data/states "$@" --shard "$shard" --hours 5.6 2>&1 \
    | grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"
date
