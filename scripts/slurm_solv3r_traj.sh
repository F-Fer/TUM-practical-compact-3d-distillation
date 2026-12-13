#!/bin/bash
# Trajectory diagnostic of the Solv3R calls (scripts/solv3r_traj_diag.py): averaging, rank of the jump, per-scene momentum, on the dev scenes.
# Usage: sbatch scripts/slurm_solv3r_traj.sh [key=value ...]      (from the repository root); resumable. Output: workspace/study/traj_<datasets>.jsonl
#SBATCH --job-name=solv3r_traj
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_traj_diag.py ] || { echo "not in the repository root: $PWD"; exit 1; }
mkdir -p workspace/study
echo "== $(hostname) $(date)"
.venv/bin/python scripts/solv3r_traj_diag.py workspace/evaluation/dvlt workspace/study/traj_dev.jsonl datasets=hiroom,dtu64,eth3d "$@" 2>&1 | grep -E "^\[traj\]|Error|Traceback" | cut -c1-240
echo "== done $(date)"
