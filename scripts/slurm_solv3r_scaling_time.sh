#!/bin/bash
# Forward time and peak memory of Solv3R against the number of views, all views (C = 16) vs keyframes (K = 48) + cached localisation (scripts/solv3r_scaling_time.py).
# Usage: sbatch scripts/slurm_solv3r_scaling_time.sh [key=value ...]    (from the repository root); resumable. Output: workspace/study/scaling_time.jsonl
#SBATCH --job-name=solv3r_scal
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_scaling_time.py ] || { echo "not in the repository root: $PWD"; exit 1; }
mkdir -p workspace/study
echo "== $(hostname) $(date)"
.venv/bin/python scripts/solv3r_scaling_time.py workspace/evaluation/dvlt workspace/study/scaling_time.jsonl "$@" 2>&1 | grep -E "^\[scaling\]|Error|Traceback" | cut -c1-240
echo "== done $(date)"
