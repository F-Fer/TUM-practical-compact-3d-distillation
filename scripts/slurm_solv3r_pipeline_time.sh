#!/bin/bash
# Stage timing of Solv3R + photometric TTO with images re-read from disk vs kept in memory (scripts/solv3r_pipeline_time.py), dev scenes, C = 8 and 16.
# Usage: sbatch scripts/slurm_solv3r_pipeline_time.sh [key=value ...]    (from the repository root); resumable. Output: workspace/study/pipeline_time.jsonl
#SBATCH --job-name=solv3r_pipe
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_pipeline_time.py ] || { echo "not in the repository root: $PWD"; exit 1; }
mkdir -p workspace/study
echo "== $(hostname) $(date)"
.venv/bin/python scripts/solv3r_pipeline_time.py workspace/evaluation/dvlt workspace/study/pipeline_time.jsonl "$@" 2>&1 | grep -E "^\[pipe\]|Error|Traceback" | cut -c1-260
echo "== done $(date)"
