#!/bin/bash
# Solv3R backbone at a lower input resolution + photometric TTO (scripts/solv3r_res_sweep.py), dev scenes, C = 8 and 16, scales 1.0 / 0.75 / 0.5.
# Usage: sbatch scripts/slurm_solv3r_res_sweep.sh [key=value ...]    (from the repository root); resumable. Output: workspace/study/res_sweep.jsonl
#SBATCH --job-name=solv3r_res
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_res_sweep.py ] || { echo "not in the repository root: $PWD"; exit 1; }
mkdir -p workspace/study
echo "== $(hostname) $(date)"
.venv/bin/python scripts/solv3r_res_sweep.py workspace/evaluation/dvlt workspace/study/res_sweep.jsonl "$@" 2>&1 | grep -E "^\[res\]|Error|Traceback" | cut -c1-260
echo "== done $(date)"
