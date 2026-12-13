#!/bin/bash
# Multi-model initialisation of the photometric TTO (scripts/ensemble_init.py), dev scenes; resumable. Output: workspace/study/ensemble_init.jsonl
# Usage: sbatch scripts/slurm_ensemble_init.sh [key=value ...]    (from the repository root)
#SBATCH --job-name=ens_init
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/ensemble_init.py ] || { echo "not in the repository root: $PWD"; exit 1; }
mkdir -p workspace/study
echo "== $(hostname) $(date)"
.venv/bin/python scripts/ensemble_init.py workspace/study/ensemble_init.jsonl "$@" 2>&1 | grep -E "^\[ens\]|Error|Traceback" | cut -c1-400
echo "== done $(date)"
