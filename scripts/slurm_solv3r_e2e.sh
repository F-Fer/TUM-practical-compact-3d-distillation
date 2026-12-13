#!/bin/bash
# End-to-end time from disk, baseline vs ours (scripts/solv3r_e2e.py), held-out large-scene datasets.
# Usage: sbatch scripts/slurm_solv3r_e2e.sh [key=value ...]    (from the repository root); resumable. Output: workspace/study/e2e.jsonl
#SBATCH --job-name=solv3r_e2e
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_e2e.py ] || { echo "not in the repository root: $PWD"; exit 1; }
mkdir -p workspace/study
echo "== $(hostname) $(date)"
.venv/bin/python scripts/solv3r_e2e.py workspace/evaluation/dvlt workspace/study/e2e.jsonl "$@" 2>&1 | grep -E "^\[e2e\]|Error|Traceback" | cut -c1-260
echo "== done $(date)"
