#!/bin/bash
# Relative-pose error correlation and ensemble accuracy (scripts/error_relative.py), dev and held-out. CPU work on saved extrinsics. Output: workspace/study/error_relative_{dev,heldout}.json
#SBATCH --job-name=err_rel
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/error_relative.py ] || { echo "not in the repository root: $PWD"; exit 1; }
mkdir -p workspace/study
echo "== $(hostname) $(date)"
.venv/bin/python scripts/error_relative.py workspace/study/error_relative_dev.json subset=dev 2>&1 | grep -E "^\[rel\]|Error|Traceback" | cut -c1-300
echo "== held-out"
.venv/bin/python scripts/error_relative.py workspace/study/error_relative_heldout.json subset=heldout models=V12,V8,L,G,B,S 2>&1 | grep -E "^\[rel\]|Error|Traceback" | cut -c1-300
echo "== done $(date)"
