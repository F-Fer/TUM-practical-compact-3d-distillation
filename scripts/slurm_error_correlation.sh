#!/bin/bash
# Error correlation of the models' camera predictions (scripts/error_correlation.py): dev scenes with all saved models, and held-out scenes with the models that have saved predictions there (V12, V8, L, G, B, S).
# CPU work on saved extrinsics; the job takes a GPU node only because that is what the partition offers. Output: workspace/study/error_correlation_{dev,heldout}.json
#SBATCH --job-name=err_corr
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/error_correlation.py ] || { echo "not in the repository root: $PWD"; exit 1; }
mkdir -p workspace/study
echo "== $(hostname) $(date)"
.venv/bin/python scripts/error_correlation.py workspace/study/error_correlation_dev.json subset=dev 2>&1 | grep -E "^\[corr\]|Error|Traceback" | cut -c1-300
echo "== held-out"
.venv/bin/python scripts/error_correlation.py workspace/study/error_correlation_heldout.json subset=heldout models=V12,V8,L,G,B,S 2>&1 | grep -E "^\[corr\]|Error|Traceback" | cut -c1-300
echo "== done $(date)"
