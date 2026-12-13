#!/bin/bash
# Second TTO seed of the held-out keyframe result (scripts/solv3r_keyframe.py seed=1): 48:16:8 against full C = 8 / 16 on the held-out large scenes, same scenes as keyframe_heldout2.jsonl.
# Usage: sbatch scripts/slurm_solv3r_keyframe_seed.sh [seed]      (from the repository root). Output: workspace/study/keyframe_heldout_s<seed>.jsonl
#SBATCH --job-name=solv3r_keyseed
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_keyframe.py ] || { echo "not in the repository root: $PWD"; exit 1; }
seed=${1:-1}
mkdir -p workspace/study
echo "== $(hostname) $(date) seed $seed"
.venv/bin/python scripts/solv3r_keyframe.py workspace/evaluation/dvlt workspace/study/keyframe_heldout_s$seed.jsonl subset=heldout datasets=7scenes,scannetpp,dtu64,eth3d configs=48:16:8 seed=$seed 2>&1 | grep -E "^\[key\]|Error|Traceback" | cut -c1-240
echo "== done $(date)"
