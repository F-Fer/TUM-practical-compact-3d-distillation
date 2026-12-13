#!/bin/bash
# Keyframes + cached localisation for Solv3R (scripts/solv3r_keyframe.py), large dev scenes (7-Scenes, ScanNet++, DTU-64, ETH3D), baselines C = 8 / 16 on all views.
# Usage: sbatch scripts/slurm_solv3r_keyframe.sh [key=value ...]    (from the repository root); resumable. Output: workspace/study/keyframe.jsonl
#SBATCH --job-name=solv3r_key
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_keyframe.py ] || { echo "not in the repository root: $PWD"; exit 1; }
mkdir -p workspace/study
echo "== $(hostname) $(date)"
.venv/bin/python scripts/solv3r_keyframe.py workspace/evaluation/dvlt workspace/study/keyframe.jsonl "$@" 2>&1 | grep -E "^\[key\]|Error|Traceback" | cut -c1-280
echo "== done $(date)"
