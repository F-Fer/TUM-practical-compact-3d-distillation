#!/bin/bash
# Keyframes + cached localisation, larger K and more cached calls (scripts/solv3r_keyframe.py).
# Stage 1: dev sweep of K / C1 / C2 on the 12 large dev scenes (selection only). Stage 2: held-out large scenes for three configs FIXED IN ADVANCE (48:16:8, 40:16:16, 64:16:8);
# say in the write-up that three held-out configs were tried.
# Usage: sbatch scripts/slurm_solv3r_keyframe_sweep.sh      (from the repository root). Output: workspace/study/keyframe_dev2.jsonl, keyframe_heldout2.jsonl
#SBATCH --job-name=solv3r_keysw
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_keyframe.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
mkdir -p workspace/study
echo "== $(hostname) $(date)"
echo "== stage 1: dev sweep"
$PY scripts/solv3r_keyframe.py workspace/evaluation/dvlt workspace/study/keyframe_dev2.jsonl configs=32:16:16,40:16:8,40:16:16,48:16:16,64:16:8,40:12:12,48:12:12 2>&1 | grep -E "^\[key\]|Error|Traceback" | cut -c1-240
echo "== stage 2: held-out, pre-registered configs"
$PY scripts/solv3r_keyframe.py workspace/evaluation/dvlt workspace/study/keyframe_heldout2.jsonl subset=heldout configs=48:16:8,40:16:16,64:16:8 2>&1 | grep -E "^\[key\]|Error|Traceback" | cut -c1-240
echo "== done $(date)"
