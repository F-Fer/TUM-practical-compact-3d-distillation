#!/bin/bash
# Shortcut distillation of the Solv3R calls (scripts/solv3r_shortcut.py): train on the non-dev scenes (self-supervised), evaluate on the dev scenes.
# Usage: sbatch scripts/slurm_solv3r_shortcut.sh <tag> [key=value ...]     (from the repository root). Output: workspace/study/shortcut_<tag>.{pt,jsonl}
#SBATCH --job-name=solv3r_short
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_shortcut.py ] || { echo "not in the repository root: $PWD"; exit 1; }
tag=$1; shift
mkdir -p workspace/study
echo "== $(hostname) $(date)"
.venv/bin/python scripts/solv3r_shortcut.py workspace/evaluation/dvlt workspace/study/shortcut_$tag "$@" 2>&1 | grep -E "^\[shortcut|Error|Traceback|error" | cut -c1-240
echo "== done $(date)"
