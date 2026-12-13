#!/bin/bash
# Optimal (generalised least squares) camera-averaging weights estimated on the DEV scenes (scripts/ensemble_weights.py) and tested on the HELD-OUT scenes: pose after the photometric TTO of
# equal-weight (S16+L) and weighted (S16+L~) camera ensembles of the same members (scripts/ensemble_init.py); the held-out S16 is computed live. Output: workspace/study/ens_weights.json,
# ensemble_weighted_heldout.jsonl; no predictions are saved.
# Usage: sbatch scripts/slurm_ensemble_weights.sh      (from the repository root)
#SBATCH --job-name=ens_w
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/ensemble_weights.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
mkdir -p workspace/study
echo "== $(hostname) $(date)"
echo "== weights from the dev scenes"
$PY scripts/ensemble_weights.py workspace/study/ens_weights.json 2>&1 | grep -E "^\[w\]|Error|Traceback" | cut -c1-300
echo "== held-out pose, equal vs weighted"
$PY scripts/ensemble_init.py workspace/study/ensemble_weighted_heldout.jsonl subset=heldout singles=S16,V12,L,G \
  ens=S16+L,S16+L~,S16+V12,S16+V12~,S16+G,S16+G~,V12+L,V12+L~,V12+G,V12+G~,L+G,L+G~,S16+V12+L,S16+V12+L~,S16+L+G,S16+L+G~,V12+L+G,V12+L+G~,S16+V12+L+G,S16+V12+L+G~ anchors= 2>&1 | grep -E "^\[ens\]|Error|Traceback" | cut -c1-400
echo "== done $(date)"
