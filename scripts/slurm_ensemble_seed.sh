#!/bin/bash
# Second TTO seed (seed=1) of the held-out camera ensembles with equal weights (scripts/ensemble_init.py), to separate real gains from seed noise: singles S16, V12, L, G and the sets S16+L, V12+L, S16+V12+L,
# S16+V12, S16+G, V12+G, S16+L+G. Output: workspace/study/ensemble_heldout_s1.jsonl (no predictions saved).
# Usage: sbatch scripts/slurm_ensemble_seed.sh      (from the repository root)
#SBATCH --job-name=ens_seed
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
.venv/bin/python scripts/ensemble_init.py workspace/study/ensemble_heldout_s1.jsonl subset=heldout seed=1 singles=S16,V12,L,G ens=S16+L,V12+L,S16+V12+L,S16+V12,S16+G,V12+G,S16+L+G anchors= 2>&1 | grep -E "^\\[ens\\]|Error|Traceback" | cut -c1-400
echo "== done $(date)"
