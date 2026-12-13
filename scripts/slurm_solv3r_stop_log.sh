#!/bin/bash
# Early-stopping study of Solv3R: signals and pose error after each of 100 calls on all 81 benchmark scenes (22 dev first), scripts/solv3r_stop_log.py
# Usage: sbatch scripts/slurm_solv3r_stop_log.sh      (from the repository root); resumable. Output: workspace/study/stop_log.jsonl
#SBATCH --job-name=solv3r_stop
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_stop_log.py ] || { echo "not in the repository root: $PWD"; exit 1; }
mkdir -p workspace/study
echo "== $(hostname) $(date)"
.venv/bin/python scripts/solv3r_stop_log.py workspace/evaluation/dvlt workspace/study/stop_log.jsonl 2>&1 | grep -E "^\[stop\]|Error|Traceback" | cut -c1-220
echo "== done $(date)"
