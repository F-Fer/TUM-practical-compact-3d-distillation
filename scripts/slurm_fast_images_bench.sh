#!/bin/bash
# Threaded vs sequential image loading (scripts/fast_images_bench.py), dev scenes of all datasets. CPU work; the job takes a GPU node only because that is what the partition offers.
# Usage: sbatch scripts/slurm_fast_images_bench.sh        (from the repository root). Output: workspace/study/fast_images.jsonl
#SBATCH --job-name=fast_images
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/fast_images_bench.py ] || { echo "not in the repository root: $PWD"; exit 1; }
mkdir -p workspace/study
echo "== $(hostname) $(date) cpus ${SLURM_CPUS_PER_TASK:-?}"
.venv/bin/python scripts/fast_images_bench.py workspace/evaluation/dvlt workspace/study/fast_images.jsonl 2>&1 | grep -E "^\[img\]|Error|Traceback" | cut -c1-240
echo "== done $(date)"
