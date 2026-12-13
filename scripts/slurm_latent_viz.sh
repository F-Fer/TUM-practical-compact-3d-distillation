#!/bin/bash
# Latent optimisation of the Solv3R C=8 state (feature-metric loss, lr 3e-4, 25 steps x 3 blur levels) on the 22 dev scenes, scored with the benchmark (pose in <dataset>_pba.json, recon F1 on the 18 non-DTU scenes),
# prediction folders kept for the point-cloud figure. Usage: sbatch scripts/slurm_latent_viz.sh
#SBATCH --job-name=latent_viz
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=05:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PY=${PY:-.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
src=workspace/time5090/solv3r_C8
out=/scratch/vc17/pr26rb00/workspace/latent_viz/solv3r_C8
echo "== $(hostname) $(date)"
$PY scripts/run_tto_latent.py $src $out calls=8 subset=dev features=vgg lr=3e-4 iters=25 2>&1 | grep -E "Traceback|Error|FAILED" | cut -c1-200
echo "== score $(date)"
$PY scripts/eval_tto.py $src $out hiroom,7scenes,scannetpp,eth3d recon_unposed --workers 1 2>&1 | grep -E "Error|Traceback"
echo "== done $(date)"
