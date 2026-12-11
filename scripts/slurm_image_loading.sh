#!/bin/bash
# Image decoding time per benchmark pose scene with COLMAP's, GLUEMAP's (PIL) and GMR's (cv2) reader
# (scripts/time_image_loading.py), for excluding image loading from every method's time in scripts/plot_roma.py.
# CPU only, one decoding thread; 2 cores so that the thread has its own.
# Usage: sbatch scripts/slurm_image_loading.sh
# Output: workspace/tto/image_loading/{colmap,pil,cv2}.json. knowledge: colmap-baseline, gluemap-baseline.
#SBATCH --job-name=img_load
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/vc17/pr26rb00/jobs/colmap/%x_%j.log
cd ~/TUM-practical-compact-3d-distillation
export CUDA_VISIBLE_DEVICES=""  # a gpu:0 job still sees the node's GPU
echo "== $(hostname) image loading"; lscpu | grep "Model name"; date
.venv-colmap-cuda/bin/python scripts/time_image_loading.py colmap
.venv/bin/python scripts/time_image_loading.py pil
.venv/bin/python scripts/time_image_loading.py cv2
date
