#!/bin/bash
# COLMAP from scratch (scripts/colmap_sfm.py: SIFT + exhaustive matching on the RTX 5090, incremental and global mapper
# on the 16 CPU cores; pycolmap-cuda12 4.x in .venv-colmap-cuda, created here on first use; its Ceres has no CUDA, so
# the mappers' BA runs on the CPU) on benchmark pose scenes, then the pose metrics of both mappers
# (scripts/colmap_score.py, main .venv). Resumable per scene: resubmit the same line after the 6 h limit.
# Usage: sbatch [--job-name=colmap_<x>] scripts/slurm_colmap.sh <datasets, comma-separated> [colmap_sfm options]
#   e.g. sbatch --job-name=colmap_spp scripts/slurm_colmap.sh scannetpp
#   refine_pp=1: the variant that refines the principal point (mapping only, reuses the databases), into *_pp/
# Output: workspace/tto/colmap/{incremental,global}[_pp] (metric_results/<ds>_pba.json, scenes/, sparse/), databases in
# workspace/tto/colmap/db. knowledge: colmap-baseline.
#SBATCH --job-name=colmap
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/vc17/pr26rb00/jobs/colmap/%x_%j.log
cd ~/TUM-practical-compact-3d-distillation
export TMPDIR=/tmp UV_CACHE_DIR=/scratch/vc17/pr26rb00/.cache/uv UV_LINK_MODE=copy
if [ ! -x .venv-colmap-cuda/bin/python ]; then
    ~/.local/bin/uv venv .venv-colmap-cuda --python 3.11 -q && ~/.local/bin/uv pip install -q --python .venv-colmap-cuda/bin/python pycolmap-cuda12==4.2.1 numpy
fi
DS=$1; shift
O=workspace/tto/colmap
echo "== $(hostname) colmap $DS $*"; nproc; date
.venv-colmap-cuda/bin/python scripts/colmap_sfm.py workspace/evaluation/dvlt $O datasets=$DS device=cuda "$@" 2>&1 | grep --line-buffered "^\[colmap\]\|Error\|error\|Traceback\|Exception"
.venv/bin/python scripts/colmap_score.py $(ls -d $O/incremental* $O/global*)
date
