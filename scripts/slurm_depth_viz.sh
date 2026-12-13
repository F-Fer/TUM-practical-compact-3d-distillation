#!/bin/bash
# Point clouds before/after the depth TTO on DTU-49: start prediction, base TTO, 16 cells + sparse scale, coloured by distance to GT. Usage: sbatch scripts/slurm_depth_viz.sh [model] [scene]
#SBATCH --job-name=depth_viz
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PY=${PY:-.venv/bin/python}
model=${1:-DA3-BASE}; scene=${2:-scan10}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARMS=/scratch/vc17/pr26rb00/workspace/depth_arms
out=$ARMS/$model; viz=$out/viz; src=workspace/evaluation/$model
mkdir -p $viz && ln -sfn $(readlink -f $src) $viz/start && ln -sfn $out/base $viz/tto
rm -rf $out/viz_combo
$PY scripts/run_tto_pba.py $src $out/viz_combo datasets=dtu max_scenes=4 iters=25 depth_grid=16 2>&1 | grep -E "Traceback|Error|FAILED"
$PY scripts/sparse_depth_fit.py $out/viz_combo $out/tracks $out/viz_sp arms=frame 2>&1 | grep -E "Traceback|Error" | head
$PY scripts/eval_tto.py $src $out/viz_sp/frame dtu recon_unposed --workers 1 2>&1 | grep -E "Error|Traceback"
ln -sfn $out/viz_sp/frame $viz/combo
EVAL_DIR=$viz xvfb-run -a $PY scripts/visualize.py dtu $scene --models start tto combo --color both --elev 35 2>&1 | tail -5
echo "== done $(date)"
