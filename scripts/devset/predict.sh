#!/bin/bash
# Feed-forward predictions on the development set (scripts/dev_datasets.py), pose mode, into
# workspace/evaluation_dev/<model>/ (same layout as workspace/evaluation/, so sba_fast.py / gmr_ba.py take it as <src>
# with datasets=dev_dtu,dev_eth3d,dev_12scenes subset=all). Predicts every scene again on each call. Run as:
#   sbatch --job-name=dev_pred --partition=rtx_5090 --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=02:00:00 \
#     --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log --wrap "bash scripts/devset/predict.sh [datasets] [models]"
# datasets default dev_dtu,dev_eth3d,dev_12scenes; models default "nvidia/dvlt depth-anything/DA3-SMALL".
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
DS=${1:-dev_dtu,dev_eth3d,dev_12scenes}
MODELS=${2:-nvidia/dvlt depth-anything/DA3-SMALL}
echo "== $(hostname) $(date) $DS"
for m in $MODELS; do
  name=${m##*/}
  $PY scripts/run_bench.py $m "eval.datasets=[$DS]" "eval.modes=[pose]" workspace.work_dir=workspace/evaluation_dev/$name \
    2>&1 | grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"
done
date
