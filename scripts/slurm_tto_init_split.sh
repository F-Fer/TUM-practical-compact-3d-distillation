#!/bin/bash
# TTO recovery curve against the start error (tto_init_error.py) and the camera / depth split of the recon F1 (tto_f1_split.py), dev scenes,
# DA3-SMALL / BASE / LARGE-1.1 and DéjàView; finished scenes are skipped, so the job can be resubmitted.
# Usage: sbatch scripts/slurm_tto_init_split.sh      (from the repository root)
# Outputs: workspace/study/init_<model>.jsonl, workspace/tto/split/<model>/<arm>/metric_results (prediction folders are deleted after scoring), log in the job log
#SBATCH --job-name=tto_init_split
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/tto_init_error.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p workspace/study
echo "== $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for m in DA3-SMALL DA3-BASE DA3-LARGE-1.1 dvlt; do
  echo "== init error $m $(date)"
  $PY scripts/tto_init_error.py workspace/evaluation/$m workspace/study/init_$m.jsonl 2>&1 | grep -E "^\[init\].*(FAILED|deg s0)|Error|Traceback" | cut -c1-200
done
for m in DA3-SMALL DA3-BASE DA3-LARGE-1.1 dvlt; do
  src=workspace/evaluation/$m; dst=workspace/tto/split/$m
  echo "== split $m $(date)"
  $PY scripts/tto_f1_split.py $src $dst datasets=hiroom,7scenes,scannetpp,eth3d 2>&1 | grep -E "FAILED|Error|Traceback" | cut -c1-200
  for a in tto tto_gtcam pred_gtcam; do
    echo "== score $m $a $(date)"
    $PY scripts/eval_tto.py $src $dst/$a hiroom,7scenes,scannetpp,eth3d recon_unposed --workers 1 2>&1 | tail -n 4
    rm -rf $dst/$a/model_results
  done
done
echo "== done $(date)"
