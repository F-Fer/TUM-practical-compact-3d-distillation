#!/bin/bash
# Recon F1 of the feed-forward start on the 18 dev scenes of the F1 sets (eval_tto.py on copies of the predictions), for slurm_tto_init_split.sh's comparison
# Usage: sbatch scripts/slurm_f1_start.sh      (from the repository root); writes workspace/tto/split/<model>/start/metric_results
#SBATCH --job-name=f1_start
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/tto_f1_split.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
DS=hiroom,7scenes,scannetpp,eth3d
for m in DA3-SMALL DA3-BASE DA3-LARGE-1.1 dvlt; do
  src=workspace/evaluation/$m; dst=workspace/tto/split/$m
  echo "== start $m $(date)"
  $PY scripts/tto_f1_split.py $src $dst datasets=$DS only=start 2>&1 | grep -E "Error|Traceback" | cut -c1-200
  $PY scripts/eval_tto.py $src $dst/start $DS recon_unposed --workers 1 2>&1 | tail -n 4
  rm -rf $dst/start/model_results
done
echo "== done $(date)"
