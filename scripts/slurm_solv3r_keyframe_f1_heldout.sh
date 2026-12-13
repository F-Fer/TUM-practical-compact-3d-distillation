#!/bin/bash
# Keyframes + cached localisation: reconstruction F1 (recon_unposed) on the HELD-OUT 7-Scenes and ScanNet++ scenes for 48:16:8 against full C = 8 / 16 (same decode, after the TTO and the start).
# Usage: sbatch scripts/slurm_solv3r_keyframe_f1_heldout.sh      (from the repository root). Output: workspace/keyframe_f1_heldout/<tag>_{start,tto}/metric_results, workspace/study/keyframe_f1_heldout.jsonl
#SBATCH --job-name=solv3r_keyf1h
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=05:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_keyframe.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
mkdir -p workspace/study
REF=workspace/time5090/solv3r_C16
OUT=workspace/keyframe_f1_heldout
echo "== $(hostname) $(date)"
$PY scripts/solv3r_keyframe.py workspace/evaluation/dvlt workspace/study/keyframe_f1_heldout.jsonl subset=heldout datasets=7scenes,scannetpp configs=48:16:8 save=$OUT 2>&1 | grep -E "^\[key\]|Error|Traceback" | cut -c1-240
for tag in full8 full16 key48_16_8; do
  for kind in tto start; do
    d=$OUT/${tag}_$kind
    [ -d $d/model_results ] || continue
    echo "== eval $tag $kind $(date)"
    $PY scripts/eval_tto.py $REF $d 7scenes,scannetpp recon_unposed --workers 1 2>&1 | tail -n 5
  done
done
# the predictions and the TSDF fusion intermediates are not needed once scored (the home quota is shared); keep the small metric files
find $OUT -type d \( -name fuse -o -name mini_npz \) -prune -exec rm -rf {} + 2>/dev/null
echo "== done $(date)"
