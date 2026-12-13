#!/bin/bash
# Keyframes + cached localisation, stage 1: reconstruction F1 (recon_unposed) of the dev F1 scenes (7-Scenes 2, ScanNet++ 3, ETH3D 3) for the start and after the TTO,
# full C = 8 / 16 against keyframe configs, all decoded by the same code (scripts/solv3r_keyframe.py save=...), scored with eval_tto.py.
# Stage 2: held-out large scenes (pose only), configs fixed in advance (20:16:8, 32:16:8) and the full baselines.
# Usage: sbatch scripts/slurm_solv3r_keyframe_f1.sh      (from the repository root). Output: workspace/keyframe_f1/<tag>_{start,tto}/metric_results, workspace/study/keyframe_{f1,heldout}.jsonl
#SBATCH --job-name=solv3r_keyf1
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_keyframe.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
mkdir -p workspace/study
REF=workspace/time5090/solv3r_C16
OUT=workspace/keyframe_f1
echo "== $(hostname) $(date)"
echo "== stage 1: dev F1 scenes, predictions"
$PY scripts/solv3r_keyframe.py workspace/evaluation/dvlt workspace/study/keyframe_f1.jsonl datasets=7scenes,scannetpp,eth3d configs=20:16:8,32:16:8,48:16:8 save=$OUT 2>&1 | grep -E "^\[key\]|Error|Traceback" | cut -c1-240
for tag in full8 full16 key20_16_8 key32_16_8 key48_16_8; do
  for kind in tto start; do
    d=$OUT/${tag}_$kind
    [ -d $d/model_results ] || continue
    echo "== eval $tag $kind $(date)"
    $PY scripts/eval_tto.py $REF $d 7scenes,scannetpp,eth3d recon_unposed --workers 1 2>&1 | tail -n 5
  done
done
echo "== stage 2: held-out large scenes, pose"
$PY scripts/solv3r_keyframe.py workspace/evaluation/dvlt workspace/study/keyframe_heldout.jsonl subset=heldout datasets=7scenes,scannetpp,dtu64,eth3d configs=20:16:8,32:16:8 2>&1 | grep -E "^\[key\]|Error|Traceback" | cut -c1-240
# the predictions and the TSDF fusion intermediates are not needed once scored (the home quota is shared); keep the small metric files
find $OUT -type d \( -name fuse -o -name mini_npz \) -prune -exec rm -rf {} + 2>/dev/null
echo "== done $(date)"
