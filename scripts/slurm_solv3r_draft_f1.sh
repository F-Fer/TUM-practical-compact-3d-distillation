#!/bin/bash
# F1 check of the reduced-size JPEG decode (scripts/fast_images.py draft=True): reconstruction F1 (recon_unposed) of the HELD-OUT ScanNet++ scenes (full C = 16 and keyframes 48:16:8) and the dev ETH3D scenes
# (full C = 16), images loaded with loader=draft, to be compared with the exact-loader F1 of jobs 4735 / 4754 (workspace/keyframe_f1_heldout, workspace/keyframe_f1).
# Usage: sbatch scripts/slurm_solv3r_draft_f1.sh      (from the repository root). Output: workspace/keyframe_f1_draft/<tag>_{start,tto}/metric_results
#SBATCH --job-name=solv3r_draftf1
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_keyframe.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
mkdir -p workspace/study
REF=workspace/time5090/solv3r_C16
OUT=workspace/keyframe_f1_draft
echo "== $(hostname) $(date)"
$PY scripts/solv3r_keyframe.py workspace/evaluation/dvlt workspace/study/draft_f1_scannetpp.jsonl subset=heldout datasets=scannetpp full_calls=16 configs=48:16:8 loader=draft save=$OUT 2>&1 | grep -E "^\[key\]|Error|Traceback" | cut -c1-240
$PY scripts/solv3r_keyframe.py workspace/evaluation/dvlt workspace/study/draft_f1_eth3d.jsonl subset=dev datasets=eth3d full_calls=16 configs= loader=draft save=$OUT 2>&1 | grep -E "^\[key\]|Error|Traceback" | cut -c1-240
for tag in full16 key48_16_8; do
  for kind in tto; do
    d=$OUT/${tag}_$kind
    [ -d $d/model_results ] || continue
    echo "== eval $tag $kind $(date)"
    $PY scripts/eval_tto.py $REF $d scannetpp,eth3d recon_unposed --workers 1 2>&1 | tail -n 5
  done
done
# the predictions and the TSDF fusion intermediates are not needed once scored (the home quota is shared); keep the small metric files
find $OUT -type d \( -name fuse -o -name mini_npz \) -prune -exec rm -rf {} + 2>/dev/null
echo "== done $(date)"
