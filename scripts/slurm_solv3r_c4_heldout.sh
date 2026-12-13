#!/bin/bash
# Two missing configs of the keyframe figure on the SAME 22 held-out scenes (7-Scenes 5 + ScanNet++ 17): all views at C = 4 and 32 keyframes + 4 cached calls.
# Pose (two TTO seeds), forward time (measured), recon F1 (eval_tto, after the TTO).
# Usage: sbatch scripts/slurm_solv3r_c4_heldout.sh      (from the repository root). Output: workspace/study/keyframe_c4_heldout{,_s1}.jsonl, workspace/keyframe_c4/<tag>_tto/metric_results
# Pull the jsonl files and the metric JSONs, then delete them here (home quota is shared).
#SBATCH --job-name=solv3r_c4
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_keyframe.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
mkdir -p workspace/study
REF=workspace/time5090/solv3r_C16
OUT=workspace/keyframe_c4
echo "== $(hostname) $(date)"
$PY scripts/solv3r_keyframe.py workspace/evaluation/dvlt workspace/study/keyframe_c4_heldout.jsonl subset=heldout datasets=7scenes,scannetpp full_calls=4 configs=32:16:4 save=$OUT 2>&1 | grep -E "^\[key\]|Error|Traceback" | cut -c1-240
$PY scripts/solv3r_keyframe.py workspace/evaluation/dvlt workspace/study/keyframe_c4_heldout_s1.jsonl subset=heldout datasets=7scenes,scannetpp full_calls=4 configs=32:16:4 seed=1 2>&1 | grep -E "^\[key\]|Error|Traceback" | cut -c1-240
for tag in full4 key32_16_4; do
  d=$OUT/${tag}_tto
  [ -d $d/model_results ] || continue
  echo "== eval $tag $(date)"
  $PY scripts/eval_tto.py $REF $d 7scenes,scannetpp recon_unposed --workers 1 2>&1 | tail -n 4
  find $d -type d \( -name fuse -o -name mini_npz \) -prune -exec rm -rf {} + 2>/dev/null
done
rm -rf $OUT/*_start
echo "== done $(date)"
