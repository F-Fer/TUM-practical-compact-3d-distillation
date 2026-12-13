#!/bin/bash
# Multi-model initialisation, second round (scripts/ensemble_init.py): stage 1 HELD-OUT pose for ensembles fixed in advance (S16+L, S16+V12, S16+G) against the singles S16 (live), V12, L, G;
# stage 2 reconstruction F1 on the dev F1 scenes (HiRoom, 7-Scenes, ScanNet++, ETH3D) of the singles S16 / L / G and the ensembles S16+L / S16+G, scored with eval_tto.py.
# Usage: sbatch scripts/slurm_ensemble_init2.sh      (from the repository root). Output: workspace/study/ensemble_heldout.jsonl, workspace/ens_f1/<tag>_tto/metric_results
#SBATCH --job-name=ens_init2
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/ensemble_init.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
mkdir -p workspace/study
REF=workspace/time5090/solv3r_C16
OUT=workspace/ens_f1
echo "== $(hostname) $(date)"
echo "== stage 1: held-out pose"
$PY scripts/ensemble_init.py workspace/study/ensemble_heldout.jsonl subset=heldout singles=S16,V12,L,G ens=S16+L,S16+V12,S16+G anchors= 2>&1 | grep -E "^\\[ens\\]|Error|Traceback" | cut -c1-300
echo "== stage 2: dev F1 scenes, predictions"
$PY scripts/ensemble_init.py workspace/study/ensemble_f1.jsonl subset=dev datasets=hiroom,7scenes,scannetpp,eth3d singles=S16,L,G ens=S16+L,S16+G anchors= save=$OUT 2>&1 | grep -E "^\\[ens\\]|Error|Traceback" | cut -c1-300
for tag in S16 L G S16_L S16_G; do
  d=$OUT/${tag}_tto
  [ -d $d/model_results ] || continue
  echo "== eval $tag $(date)"
  $PY scripts/eval_tto.py $REF $d hiroom,7scenes,scannetpp,eth3d recon_unposed --workers 1 2>&1 | tail -n 6
done
# the predictions and the TSDF fusion intermediates are not needed once scored (the home quota is shared); keep the small metric files
find $OUT -type d \( -name fuse -o -name mini_npz \) -prune -exec rm -rf {} + 2>/dev/null
echo "== done $(date)"
