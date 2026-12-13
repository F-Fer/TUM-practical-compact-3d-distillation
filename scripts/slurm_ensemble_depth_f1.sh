#!/bin/bash
# Depth fusion for the camera ensemble (scripts/ensemble_init.py, ens=S16+L*): reconstruction F1 on the dev F1 scenes (HiRoom 10, 7-Scenes 2, ScanNet++ 3, ETH3D 3) of S16+L and S16+G with the
# base depth (as before, tags S16_L, S16_G) against the same ensembles with fused depth (tags S16_LD, S16_GD), plus the singles L and G for reference, scored with eval_tto.py; the predictions are
# deleted at the end and the metric files kept. Output: workspace/ens_f1b/<tag>_tto/metric_results, workspace/study/ensemble_f1b.jsonl
# Usage: sbatch scripts/slurm_ensemble_depth_f1.sh      (from the repository root)
#SBATCH --job-name=ens_depth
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
OUT=workspace/ens_f1b
echo "== $(hostname) $(date)"
$PY scripts/ensemble_init.py workspace/study/ensemble_f1b.jsonl subset=dev datasets=hiroom,7scenes,scannetpp,eth3d singles=L,G ens=S16+L,S16+L*,S16+G,S16+G* anchors= save=$OUT 2>&1 | grep -E "^\[ens\]|Error|Traceback" | cut -c1-300
for tag in L G S16_L S16_LD S16_G S16_GD; do
  d=$OUT/${tag}_tto
  [ -d $d/model_results ] || continue
  echo "== eval $tag $(date)"
  $PY scripts/eval_tto.py $REF $d hiroom,7scenes,scannetpp,eth3d recon_unposed --workers 1 2>&1 | tail -n 6
done
# the predictions and the TSDF fusion intermediates are not needed once scored (the home quota is shared); keep the small metric files
find $OUT -type d \( -name fuse -o -name mini_npz \) -prune -exec rm -rf {} + 2>/dev/null
echo "== done $(date)"
