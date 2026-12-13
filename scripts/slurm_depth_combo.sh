#!/bin/bash
# 16-cell depth grid with the poses (run_tto_pba depth_grid=16), then the sparse-anchored per-frame scale (sparse_depth_fit.py, cached RoMa tracks of slurm_sparse_depth.sh) on its cameras;
# scored on all 18 F1 scenes and DTU-49 Chamfer. Usage: sbatch scripts/slurm_depth_combo.sh <model>
#SBATCH --job-name=depth_combo
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PY=${PY:-.venv/bin/python}
model=$1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARMS=${ARMS:-/scratch/vc17/pr26rb00/workspace/depth_arms}
DS=hiroom,7scenes,scannetpp,eth3d
SCENES=20241230/828738/cam_sampled_08,20241230/828744/cam_sampled_04,20241230/828745/cam_sampled_05,20241230/828749/cam_sampled_12,20241230/828750/cam_sampled_08,20241230/828757/cam_sampled_06,20241230/828760/cam_sampled_04,20241230/828761/cam_sampled_11,20241230/828763/cam_sampled_12,20241230/828766/cam_sampled_10,chess,fire,09c1414f1b,1ada7a0617,21d970d8de,courtyard,delivery_area,electro
case $model in solv3r_C*) src=workspace/time5090/$model ;; *) src=workspace/evaluation/$model ;; esac
out=$ARMS/$model
echo "== $(hostname) $model $(date)"
rm -rf $out/g16
$PY scripts/run_tto_pba.py $src $out/g16 datasets=$DS scenes=$SCENES iters=25 depth_grid=16 2>&1 | grep -E "Traceback|Error|FAILED"
$PY scripts/run_tto_pba.py $src $out/g16 datasets=dtu max_scenes=4 iters=25 depth_grid=16 2>&1 | grep -E "Traceback|Error|FAILED"
$PY scripts/sparse_depth_fit.py $out/g16 $out/tracks $out/combo arms=frame 2>&1 | grep -E "Traceback|Error|skipped" | head
mv $out/combo/sparse_frame $out/g16_sparse_frame 2>/dev/null; rmdir $out/combo 2>/dev/null
for a in g16 g16_sparse_frame; do
  echo "== score $a $(date)"
  $PY scripts/eval_tto.py $src $out/$a $DS,dtu recon_unposed --workers 1 2>&1 | grep -E "Error|Traceback"
  rm -rf $out/$a/model_results
done
echo "== done $(date)"
