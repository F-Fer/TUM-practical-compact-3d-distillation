#!/bin/bash
# Sparse-anchored depth correction for one model (scripts/sparse_depth_fit.py): base TTO (T = 25), RoMa tracks (cached), triangulation with the TTO cameras, smooth per-frame correction, scored on
# all 18 F1 scenes and DTU-49 Chamfer. Usage: sbatch scripts/slurm_sparse_depth.sh <model>      (DA3-SMALL | DA3-BASE | DA3-LARGE-1.1 | solv3r_C8 | solv3r_C16)
#SBATCH --job-name=sparse_depth
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=06:00:00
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
out=$ARMS/$model; mkdir -p $out
ROMA="tracker=roma max_reproj=1000000 loss=cauchy loss_scale=0.25 vis_thresh=0.5 extra_queries=4 shared_camera=true roma_setting=fast query_frames=4"
echo "== $(hostname) $model $(date)"
[ -d $out/base/model_results ] || { rm -rf $out/base; $PY scripts/run_tto_pba.py $src $out/base datasets=$DS scenes=$SCENES iters=25 2>&1 | grep -E "Traceback|Error|FAILED"; $PY scripts/run_tto_pba.py $src $out/base datasets=dtu max_scenes=4 iters=25 2>&1 | grep -E "Traceback|Error|FAILED"; }
echo "== tracks $(date)"
$PY scripts/run_tto_ba.py $src $out/ba_unused datasets=$DS scenes=$SCENES $ROMA cache_tracks=$out/tracks 2>&1 | grep -E "Traceback|FAILED"
$PY scripts/run_tto_ba.py $src $out/ba_unused datasets=dtu max_scenes=4 $ROMA cache_tracks=$out/tracks 2>&1 | grep -E "Traceback|FAILED"
echo "== fit $(date)"
$PY scripts/sparse_depth_fit.py $out/base $out/tracks $out 2>&1 | grep -E "Traceback|Error|skipped" | head
for a in frame g2 g4 g8 g4_r100; do
  echo "== score $a $(date)"
  $PY scripts/eval_tto.py $src $out/sparse_$a $DS,dtu recon_unposed --workers 1 2>&1 | grep -E "Error|Traceback"
  rm -rf $out/sparse_$a/model_results
done
[ -f $out/base/metric_results/hiroom_recon_unposed.json ] || $PY scripts/eval_tto.py $src $out/base $DS,dtu recon_unposed --workers 1 2>&1 | grep -E "Error|Traceback"
echo "== done $(date)"
