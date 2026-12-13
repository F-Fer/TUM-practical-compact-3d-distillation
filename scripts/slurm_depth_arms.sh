#!/bin/bash
# Depth-TTO arms for one model: the photometric TTO (T = 25) is the base; arms change only the depth (scripts/depth_arms.py: pixel filters, per-pixel refinement with the TTO cameras frozen)
# or the depth parametrisation of the TTO itself (depth_grid 12 / 16 / 24 jointly with the poses, depth-only polish with finer grids and the base cameras frozen).
# Scored on all 18 F1 scenes (HiRoom 10, 7-Scenes 2, ScanNet++ 3, ETH3D 3) and DTU-49 Chamfer (4 scenes); pose of the TTO arms by the run itself.
# Usage: sbatch scripts/slurm_depth_arms.sh <model> [arm,arm,...]     model: DA3-SMALL | DA3-BASE | DA3-LARGE-1.1 | solv3r_C8 | solv3r_C16 ...
# Output: $ARMS/<model>/<arm>/metric_results/*_recon_unposed.json (prediction folders are deleted after scoring), base in $ARMS/<model>/base
#SBATCH --job-name=depth_arms
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/depth_arms.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
model=$1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARMS=${ARMS:-/scratch/vc17/pr26rb00/workspace/depth_arms}
DS=hiroom,7scenes,scannetpp,eth3d
FILT=${2:-conf0.05,conf0.2,geo0.03_2,geo0.01_2,geo0.01_3,geo0.01_4,free,free-w_prior=1,free-w_prior=5,free-w_prior=1-w_tv=1,free-w_prior=1-visits=20,free-w_prior=1+geo0.01_3}
GRID=${GRID:-joint_g12 joint_g16 joint_g24 polish_g16 polish_g32}
SCENES=20241230/828738/cam_sampled_08,20241230/828744/cam_sampled_04,20241230/828745/cam_sampled_05,20241230/828749/cam_sampled_12,20241230/828750/cam_sampled_08,20241230/828757/cam_sampled_06,20241230/828760/cam_sampled_04,20241230/828761/cam_sampled_11,20241230/828763/cam_sampled_12,20241230/828766/cam_sampled_10,chess,fire,09c1414f1b,1ada7a0617,21d970d8de,courtyard,delivery_area,electro
case $model in
  solv3r_C*) src=workspace/time5090/$model ;;
  *) src=workspace/evaluation/$model ;;
esac
out=$ARMS/$model; mkdir -p $out
echo "== $(hostname) $model $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

tto() {  # name, extra options: run_tto_pba on the F1 datasets (dev scenes) and DTU-49 (4 scenes), then the pose JSONs stay in <name>/metric_results
  local name=$1; shift
  $PY scripts/run_tto_pba.py $src $out/$name datasets=$DS scenes=$SCENES iters=25 "$@" 2>&1 | grep -E "Traceback|Error|FAILED"
  $PY scripts/run_tto_pba.py $src $out/$name datasets=dtu max_scenes=4 iters=25 "$@" 2>&1 | grep -E "Traceback|Error|FAILED"
}
score() {  # name: recon_unposed on every dataset present, then drop the predictions
  local name=$1
  echo "== score $model $name $(date)"
  $PY scripts/eval_tto.py $src $out/$name $DS,dtu recon_unposed --workers 1 2>&1 | grep -E "fscore|overall|Error|Traceback"
  rm -rf $out/$name/model_results
}

echo "== base $(date)"
tto base
score_base=1
for g in $GRID; do
  case $g in
    joint_g*) echo "== $g $(date)"; tto $g depth_grid=${g#joint_g}; score $g ;;
    polish_g*) echo "== $g $(date)"; tto $g depth_grid=${g#polish_g} poses=false focal=none init_from=$out/base; score $g ;;
  esac
done
echo "== filters / refinement $(date)"
for ds in $DS dtu; do
  $PY scripts/depth_arms.py $out/base $out datasets=$ds arms=$FILT 2>&1 | grep -E "FAILED|Error|Traceback"
done
for a in ${FILT//,/ }; do score $a; done
score base
echo "== done $(date)"
