#!/bin/bash
# Data for the point-cloud figures of the experiments (scripts/plot_experiment_clouds.py): fused clouds of one scene per experiment, staged as small files.
#   keyframes: ScanNet++ held-out scene 286b55a2bf (100 frames): all views C = 8, C = 16 and 48 keyframes + 8 cached calls, each followed by the photometric TTO
#   ensemble:  HiRoom dev scene 20241230/828738/cam_sampled_08: Solv3R C = 16, DA3-LARGE, DA3-GIANT, their camera average S16+L with the base depth and with the fused depth (S16+L*)
# The predictions are scored with eval_tto.py (TSDF fusion, F1), the fused clouds are downsampled to workspace/fig_stage/<set>/ by scripts/figure_data_stage.py and the heavy outputs are deleted at the end.
# Usage: sbatch scripts/slurm_figure_data.sh      (from the repository root; ONLY=key sbatch --export=ALL,ONLY=key ... redoes the keyframe set only, KEYVOX=<m> sets its voxel, default 0.01). Pull workspace/fig_stage and workspace/study/fig_*.jsonl, then delete them (home quota is shared).
#SBATCH --job-name=fig_data
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/figure_data_stage.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
REF=workspace/time5090/solv3r_C16
RAW=workspace/fig_raw
STAGE=workspace/fig_stage
mkdir -p workspace/study $STAGE
echo "== $(hostname) $(date)"
# keyframe set (default: the ScanNet++ held-out scene 286b55a2bf, 100 views, 48 keyframes; KEYDS / KEYSCENE / KEYSUB / KEYK / KEYVOX select another scene)
KEYDS=${KEYDS:-scannetpp}; KEYSCENE=${KEYSCENE:-286b55a2bf}; KEYSUB=${KEYSUB:-heldout}; KEYK=${KEYK:-48}
KT=key${KEYK}_16_8
echo "== keyframes: predictions ($KEYDS $KEYSCENE, K = $KEYK)"
$PY scripts/solv3r_keyframe.py workspace/evaluation/dvlt workspace/study/fig_key.jsonl subset=$KEYSUB datasets=$KEYDS scenes=$KEYSCENE full_calls=8,16 configs=$KEYK:16:8 save=$RAW/key 2>&1 | grep -E "^\[key\]|Error|Traceback" | cut -c1-260
for tag in full8 full16 $KT; do
  echo "== eval $tag"; $PY scripts/eval_tto.py $REF $RAW/key/${tag}_tto $KEYDS recon_unposed --workers 1 2>&1 | tail -n 3
done
E=model_results/$KEYDS/$KEYSCENE/unposed/exports
$PY scripts/figure_data_stage.py $KEYDS $KEYSCENE $STAGE/key ${KEYVOX:-0.01} full8=$RAW/key/full8_tto/$E full16=$RAW/key/full16_tto/$E key=$RAW/key/${KT}_tto/$E 2>&1 | tail -n 6
if [ "${ONLY:-all}" != "key" ]; then
echo "== ensemble: predictions"
$PY scripts/ensemble_init.py workspace/study/fig_ens.jsonl subset=dev datasets=hiroom scenes=20241230/828738/cam_sampled_08 singles=S16,L,G ens=S16+L,S16+L* anchors= save=$RAW/ens 2>&1 | grep -E "^\[ens\]|Error|Traceback" | cut -c1-260
for tag in S16 L G S16_L S16_LD; do
  echo "== eval $tag"; $PY scripts/eval_tto.py $REF $RAW/ens/${tag}_tto hiroom recon_unposed --workers 1 2>&1 | tail -n 3
done
E=model_results/hiroom/20241230/828738/cam_sampled_08/unposed/exports
$PY scripts/figure_data_stage.py hiroom 20241230/828738/cam_sampled_08 $STAGE/ens 0.01 S16=$RAW/ens/S16_tto/$E L=$RAW/ens/L_tto/$E G=$RAW/ens/G_tto/$E S16_L=$RAW/ens/S16_L_tto/$E S16_LD=$RAW/ens/S16_LD_tto/$E 2>&1 | tail -n 7
fi
rm -rf $RAW
du -sh $STAGE
echo "== done $(date)"
