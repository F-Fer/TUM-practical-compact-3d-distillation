#!/bin/bash
# Recon F1 (recon_unposed, HiRoom + 7-Scenes + ScanNet++ dev scenes) of the Solv3R runs of slurm_time_solv3r_dvlt.sh, without and with the TTO, for the figures
# against DéjàView and for the long runs. Re-scores the saved predictions (eval_only), no inference.
# Usage: sbatch scripts/slurm_solv3r_f1.sh      (from the repository root); writes <run>/metric_results/<ds>_recon_unposed.json in workspace/time5090/solv3r_C<C> and solv3r_C<C>_tto
#SBATCH --job-name=solv3r_f1
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/tto_configs.sh ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
DS=hiroom,7scenes,scannetpp
SCENES=20241230/828738/cam_sampled_08,20241230/828744/cam_sampled_04,20241230/828745/cam_sampled_05,20241230/828749/cam_sampled_12,20241230/828750/cam_sampled_08,20241230/828757/cam_sampled_06,20241230/828760/cam_sampled_04,20241230/828761/cam_sampled_11,20241230/828763/cam_sampled_12,20241230/828766/cam_sampled_10,chess,fire,09c1414f1b,1ada7a0617,21d970d8de
echo "== $(hostname) $(date)"
for c in 8 16 4 32 64 100 3 2; do
  d=workspace/time5090/solv3r_C$c
  echo "== start C=$c $(date)"
  $PY scripts/run_bench.py --solv3r-calls $c jgkwak/solv3r "eval.datasets=[$DS]" "eval.modes=[recon_unposed]" "eval.scenes=[$SCENES]" eval.eval_only=true \
      inference.num_fusion_workers=1 workspace.work_dir=$d 2>&1 | grep -v -i -E "warning|it/s\]|s/it\]" | tail -n 3
  echo "== tto C=$c $(date)"
  $PY scripts/eval_tto.py $d ${d}_tto $DS recon_unposed --workers 1 2>&1 | tail -n 4
done
echo "== done $(date)"
