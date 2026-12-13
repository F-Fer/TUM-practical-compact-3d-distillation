#!/bin/bash
# Forward time and TTO time of Solv3R on the RTX 5090, dev scenes (22 pose scenes), to compare with the DéjàView runs already made there (workspace/evaluation/dvlt*, workspace/tto/dvlt*):
#   1. run_bench.py pose mode per model / step count (timings.jsonl: per-call forward time and peak memory)
#   2. photometric TTO (run_tto_pba.py defaults, T = 25) on each prediction; the pose metrics and the per-scene decode / optimisation times are in its metric JSONs
# Models: Solv3R with C = 16 8 4 3 2 and 32 64 100 solver calls.
# Usage: sbatch scripts/slurm_time_solv3r_dvlt.sh      (from the repository root)
# Outputs: workspace/time5090/<model>/ (benchmark run), workspace/time5090/<model>_tto/ (TTO), summary by scripts/time_summary.py
#SBATCH --job-name=time_s3_dv
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/tto_configs.sh ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
DATASETS=hiroom,7scenes,scannetpp,dtu64,eth3d
SCENES=20241230/828738/cam_sampled_08,20241230/828744/cam_sampled_04,20241230/828745/cam_sampled_05,20241230/828749/cam_sampled_12,20241230/828750/cam_sampled_08,20241230/828757/cam_sampled_06,20241230/828760/cam_sampled_04,20241230/828761/cam_sampled_11,20241230/828763/cam_sampled_12,20241230/828766/cam_sampled_10,chess,fire,09c1414f1b,1ada7a0617,21d970d8de,scan105,scan114,scan118,scan122,courtyard,delivery_area,electro
echo "== $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# C = 16 8 4 3 2 as on tum1, then long runs (the supervisor asked for up to 100 calls; Solv3R, unlike DéjàView, is not bounded in the number of calls)
for c in 16 8 4 32 64 100 3 2; do
  name=solv3r_C$c; args="--solv3r-calls $c jgkwak/solv3r"
  echo "== bench $name $(date)"
  $PY scripts/run_bench.py $args "eval.datasets=[$DATASETS]" "eval.modes=[pose]" "eval.scenes=[$SCENES]" inference.num_fusion_workers=1 \
      workspace.work_dir=workspace/time5090/$name 2>&1 | grep -v -i -E "warning|it/s\]|s/it\]" | tail -n 3
  echo "== tto $name $(date)"
  $PY scripts/run_tto_pba.py workspace/time5090/$name workspace/time5090/${name}_tto datasets=$DATASETS scenes=$SCENES iters=25 2>&1 | grep -E "Traceback|Error|mean"
done
echo "== done $(date)"
