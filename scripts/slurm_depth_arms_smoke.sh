#!/bin/bash
# Smoke test of scripts/depth_arms.py: 2 HiRoom + 1 ScanNet++ dev scenes of DA3-LARGE-1.1, base TTO, three arms, scored.
#SBATCH --job-name=depth_smoke
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PY=.venv/bin/python
src=workspace/evaluation/DA3-LARGE-1.1; out=/scratch/vc17/pr26rb00/workspace/depth_arms/smoke; rm -rf $out; mkdir -p $out
S=20241230/828738/cam_sampled_08,20241230/828744/cam_sampled_04,09c1414f1b
$PY scripts/run_tto_pba.py $src $out/base datasets=hiroom,scannetpp scenes=$S iters=25 2>&1 | grep -E "Traceback|Error|run_tto_pba\] hiroom|run_tto_pba\] scannetpp"
for ds in hiroom scannetpp; do $PY scripts/depth_arms.py $out/base $out datasets=$ds arms=conf0.1,geo0.03_2,free,free+geo0.03_2 2>&1 | grep -v -i warn; done
for a in base conf0.1 geo0.03_2 free free+geo0.03_2; do echo "== score $a"; $PY scripts/eval_tto.py $src $out/$a hiroom,scannetpp recon_unposed --workers 1 2>&1 | grep -E "fscore|Error|Traceback"; done
echo "== done"
