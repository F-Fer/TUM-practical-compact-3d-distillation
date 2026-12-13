#!/bin/bash
# Completes the recon evaluation of the Solv3R vs DéjàView comparison to ALL dev scenes: ETH3D F1 (3 scenes; HiRoom, 7-Scenes, ScanNet++ were scored before: 18 F1 scenes
# in total) and DTU-49 Chamfer (4 scenes scan1, scan10, scan11, scan110), without and with the photometric TTO (T = 25), for Solv3R C = 2 ... 100 and DéjàView K = 3 ... 12.
# Usage: sbatch scripts/slurm_full_recon.sh      (from the repository root)
# Solv3R: workspace/time5090/solv3r_C<C> (+ _tto); DéjàView: workspace/tto/dvlt[_K<K>]/pho_it25 on workspace/evaluation/dvlt[_K<K>] (the starts come from the full benchmark runs there).
#SBATCH --job-name=full_recon
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/tto_configs.sh ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
ETH=courtyard,delivery_area,electro
DTU=scan1,scan10,scan11,scan110
echo "== $(hostname) $(date)"
for c in 8 16 4 32 64 100 3 2; do
  d=workspace/time5090/solv3r_C$c
  echo "== solv3r C=$c eth3d $(date)"
  $PY scripts/run_bench.py --solv3r-calls $c jgkwak/solv3r "eval.datasets=[eth3d]" "eval.modes=[recon_unposed]" "eval.scenes=[$ETH]" eval.eval_only=true \
      inference.num_fusion_workers=1 workspace.work_dir=$d 2>&1 | grep -v -i -E "warning|it/s\]|s/it\]" | tail -n 2
  $PY scripts/eval_tto.py $d ${d}_tto eth3d recon_unposed --workers 1 2>&1 | tail -n 4
  echo "== solv3r C=$c dtu-49 $(date)"
  $PY scripts/run_bench.py --solv3r-calls $c jgkwak/solv3r "eval.datasets=[dtu]" "eval.modes=[recon_unposed]" "eval.scenes=[$DTU]" inference.num_fusion_workers=1 \
      workspace.work_dir=$d 2>&1 | grep -v -i -E "warning|it/s\]|s/it\]" | tail -n 2
  $PY scripts/run_tto_pba.py $d ${d}_tto datasets=dtu max_scenes=4 iters=25 2>&1 | grep -E "Traceback|Error"
  $PY scripts/eval_tto.py $d ${d}_tto dtu recon_unposed --workers 1 2>&1 | tail -n 4
done
for k in 12 8 6 4 3; do
  m=dvlt_K$k; [ $k = 12 ] && m=dvlt
  d=workspace/tto/$m/pho_it25; s=workspace/evaluation/$m
  echo "== dvlt K=$k eth3d + dtu-49 $(date)"
  $PY scripts/eval_tto.py $s $d eth3d recon_unposed --workers 1 2>&1 | tail -n 4
  $PY scripts/run_tto_pba.py $s $d datasets=dtu max_scenes=4 iters=25 2>&1 | grep -E "Traceback|Error"
  $PY scripts/eval_tto.py $s $d dtu recon_unposed --workers 1 2>&1 | tail -n 4
done
echo "== done $(date)"
