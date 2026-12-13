#!/bin/bash
# Everything for the Solv3R study in ONE job, dev scenes only (the set of the compute plots), ordered so that useful
# results exist early; a failing step doesn't stop the others.
#   1. pose benchmark of Solv3R at C solver calls (run_bench.py --solv3r-calls), C = 16 4 8 3 2
#   2. photometric / feature-metric TTO (run_tto_pba.py, pho_it25 / fmh_it25) on each C
#   3. latent TTO (run_tto_latent.py) on C = 4 and 16
# Usage: sbatch scripts/slurm_solv3r_all.sh        (from the repo root; set RECON=1 to also score recon_unposed of the TTO runs)
# Outputs: workspace/evaluation/solv3r_C<C>, workspace/tto/solv3r_C<C>/{pho,fmh,lat}_it<T>, log in workspace/solv3r_all.log
#SBATCH --job-name=solv3r_all
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/run_tto_latent.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
DATASETS=hiroom,7scenes,scannetpp,dtu64,eth3d
SCENES=20241230/828738/cam_sampled_08,20241230/828744/cam_sampled_04,20241230/828745/cam_sampled_05,20241230/828749/cam_sampled_12,20241230/828750/cam_sampled_08,20241230/828757/cam_sampled_06,20241230/828760/cam_sampled_04,20241230/828761/cam_sampled_11,20241230/828763/cam_sampled_12,20241230/828766/cam_sampled_10,chess,fire,09c1414f1b,1ada7a0617,21d970d8de,scan105,scan114,scan118,scan122,courtyard,delivery_area,electro
CS="16 4 8 3 2"
T=25
echo "== $(hostname) $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for c in $CS; do
    echo "== [1] benchmark C=$c $(date)"
    $PY scripts/run_bench.py --solv3r-calls $c jgkwak/solv3r "eval.datasets=[$DATASETS]" "eval.modes=[pose]" "eval.scenes=[$SCENES]" \
        inference.num_fusion_workers=1 2>&1 | grep -v -i -E "warning|it/s\]|s/it\]"
done

for c in $CS; do
    src=workspace/evaluation/solv3r_C$c
    for fam in pho fmh; do
        extra=""; [ $fam = fmh ] && extra="features=vgg"
        out=workspace/tto/solv3r_C$c/${fam}_it$T
        mkdir -p "$out"
        echo "== [2] $fam C=$c $(date)"
        # shellcheck disable=SC2086
        $PY scripts/run_tto_pba.py "$src" "$out" datasets=$DATASETS scenes=$SCENES iters=$T $extra 2>&1 \
            | tee -a "$out.log" | grep -E "^\[run_tto_pba\].*mean|Traceback|Error"
        [ "${RECON:-0}" = 1 ] && $PY scripts/eval_tto.py "$src" "$out" hiroom,7scenes,scannetpp recon_unposed --workers 1 2>&1 | tail -n 4
    done
done

for c in 4 16; do
    src=workspace/evaluation/solv3r_C$c
    for lr in 3e-3 1e-2; do
        out=workspace/tto/solv3r_C$c/lat_it${T}_lr$lr
        mkdir -p "$out"
        echo "== [3] latent C=$c lr=$lr $(date)"
        $PY scripts/run_tto_latent.py "$src" "$out" calls=$c iters=$T lr=$lr datasets=$DATASETS scenes=$SCENES 2>&1 \
            | tee -a "$out.log" | grep -E "^\[run_tto_latent\]|Traceback|Error"
    done
done
echo "== done $(date)"
