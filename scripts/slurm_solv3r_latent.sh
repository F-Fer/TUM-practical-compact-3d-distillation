#!/bin/bash
# Latent (gradient-based) photometric TTO on Solv3R with C calls (scripts/run_tto_latent.py), dev subset.
# Usage: sbatch scripts/slurm_solv3r_latent.sh <C> [T] [key=value ...]     (submit from the repo root; needs workspace/evaluation/solv3r_C<C>)
#   e.g. sbatch scripts/slurm_solv3r_latent.sh 4 25 lr=3e-3
# Writes workspace/tto/solv3r_C<C>/lat_it<T> (read by eval_tto.py / plot_compute.py like pho_it<T>).
#SBATCH --job-name=solv3r_latent
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/run_tto_latent.py ] || { echo "not in the repository root: $PWD"; exit 1; }
c=$1; t=${2:-25}; shift; shift
PY=${PY:-.venv/bin/python}
src=workspace/evaluation/solv3r_C$c
out=workspace/tto/solv3r_C$c/lat_it$t
mkdir -p "$out"
echo "== $(hostname) C=$c T=$t"; date
$PY scripts/run_tto_latent.py "$src" "$out" calls=$c iters=$t subset=dev "$@" 2>&1 | tee -a "$out.log" | grep -E "^\[run_tto_latent\]|Traceback|Error"
$PY scripts/eval_tto.py "$src" "$out" hiroom,7scenes,scannetpp recon_unposed --workers 1 2>&1 | tail -n 6
date
