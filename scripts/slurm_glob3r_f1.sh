#!/bin/bash
# Recon F1 (recon_unposed: HiRoom, 7-Scenes, ScanNet++, ETH3D) of a Glob3R run (scripts/glob3r_run.py writes the
# evaluator's results.npz per scene): TSDF fusion + scoring with the DA3 evaluator through scripts/eval_tto.py, one
# fusion worker (ETH3D's fusions need the RAM). One dataset per call, so a crash (e.g. fusion OOM on ETH3D) keeps the
# others; datasets already scored are skipped. CPU only.
# Usage: sbatch [--dependency=afterok:<id>] scripts/slurm_glob3r_f1.sh <run name> [datasets, default all four]
# knowledge: glob3r-baseline.
#SBATCH --job-name=glob3r_f1
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=16
#SBATCH --mem=58G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/vc17/pr26rb00/jobs/glob3r/%x_%j.log
cd ~/TUM-practical-compact-3d-distillation
export CUDA_VISIBLE_DEVICES=""  # a gpu:0 job still sees the node's GPU
D=workspace/tto/glob3r/$1
echo "== $(hostname) glob3r_f1 $D"; date
for ds in $(echo ${2:-hiroom,7scenes,scannetpp,eth3d} | tr , ' '); do
    if [ -e $D/metric_results/${ds}_recon_unposed.json ]; then echo "$ds: done"; continue; fi
    .venv/bin/python scripts/eval_tto.py workspace/evaluation/dvlt $D $ds recon_unposed --workers 1 2>&1 | tail -8
    date
done
.venv/bin/python scripts/sba_f1.py $D
date
