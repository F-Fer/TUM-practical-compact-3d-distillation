#!/bin/bash
# RoMa v2 + BA with the camera model the GMR versions use (radial=2: k r^2 + k2 r^4, refine_pp=1: shared principal
# point; ETH3D dev W2 89.3 -> 99.3), so the time-vs-performance plot compares the same BA. BA only: the RoMa tracks of
# roma_settings.sh (cache/<setting>_q8, all 81 scenes, made from DéjàView) are reused, and the reported time includes
# their matching time. Output workspace/tto/<model>/roma/<setting>_q8k.
# Run as: sbatch --job-name=roma_k --partition=rtx_5090 --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=06:00:00 \
#   --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log --wrap "bash scripts/gmr_jobs/roma_k.sh <model> ... "
cd ~/TUM-practical-compact-3d-distillation
for m in "$@"; do
    for s in turbo fast base precise; do
        MODEL=$m CACHE=workspace/tto/dvlt/roma/cache/${s}_q8 bash scripts/gmr_jobs/roma_settings.sh $s q8k radial=2 refine_pp=1
    done
done
