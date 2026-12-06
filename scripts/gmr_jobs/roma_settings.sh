#!/bin/bash
# Baseline for GMR: RoMa v2 + GPU BA (sba_fast.py feat=roma: 8 query frames, 50 LM iterations, Cauchy 0.25 px, the
# configuration of the 3080 held-out runs sba_ho_r8) from DéjàView (released, K = 12, workspace/evaluation/dvlt) on all
# 81 pose scenes, one RoMa setting per call: turbo (320 px) | fast (512) | base (640) | precise (800 + 1280, bidirectional).
# RoMa gets the native images downscaled to <= 1280 px (roma_res; before 2026-12-05 it got the ~504 px prediction-size
# images, decoded inside the timer). Resumable: finished scenes are skipped, RoMa tracks are cached per scene.
# Run as: sbatch --job-name=roma_<setting> <options> --wrap "bash scripts/gmr_jobs/roma_settings.sh <setting> [run suffix] [overrides]"
# Other start models (same image sizes as DéjàView: DA3-SMALL, DA3-GIANT-1.1): MODEL=<name in workspace/evaluation>;
# CACHE=workspace/tto/dvlt/roma/cache/<setting>_<suffix> reuses DéjàView's RoMa tracks (only BA runs; the reported time
# includes the cached matching time; the query pixels were picked by DéjàView's confidence).
# knowledge: fast-sparse-ba, guided-match-refinement.
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
S=$1; SUF=${2:-q8}; shift; [ $# -gt 0 ] && shift
M=${MODEL:-dvlt}
O=workspace/tto/$M/roma  # -> /cluster/vc17/pr26rb00/tto/$M/roma
mkdir -p $O/logs $O/cache
C=${CACHE:-$O/cache/${S}_$SUF}
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
echo "== $(hostname) roma $M $S $SUF $*"; nvidia-smi --query-gpu=name --format=csv,noheader; date
$PY scripts/sba_fast.py workspace/evaluation/$M $O/${S}_$SUF feat=roma roma_setting=$S roma_res=1280 iters=50 \
    loss_scale=0.25 subset=all cache=$C "$@" 2>&1 | filt
$PY scripts/sba_sum.py $O/${S}_$SUF | tail -n 6
date
