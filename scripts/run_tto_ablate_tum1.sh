#!/bin/bash
# Which ingredient of the output-space TTO (run_tto_pba.py) gives the poses that latent optimisation does not reach? One option off at a time,
# photometric defaults at T=25, from the Solv3R C=8 predictions, 10 HiRoom dev scenes. Scored from the metric JSONs (see abl_summary.py).
# tmux new -d -s solv3r_abl "cd ~/dev/TUM-dvlt-antonin && scripts/run_tto_ablate_tum1.sh 2>&1 | tee workspace/study/abl.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SRC=workspace/evaluation/solv3r_C8
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 30; done
run() {
    name=$1; shift
    out=workspace/tto/solv3r_C8/abl_$name
    rm -rf "$out"
    echo "== $name $(date +%H:%M:%S)"
    $PY scripts/run_tto_pba.py $SRC "$out" subset=dev datasets=hiroom iters=25 save=false "$@" 2>&1 | grep -E "Traceback|Error" | head -3
}
run default
run w_geo0 w_geo=0
run w_prior0 w_prior=0
run grid0 depth_grid=0
run nolm lm_iters=0
run conf0 conf_quantile=0
run noocc occ_thresh=1000
run lv421 "levels=4,2,1" lm_levels=2
run nobright lr_bright=0
run top3 nbr_mode=top neighbors=3
run nofocal focal=none
run noradial radial=false
run vgg features=vgg
run vgg_nolm features=vgg lm_iters=0
run poseonly depth_grid=0 focal=none radial=false w_geo=0
echo "== done $(date)"
