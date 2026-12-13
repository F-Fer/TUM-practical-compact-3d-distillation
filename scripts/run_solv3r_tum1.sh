#!/bin/bash
# The Solv3R study (the same steps as slurm_solv3r_all.sh) on tum1's RTX 3080 (10 GB), in tmux:
#   tmux new -d -s solv3r "cd ~/dev/TUM-dvlt-antonin && scripts/run_solv3r_tum1.sh 2>&1 | tee workspace/solv3r_tum1.log"
# Timings are tum1-only (3080), not comparable to the 5090. The GPU is shared: every step waits until it is free (< 1.5 GB used).
# 7-Scenes and ScanNet++ (100 frames) run last and separately, in case they run out of memory.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}  # read-only use of the shared venv
DEV=(
  "hiroom 20241230/828738/cam_sampled_08,20241230/828744/cam_sampled_04,20241230/828745/cam_sampled_05,20241230/828749/cam_sampled_12,20241230/828750/cam_sampled_08,20241230/828757/cam_sampled_06,20241230/828760/cam_sampled_04,20241230/828761/cam_sampled_11,20241230/828763/cam_sampled_12,20241230/828766/cam_sampled_10"
  "dtu64 scan105,scan114,scan118,scan122"
  "eth3d courtyard,delivery_area,electro"
  "7scenes chess,fire"
  "scannetpp 09c1414f1b,1ada7a0617,21d970d8de"
)
CS="16 4 8 3 2"
T=25

wait_gpu() {
    while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do
        echo "   GPU busy, waiting $(date +%H:%M)"; sleep 60
    done
}

for c in $CS; do
    for e in "${DEV[@]}"; do
        ds=${e%% *}; sc=${e#* }
        wait_gpu; echo "== [1] benchmark C=$c $ds $(date)"
        $PY scripts/run_bench.py --solv3r-calls $c jgkwak/solv3r "eval.datasets=[$ds]" "eval.modes=[pose]" "eval.scenes=[$sc]" \
            inference.num_fusion_workers=1 2>&1 | grep -v -i -E "warning|it/s\]|s/it\]" | tail -n 8
    done
done

ALL_DS=$(for e in "${DEV[@]}"; do printf '%s,' "${e%% *}"; done); ALL_DS=${ALL_DS%,}
ALL_SC=$(for e in "${DEV[@]}"; do printf '%s,' "${e#* }"; done); ALL_SC=${ALL_SC%,}
for c in $CS; do
    src=workspace/evaluation/solv3r_C$c
    for fam in pho fmh; do
        extra=""; [ $fam = fmh ] && extra="features=vgg"
        out=workspace/tto/solv3r_C$c/${fam}_it$T; mkdir -p "$out"
        wait_gpu; echo "== [2] $fam C=$c $(date)"
        $PY scripts/run_tto_pba.py "$src" "$out" datasets=$ALL_DS scenes=$ALL_SC iters=$T $extra 2>&1 \
            | tee -a "$out.log" | grep -E "^\[run_tto_pba\].*mean|Traceback|Error"
    done
done

for c in 4 16; do
    src=workspace/evaluation/solv3r_C$c
    for lr in 3e-3 1e-2; do
        out=workspace/tto/solv3r_C$c/lat_it${T}_lr$lr; mkdir -p "$out"
        wait_gpu; echo "== [3] latent C=$c lr=$lr $(date)"
        $PY scripts/run_tto_latent.py "$src" "$out" calls=$c iters=$T lr=$lr datasets=$ALL_DS scenes=$ALL_SC 2>&1 \
            | tee -a "$out.log" | grep -E "^\[run_tto_latent\]|Traceback|Error"
    done
done
echo "== done $(date)"
