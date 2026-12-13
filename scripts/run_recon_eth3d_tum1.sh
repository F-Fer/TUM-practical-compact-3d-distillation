#!/bin/bash
# The ETH3D dev scenes (courtyard, delivery_area, electro) of the Solv3R recon_unposed scoring (run_recon_tum1.sh left ETH3D out: its
# full-resolution TSDF fusion needs up to ~58 GB of RAM). Every scoring step runs in its own memory-capped scope (no swap), so an
# overshoot kills only that step and not the other users' sessions on the shared tum1.
# tmux new -d -s solv3r_eth3d "cd ~/dev/TUM-dvlt-antonin && scripts/run_recon_eth3d_tum1.sh 2>&1 | tee workspace/solv3r_eth3d.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
CAP=${CAP:-40G}
capped() { systemd-run --user --scope -q -p MemoryMax=$CAP -p MemorySwapMax=0 "$@"; }
for c in ${CS:-16 8 4 3 2}; do
    src=workspace/evaluation/solv3r_C$c
    echo "== [baseline] C=$c $(date)"
    capped $PY scripts/run_bench.py --solv3r-calls $c jgkwak/solv3r "eval.datasets=[eth3d]" "eval.modes=[recon_unposed]" "eval.scenes=[courtyard,delivery_area,electro]" \
        eval.eval_only=true inference.num_fusion_workers=1 2>&1 | grep -v -i -E "warning|it/s\]|s/it\]" | tail -n 4
    for fam in pho fmh; do
        echo "== [$fam] C=$c $(date)"
        capped $PY scripts/eval_tto.py "$src" "workspace/tto/solv3r_C$c/${fam}_it25" eth3d recon_unposed --workers 1 2>&1 | tail -n 6
    done
done
echo "== done $(date)"
