#!/bin/bash
# DTU-49 recon (Chamfer distance, mm) of the Solv3R study on the dev scenes (the first 4 scenes of the 49-view `dtu` set: scan1, scan10,
# scan11, scan110): Solv3R at C calls (inference), then photometric and feature-metric TTO, then the recon scoring. Memory-capped steps.
# tmux new -d -s solv3r_dtu "cd ~/dev/TUM-dvlt-antonin && scripts/run_dtu49_tum1.sh 2>&1 | tee workspace/solv3r_dtu49.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
CAP=${CAP:-40G}
capped() { systemd-run --user --scope -q -p MemoryMax=$CAP -p MemorySwapMax=0 "$@"; }
while [ -n "${WAIT_FOR:-}" ] && ! grep -q "== done" "$WAIT_FOR" 2>/dev/null; do sleep 20; done
for c in ${CS:-16 8 4 3 2}; do
    src=workspace/evaluation/solv3r_C$c
    echo "== [baseline] C=$c $(date)"
    capped $PY scripts/run_bench.py --solv3r-calls $c jgkwak/solv3r "eval.datasets=[dtu]" "eval.modes=[recon_unposed]" "eval.scenes=[scan1,scan10,scan11,scan110]" \
        inference.num_fusion_workers=1 2>&1 | grep -v -i -E "warning|it/s\]|s/it\]" | tail -n 4
    for fam in pho fmh; do
        out=workspace/tto/solv3r_C$c/${fam}_it25
        extra=""; [ $fam = fmh ] && extra="features=vgg"
        echo "== [$fam] C=$c $(date)"
        # shellcheck disable=SC2086
        capped $PY scripts/run_tto_pba.py "$src" "$out" datasets=dtu max_scenes=4 iters=25 $extra 2>&1 | tee -a "$out.log" | grep -E "^\[run_tto_pba\].*(dtu [0-9]|Traceback|Error)"
        capped $PY scripts/eval_tto.py "$src" "$out" dtu recon_unposed --workers 1 2>&1 | tail -n 6
    done
done
echo "== done $(date)"
