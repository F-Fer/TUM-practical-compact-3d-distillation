#!/bin/bash
# Does the photometric TTO improve the depth, or only the poses? Same TTO from the Solv3R C=8 predictions with the depth-correction grid off
# (depth_grid=0: poses + shared focal only, the head's depth stays as it is), scored with recon_unposed F1 on the 18 scenes; compare with pho_it25.
# tmux new -d -s solv3r_dg "cd ~/dev/TUM-dvlt-antonin && scripts/run_depthgrid_tum1.sh 2>&1 | tee workspace/study/dg.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
CAP=${CAP:-40G}
capped() { systemd-run --user --scope -q -p MemoryMax=$CAP -p MemorySwapMax=0 "$@"; }
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 30; done
SRC=workspace/evaluation/solv3r_C8
OUT=workspace/tto/solv3r_C8/pho_nodepth
echo "== tto $(date)"
for ds in hiroom 7scenes scannetpp dtu64 eth3d; do
    capped $PY scripts/run_tto_pba.py $SRC $OUT subset=dev datasets=$ds iters=25 depth_grid=0 2>&1 | grep -E "Traceback|Error" | head -3
done
capped $PY scripts/run_tto_pba.py $SRC $OUT datasets=dtu max_scenes=4 iters=25 depth_grid=0 2>&1 | grep -E "Traceback|Error" | head -3
echo "== recon $(date)"
capped $PY scripts/eval_tto.py $SRC $OUT hiroom,7scenes,scannetpp,dtu recon_unposed --workers 1 2>&1 | tail -n 14
capped $PY scripts/eval_tto.py $SRC $OUT eth3d recon_unposed --workers 1 2>&1 | tail -n 6
echo "== done $(date)"
