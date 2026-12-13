#!/bin/bash
# camera vs depth share of the recon F1 gap (tto_f1_split.py), then scoring; waits for the init-error job
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
EV=$HOME/dev/TUM-practical-compact-3d-distillation/workspace/evaluation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DS=${DS:-hiroom,7scenes,scannetpp}
while tmux has-session -t init_err 2>/dev/null; do sleep 30; done
for m in DA3-SMALL DA3-BASE DA3-LARGE-1.1 dvlt solv3r_C8; do
  src=$EV/$m; [ "$m" = solv3r_C8 ] && src=workspace/evaluation/solv3r_C8
  echo "== $m $(date)"
  $PY scripts/tto_f1_split.py $src workspace/tto/split/$m datasets=$DS 2>&1 | grep -E "FAILED|Error|Traceback" | cut -c1-200
  for a in tto tto_gtcam pred_gtcam; do
    echo "== score $m $a $(date)"
    $PY scripts/eval_tto.py $src workspace/tto/split/$m/$a $DS recon_unposed --workers 1 2>&1 | tail -n 4
  done
done
echo "== done $(date)"
