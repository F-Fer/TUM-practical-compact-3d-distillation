#!/bin/bash
# recovery curve of the photometric TTO against the rotation error of its start, per model (tto_init_error.py), dev scenes
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
EV=$HOME/dev/TUM-practical-compact-3d-distillation/workspace/evaluation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p workspace/study
for m in DA3-SMALL DA3-BASE DA3-LARGE-1.1 dvlt VGGT-1B Pi3 solv3r_C8; do
  src=$EV/$m; [ "$m" = solv3r_C8 ] && src=workspace/evaluation/solv3r_C8
  echo "== $m $(date)"
  $PY scripts/tto_init_error.py $src workspace/study/init_$m.jsonl 2>&1 | grep -E "^\[init\]|Error|Traceback" | cut -c1-200
done
echo "== done $(date)"
