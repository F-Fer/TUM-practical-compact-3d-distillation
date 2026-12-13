#!/bin/bash
# Does the output-space TTO's solution have a lower loss than the latent optimum? diag with probe_tto=true (3 Adam steps only; the rows carry
# init_loss_explicit (must equal the step-0 loss), tto_loss_explicit and tto_auc03). Waits for run_alt2_tum1.sh.
# tmux new -d -s solv3r_probe "cd ~/dev/TUM-dvlt-antonin && scripts/run_probe_tum1.sh 2>&1 | tee workspace/study/probe.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while ! grep -q "== done" workspace/study/alt2.log 2>/dev/null; do sleep 30; done
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1500 ]; do sleep 30; done
echo "== probe $(date)"
rm -f workspace/study/diag_probe.jsonl
$PY scripts/solv3r_latent_study.py diag workspace/evaluation/solv3r_C8 workspace/study/diag_probe.jsonl datasets=hiroom calls=8 losses=vgg,grey lrs=1e-4 iters=1 eval_every=3 probe_tto=true 2>&1 | grep -E "Traceback|Error|FAILED" | cut -c1-200 | head -4
echo "== done $(date)"
