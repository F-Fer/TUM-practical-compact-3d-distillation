#!/bin/bash
# GMR scale-up, D0 (knowledge/ideas/guided-match-refinement.md): smoke test of the scaled pipeline, then the ARKit-only
# recipe of `ark` (3k steps, 1 source x 4 neighbours, the same 400 windows, SMALL raw / B′ states) through
# scripts/gmr_states.py + gmr_train2.py instead of gmr_train.py, scored like `ark` (SMALL dev from B′, match benchmark).
# Run as: sbatch --job-name=gmr_d0 <the options of slurm_gmr_train.sh> --wrap "bash scripts/gmr_jobs/d0.sh"
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=workspace/tto
FT=$T/DA3-SMALL/gmr/ft
E=$T/DA3-SMALL/gmr/eval
L=$T/DA3-SMALL/gmr/logs
S=workspace/gmr_data/states
A200=$T/DA3-SMALL/gmr/arkit
mkdir -p "$E" "$S" workspace/gmr_data/smoke
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
echo "== $(hostname) d0"; date
$PY scripts/gmr_states.py workspace/gmr_data/smoke "arkit200=$A200" --states S_raw,S_bp,D_raw --max_windows 4 2>&1 | filt > "$L/states_smoke.log"
tail -n 3 "$L/states_smoke.log"
$PY scripts/gmr_train2.py "$FT/smoke2.pt" data=arkit200:1 states_dir=workspace/gmr_data/smoke states=S_raw,S_bp,D_raw steps=30 log=10 \
    save_every=30 workers=2 resume=0 eval_every=30 2>&1 | filt > "$L/train2_smoke.log"
tail -n 6 "$L/train2_smoke.log"
grep -q "step 30 " "$L/train2_smoke.log" || { echo "[d0] smoke test failed"; exit 1; }
date
$PY scripts/gmr_states.py "$S" "arkit200=$A200" --states S_raw,S_bp,B_raw,B_bp,L_raw,D_raw 2>&1 | filt > "$L/states_arkit200.log"
echo "[d0] arkit200 states: $(ls $S/arkit200 | wc -l) windows"; date
[ -e "$FT/d0.3000.pt" ] || $PY scripts/gmr_train2.py "$FT/d0.pt" data=arkit200:1 states=S_raw,S_bp sources=1 pairs=4 steps=3000 2>&1 \
    | filt > "$L/train2_d0.log"
echo "[d0] $(grep 'step 3000' "$L/train2_d0.log")"; date
$PY scripts/gmr_ba.py "$T/DA3-SMALL/bp25" "$T/DA3-SMALL/gmr/t_d0_dev" pts=1024 stages=4@2,4,4,2,1 "refiner_ckpt=$FT/d0.pt" 2>&1 \
    | filt > "$L/DA3-SMALL_t_d0_dev.log"
$PY scripts/sba_sum.py "$T/DA3-SMALL/gmr/t_d0_dev" "$T/DA3-SMALL/gmr/t_ark_dev" | tail -n 3
[ -e "$E/dev_d0.json" ] || $PY scripts/gmr_eval.py "$E/dev_d0.json" "refiner_ckpt=$FT/d0.pt" 2>&1 | filt > "$L/eval_dev_d0.log"
[ -e "$E/dev_ark.json" ] || $PY scripts/gmr_eval.py "$E/dev_ark.json" "refiner_ckpt=$FT/ark.pt" 2>&1 | filt > "$L/eval_dev_ark.log"
tail -n 8 "$L/eval_dev_d0.log" "$L/eval_dev_ark.log"
date
