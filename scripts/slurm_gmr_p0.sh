#!/bin/bash
# GMR scale-up, phase 0 (knowledge/ideas/guided-match-refinement.md): rebuild on tum2 what existed only on tum1.
#   1. B′ (T = 25) start states for all 81 pose scenes of SMALL / BASE / LARGE-1.1 -> workspace/tto/<model>/bp25
#   2. the refiners of 2026-11-25: a (held-out HiRoom + ScanNet++), cva / cvb (dev + one half of them)
#   3. reference runs on the RTX 5090: SMALL dev from B′ (full + cheap config), from the raw prediction, clean-fold
#      held-out for SMALL / BASE / LARGE-1.1, raw starts for BASE / LARGE / DéjàView
#   4. scripts/gmr_jobs/p0_tail.sh, if present (read when this step starts, so it can be written meanwhile)
# Every step resumes (B′ and gmr_ba skip scored scenes, training is skipped when its last checkpoint exists).
# Usage: sbatch scripts/slurm_gmr_p0.sh
#SBATCH --job-name=gmr_p0
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log
set -uo pipefail
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=workspace/tto
L=$T/DA3-SMALL/gmr/logs
FT=$T/DA3-SMALL/gmr/ft
POSE=hiroom,7scenes,scannetpp,dtu64,eth3d
mkdir -p "$L" "$FT"
echo "== $(hostname)"; date; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }

# 1. B′ start states
for m in DA3-SMALL DA3-BASE DA3-LARGE-1.1; do
    [ -e "$T/$m/bp25/DONE" ] && continue
    $PY scripts/run_tto_pba.py "workspace/evaluation/$m" "$T/$m/bp25" iters=25 "datasets=$POSE" 2>&1 | filt > "$L/bp25_$m.log"
    n=$(find "$T/$m/bp25/model_results" -name results.npz | wc -l)
    echo "[p0] $m B′: $n scenes"; [ "$n" -ge 81 ] && touch "$T/$m/bp25/DONE"
    date
done

# 2. refiners (3k steps each, states: DA3-SMALL raw + its B′)
ST="workspace/evaluation/DA3-SMALL,$T/DA3-SMALL/bp25"
for spec in "a held-out" "cva cv_a" "cvb cv_b"; do
    set -- $spec
    [ -e "$FT/$1.3000.pt" ] && continue
    $PY scripts/gmr_train.py "$FT/$1.pt" "states=$ST" "subset=$2" 2>&1 | filt > "$L/train_$1.log"
    echo "[p0] trained $1: $(grep 'step 3000' "$L/train_$1.log")"; date
done

# scene lists of the clean folds: cva was trained on held-out[0::2] of HiRoom / ScanNet++, cvb on held-out[1::2];
# 7-Scenes / DTU / ETH3D were in neither and go to cva
cvlist() {
    $PY - "$1" "$2" <<'EOF'
import os, sys
src, fold = sys.argv[1], sys.argv[2]
DEV = {"hiroom": 10, "7scenes": 2, "scannetpp": 3, "dtu64": 4, "eth3d": 3}
out = []
for ds, n in DEV.items():
    d = os.path.join(src, "model_results", ds)
    names = sorted(os.path.relpath(os.path.dirname(p), d) for p, _, _ in os.walk(d) if os.path.basename(p) == "unposed")[n:]
    if ds in ("hiroom", "scannetpp"):
        out += names[1::2] if fold == "a" else names[0::2]
    elif fold == "a":
        out += names
print(",".join(out))
EOF
}
G() {  # G <model> <run> <src> [overrides]: one gmr_ba run, logged
    local m=$1 r=$2 s=$3; shift 3
    $PY scripts/gmr_ba.py "$s" "$T/$m/gmr/$r" pts=1024 stages=4@2,4,4,2,1 "$@" 2>&1 | filt > "$L/${m}_$r.log"
    echo "[p0] $m $r: $(grep -c '^\[gmr\]' "$L/${m}_$r.log") scenes"
}

# 3. reference runs
G DA3-SMALL t_a "$T/DA3-SMALL/bp25" "refiner_ckpt=$FT/a.pt"
G DA3-SMALL t_a_cheap "$T/DA3-SMALL/bp25" "refiner_ckpt=$FT/a.pt" res=240x320 nbr=6 stages=4@2,4,4,2 iters=15
G DA3-SMALL t_a_raw workspace/evaluation/DA3-SMALL "refiner_ckpt=$FT/a.pt"
date
for m in DA3-SMALL DA3-BASE DA3-LARGE-1.1; do
    G "$m" t_cv_ho "$T/$m/bp25" "refiner_ckpt=$FT/cva.pt" subset=held-out "scenes=$(cvlist "$T/$m/bp25" a)"
    G "$m" t_cv_ho "$T/$m/bp25" "refiner_ckpt=$FT/cvb.pt" subset=held-out "scenes=$(cvlist "$T/$m/bp25" b)"
    date
done
for m in DA3-BASE DA3-LARGE-1.1; do
    G "$m" t_a "$T/$m/bp25" "refiner_ckpt=$FT/a.pt"
    G "$m" t_a_raw "workspace/evaluation/$m" "refiner_ckpt=$FT/a.pt"
done
G dvlt t_a_raw workspace/evaluation/dvlt "refiner_ckpt=$FT/a.pt"
date

# 4. whatever was added meanwhile
[ -e scripts/gmr_jobs/p0_tail.sh ] && bash scripts/gmr_jobs/p0_tail.sh
date
