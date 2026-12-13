#!/bin/bash
# Test of scripts/solv3r_reconstruct.py on one held-out ScanNet++ scene (100 frames, keyframes) and one HiRoom dev scene (all views), from the image folders; the scores of the saved files are checked
# against GT with the benchmark's AUC@3 / AUC@30 to confirm the standalone pipeline gives the numbers of the study. Output: workspace/study/reconstruct_test.log
#SBATCH --job-name=solv3r_recon
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f scripts/solv3r_reconstruct.py ] || { echo "not in the repository root: $PWD"; exit 1; }
PY=${PY:-.venv/bin/python}
mkdir -p workspace/study/reconstruct_test
echo "== $(hostname) $(date)"
$PY - <<'PYEOF' 2>&1 | grep -v -i -E "warning"
import os, subprocess, sys, json, numpy as np, torch
sys.path.insert(0, "scripts"); sys.path.insert(0, "third_party/solv3r")
import run_tto_pba as pba
from depth_anything_3.bench.utils import compute_pose
from depth_anything_3.utils.geometry import as_homogeneous
src = "workspace/evaluation/dvlt/model_results"
def scene(ds, idx):
    d = os.path.join(src, ds)
    sc = sorted(os.path.dirname(p) for p, _, _ in os.walk(d) if os.path.basename(p) == "unposed")
    return sc[idx]
for ds, idx, name in (("scannetpp", pba.DEV["scannetpp"], "scannetpp_heldout0"), ("hiroom", 0, "hiroom_dev0")):
    sd = scene(ds, idx)
    gt = dict(np.load(os.path.join(sd, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))
    files = [str(f) for f in gt["image_files"]]
    out = f"workspace/study/reconstruct_test/{name}.npz"
    r = subprocess.run([".venv/bin/python", "scripts/solv3r_reconstruct.py", *files, out], capture_output=True, text=True)
    print((r.stdout.strip().splitlines() or ["(no output) " + r.stderr[-300:]])[-1])
    o = np.load(out)
    m = compute_pose(torch.from_numpy(as_homogeneous(o["extrinsics"])), torch.from_numpy(as_homogeneous(gt["extrinsics"])))
    print(f"[reconstruct-check] {name}: S={len(files)} saved depth {o['depth'].shape} AUC@3 {100*float(m['auc03']):.1f} AUC@30 {100*float(m['auc30']):.1f}")
PYEOF
echo "== done $(date)"
