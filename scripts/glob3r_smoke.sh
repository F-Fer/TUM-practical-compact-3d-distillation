#!/bin/bash
# Glob3R smoke test (run at the end of scripts/setup_glob3r.sh): two HiRoom scenes, DTU scan105 and ETH3D facade (the
# largest scene in RAM), pose scores, then HiRoom recon F1. Exits non-zero unless every scene reconstructs with >= 80%
# of its frames registered, the HiRoom pose AUC@30 is >= 50 and F1 >= 0.3, so full runs chained with afterok only start
# on a working pipeline.
# Usage: sbatch scripts/setup_glob3r.sh "bash scripts/glob3r_smoke.sh"
set -e
cd ~/TUM-practical-compact-3d-distillation
D=workspace/tto/glob3r/smoke
rm -rf $D
(source scripts/glob3r_env.sh && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp &&
 $GLOB3R_ENV/bin/python scripts/glob3r_run.py workspace/evaluation/dvlt $D datasets=hiroom,dtu64,eth3d \
    scenes=20241230/828745/cam_sampled_05,20241230/828738/cam_sampled_08,scan105,facade) 2>&1 |
    grep --line-buffered -v -i -E "it/s\]|s/it\]"
/usr/bin/env -u LD_LIBRARY_PATH .venv/bin/python scripts/colmap_score.py $D
CUDA_VISIBLE_DEVICES= /usr/bin/env -u LD_LIBRARY_PATH .venv/bin/python scripts/eval_tto.py workspace/evaluation/dvlt $D \
    hiroom recon_unposed --workers 1 2>&1 | tail -8
/usr/bin/env -u LD_LIBRARY_PATH .venv/bin/python - $D <<'EOF'
import glob, json, sys
import numpy as np
d = sys.argv[1]
fails = []
scenes = glob.glob(f"{d}/scenes/*/*.npz") + glob.glob(f"{d}/scenes/*/*/*/*.npz")
for p in scenes:
    z = np.load(p)
    info = json.loads(str(z["info"]))
    print(f"{p}: {info['num_reg']}/{info['num_frames']} registered, {info['opt_s']:.1f} s")
    if info["reg_rate"] < 0.8:
        fails.append(p)
if len(scenes) != 4:
    fails.append(f"{len(scenes)} scenes written, expected 4")
pose = json.load(open(f"{d}/metric_results/hiroom_pba.json"))
auc30 = np.mean([v["auc30"] for k, v in pose.items() if k != "mean" and isinstance(v, dict)])
f1 = json.load(open(f"{d}/metric_results/hiroom_recon_unposed.json"))["mean"]["fscore"]
print(f"HiRoom smoke: AUC@30 {100 * auc30:.1f}, F1 {f1:.3f}")
if auc30 < 0.5 or f1 < 0.3:
    fails.append("HiRoom AUC@30 or F1 too low")
for f in fails:
    print("SMOKE FAIL:", f)
sys.exit(1 if fails else 0)
EOF
echo "SMOKE OK"
