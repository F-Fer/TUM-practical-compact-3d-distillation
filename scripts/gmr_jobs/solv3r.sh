#!/bin/bash
# GMR on Solv3R (C = 16 calls, all views, camera head decode) instead of DéjàView, all 81 pose scenes, current one-recipe
# versions (gmr_ba.py VERSIONS since 2026-12-13), so the rows line up with results/gmr/gmr_scaling.md (DéjàView r_*).
# Antonin's earlier Solv3R + GMR runs (his clone, job 6244) used the gmr_ba.py of before 2026-12-13 (no depth grid).
# Parts:
#   FWD = Solv3R forward on the 81 scenes (scripts/solv3r_keyframe.py, full_calls=16, no keyframes), timed per scene
#         (rows in workspace/evaluation/solv3r_C16_rows.jsonl); the start prediction becomes the work dir
#         workspace/evaluation/solv3r_C16 and Solv3R + photometric TTO (T = 25, the same call) workspace/evaluation/solv3r_C16_pba;
#         both pose-scored with eval_tto.py;
#   GMR = turbo / fast / base / precise from it, seed 0, saved (versions_all.sh, SKIP_F1=1) to workspace/tto/solv3r_C16/gmrv_all/r_*;
#   F1  = recon_unposed (HiRoom, 7-Scenes, ScanNet++, ETH3D) of the start, the photometric TTO and the four versions (CPU).
# Run as (FWD and GMR in one GPU job, F1 after it):
#   sbatch --job-name=solv3r_gmr --partition=rtx_5090 --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=03:00:00 \
#     --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log scripts/gmr_jobs/solv3r.sh FWD GMR
#   sbatch --dependency=afterok:<id> --job-name=solv3r_f1 --partition=rtx_5090 --gres=gpu:0 --cpus-per-task=16 --mem=56G \
#     --time=06:00:00 --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log scripts/gmr_jobs/solv3r.sh F1
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp HF_HOME=/scratch/vc17/pr26rb00/.cache/huggingface
ALL=hiroom,7scenes,scannetpp,dtu64,eth3d
E=workspace/evaluation
M=solv3r_C16
G=workspace/tto/$M/gmrv_all
mkdir -p $G/logs
echo "== $(hostname) solv3r $*"; date
for part in "$@"; do
case $part in
FWD)
    # resumable per scene (the rows file); the save dirs are renamed only once every scene is done
    if [ ! -e $E/$M/model_results ]; then
        for sub in dev heldout; do
            $PY scripts/solv3r_keyframe.py $E/dvlt $E/${M}_rows.jsonl datasets=$ALL subset=$sub configs= full_calls=16 \
                save=$E/${M}_save < /dev/null 2>&1 | grep --line-buffered -E "^\[key\]|Error|Traceback|FAILED"
        done
        n=$(wc -l < $E/${M}_rows.jsonl)
        [ "$n" -ge 81 ] || { echo "only $n of 81 scenes done"; exit 1; }
        mv $E/${M}_save/full16_start $E/$M && mv $E/${M}_save/full16_tto $E/${M}_pba && rmdir $E/${M}_save
    fi
    for d in $M ${M}_pba; do
        [ -e $E/$d/metric_results/eth3d_pose.json ] || $PY scripts/eval_tto.py $E/$d $E/$d $ALL pose > $G/logs/${d}_pose.log 2>&1
        $PY - $E/$d <<'EOF'
import json, os, sys
r = {ds: json.load(open(os.path.join(sys.argv[1], "metric_results", f"{ds}_pose.json")))["mean"] for ds in "hiroom 7scenes scannetpp dtu64 eth3d".split()}
m = lambda k: 100 * sum(v[k] for v in r.values()) / len(r)
print(sys.argv[1], " ".join(f"{ds} {100 * v['auc03']:.1f}" for ds, v in r.items()), f"| AUC@3 {m('auc03'):.1f}  AUC@30 {m('auc30'):.1f}")
EOF
    done
    ;;
GMR)
    [ -e $E/$M/model_results ] || { echo "no Solv3R start prediction, run FWD first"; exit 1; }
    for v in turbo fast base precise; do SKIP_F1=1 bash scripts/gmr_jobs/versions_all.sh $M r_$v version=$v | grep -v "^== "; done
    ;;
F1)
    export CUDA_VISIBLE_DEVICES=""
    for d in $M ${M}_pba; do
        [ -e $E/$d/metric_results/eth3d_recon_unposed.json ] || $PY scripts/eval_tto.py $E/$d $E/$d hiroom,7scenes,scannetpp,eth3d \
            recon_unposed --workers 1 > $G/logs/${d}_f1.log 2>&1
        $PY scripts/sba_f1.py $E/$d
    done
    bash scripts/gmr_jobs/versions_f1.sh $M gmrv_all r_turbo r_fast r_base r_precise | grep -v "^== "
    ;;
esac
done
date
