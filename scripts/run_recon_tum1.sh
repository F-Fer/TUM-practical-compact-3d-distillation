#!/bin/bash
# Recon_unposed (F1 after TSDF fusion) of the Solv3R study on the dev scenes of HiRoom, 7-Scenes and ScanNet++ (ETH3D is left out: its
# fusion needs up to 58 GB of RAM, which the shared tum1 can't give; DTU-49 would need its own inference). Per C: the saved baseline
# predictions (run_bench eval_only), then pho_it25 and fmh_it25 (eval_tto.py). One fusion worker.
# tmux new -d -s solv3r_recon "cd ~/dev/TUM-dvlt-antonin && scripts/run_recon_tum1.sh 2>&1 | tee workspace/solv3r_recon.log"
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/dev/TUM-practical-compact-3d-distillation/.venv/bin/python}
DS=hiroom,7scenes,scannetpp
SCENES=20241230/828738/cam_sampled_08,20241230/828744/cam_sampled_04,20241230/828745/cam_sampled_05,20241230/828749/cam_sampled_12,20241230/828750/cam_sampled_08,20241230/828757/cam_sampled_06,20241230/828760/cam_sampled_04,20241230/828761/cam_sampled_11,20241230/828763/cam_sampled_12,20241230/828766/cam_sampled_10,chess,fire,09c1414f1b,1ada7a0617,21d970d8de
for c in ${CS:-16 8 4 3 2}; do
    src=workspace/evaluation/solv3r_C$c
    echo "== [baseline] C=$c $(date)"
    $PY scripts/run_bench.py --solv3r-calls $c jgkwak/solv3r "eval.datasets=[$DS]" "eval.modes=[recon_unposed]" "eval.scenes=[$SCENES]" \
        eval.eval_only=true inference.num_fusion_workers=1 2>&1 | grep -v -i -E "warning|it/s\]|s/it\]" | tail -n 4
    for fam in pho fmh; do
        echo "== [$fam] C=$c $(date)"
        $PY scripts/eval_tto.py "$src" "workspace/tto/solv3r_C$c/${fam}_it25" $DS recon_unposed --workers 1 2>&1 | tail -n 8
    done
done
echo "== done $(date)"
