#!/bin/bash
# GMR scale-up, step 2: photometric BA after W2 lowers the pose AUC (PBA's objective is biased near the true poses,
# knowledge/ideas/objective-bias-gt-start.md). Tests on SMALL dev (refiner d2b): PBA with a pose prior (w_pose), PBA on
# the depth only (poses, focal and radial fixed), and recon F1 (recon_unposed, 4 sets) of W2, W2 + depth-only PBA and
# W2 + B′'s PBA. knowledge/ideas/guided-match-refinement.md (PBA at the end).
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
T=workspace/tto; G=$T/DA3-SMALL/gmr; L=$G/logs
echo "== $(hostname) w2pts"; date
for w in 10 1000; do SUF=p25wp$w OPTS="iters=25 w_pose=$w save=false" bash scripts/gmr_jobs/w2p.sh DA3-SMALL:t_d2b_w2; done
SUF=pd OPTS="iters=25 poses=false focal=none radial=false" bash scripts/gmr_jobs/w2p.sh DA3-SMALL:t_d2b_w2
for r in t_d2b_w2 t_d2b_w2_pd t_d2a_w2 t_d2a_w2_p25; do
    [ -e $G/$r/metric_results/eth3d_recon_unposed.json ] || $PY scripts/eval_tto.py workspace/evaluation/DA3-SMALL $G/$r \
        hiroom,7scenes,scannetpp,eth3d recon_unposed --workers 1 > $L/DA3-SMALL_${r}_f1.log 2>&1
done
$PY scripts/sba_f1.py $G/t_d2b_w2 $G/t_d2b_w2_pd $G/t_d2a_w2 $G/t_d2a_w2_p25
date
