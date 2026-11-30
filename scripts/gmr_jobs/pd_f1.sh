#!/bin/bash
# GMR scale-up: photometric BA at the end on the depth only (cameras fixed; knowledge/ideas/guided-match-refinement.md,
# "PBA at the end, depth only") and recon F1 (recon_unposed, 4 sets) before and after it.
# Run as: sbatch --job-name=gmr_pdf1 <options> --wrap "bash scripts/gmr_jobs/pd_f1.sh <model>:<run> ..."
#   (source workspace/tto/<model>/gmr/<run> with saved predictions, output <run>_pd)
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
T=workspace/tto; L=$T/DA3-SMALL/gmr/logs
echo "== $(hostname) pd_f1 $*"; date
for mr in "$@"; do
    m=${mr%%:*}; r=${mr#*:}
    SUF=pd OPTS="iters=25 poses=false focal=none radial=false" bash scripts/gmr_jobs/w2p.sh $mr | grep -v "^20[0-9][0-9]-"
    for x in $r ${r}_pd; do
        [ -e $T/$m/gmr/$x/metric_results/eth3d_recon_unposed.json ] || $PY scripts/eval_tto.py workspace/evaluation/$m \
            $T/$m/gmr/$x hiroom,7scenes,scannetpp,eth3d recon_unposed --workers 1 > $L/${m}_${x}_f1.log 2>&1
    done
    $PY scripts/sba_f1.py $T/$m/gmr/$r $T/$m/gmr/${r}_pd | sed "s/^/$m /"
done
date
