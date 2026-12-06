#!/bin/bash
# GMR scale-up, step 2: photometric BA at the end (the pipeline order Finn wants: raw → GMR (W2) → PBA). Runs
# run_tto_pba.py from finished GMR runs and scores the result; by default iters=25 (B′'s configuration), other PBA
# options and the output suffix from the environment (OPTS, SUF), e.g. an LM-only polish:
#   SUF=pl1 OPTS="levels=1 lm_levels=0 save=false" bash scripts/gmr_jobs/w2p.sh DA3-SMALL:t_d2b_w2
# Run as: sbatch --job-name=gmr_w2p <options> --wrap "bash scripts/gmr_jobs/w2p.sh <model>:<run> ..."
#   (source workspace/tto/<model>/gmr/<run>, output workspace/tto/<model>/gmr/<run>_<SUF>)
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
T=workspace/tto
L=$T/DA3-SMALL/gmr/logs
POSE=hiroom,7scenes,scannetpp,dtu64,eth3d
SUF=${SUF:-p25}; OPTS=${OPTS:-iters=25}
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
echo "== $(hostname) w2p $SUF ($OPTS): $*"; date
for mr in "$@"; do
    m=${mr%%:*}; r=${mr#*:}; o=$T/$m/gmr/${r}_$SUF
    [ -e "$o/metric_results/eth3d_pba.json" ] || $PY scripts/run_tto_pba.py "$T/$m/gmr/$r" "$o" $OPTS "datasets=$POSE" 2>&1 \
        | filt > "$L/${m}_${r}_$SUF.log"
    $PY scripts/sba_sum.py "$T/$m/gmr/$r" "$o" 2>/dev/null | tail -n 2 | sed "s/^/$m /"
done
date
