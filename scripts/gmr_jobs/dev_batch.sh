#!/bin/bash
# GMR versions on the development set (scripts/dev_datasets.py; feed-forward predictions in workspace/evaluation_dev/<model>):
# runs every line of a batch file in turn, then summarises them (sba_sum.py: per-set AUC@3, AUC@1, AUC@30, time, memory).
# A line is "<name> gmr|sba|pba <key=value ...>" (gmr_ba.py / sba_fast.py / run_tto_pba.py options; '#' lines are
# skipped); the run goes to workspace/tto/<model>/gmrv/<name>. "from=<name>" starts from that earlier run's saved
# predictions instead of the feed-forward ones (pre-alignment: a pba line, then a gmr line from it; its time is the sum).
# Runs resume per scene (a scene in the metrics JSON is skipped), so a batch can be re-submitted after a timeout or with
# more datasets. gmr / sba: save=0 unless the line sets it (no F1 on the dev set); pba lines save (a later line reads it).
# Run as: sbatch --job-name=gmrv --partition=rtx_5090 --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=06:00:00 \
#   --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log --wrap "bash scripts/gmr_jobs/dev_batch.sh <model> <batch file>"
# DATASETS (default dev_dtu,dev_12scenes,dev_eth3d) restricts the sets; set it in --wrap, not with sbatch --export
# (which splits its value at the commas). Two jobs may run one batch on disjoint sets at once (metrics are per set,
# logs are logs/<name>.<sets>.log); a line with its own datasets= must then be left out of one of them.
cd ~/TUM-practical-compact-3d-distillation
PY=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=/tmp
M=$1; B=$2
DS=${DATASETS:-dev_dtu,dev_12scenes,dev_eth3d}
LT=${DATASETS:+.${DATASETS//,/+}}  # log suffix when DATASETS is set: jobs on other sets of the same batch keep their own logs
SRC=workspace/evaluation_dev/$M
O=workspace/tto/$M/gmrv
mkdir -p $O/logs
filt() { grep --line-buffered -v -i -E "warning|it/s\]|s/it\]"; }
echo "== $(hostname) dev_batch $M $B ($DS)"; date
names=()
while read -r name tool opts; do
    [ -z "$name" ] || [ "${name:0:1}" = "#" ] && continue
    names+=("$O/$name")
    echo "-- $name $tool $opts"; date
    src=$SRC; rest=()
    for o in $opts; do case $o in from=*) src=$O/${o#from=} ;; *) rest+=("$o") ;; esac; done
    mkdir -p $O/$name && echo "$src" > $O/$name/source.txt  # plot_gmrv.py adds the source run's time
    case $tool in
        gmr) $PY scripts/gmr_ba.py $src $O/$name datasets=$DS subset=all save=0 "${rest[@]}" < /dev/null 2>&1 | filt > $O/logs/$name$LT.log ;;
        sba) $PY scripts/sba_fast.py $src $O/$name datasets=$DS subset=all save=0 "${rest[@]}" < /dev/null 2>&1 | filt > $O/logs/$name$LT.log ;;
        pba) $PY scripts/run_tto_pba.py $src $O/$name datasets=$DS "${rest[@]}" < /dev/null 2>&1 | filt > $O/logs/$name$LT.log ;;
        *) echo "unknown tool $tool"; continue ;;
    esac
    grep -E "Traceback|Error|FAILED" $O/logs/$name$LT.log | head -5
    $PY scripts/sba_sum.py $O/$name | tail -1
done < $B
echo "== summary"
$PY scripts/sba_sum.py "${names[@]}"
date
