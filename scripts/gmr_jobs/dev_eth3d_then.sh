#!/bin/bash
# After the ETH3D dev extraction: feed-forward predictions on dev_eth3d (both models), then DéjàView dev batches: the
# first batch file on dev_eth3d only (it runs on DTU / 12-Scenes in another job: two jobs must not write one run), the
# others on all three dev sets.
# Run as: sbatch ... --wrap "bash scripts/gmr_jobs/dev_eth3d_then.sh <eth3d-only batch> <batch file> ..."
cd ~/TUM-practical-compact-3d-distillation
D=/cluster/vc17/pr26rb00/dev_dataset
if [ ! -e $D/eth3d/.DONE ]; then  # the extraction job leaves the scenes in eth3d_x
    # a scene is the folder that holds dslr_calibration_jpg, at whatever depth the archive put it
    for c in $(find $D/eth3d_x -maxdepth 3 -type d -name dslr_calibration_jpg); do mv "$(dirname "$c")" $D/eth3d/; done
    [ "$(ls $D/eth3d | wc -l)" -ge 12 ] && touch $D/eth3d/.DONE || { echo "ETH3D layout unexpected:"; find $D/eth3d_x -maxdepth 3 | head; exit 1; }
fi
ls $D/eth3d
bash scripts/devset/predict.sh dev_eth3d
DATASETS=dev_eth3d bash scripts/gmr_jobs/dev_batch.sh dvlt $1
shift
for b in "$@"; do bash scripts/gmr_jobs/dev_batch.sh dvlt $b; done
