#!/bin/bash
# Download the development set (scripts/devset/scenes.py) to /cluster (HDD; workspace/benchmark_dataset/dev links there).
# Resumable (wget -c, existing files are skipped). CPU job:
#   sbatch --job-name=dev_dl --partition=rtx_5090 --gres=gpu:0 --cpus-per-task=4 --mem=8G --time=06:00:00 \
#     --output=/scratch/vc17/pr26rb00/jobs/gmr/%x_%j.log --wrap "bash scripts/devset/download.sh"
# The ETH3D archive is a .7z (no 7z binary on tum2): extracted with py7zr from PyPI through uvx (2026-12-05).
set -e
cd ~/TUM-practical-compact-3d-distillation
export CUDA_VISIBLE_DEVICES=""
D=/cluster/vc17/pr26rb00/dev_dataset
mkdir -p $D/dl $D/dtu/Cameras $D/eth3d $D/12scenes
echo "== $(hostname) $(date)"

# DTU: 8 scans x 49 images from the 130 GB Rectified.zip by range requests (~1.1 GB); DTU-49's camera files
.venv/bin/python scripts/devset/fetch_dtu.py $D/dtu
cp -n workspace/benchmark_dataset/dtu/Cameras/0000*_cam.txt $D/dtu/Cameras/

# ETH3D high-res multi-view test scenes: distorted JPGs + dslr_calibration_jpg, as the benchmark's ETH3D (3.8 GB)
wget -q -c -O $D/dl/multi_view_test_dslr_jpg.7z https://www.eth3d.net/data/multi_view_test_dslr_jpg.7z
echo "[eth3d] downloaded"
if [ ! -e $D/eth3d/.DONE ]; then
    # into a new empty folder, run from outside it; then the scene folders move up into eth3d/
    rm -rf $D/eth3d_x && mkdir -p $D/eth3d_x && (cd / && ~/.local/bin/uvx --from py7zr py7zr x $D/dl/multi_view_test_dslr_jpg.7z $D/eth3d_x)
    for c in $(find $D/eth3d_x -maxdepth 3 -type d -name dslr_calibration_jpg); do mv "$(dirname "$c")" $D/eth3d/; done
    touch $D/eth3d/.DONE
fi
echo "[eth3d] extracted: $(ls $D/eth3d | tr '\n' ' ')"

# 12-Scenes: 4 zips (12.6 GB), extracted with Python's zipfile (no unzip on tum2)
for z in apt1 apt2 office1 office2; do
  if [ ! -f $D/12scenes/$z.DONE ]; then
    wget -q -c -O $D/dl/$z.zip http://graphics.stanford.edu/projects/reloc/data/$z.zip
    .venv/bin/python -m zipfile -e $D/dl/$z.zip $D/12scenes/ && touch $D/12scenes/$z.DONE
  fi
  echo "[12scenes] $z done"
done
du -sh $D/*
echo "== done $(date)"
