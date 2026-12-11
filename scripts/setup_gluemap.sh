#!/bin/bash
# GLUEMAP (third_party/gluemap, colmap/gluemap, CVPR 2026) environment on tum2: a conda-forge env (micromamba) with
# Ceres / Eigen / METIS / Boost / compilers for its C++ extension pygluemap and PyTorch from conda-forge (the same
# libstdc++ as Ceres; GLUEMAP pins torch 2.4.1 + CUDA 12.4, which can't run on the RTX 5090, so CUDA >= 12.8 here),
# GLUEMAP's pip dependencies (its pins, except torch / torchvision / numpy from conda and opencv headless: the nodes
# have no libGL), the editable build of GLUEMAP, its four checkpoints, and a check. Idempotent: every step is
# skipped when done. Optionally runs a command afterwards (the smoke test).
# Usage: sbatch scripts/setup_gluemap.sh ["command to run after the setup"]
# Env: /scratch/vc17/pr26rb00/envs/gluemap (python: $GLUEMAP_ENV/bin/python), checkpoints:
# /scratch/vc17/pr26rb00/gluemap/checkpoints. knowledge: gluemap-baseline.
#SBATCH --job-name=gluemap_setup
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/vc17/pr26rb00/jobs/gluemap/%x_%j.log
set -e
cd ~/TUM-practical-compact-3d-distillation
S=/scratch/vc17/pr26rb00
export MAMBA_ROOT_PREFIX=$S/micromamba GLUEMAP_ENV=$S/envs/gluemap CKPT=$S/gluemap/checkpoints TMPDIR=/tmp
export PIP_CACHE_DIR=$S/.cache/pip HF_HOME=$S/.cache/huggingface TORCH_HOME=$S/.cache/torch
# micromamba finds the __cuda virtual package through nvidia-smi, which fails on the nodes (NVML driver/library
# version mismatch; CUDA itself works), and without it conda-forge's GPU PyTorch is unsolvable
export CONDA_OVERRIDE_CUDA=12.8
MM=$MAMBA_ROOT_PREFIX/bin/micromamba
fetch() {  # the compute nodes have no curl
    .venv/bin/python -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$1" "$2"
}
echo "== $(hostname) $(date)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true

if [ ! -x $MM ]; then
    mkdir -p $MAMBA_ROOT_PREFIX
    fetch https://micro.mamba.pm/api/micromamba/linux-64/latest $TMPDIR/micromamba.tar.bz2
    tar -xjf $TMPDIR/micromamba.tar.bz2 -C $MAMBA_ROOT_PREFIX bin/micromamba
fi
$MM --version
$MM info | grep -A4 -i 'virtual packages' || true

if [ ! -x $GLUEMAP_ENV/bin/python ]; then
    # GLUEMAP's INSTALL.md pins (eigen 3.4.0, ceres 2.2.0, metis 5.1.0, boost 1.85.0); fall back to unpinned if the
    # newer PyTorch can't be solved with them
    $MM create -y -p $GLUEMAP_ENV -c conda-forge python=3.11 "pytorch-gpu>=2.7" torchvision "cuda-version>=12.8,<13" \
        eigen=3.4.0 ceres-solver=2.2.0 metis=5.1.0 boost=1.85.0 compilers cmake ninja git pip ||
    { rm -rf $GLUEMAP_ENV; $MM create -y -p $GLUEMAP_ENV -c conda-forge python=3.11 "pytorch-gpu>=2.7" torchvision "cuda-version>=12.8,<13" \
        eigen ceres-solver metis boost compilers cmake ninja git pip; }
fi
eval "$($MM shell hook -s bash)"
micromamba activate $GLUEMAP_ENV
command -v git >/dev/null || $MM install -y -p $GLUEMAP_ENV -c conda-forge git  # the nodes have no git (pip needs it)
PY=$GLUEMAP_ENV/bin/python
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_arch_list())"

if ! $PY -c "import kornia, lightglue, pycolmap, pyceres, uniception, pytorch_lightning" 2>/dev/null; then
    # keep conda's torch / torchvision / numpy
    $PY -c "import torch, torchvision, numpy; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\nnumpy=={numpy.__version__}')" > $TMPDIR/constraints.txt
    $PY -m pip install -q -c $TMPDIR/constraints.txt scipy==1.17.1 pycolmap-cuda12==4.0.4 pyceres==2.6 h5py==3.16.0 \
        networkx==3.6.1 Pillow==12.2.0 tqdm==4.67.3 einops==0.8.2 kornia==0.8.2 imagesize==2.0.0 safetensors==0.7.0 \
        pyyaml==6.0.3 faiss-cpu==1.13.2 hydra-core==1.3.2 omegaconf==2.3.0 huggingface_hub==1.12.0 \
        opencv-python-headless==4.13.0.92 plyfile==1.1.3 scikit-learn==1.8.0 uniception==0.1.7 \
        pytorch-lightning==2.6.1 pytorch-metric-learning==2.9.0 \
        "lightglue @ git+https://github.com/cvg/LightGlue.git@eb42fee2d71449efb0aa5c10549752b5d75384d8"
    if $PY -m pip show -q opencv-python 2>/dev/null; then  # pulled in by a dependency: needs libGL
        $PY -m pip uninstall -q -y opencv-python
        $PY -m pip install -q --force-reinstall --no-deps opencv-python-headless==4.13.0.92
    fi
    # uniception lists torchaudio but imports it only in its install scripts; PyPI's build doesn't match conda's torch
    $PY -m pip uninstall -q -y torchaudio || true
fi

# our models as GLUEMAP backbones (scripts/gluemap_ours.py): DéjàView imports accelerate and open3d at module level,
# DA3's network addict; --no-deps keeps everything above unchanged
$PY -m pip show -q accelerate open3d addict 2>/dev/null || $PY -m pip install -q --no-deps accelerate==1.8.1 open3d==0.19.0 addict==2.4.0
# open3d's own requirements (it imports plotly and dash at import time), pinned to the main .venv's versions
$PY -m pip show -q dash 2>/dev/null || $PY -m pip install -q dash==4.4.1 plotly==7.1.0 flask==3.1.3 werkzeug==3.1.9 \
    pandas==3.0.6 nbformat==5.11.1 configargparse==1.8.0 pyquaternion==0.9.9 ipywidgets numpy==$($PY -c "import numpy; print(numpy.__version__)")

if ! $PY -c "import pygluemap" 2>/dev/null; then
    CMAKE_PREFIX_PATH=$GLUEMAP_ENV $PY -m pip install -q --no-deps -e third_party/gluemap 2>&1 | tail -20
fi

mkdir -p $CKPT
[ -s $CKPT/dino_salad.ckpt ] || fetch https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt $CKPT/dino_salad.ckpt
$PY - <<'EOF'
import os
from huggingface_hub import hf_hub_download
ck = os.environ["CKPT"]
for repo, f, name in [("yyfz233/Pi3", "model.safetensors", "pi3.safetensors"),
                      ("facebook/VGGSfM", "vggsfm_v2_tracker.pt", "vggsfm_v2_0_0_track_predictor.bin"),
                      ("doppelgangers25/doppelgangers_plusplus", "checkpoint-dg+visym.pth", "checkpoint-dg+visym.pth")]:
    dst = os.path.join(ck, name)
    if not os.path.exists(dst):
        os.symlink(hf_hub_download(repo, f), dst)
    print(name, os.path.getsize(dst) // 2**20, "MB")
EOF

echo "--- check"
cd third_party/gluemap
$PY - <<'EOF'
import torch
x = torch.randn(2048, 2048, device="cuda")
print("matmul on", torch.cuda.get_device_name(), torch.cuda.get_device_capability(), float((x @ x).abs().mean()))
import cv2, pycolmap, pyceres, pygluemap
print("pycolmap", pycolmap.__version__, "cuda", pycolmap.has_cuda, "| pygluemap", pygluemap.__file__)
import thirdparty.path_to_thirdparty  # noqa: F401
from gluemap.utils.model_loader import load_models  # noqa: F401
from benchmark.run_benchmark import run_single_dataset  # noqa: F401
print("gluemap imports ok")
EOF
cd ../..
git -C third_party/gluemap status --short | head -5
echo "== setup done $(date)"
if [ -n "$1" ]; then
    echo "--- $1"
    bash -c "$1"
fi
