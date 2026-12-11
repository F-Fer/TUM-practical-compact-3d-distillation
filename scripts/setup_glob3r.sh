#!/bin/bash
# Glob3R (third_party/Glob3R: aigc3d/Glob3R, Deng et al., NeurIPS 2026, arXiv 2607.09225) environment on tum2, following
# its docs/installation.md without system packages: a conda-forge env (micromamba) with Python 3.12, SuiteSparse 7.10.1,
# the CUDA 12.8 compiler and headers, cuDSS 0.7.1 as in its docs (BAE's solver extension links it and fails to compile with 1.0; the nodes have no system cuDSS and no
# CUDA toolkit) and GCC 13; pip: its torch 2.9.0 + cu128 wheel (sm_120 for the RTX 5090), its requirements.txt pins
# (opencv headless instead of opencv-python: the nodes have no libGL), scikit-sparse built against the env's SuiteSparse,
# then its pinned backend submodules PyPose / BAE / InstantSfM (--no-deps, as its scripts/install_backend.sh, which
# expects cuDSS in /usr; built for sm_120) and Glob3R itself (editable). Weights in /scratch/vc17/pr26rb00/glob3r/weights
# (pytorch_model.bin, dino_salad.ckpt, dinov2_vitb14_pretrain.pth, dinov2_vitb14_reg4_pretrain.pth). Ends with its CUDA
# check (BAE initialises CUDA on import). Idempotent: every step is skipped when done. Optionally runs a command afterwards.
# Usage: sbatch scripts/setup_glob3r.sh ["command to run after the setup"]
# Env: source scripts/glob3r_env.sh (python: $GLOB3R_ENV/bin/python). knowledge: glob3r-baseline.
#SBATCH --job-name=glob3r_setup
#SBATCH --partition=rtx_5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/vc17/pr26rb00/jobs/glob3r/%x_%j.log
set -e
cd ~/TUM-practical-compact-3d-distillation
S=/scratch/vc17/pr26rb00
export MAMBA_ROOT_PREFIX=$S/micromamba GLOB3R_ENV=$S/envs/glob3r TMPDIR=/tmp
export PIP_CACHE_DIR=$S/.cache/pip
export CONDA_OVERRIDE_CUDA=12.8  # micromamba's __cuda detection fails on the nodes (see setup_gluemap.sh)
MM=$MAMBA_ROOT_PREFIX/bin/micromamba
G=third_party/Glob3R
echo "== $(hostname) $(date)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true

if [ ! -x $GLOB3R_ENV/bin/python ]; then
    $MM create -y -p $GLOB3R_ENV -c conda-forge python=3.12 pip "suitesparse=7.10.1" "cuda-version=12.8" cuda-nvcc \
        cuda-cudart-dev libcusparse-dev libcusolver-dev libcublas-dev libcurand-dev cuda-nvrtc-dev cuda-profiler-api \
        "libcudss-dev=0.7.1.4" "gcc=13" "gxx=13" ninja git "cython<3.2" "setuptools>=77" wheel
fi
# cuDSS 0.7.1 as in its docs/installation.md: with conda-forge's 1.0 BAE's solver extension doesn't compile
if ! grep -q "define CUDSS_VERSION_MAJOR 0" $GLOB3R_ENV/include/cudss.h 2>/dev/null; then
    $MM install -y -p $GLOB3R_ENV -c conda-forge "libcudss-dev=0.7.1.4" "cuda-version=12.8"
fi
source scripts/glob3r_env.sh
PY=$GLOB3R_ENV/bin/python
which nvcc g++; nvcc --version | tail -2
find $GLOB3R_ENV -name 'cudss.h' -o -name 'libcudss.so*' | head -5

if ! $PY -c "import torch" 2>/dev/null; then
    $PY -m pip install -q torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
fi
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_arch_list())"

if ! $PY -c "import sksparse.cholmod" 2>/dev/null; then
    $PY -m pip install -q numpy==1.26.4 scipy==1.13.0
    $PY -m pip install -q --no-cache-dir --no-build-isolation --no-binary=scikit-sparse scikit-sparse==0.4.15
fi
if ! $PY -c "import gtsam, pyceres, kornia, open3d, warp, faiss, evo, plyfile, cv2" 2>/dev/null; then
    grep -v -E "^(torch|torchvision|opencv-python)==" $G/requirements.txt > $TMPDIR/glob3r_req.txt
    $PY -m pip install -q --no-build-isolation -r $TMPDIR/glob3r_req.txt opencv-python-headless==4.10.0.84
    if $PY -m pip show -q opencv-python 2>/dev/null; then  # pulled in by a dependency: needs libGL
        $PY -m pip uninstall -q -y opencv-python
        $PY -m pip install -q --force-reinstall --no-deps opencv-python-headless==4.10.0.84
    fi
fi

# the pinned backend (its scripts/install_backend.sh without the /usr checks); in-tree builds of the submodules
export USE_CUDSS=1 MAX_JOBS=8
for m in pypose bae instantsfm; do
    if ! $PY -m pip show -q $m 2>/dev/null; then
        echo "--- installing $m ($(git -C $G/third_party/$m rev-parse --short HEAD))"
        L=$S/jobs/glob3r/build_${m}_${SLURM_JOB_ID:-x}.log
        if ! $PY -m pip install -v --no-cache-dir --no-deps --no-build-isolation $G/third_party/$m > $L 2>&1; then
            grep -n -E "error|Error" $L | grep -v -i warn | head -40; echo "build of $m failed, full log: $L"; exit 1
        fi
    fi
done
$PY -m pip show -q glob3r 2>/dev/null || $PY -m pip install -q --no-deps --no-build-isolation -e $G

echo "--- check"
cd $G
$PY - <<'EOF'
import ctypes
import torch
import bae.sparse.solve
from glob3r.optimization.solver import SparseConjugateGradient
ctypes.CDLL("libcudss.so")
a = torch.tensor([[4., 1.], [1., 3.]], device="cuda", dtype=torch.float64).to_sparse_csr()
b = torch.tensor([1., 2.], device="cuda", dtype=torch.float64)
x = SparseConjugateGradient(tol=1e-8, equilibrate=True)(a, b)
assert torch.allclose(a @ x, b, atol=1e-7)
print(torch.__version__, torch.cuda.get_device_name(0), "solver ok")
import gtsam, pyceres, sksparse.cholmod, open3d, kornia, pypose, instantsfm  # noqa: F401
from glob3r.optimization.reconstruction import ReconstructionOptimizer  # noqa: F401
from glob3r.inference import unordered  # noqa: F401
print("glob3r imports ok")
EOF
cd ../..
git -C $G status --short | head -5
echo "== setup done $(date)"
if [ -n "$1" ]; then
    echo "--- $1"
    bash -c "$1"
fi
