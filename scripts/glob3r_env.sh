# Environment variables for Glob3R's env (scripts/setup_glob3r.sh); source it before running its Python.
# CUDA comes from conda-forge, whose headers and libraries live in $GLOB3R_ENV/targets/x86_64-linux: torch's extension
# builder (BAE, Glob3R's JIT csr_ops) expects them under $CUDA_HOME/{bin,include,lib64}, so CUDA_HOME is a directory of
# links into the env. LD_LIBRARY_PATH as in Glob3R's installation.md (SuiteSparse, cuDSS from the env).
export GLOB3R_ENV=${GLOB3R_ENV:-/scratch/vc17/pr26rb00/envs/glob3r}
export GLOB3R_WEIGHTS=${GLOB3R_WEIGHTS:-/scratch/vc17/pr26rb00/glob3r/weights}
export GLOB3R_CKPT=$GLOB3R_WEIGHTS/pytorch_model.bin
_T=$GLOB3R_ENV/targets/x86_64-linux
export CUDA_HOME=$GLOB3R_ENV/cuda_home
if [ ! -e $CUDA_HOME/lib64 ] && [ -d $_T ]; then
    mkdir -p $CUDA_HOME
    ln -sfn $GLOB3R_ENV/bin $CUDA_HOME/bin
    ln -sfn $_T/include $CUDA_HOME/include
    ln -sfn $_T/lib $CUDA_HOME/lib64
fi
export PATH=$GLOB3R_ENV/bin:$PATH
export CC=$GLOB3R_ENV/bin/gcc CXX=$GLOB3R_ENV/bin/g++ CUDAHOSTCXX=$GLOB3R_ENV/bin/g++
export CPATH=$GLOB3R_ENV/include:$_T/include${CPATH:+:$CPATH}
export LIBRARY_PATH=$GLOB3R_ENV/lib:$_T/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
export LD_LIBRARY_PATH=$GLOB3R_ENV/lib:$_T/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
for _d in $GLOB3R_ENV/include/libcudss/12 $_T/include/libcudss/12; do
    if [ -d $_d ]; then export CPATH=$_d:$CPATH; fi
done
for _d in $GLOB3R_ENV/lib/libcudss/12 $_T/lib/libcudss/12; do
    if [ -d $_d ]; then export LIBRARY_PATH=$_d:$LIBRARY_PATH LD_LIBRARY_PATH=$_d:$LD_LIBRARY_PATH; fi
done
export SUITESPARSE_INCLUDE_DIR=$GLOB3R_ENV/include/suitesparse SUITESPARSE_LIBRARY_DIR=$GLOB3R_ENV/lib
export TORCH_CUDA_ARCH_LIST=12.0  # RTX 5090 (sm_120)
export TORCH_EXTENSIONS_DIR=/scratch/vc17/pr26rb00/.cache/torch_extensions
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export PIP_CACHE_DIR=/scratch/vc17/pr26rb00/.cache/pip HF_HOME=/scratch/vc17/pr26rb00/.cache/huggingface
export TORCH_HOME=/scratch/vc17/pr26rb00/.cache/torch
unset LD_PRELOAD PYTHONPATH
