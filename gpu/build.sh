#!/bin/bash
# gpu/build.sh   builds build/solve_gpu. Run from the repo root. No sudo.
# Uses nvcc if it is installed (dolap has CUDA 12.3). If not, gets NVIDIA's CUDA 13 compiler and cuSPARSE from pip
# into build/cuda, nothing outside the repo folder. That needs an NVIDIA driver of version 580 or newer.
set -eu
mkdir -p build
FLAGS= ; LIBS=
if ! command -v nvcc > /dev/null; then
    if [ ! -f build/cuda/ready ]; then
        rm -rf build/cuda
        python3 -m venv build/cuda
        build/cuda/bin/pip install -q nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-cuda-cccl nvidia-cusparse
        touch build/cuda/ready
    fi
    NVCC=$(find "$PWD/build/cuda" -name nvcc -type f | head -1)
    CU=$(dirname "$(dirname "$NVCC")")
    SP=$(dirname "$(dirname "$(find "$PWD/build/cuda" -name cusparse.h | head -1)")")
    JIT=$(dirname "$(find "$PWD/build/cuda" -name 'libnvJitLink.so*' | head -1)")
    PATH=$CU/bin:$PATH
    FLAGS="-I$CU/include -I$SP/include"
    LIBS="-L$CU/lib -L$SP/lib -Xlinker -rpath=$SP/lib -Xlinker -rpath=$JIT -Xlinker -rpath-link=$JIT"
    [ -e "$SP/lib/libcusparse.so" ] || ln -s "$(basename "$(ls "$SP"/lib/libcusparse.so.* | head -1)")" "$SP/lib/libcusparse.so"
fi
nvcc -O3 -arch=all-major -std=c++17 --extended-lambda -Xcompiler -fopenmp -Isrc -Igpu $FLAGS -c gpu/solve_gpu.cu -o build/solve_gpu.o
g++ -O3 -std=c++17 -fopenmp -Isrc -c src/mps.cpp -o build/mps.o
nvcc build/solve_gpu.o build/mps.o -o build/solve_gpu $LIBS -lcusparse -lgomp
echo "built build/solve_gpu"
