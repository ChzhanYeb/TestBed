#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/cuda/bin:$PATH"
cd /home/chzhanyeb/AiInfra/CUDA/oplib
nvcc -O3 -std=c++17 -arch=sm_89 --use_fast_math -I. -Icommon tools/reduce_debug.cu -o build/reduce_debug -lcuda
./build/reduce_debug "${1:-1048576}"