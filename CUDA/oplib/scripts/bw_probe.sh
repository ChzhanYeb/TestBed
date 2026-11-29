#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/cuda/bin:$PATH"
ROOT=/home/chzhanyeb/AiInfra/CUDA/oplib
cd "$ROOT"
mkdir -p build results
nvcc -O3 -std=c++17 -arch=sm_89 --use_fast_math -I. -Icommon tools/bw_probe.cu -o build/bw_probe -lcuda
echo "=== built ==="
./build/bw_probe