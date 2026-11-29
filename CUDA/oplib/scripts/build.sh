#!/usr/bin/env bash
# ============================================================================
#  oplib/scripts/build.sh  --  构建 opbench
# ============================================================================
set -euo pipefail
export PATH="/usr/local/cuda/bin:$PATH"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p build results

ARCH="${ARCH:-sm_89}"
NVCCFLAGS=(-O3 -std=c++17 "-arch=${ARCH}" --use_fast_math -lineinfo
           -Xptxas -v
           -Xcompiler -Wall,-Wno-unused-variable,-Wno-unused-function
           -I. -Icommon)

echo "=== nvcc $(nvcc --version | grep release) arch=${ARCH} ==="
nvcc "${NVCCFLAGS[@]}" opbench.cu -o build/opbench -lcuda -lcublas
echo "=== build OK: $ROOT/build/opbench ==="