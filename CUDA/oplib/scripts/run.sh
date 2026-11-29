#!/usr/bin/env bash
# ============================================================================
#  oplib/scripts/run.sh  --  运行统一 Benchmark
# ============================================================================
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p results
./build/opbench "$@" 2>&1 | tee results/opbench_console.txt
exit "${PIPESTATUS[0]}"