#!/usr/bin/env bash
# ============================================================================
#  scripts/profile.sh —— Profile 阶段 (Profile -> 优化 -> Benchmark -> 验证 的一环)
#
#  采集内容:
#    1) Nsight Compute  : 执行时间 / Memory Throughput / Occupancy / Warp Stall
#    2) Nsight Systems  : kernel 时间线 + kernel 级耗时汇总
#    3) 静态资源        : 寄存器/静态 smem/占用率 (由 opbench 的 CSV 给出)
#
#  用法:
#     bash scripts/profile.sh [all|reduce|gemm|softmax|attention]
#
#  产物 (results/profiling/):
#     ncu_<tag>.csv         逐 kernel 关键指标 (CSV)
#     ncu_<tag>_full.txt    完整 section (SpeedOfLight/Occupancy/WarpStateStats/...)
#     ncu_<tag>.err         ncu 的 stderr (权限问题会写在这里)
#     nsys_<tag>.nsys-rep   Nsight Systems 报告
#     nsys_<tag>.txt        nsys --stats 文本输出
#     PROFILE_NOTES.md      本次采集的结论与限制
#
#  已知限制 (本机实测, 见 PROFILE_NOTES.md):
#    * WSL 内 ncu 报 ERR_NVGPUCTRPERM —— 读取 GPU 性能计数器需要 root,
#      而本环境 sudo 需要密码。故 ncu 结果只作为"未能采集"记录。
#      Windows 侧 Nsight Compute 2025.2.0 存在, 但 Windows CUDA 12.9 的
#      cudafe++ 与已安装的 MSVC 19.44 不兼容 (ACCESS_VIOLATION), 无法编出
#      供 Windows ncu 采样的 .exe。
#    * 因此本章依赖 Nsight Systems (无需 root) + opbench 自带的静态资源统计。
# ============================================================================
set -u
cd "$(dirname "$0")/.."
export PATH="/usr/local/cuda/bin:$PATH"

TAG="${1:-all}"
OUT=results/profiling
BIN=./build/opbench
mkdir -p "$OUT"

if [ ! -x "$BIN" ]; then
    echo "找不到 $BIN, 先执行: bash scripts/build.sh" >&2
    exit 1
fi

case "$TAG" in
  reduce)     KREG='regex:(reduce)' ;;
  gemm)       KREG='regex:(gemm|cublas)' ;;
  softmax)    KREG='regex:(softmax)' ;;
  attention)  KREG='regex:(flash_attn|attn_)' ;;
  *)          KREG='regex:.' ;;
esac

SUITE=$TAG
[ "$TAG" = all ] && SUITE=reduce,gemm,softmax,online_softmax,flash_attention

METRICS="gpu__time_duration.sum,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__registers_per_thread,\
launch__shared_mem_per_block_dynamic,\
launch__occupancy_per_shared_mem,\
launch__waves_per_multiprocessor,\
smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_wait_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio,\
smsp__inst_executed.avg.per_cycle_active"

echo "=== [1/3] Nsight Compute (需要 GPU 性能计数器权限) ==="
ncu --target-processes all --kernel-name "$KREG" \
    --launch-count 3 --launch-skip 8 --metrics "$METRICS" --csv \
    "$BIN" --suite "$SUITE" --quick --attn 512,512,64 \
    > "$OUT/ncu_${TAG}.csv" 2> "$OUT/ncu_${TAG}.err" || true
#  注意: ncu 的这条错误是打在 stdout 上的 (会进 CSV), 不是 stderr,
#  所以两个文件都要查, 否则会漏报权限问题。
if grep -q 'ERR_NVGPUCTRPERM' "$OUT/ncu_${TAG}.err" "$OUT/ncu_${TAG}.csv" 2>/dev/null; then
    echo "   !! 未能采集: ERR_NVGPUCTRPERM (读 GPU 性能计数器需要 root)"
    echo "   详见 $OUT/PROFILE_NOTES.md"
else
    echo "   -> $OUT/ncu_${TAG}.csv  ($(wc -l < "$OUT/ncu_${TAG}.csv") 行)"
fi

echo "=== [2/3] Nsight Compute: 完整 section ==="
ncu --target-processes all --kernel-name "$KREG" \
    --launch-count 2 --launch-skip 8 \
    --section SpeedOfLight --section Occupancy --section WarpStateStats \
    --section MemoryWorkloadAnalysis --section SchedulerStats \
    "$BIN" --suite "$SUITE" --quick --attn 512,512,64 \
    > "$OUT/ncu_${TAG}_full.txt" 2>&1 || true
[ -s "$OUT/ncu_${TAG}_full.txt" ] || echo "   (空: 同上权限限制)"
echo "   -> $OUT/ncu_${TAG}_full.txt"

echo "=== [3/3] Nsight Systems (无需 root) ==="
nsys profile --force-overwrite true -o "$OUT/nsys_${TAG}" --stats=false \
    "$BIN" --suite "$SUITE" --quick --attn 512,512,64 \
    > "$OUT/nsys_${TAG}.run.log" 2>&1 || true
nsys stats --report cuda_gpu_kern_sum --report cuda_gpu_sum \
    --format table "$OUT/nsys_${TAG}.nsys-rep" > "$OUT/nsys_${TAG}.txt" 2>/dev/null || true
echo "   -> $OUT/nsys_${TAG}.nsys-rep / nsys_${TAG}.txt"

echo "=== 静态资源 (寄存器 / smem / 占用率, 来自 opbench CSV) ==="
if [ -f results/opbench_results.csv ]; then
    awk -F, 'NR==1{for(i=1;i<=NF;i++){h[$i]=i}; next}
             {printf "%-16s %-34s regs=%-4s smem=%-7s blk/SM=%-3s occ=%-6s\n",
                     $h["op"], substr($h["version"],0,0) $h["version"], $h["regs_per_thread"],
                     $h["smem_bytes"], $h["blocks_per_sm"], $h["occupancy"]}' \
        results/opbench_results.csv 2>/dev/null | head -40 > "$OUT/static_resources.txt" || true
    echo "   -> $OUT/static_resources.txt"
fi

echo
echo "完成。"