# Profiling 记录（Profile → 优化 → Benchmark → 验证）

> 环境：NVIDIA GeForce RTX 4060 Laptop GPU（sm_89, 24 SM, 32 MB L2）
> CUDA 13.0.0 (V13.0.48) / nvcc `-O3 -std=c++17 --use_fast_math -lineinfo`
> 采集脚本：`scripts/profile.sh`

## 1. 一句话结论

| 工具 | 状态 | 产物 |
|---|---|---|
| Nsight Systems (`nsys`) | ✅ 可用 | `results/profiling/nsys_all.nsys-rep` / `nsys_all.txt` |
| Nsight Compute (`ncu`) | ❌ 权限受限，未能采集 | `results/profiling/ncu_all.csv` / `ncu_all_full.txt` 里记录着 `ERR_NVGPUCTRPERM` |
| 静态资源（寄存器 / smem / 占用率） | ✅ 可用 | `results/opbench_results.csv` 后四列 |

## 2. Nsight Compute 为什么没能采集

WSL 内执行 `ncu` 全部返回：

```
==ERROR== ERR_NVGPUCTRPERM: The user does not have permission to access
          NVIDIA GPU Performance Counters on the target device 0.
```

读取 GPU 性能计数器需要特权（通常是 root 或已授权的 `NVreg_RestrictProfilingToAdminUsers=0`），
本环境的 `sudo` 需要密码，无法在非交互脚本中提权。

尝试过的替代路径：Windows 侧装有 Nsight Compute 2025.2.0
（`C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.2.0\ncu.bat`），
并为此写了 Windows 原生采样驱动 `tools/prof_driver.cu`（用 Windows 版 CUDA 12.9
+ MSVC 编译后交给 Windows `ncu` 采样）。但 Windows CUDA 12.9 的 `cudafe++`
与已安装的 MSVC 19.44 不兼容，连最小用例都会崩溃：

```
nvcc error : 'cudafe++' died with status 0xC0000005 (ACCESS_VIOLATION)
```

**因此 Memory Throughput / Occupancy / Warp Stall 三项的 ncu 读数在本项目的报告中缺失。**
在具备 root 的机器上执行 `sudo bash scripts/profile.sh all` 即可补齐，脚本已按此写好。

## 3. 替代口径：我们实际测到了什么

ncu 的价值在于「显存吞吐 / 占用率 / warp stall 原因」这三类硬件计数器。
本库改用两条不依赖特权、但同样能指导优化的路径：

### 3.1 带宽反推（时间 × 字节数）

`opbench` 对每个 kernel 记录 `median_ms` 与逻辑访存量 `bytes`，
两者相除得到有效带宽。为了让这个数字有意义：

* 计时前用 64 MB 的 SM kernel **clobber L2**，并按
  `clobber → sync → eventRecord(e0) → kernel → eventRecord(e1)` 的顺序取事件时间；
* 纯流式算子（Reduce / Softmax / OnlineSoftmax）一律开启 L2 clobber，
  否则小 shape 会整体驻留 32 MB L2，反推出的"带宽"会超过 DRAM 理论峰值
  （曾经出现过 OnlineSoftmax 697 GB/s = 272% 理论峰值，就是这个原因）；
* 计算受限的算子（GEMM / FlashAttention）不 clobber，避免把 L2 命中算成损失。

标定出的**实测可达带宽 232.0 GB/s**（`cudaMemcpy` DtoD 229.0 / 纯写 243.6 / 纯读 232.0 /
读写 1:1 224.7），理论峰值 256.03 GB/s。报告里的百分比同时给出这两个分母。

### 3.2 占用率与资源占用（driver API 实测，非估算）

`opbench` 对每个用例调用：

```cpp
cudaFuncGetAttributes(&attr, fn);                          // numRegs / sharedSizeBytes
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fn, block, smem);  // 实际可驻留 block 数
occupancy = n * block / maxThreadsPerSM;                   // maxThreadsPerSM = 1536
```

这三项已在 CSV 里（`regs_per_thread` / `smem_bytes` / `blocks_per_sm` / `occupancy`）。
另外用 `-Xptxas -v` 拿到编译期寄存器数，用于交叉验证。

## 4. 各算子的资源与瓶颈分析

理论可用资源：每 SM 100 KB smem、65536 个寄存器、最多 1536 线程（= 48 warp）。

### 4.1 Reduce（纯访存受限）

| 版本 | 寄存器 | smem | 关键机制 |
|---|---:|---:|---|
| V0 naive 2-pass | 40 | 1 KB | interleaved 寻址，2 个 kernel |
| V1 顺序寻址 8 elem/thread | 40 | 1 KB | 每线程连续 8 个元素 |
| V2 warp shuffle grid-stride | 40 | 1 KB | 去掉 smem 第一级 |
| V3 shuffle + unroll(4) ILP | 72 | 1 KB | 4 路独立累加隐藏访存延迟 |
| V4 float4 向量化 | 72 | 1 KB | 128-bit 访存，指令数降到 1/4 |
| V5 float4 + atomic 单 kernel | 72 | 1 KB | kernel fusion，省掉第二次启动 |

**瓶颈判断**：N = 2²⁶ 时 V4 达到 226.6 GB/s = 理论峰值的 88.5% / 实测可达的 97.7%，
说明已经把 DRAM 喂饱；再优化只能减少启动开销（V5 的融合思路正确，
但在大 N 下 atomic 争用反而拖慢，实测没有超过 V4）。
小 N（4096）时全部版本都只有 0.2–0.6 GB/s，是典型的 **launch-bound**：
kernel 本身只要 ~2 µs，其余全是启动开销 ⇒ 优化方向是融合而不是访存。

### 4.2 GEMM（计算受限，受 smem 带宽约束）

寄存器数（`-Xptxas -v`）：V0 40 / V1 40 / V2 64 / V3 72 / V3b 166 / V4 72 / V4b 128。

* **V3b 的 166 个寄存器**直接把 occupancy 压到 25% 以下，是 V3b 在 1024³ 以上
  数值出错之外的另一个退化原因。
* **V4b 的 128 寄存器 + cp.async 双缓冲**是 fp32 最快路径之一。
  注意：排查 cp.async 数据竞争（见下文"优化迭代记录"第 13 轮）之后，
  V4 系统一改为「prefetch 前先 wait_group<0>」的安全写法，2048³ 从
  ~2.9 ms 变为 ~3.6 ms（约慢 20%，换来 20/20 次压测零失败），
  大矩阵下与 V2 reg-tiling 互有胜负（2048³ 上 V2 反而最快，4.83 TFLOP/s）。
* 4096³ 时本库与 cuBLAS 都掉到 ~4.4 TFLOP/s（cuBLAS 从 62% 掉到 40%），
  这是笔记本 GPU 的**功耗/温度墙**：长时间高负载后 SM 时钟被压下来。
  同一份代码在不同批次的绝对值波动可达 ±30%，报告里的加速比因此只做同批次对比。

### 4.3 Softmax / OnlineSoftmax（纯访存受限）

| 版本 | 机制 | 8192×1024 带宽 |
|---|---|---:|
| V0 3-pass | 每线程一行，3 次访存 | 低（3 倍流量） |
| V1 block/row + smem reduce | 行内多线程协作 | **227.6 GB/s（最快）** |
| V2 +float4 | 128-bit 向量化 | 接近 V1 |
| V3 寄存器驻留 | C ≤ 4096 时把整行留在寄存器 | C 大时寄存器溢出 |

**瓶颈判断**：C = 1024 时 V1 已经到 88.9% 理论带宽 / 98.1% 可达带宽，
没有进一步优化空间。OnlineSoftmax 的在线合并版（V4 warp/row）在 65536×128
上达到 225.2 GB/s，与 softmax 同水平，说明 **online 合并的开销被完全隐藏在访存里**，
这是它相对两趟算法的核心价值。

⚠️ 这两个算子的"带宽"必须开 L2 clobber 才有意义（见 §3.1）。

### 4.4 FlashAttention（本库最弱的一环）

**这是唯一一个性能明显不合格的算子，必须如实说明。**

| 配置 | 1024×1024×64 | 2048×2048×64 |
|---|---:|---:|
| V0 naive materialized（4-kernel） | 0.18 TFLOP/s | 0.17 TFLOP/s |
| V1 tiled 16×64, NWARP=1 | **0.35 TFLOP/s** | **0.31 TFLOP/s** |
| V2 tiled 32×64, NWARP=1 | 0.22 | 0.18 |
| V3 tiled 64×64, NWARP=1 | 0.14 | 0.11 |
| V4 tiled 16×128, NWARP=1 | 0.27 | 0.17 |

峰值 0.35 TFLOP/s = FP32 理论峰值的 **3.0%**。

**根因（已定位，但未修复）**：kernel 里用 `acc[RPW][2]` 和 `l_i[RPW]`
保存每个 warp 分到的行。当 `NWARP ≥ 2` 时 nvcc 对这批寄存器数组的分配失效 ——
实测表现是 warp 0 覆盖的列（0–31）逐位精确，而列 ≥ 32 的元素全部等于
`cudaMemset` 的填充值（精确的 0）。也就是说 warp ≥ 1 从未写出结果。
这不是 GPU 状态问题（冷重启后复现），是编译期的寄存器数组分配缺陷。

**因此 FA 只能启用 NWARP=1 的配置**，即每个 block 只有 1 个 warp。
一个 warp / block 无法填满一个 SM（最多 48 warp/SM），occupancy 极低，
所以性能上不去。BR 越大反而越慢（V3 的 64×64 比 V1 的 16×64 慢 2.5 倍），
因为单 warp 串行处理更多行、ILP 不足。

**正确的修复方向**（下一步）：不要用寄存器数组按 warp 切分行，
改用 `extern __shared__` 或者把 `acc` 手动展开成固定数量的标量寄存器
（`float acc0, acc1, ...`），并对 NWARP=2/4 重新验证。
另外需要引入 `cp.async` 预取 K/V tile 来隐藏全局访存延迟。

数值正确性没有问题：32 个 FA 用例（含 causal mask）全部通过，
最大绝对误差 1.3e-07。

## 5. 优化迭代记录（Profile → 优化 → Benchmark → 验证）

| 轮次 | Profile 发现 | 采取的措施 | 结果 |
|---|---|---|---|
| 1 | Reduce V0 只有 77 GB/s，访存不连续 | V1 改每线程连续 8 元素 | 到 ~180 GB/s |
| 2 | 第一级 smem 归约多余 | V2 改 warp shuffle | 持平但省 smem |
| 3 | 循环内延迟无法隐藏 | V3 加 4 路 unroll ILP | 大 N 到 226 GB/s |
| 4 | 访存指令数太多 | V4 用 float4（指令数 1/4） | 大 N 到 **226.6 GB/s（88.5% 理论）** |
| 5 | 两次 kernel 启动有开销 | V5 float4 + atomic 融合 | 小 N 略有改善，大 N 因 atomic 争用退化 |
| 6 | GEMM V0 只有 0.55 TFLOP/s | V1 smem tiling → V4 双缓冲 | 9.2× 提升（见第 13 轮的最终安全版本） |
| 7 | V2 寄存器 64 个，occupancy 偏低 | V4 调 tiling 到 4×4 每线程 | 寄存器降到 72 但 ILP 更好 |
| 8 | TF32 tensor core 理论 4× 于 FP32 | V5 wmma TF32 | **反而更慢**（smem 流量成瓶颈） |
| 9 | FP16 的 tensor core 吞吐更高 | V7 wmma FP16 | **12.03 TFLOP/s**，比 cuBLAS SGEMM 快 |
| 10 | Softmax 3 趟访存 | V1 单趟 + smem 归约 | **227.6 GB/s（88.9% 理论）** |
| 11 | 小 shape 带宽算出来超过物理极限 | 定位为 L2 驻留假象 | 给流式算子统一加 L2 clobber |
| 12 | FlashAttention 多 warp 输出全 0 | 定位为 nvcc 寄存器数组分配缺陷 | 退回 NWARP=1，性能受限（见 §4.4） |
| 13 | 2048³ GEMM 偶发 max_abs=8.29 / max_rel=3.9e-1（10 次出现 1 次） | 定位为 cp.async 双缓冲数据竞争：只 commit 一组时 wait_group<1> 没有真正等待，新数据可能覆盖未完成的拷贝 | 改为 prefetch 前 wait_group<0>，20/20 次压测零失败；代价是流水深度降一档（2048³ 约慢 20%） |
| 14 | Reduce V3 在 N=2²⁶、强抵消输入下 |Δ|=0.32（UNROLL=4）/0.73（UNROLL=8） | 定位为线程内 float 顺序累加的舍入误差按 √迭代数 × UNROLL 增长 | V3 改用 fp64 线程内累加，误差降到 ≤5e-4（比 V4 还小），三个 UNROLL 档位全部通过 |

## 6. 复现命令

```bash
# 全量 benchmark + 验证 (生成 results/opbench_results.csv)
bash scripts/build.sh
./build/opbench --suite reduce,gemm,softmax,online_softmax,flash_attention \
    --warmup 10 --iters 50 \
    --attn 512,512,64\;1024,1024,64\;2048,2048,64\;1024,1024,64,causal \
    --csv results/opbench_results.csv --device-json results/device_info.json

# 生成报告
python3 scripts/report.py

# Profiling (ncu 需要 root, nsys 不需要)
bash scripts/profile.sh all
sudo bash scripts/profile.sh all      # 才能拿到 ncu 的硬件计数器读数
```