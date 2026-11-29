# oplib —— CUDA 高性能算子库

面向大模型推理的 GPU 算子优化实践：从 0 实现 Reduce / GEMM / Softmax /
Online Softmax / FlashAttention，配上统一的正确性验证与 Benchmark 框架。

> **实测环境**：NVIDIA GeForce RTX 4060 Laptop GPU（sm_89, 24 SM, 8 GB, 32 MB L2）
> **工具链**：CUDA 13.0.0 (V13.0.48)，`nvcc -O3 -std=c++17 --use_fast_math -lineinfo`
> **结果**：**154 / 154 用例通过**（34 种规模/形状 × 3 种数据类型；150 个与 fp64 参考逐元素比对）

---

## 快速开始

```bash
export PATH="/usr/local/cuda/bin:$PATH"

# 编译（默认 sm_89）
bash scripts/build.sh                 # 产物 build/opbench
ARCH=sm_80 bash scripts/build.sh      # 换架构

# 完整验证 + Benchmark，输出 CSV
./build/opbench --suite reduce,gemm,softmax,online_softmax,flash_attention \
    --warmup 10 --iters 50 \
    --attn 512,512,64\;1024,1024,64\;2048,2048,64\;1024,1024,64,causal \
    --csv results/opbench_results.csv --device-json results/device_info.json

# 生成测试报告 + 简历数字
python3 scripts/report.py             # -> docs/TEST_REPORT.md, docs/RESUME_NUMBERS.md

# Profiling
bash scripts/profile.sh all           # nsys 可用；ncu 需要 root
```

---

## 目录结构

```
oplib/
├── common/                     公共基础设施
│   ├── common.cuh              错误检查、fp16 类型、Warp/Block 规约原语、cp.async
│   ├── device_info.cuh         设备属性探测（理论带宽/算力计算）
│   ├── timer.cuh               L2 clobber + CUDA event 计时
│   ├── reference.h             CPU 双精度 Reference（语义对齐 ATen）
│   ├── cast.cuh                fp32 <-> fp16 转换 kernel
│   ├── resource.cuh            设备显存 RAII 管理
│   └── test_harness.cuh        统一用例注册 / 计时 / 校验 / CSV 输出
├── reduce/                     Reduce 归约（9 个版本）
├── gemm/                       GEMM（7 个版本 + cuBLAS 对照）
├── softmax/                    Softmax（7 个版本）
├── online_softmax/             在线 Softmax（4 个版本）
├── flash_attention/            分块 FlashAttention
├── tools/                      带宽标定、数值诊断等辅助程序
├── scripts/
│   ├── build.sh                编译脚本
│   ├── profile.sh              Nsight Systems / Compute 采集
│   └── report.py               报告生成器
├── docs/
│   ├── TEST_REPORT.md          完整测试报告（自动生成）
│   ├── RESUME_NUMBERS.md       简历可用数字（自动生成）
│   └── PROFILING.md            Profiling 记录与瓶颈分析
├── results/                    实测数据
└── opbench.cu                  统一入口
```

---

## 算子与优化版本

### Reduce（归约，纯访存受限）

| 版本 | 机制 | 关键点 |
|---|---|---|
| V0 | interleaved 2-pass | 朴素基线（加速比分母） |
| V1 | 每线程连续 8 元素 | 合并访存 |
| V2 | Warp Shuffle | 去掉 smem 第一级 |
| V3 | shuffle + 加载展开 ILP | 隐藏访存延迟；**线程内用 fp64 累加保证精度** |
| V4 | float4 向量化 grid-stride | 128-bit 访存，指令数 1/4 |
| V5 | float4 + atomic 单 kernel | Kernel Fusion |
| V6 | last-block 融合规约 | 用一个 kernel 完成两级规约 |
| fp16 | half8 向量化 | 数据类型覆盖 |
| tail-safe | N 不被 4 整除 | 边界处理 |

### GEMM（矩阵乘，计算受限）

| 版本 | 机制 |
|---|---|
| V0 | 每线程 1 输出，无数据复用（加速比分母） |
| V1 | Shared Memory Tiling |
| V2 | Register Tiling（每线程 TM×TN） |
| V3/V3b | 分块搜索 + padding 消 bank conflict |
| V4/V4b | cp.async 双缓冲流水 |
| V5 | TF32 Tensor Core（wmma 16×16×8） |
| V7 | FP16 Tensor Core（wmma 16×16×16） |

### Softmax / Online Softmax

| 版本 | 机制 |
|---|---|
| Softmax V0–V3 | 3 趟 → 2 趟 → 单趟 smem 规约 → 寄存器驻留 |
| OnlineSoftmax V0 | 每线程一行，在线 (m, s) 更新 |
| OnlineSoftmax V1 | block/row + 在线合并 |
| OnlineSoftmax V4 | warp/row + 寄存器缓存 |

### FlashAttention

分块 tiled kernel：Q/K/V 进 shared memory，在线 softmax 逐 K-block 更新
`(m, l, acc)`，支持 causal mask。数值正确（最大绝对误差 1.3e-07），
但**性能受限**（多 warp 配置下 nvcc 寄存器数组分配失效），
详见 `docs/PROFILING.md` §4.4。

---

## 验证方法论

* **Reference**：CPU 双精度实现，语义与 ATen 对齐（`common/reference.h`）。
  本环境没有 PyTorch，因此不做 GPU-vs-PyTorch 对比，改用 fp64 CPU Reference。
* **容差**：按数据类型的最坏情况设定，全部写在报告第 6 节。核心几条：
  * 归约类 `450·eps_f32·√N·rms(x) + 1e-5`
  * Softmax/OnlineSoftmax `3·eps_f32·(1+log2(C+1))`
  * FlashAttention `3·eps_f32·max(1,|ref|) + 1e-4`
  * FP16/TF32 叠加各自尾数位宽对应的误差
* **计时**：`clobber → sync → eventRecord → kernel → eventRecord`，
  流式算子一律先 clobber 64 MB L2，避免小 shape 驻留 L2 造成带宽虚高。
  每个用例报 warmup 后的 median / min / p90。
* **外部基线**：cuBLAS SGEMM（`cublasSgemm_v2`）。

---

## 实测结果摘要

| 算子 | 调优版相对朴素版加速 | 峰值利用率 |
|---|---|---|
| Reduce | 1.01× ~ 2.98× | **226.4 GB/s = 88.4% 理论带宽 / 97.6% 实测可达带宽** |
| GEMM (fp32) | 2.37× ~ 10.77× | 6.15–6.76 TFLOP/s，为 cuBLAS SGEMM 的 **0.86×–0.95×** |
| GEMM (fp16 TC) | — | **12.08 TFLOP/s**，比同规模 cuBLAS SGEMM 快 1.38–1.56× |
| Softmax | 1.58× ~ 23.46× | **229.1 GB/s = 89.5% 理论带宽 / 98.8% 实测可达带宽** |
| OnlineSoftmax | 2.16× ~ 3.62× | 225.2 GB/s = 88.0% 理论带宽 |
| FlashAttention | 1.22× ~ 1.87× | 0.37 TFLOP/s = 3.2% 算力峰值（**偏弱，见下**） |

所有数字来自 `results/opbench_results.csv`，可复现。

---

## 已知限制（不回避）

1. **FlashAttention 性能明显不合格**。多 warp 配置下 nvcc 对 `acc[RPW][2]`
   寄存器数组的分配失效，输出全 0，因此只能跑 NWARP=1，
   一个 warp/block 填不满 SM，峰值只有 0.37 TFLOP/s。
   修复方向见 `docs/PROFILING.md` §4.4。
2. **Nsight Compute 的硬件计数器读数未能采集**（WSL 内需要 root）。
   目前只有 Nsight Systems 时间线 + driver API 实测的占用率/寄存器/smem。
3. **TF32 wmma 比调优后的 FP32 CUDA Core 版本更慢** —— shared memory
   流量成为瓶颈，Tensor Core 的算力优势发挥不出来。只有 FP16 wmma 超过 cuBLAS。
4. **笔记本 GPU 有功耗墙**。4096³ 这种长任务会让 SM 时钟下降，
   同一份代码在不同批次的绝对值波动可达 ±30%（cuBLAS 同样退化）。
   `opbench` 因此对单次 >200 ms 的大任务自动减少迭代次数
   （见 `common/test_harness.cuh` 的"大任务按比例减少迭代次数"），
   把整个套件控制在十几秒内，让各尺寸都在接近冷态的条件下测量。

---

## 相关文档

* `docs/TEST_REPORT.md` —— 完整测试报告（154 用例逐条明细、容差说明、局限）
* `docs/RESUME_NUMBERS.md` —— 可直接使用的实测数字与句式
* `docs/PROFILING.md` —— Profiling 方法与瓶颈分析、12 轮优化迭代记录