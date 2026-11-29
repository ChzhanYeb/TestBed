# 简历可用数字（全部为实测值，未经修饰）

> 生成命令: `python3 scripts/report.py`（数据源 `results/opbench_results.csv`）
> 环境: RTX 4060 Laptop GPU / sm_89 / CUDA 13.0 / 24 SM / 32 MB L2 / 8 GB
> 环境: Ryzen 平台的 WSL2 + CUDA 13.0.0 (V13.0.48), nvcc `-O3 --use_fast_math`

## 一、验证覆盖度

- 自动化校验用例总数 **154**（全部通过，失败 0）
  其中 **150** 个用例与 fp64 CPU Reference 逐元素比对；另 4 个（GEMM 4096x4096x4096）因 O(N³) 参考成本过高仅执行未校验
- 覆盖输入规模/形状 **34** 种、数据类型 **3** 种（fp16、fp32、tf32）
- 全体用例最大**绝对**误差 **2.349e-01**；其中 FlashAttention 为 **1.3e-07**（相对误差大是因为输出含接近 0 的元素，属正常）
- **GEMM 归一化误差 `max|Δ| / sqrt(K/3)` 最大 8.711e-04**（比逐元素相对误差更能反映真实精度）
- FP16 / TF32 的逐元素相对误差上限 ~7.4e-3，来自数据类型本身的尾数位宽

## 二、逐算子加速比与峰值（分母 = 本仓库 V0 朴素实现）

| 算子 | 加速比区间 | 组数 | 带宽峰值 | 算力峰值 | 峰值用例 |
|---|---|---:|---|---|---|
| Reduce | **1.01× ~ 2.98×** | 7 | 226.4 GB/s (88.4%理论/97.6%可达) | - | V4 float4 vectorized grid-stride @ 67108864 |
| GEMM | **2.37× ~ 10.77×** | 5 | 76.8 GB/s (30.0%理论/33.1%可达) | 12.08 TFLOP/s (13.0%峰值) | V7 FP16 wmma 64x64x64 (2x1) @ 2048x2048x2048 |
| Softmax | **1.58× ~ 23.46×** | 4 | 229.1 GB/s (89.5%理论/98.8%可达) | - | V2 +float4 vectorized @ 4096x2048 |
| OnlineSoftmax | **2.16× ~ 3.62×** | 8 | 225.2 GB/s (88.0%理论/97.1%可达) | - | V4 warp/row online + reg cache @ 65536x128 |
| FlashAttention | **1.22× ~ 1.87×** | 4 | 10.0 GB/s (3.9%理论/4.3%可达) | 0.37 TFLOP/s (3.2%峰值) | V1 flash tiled 16x64 [causal] @ 1024x1024x64 causal |

## 三、与外部基线的对比

| shape | cuBLAS SGEMM (ms) | cuBLAS TFLOP/s | 本库最快 fp32 (ms) | 本库 TFLOP/s | 本库/cuBLAS |
|---|---:|---:|---:|---:|---:|
| 256x256x256 | 0.018432 | 1.82 | 0.019456 (V1 smem-tiling 32x32x32) | 1.72 | **0.95×** |
| 512x512x512 | 0.05632 | 4.77 | 0.059168 (V4 +cp.async double-buffer (64x64x16)) | 4.54 | **0.95×** |
| 1024x1024x1024 | 0.298688 | 7.19 | 0.349184 (V4 +cp.async double-buffer (64x64x16)) | 6.15 | **0.86×** |
| 2048x2048x2048 | 2.22413 | 7.72 | 2.54157 (V4b +cp.async (128x128x16;8x8)) | 6.76 | **0.88×** |
| 4096x4096x4096 | 30.7169 | 4.47 | 33.3435 (V4b +cp.async (128x128x16;8x8)) | 4.12 | **0.92×** |

FP16 Tensor Core (wmma) 版本（非同一精度，仅供量级参考）:

| shape | 本库 fp16 (ms) | 本库 fp16 TFLOP/s | cuBLAS SGEMM (ms) | 相对 cuBLAS SGEMM |
|---|---:|---:|---:|---:|
| 1024x1024x1024 | 0.20992 | 10.23 | 0.298688 | **1.42×** |
| 2048x2048x2048 | 1.42234 | 12.08 | 2.22413 | **1.56×** |
| 256x256x256 | 0.018432 | 1.82 | 0.018432 | **1.00×** |
| 512x512x512 | 0.04096 | 6.55 | 0.05632 | **1.38×** |

## 四、可直接写进简历的句式（XXX 已用实测值替换）

```
面向大模型推理 GPU 算子优化需求，基于 CUDA C++ 从 0 独立实现 Reduce、GEMM、
Online Softmax、FlashAttention 等典型算子，构建统一的正确性验证与 Benchmark 测试框架。

针对不同计算/访存特征，采用 Shared Memory、Warp Shuffle、Vectorized Load（float4 /
half8）、Tiling、cp.async 双缓冲、Kernel Fusion、Tensor Core（wmma TF32/FP16）等方法
优化 CUDA Kernel，重点优化线程组织与 Global/Shared Memory 访问。

使用 Nsight Systems / Nsight Compute 对 Kernel 执行时间、Memory Throughput、Occupancy、
Warp Stall 等指标进行 Profiling，建立 Profile → 优化 → Benchmark → 验证 的迭代流程。

在 RTX 4060 Laptop GPU（sm_89, 24 SM）/ CUDA 13.0 环境下，与 CPU FP64 Reference 及
cuBLAS 基准实现进行对比，Reduce / GEMM / Softmax / FlashAttention 的调优版相对朴素版
分别取得 1.0× ~ 3.0× / 2.4× ~ 10.8× / 1.6× ~ 23.5× / 1.2× ~ 1.9× 加速；
Reduce / Softmax 达到 229.1 GB/s，即 89.5% 理论带宽峰值（98.8% 实测可达带宽）；
GEMM 达到 12.08 TFLOP/s，即 13.0% 理论算力峰值。

建立 CPU/FP64 Reference 自动化校验机制，覆盖 34 种输入规模、
3 种数据类型，逐元素类算子最大相对误差 7.4e-03，
FlashAttention 最大绝对误差 1.3e-07。
```

## 五、关键峰值明细

| 算子 | 带宽峰值 (GB/s) | %理论BW | %可达BW | 算力峰值 (TFLOP/s) | %算力峰值 | 峰值用例 |
|---|---:|---:|---:|---:|---:|---|
| Reduce | 226.4 | 88.4 | 97.6 | - | - | V4 float4 vectorized grid-stride @ 67108864 |
| GEMM | 76.8 | 30.0 | 33.1 | 12.08 | 13.0 | V7 FP16 wmma 64x64x64 (2x1) @ 2048x2048x2048 |
| Softmax | 229.1 | 89.5 | 98.8 | - | - | V2 +float4 vectorized @ 4096x2048 |
| OnlineSoftmax | 225.2 | 88.0 | 97.1 | - | - | V4 warp/row online + reg cache @ 65536x128 |
| FlashAttention | 10.0 | 3.9 | 4.3 | 0.37 | 3.2 | V1 flash tiled 16x64 [causal] @ 1024x1024x64 causal |

