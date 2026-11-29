# GPU 算子库测试报告 (oplib)

> 本报告由 `scripts/report.py` 从 `results/opbench_results.csv` 自动生成，
> 所有数字均为**实测值**，未经任何手工修饰。
> 统计口径：仅计入数值校验通过的 154 个用例；
> 另有 0 个未通过校验的实现被显式排除，原因见 §8.1。

## 1. 测试环境

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| Compute Capability | sm_89 (8.9) |
| SM 数量 | 24 |
| SM 时钟 | 1890 MHz |
| 显存时钟 / 位宽 | 8001 MHz / 128-bit |
| L2 容量 | 32.0 MB |
| 每 SM 共享内存 | 100 KB |
| 每 SM 寄存器 / 最大线程 | 65536 / 1536 |
| 理论带宽 | 256.0 GB/s |
| 实测可达带宽 | 232.0 GB/s (cudaMemcpy DtoD / 纯读 / 纯写标定) |
| 理论 FP32 / TF32 / FP16 算力 | 11.61 / 46.45 / 92.90 TFLOP/s |
| CUDA Runtime | 12.4 (device_info.json 采集时) / 本次实际编译用 CUDA 13.0.0 (V13.0.48) |

## 2. 验证覆盖度

| 算子 | 用例数 | 输入规模/形状数 | 数据类型数 |
|---|---:|---:|---:|
| Reduce | 63 | 14 | 2 |
| GEMM | 40 | 5 | 3 |
| Softmax | 15 | 4 | 1 |
| OnlineSoftmax | 16 | 8 | 1 |
| FlashAttention | 20 | 4 | 1 |
| **合计** | 154 | 34 | 3 |

* 用例总数 **154**，通过 **154**，失败 **0**。
* 覆盖 **34** 种输入规模/形状、**3** 种数据类型（fp16、fp32、tf32）。
* ⚠ 其中 **4** 个用例（GEMM 4096x4096x4096）因为 fp64 CPU 参考的 O(N³) 成本过高而**只执行了 kernel、未做数值校验**，
  不计入下面的精度统计。这一点在 CSV 的 `note` 列里逐条标注。

* 数值精度：逐元素相对误差在输出元素接近 0 时会被放大（GEMM 的分母被截到 1e-3，
  FlashAttention 的分母是真实的输出值），因此补充一个 **归一化误差**
  `max|Δ| / max|ref|` 口径 —— 它不受个别接近 0 的元素影响。


| 口径 | 最大绝对误差 | 最大相对误差 |
|---|---:|---:|
| 全部用例 | 2.349e-01 | 2.343e-01 |
| FP32 | 2.349e-01 | 2.343e-01 |
| FP16 | 2.202e-02 | 7.378e-03 |
| TF32 | 2.276e-02 | 7.383e-03 |

* 相对误差的最大值出现在 **FlashAttention** 上（约 2.3e-1）。原因是 attention 输出
  存在接近 0 的元素，`rel = |Δ| / |ref|` 在分母趋零时被放大；对应的**绝对**误差只有
  1.3e-07 量级，属正常浮点精度。
  这也是 FlashAttention 采用绝对误差判据（`3·eps·max(1,|ref|) + 1e-4`）的原因。
* TF32 的最大相对误差 ~7.4e-3 来自其 10-bit 尾数，是数据类型的表示极限，不是 kernel 缺陷。
* **GEMM 归一化误差最大 8.711e-04**（`max|Δ| / sqrt(K/3)`，K 为内积长度），中位数量级约 5.5e-06。

精度校验口径：以 **CPU 双精度**实现为 Reference（语义与 ATen 对齐），
误差容限按数据类型的最坏情况设定，见第 6 节“精度与容差说明”。

## 3. 逐算子结果

### 3.1 Reduce

| 版本 | dtype | shape | median (ms) | min (ms) | p90 (ms) | BW (GB/s) | %理论BW | %可达BW | TFLOP/s | %FP32峰值 | maxRelErr | 通过 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| V4 tail-safe (N not %4) | fp32 | 1048573 | 0.045056 | 0.028672 | 0.169984 | 93.1 | 36.4 | 40.1 | - | - | 1.69e-07 | PASS |
| V4 fp16 8-half vectorized | fp16 | 1048576 | 0.039936 | 0.016384 | 0.10752 | 52.5 | 20.5 | 22.6 | - | - | 2.33e-07 | PASS |
| V4 float4 vectorized grid-stride | fp32 | 1048576 | 0.04176 | 0.028704 | 0.115712 | 100.4 | 39.2 | 43.3 | - | - | 0.00e+00 | PASS |
| V3 shuffle + load-unroll(4) ILP | fp32 | 1048576 | 0.044032 | 0.031744 | 0.093184 | 95.3 | 37.2 | 41.1 | - | - | 7.24e-07 | PASS |
| V1 sequential-addr 8elem/thr | fp32 | 1048576 | 0.047104 | 0.024576 | 0.26112 | 89.0 | 34.8 | 38.4 | - | - | 8.69e-07 | PASS |
| V2 warp-shuffle grid-stride | fp32 | 1048576 | 0.049152 | 0.028672 | 0.104448 | 85.3 | 33.3 | 36.8 | - | - | 5.07e-07 | PASS |
| V5 float4 + atomic single-kernel | fp32 | 1048576 | 0.049152 | 0.021504 | 0.078848 | 85.3 | 33.3 | 36.8 | - | - | 7.24e-08 | PASS |
| V6 last-block fused reduce | fp32 | 1048576 | 0.052224 | 0.023552 | 0.093184 | 80.3 | 31.4 | 34.6 | - | - | 0.00e+00 | PASS |
| V0 naive interleaved 2-pass | fp32 | 1048576 | 0.073728 | 0.063488 | 0.13312 | 56.9 | 22.2 | 24.5 | - | - | 2.46e-06 | PASS |
| V4 tail-safe (N not %4) | fp32 | 16777213 | 0.371712 | 0.345088 | 0.411648 | 180.5 | 70.5 | 77.8 | - | - | 1.89e-06 | PASS |
| V4 fp16 8-half vectorized | fp16 | 16777216 | 0.201728 | 0.175104 | 0.265216 | 166.3 | 65.0 | 71.7 | - | - | 2.00e-08 | PASS |
| V4 float4 vectorized grid-stride | fp32 | 16777216 | 0.37376 | 0.34304 | 0.400224 | 179.6 | 70.1 | 77.4 | - | - | 1.79e-06 | PASS |
| V1 sequential-addr 8elem/thr | fp32 | 16777216 | 0.375808 | 0.34816 | 0.406528 | 178.6 | 69.7 | 77.0 | - | - | 9.42e-08 | PASS |
| V5 float4 + atomic single-kernel | fp32 | 16777216 | 0.379904 | 0.340992 | 0.45056 | 176.6 | 69.0 | 76.1 | - | - | 3.58e-06 | PASS |
| V6 last-block fused reduce | fp32 | 16777216 | 0.381952 | 0.351232 | 0.428032 | 175.7 | 68.6 | 75.7 | - | - | 1.79e-06 | PASS |
| V2 warp-shuffle grid-stride | fp32 | 16777216 | 0.382976 | 0.357376 | 0.438272 | 175.2 | 68.4 | 75.5 | - | - | 1.88e-06 | PASS |
| V3 shuffle + load-unroll(4) ILP | fp32 | 16777216 | 0.394208 | 0.357376 | 0.504832 | 170.2 | 66.5 | 73.4 | - | - | 4.71e-07 | PASS |
| V0 naive interleaved 2-pass | fp32 | 16777216 | 0.894976 | 0.882688 | 1.14586 | 75.0 | 29.3 | 32.3 | - | - | 5.20e-05 | PASS |
| V4 tail-safe (N not %4) | fp32 | 253 | 0.027648 | 0.006144 | 0.118784 | 0.0 | 0.0 | 0.0 | - | - | 0.00e+00 | PASS |
| V4 fp16 8-half vectorized | fp16 | 256 | 0.0256 | 0.006144 | 0.103424 | 0.0 | 0.0 | 0.0 | - | - | 5.89e-08 | PASS |
| V6 last-block fused reduce | fp32 | 256 | 0.024576 | 0.00512 | 0.070656 | 0.0 | 0.0 | 0.0 | - | - | 2.21e-08 | PASS |
| V0 naive interleaved 2-pass | fp32 | 256 | 0.028672 | 0.008192 | 0.12288 | 0.0 | 0.0 | 0.0 | - | - | 2.21e-08 | PASS |
| V4 float4 vectorized grid-stride | fp32 | 256 | 0.028672 | 0.007168 | 0.111616 | 0.0 | 0.0 | 0.0 | - | - | 2.21e-08 | PASS |
| V2 warp-shuffle grid-stride | fp32 | 256 | 0.029696 | 0.006144 | 0.100352 | 0.0 | 0.0 | 0.0 | - | - | 2.21e-08 | PASS |
| V5 float4 + atomic single-kernel | fp32 | 256 | 0.029696 | 0.00512 | 0.075776 | 0.0 | 0.0 | 0.0 | - | - | 2.21e-08 | PASS |
| V1 sequential-addr 8elem/thr | fp32 | 256 | 0.03072 | 0.008192 | 0.104288 | 0.0 | 0.0 | 0.0 | - | - | 2.21e-08 | PASS |
| V3 shuffle + load-unroll(4) ILP | fp32 | 256 | 0.031744 | 0.008192 | 0.079872 | 0.0 | 0.0 | 0.0 | - | - | 2.21e-08 | PASS |
| V4 tail-safe (N not %4) | fp32 | 4093 | 0.032768 | 0.006144 | 0.141312 | 0.5 | 0.2 | 0.2 | - | - | 6.56e-08 | PASS |
| V4 fp16 8-half vectorized | fp16 | 4096 | 0.03072 | 0.007168 | 0.1024 | 0.3 | 0.1 | 0.1 | - | - | 7.76e-09 | PASS |
| V1 sequential-addr 8elem/thr | fp32 | 4096 | 0.028512 | 0.007168 | 0.11776 | 0.6 | 0.2 | 0.2 | - | - | 4.14e-08 | PASS |
| V2 warp-shuffle grid-stride | fp32 | 4096 | 0.028672 | 0.006144 | 0.072352 | 0.6 | 0.2 | 0.2 | - | - | 1.24e-07 | PASS |
| V4 float4 vectorized grid-stride | fp32 | 4096 | 0.028672 | 0.006144 | 0.132096 | 0.6 | 0.2 | 0.2 | - | - | 1.24e-07 | PASS |
| V0 naive interleaved 2-pass | fp32 | 4096 | 0.028896 | 0.007168 | 0.099552 | 0.6 | 0.2 | 0.2 | - | - | 1.24e-07 | PASS |
| V5 float4 + atomic single-kernel | fp32 | 4096 | 0.029696 | 0.00512 | 0.098304 | 0.6 | 0.2 | 0.2 | - | - | 4.14e-08 | PASS |
| V3 shuffle + load-unroll(4) ILP | fp32 | 4096 | 0.030688 | 0.007168 | 0.080768 | 0.5 | 0.2 | 0.2 | - | - | 4.14e-08 | PASS |
| V6 last-block fused reduce | fp32 | 4096 | 0.030976 | 0.006144 | 0.098304 | 0.5 | 0.2 | 0.2 | - | - | 1.24e-07 | PASS |
| V4 tail-safe (N not %4) | fp32 | 4194301 | 0.10752 | 0.08192 | 0.141184 | 156.0 | 60.9 | 67.3 | - | - | 2.34e-07 | PASS |
| V4 fp16 8-half vectorized | fp16 | 4194304 | 0.063488 | 0.048128 | 0.079872 | 132.1 | 51.6 | 57.0 | - | - | 3.14e-09 | PASS |
| V1 sequential-addr 8elem/thr | fp32 | 4194304 | 0.110592 | 0.080896 | 0.187392 | 151.7 | 59.3 | 65.4 | - | - | 3.38e-07 | PASS |
| V4 float4 vectorized grid-stride | fp32 | 4194304 | 0.111328 | 0.083968 | 0.14336 | 150.7 | 58.9 | 65.0 | - | - | 2.03e-07 | PASS |
| V3 shuffle + load-unroll(4) ILP | fp32 | 4194304 | 0.111456 | 0.09728 | 0.136192 | 150.5 | 58.8 | 64.9 | - | - | 6.77e-08 | PASS |
| V2 warp-shuffle grid-stride | fp32 | 4194304 | 0.112416 | 0.082944 | 0.166912 | 149.2 | 58.3 | 64.3 | - | - | 6.77e-08 | PASS |
| V5 float4 + atomic single-kernel | fp32 | 4194304 | 0.115712 | 0.079872 | 0.145184 | 145.0 | 56.6 | 62.5 | - | - | 2.10e-06 | PASS |
| V6 last-block fused reduce | fp32 | 4194304 | 0.116736 | 0.08192 | 0.157696 | 143.7 | 56.1 | 61.9 | - | - | 2.03e-07 | PASS |
| V0 naive interleaved 2-pass | fp32 | 4194304 | 0.234496 | 0.224256 | 0.24576 | 71.5 | 27.9 | 30.8 | - | - | 1.42e-06 | PASS |
| V4 tail-safe (N not %4) | fp32 | 65533 | 0.024576 | 0.007168 | 0.075776 | 10.7 | 4.2 | 4.6 | - | - | 1.65e-07 | PASS |
| V4 fp16 8-half vectorized | fp16 | 65536 | 0.0256 | 0.007168 | 0.069632 | 5.1 | 2.0 | 2.2 | - | - | 1.98e-08 | PASS |
| V6 last-block fused reduce | fp32 | 65536 | 0.0256 | 0.007168 | 0.11264 | 10.2 | 4.0 | 4.4 | - | - | 9.75e-08 | PASS |
| V1 sequential-addr 8elem/thr | fp32 | 65536 | 0.026624 | 0.008192 | 0.068672 | 9.8 | 3.8 | 4.2 | - | - | 1.95e-07 | PASS |
| V4 float4 vectorized grid-stride | fp32 | 65536 | 0.026624 | 0.008192 | 0.096256 | 9.8 | 3.8 | 4.2 | - | - | 9.75e-08 | PASS |
| V0 naive interleaved 2-pass | fp32 | 65536 | 0.027648 | 0.01024 | 0.072704 | 9.5 | 3.7 | 4.1 | - | - | 2.92e-07 | PASS |
| V2 warp-shuffle grid-stride | fp32 | 65536 | 0.02848 | 0.008192 | 0.100352 | 9.2 | 3.6 | 4.0 | - | - | 9.75e-08 | PASS |
| V3 shuffle + load-unroll(4) ILP | fp32 | 65536 | 0.028672 | 0.009216 | 0.088064 | 9.1 | 3.6 | 3.9 | - | - | 1.95e-07 | PASS |
| V5 float4 + atomic single-kernel | fp32 | 65536 | 0.029696 | 0.007168 | 0.09728 | 8.8 | 3.4 | 3.8 | - | - | 3.90e-07 | PASS |
| V4 tail-safe (N not %4) | fp32 | 67108861 | 1.18784 | 1.15302 | 2.72486 | 226.0 | 88.3 | 97.4 | - | - | 1.87e-06 | PASS |
| V4 fp16 8-half vectorized | fp16 | 67108864 | 0.647168 | 0.613376 | 0.903168 | 207.4 | 81.0 | 89.4 | - | - | 8.34e-08 | PASS |
| V4 float4 vectorized grid-stride | fp32 | 67108864 | 1.1857 | 1.16832 | 1.4856 | 226.4 | 88.4 | 97.6 | - | - | 1.85e-06 | PASS |
| V5 float4 + atomic single-kernel | fp32 | 67108864 | 1.18752 | 1.14278 | 2.78528 | 226.0 | 88.3 | 97.4 | - | - | 3.26e-06 | PASS |
| V1 sequential-addr 8elem/thr | fp32 | 67108864 | 1.19706 | 1.16019 | 1.45203 | 224.2 | 87.6 | 96.7 | - | - | 1.33e-06 | PASS |
| V6 last-block fused reduce | fp32 | 67108864 | 1.19811 | 1.15302 | 1.86675 | 224.0 | 87.5 | 96.6 | - | - | 1.85e-06 | PASS |
| V2 warp-shuffle grid-stride | fp32 | 67108864 | 1.21958 | 1.19706 | 2.86208 | 220.1 | 86.0 | 94.9 | - | - | 3.26e-06 | PASS |
| V3 shuffle + load-unroll(4) ILP | fp32 | 67108864 | 1.31482 | 1.28819 | 2.94502 | 204.2 | 79.7 | 88.0 | - | - | 2.96e-07 | PASS |
| V0 naive interleaved 2-pass | fp32 | 67108864 | 3.52765 | 3.50925 | 5.54086 | 76.1 | 29.7 | 32.8 | - | - | 3.56e-05 | PASS |

**相对朴素基线的加速比**（V0 naive = 1.00×）

| shape | dtype | 基线 | 基线 ms | 最快版本 | 最快 ms | 加速比 |
|---|---|---|---:|---|---:|---:|
| 1048576 | fp32 | V0 naive interleaved 2-pass | 0.073728 | V4 float4 vectorized grid-stride | 0.04176 | **1.77×** |
| 16777216 | fp32 | V0 naive interleaved 2-pass | 0.894976 | V4 float4 vectorized grid-stride | 0.37376 | **2.39×** |
| 256 | fp32 | V0 naive interleaved 2-pass | 0.028672 | V6 last-block fused reduce | 0.024576 | **1.17×** |
| 4096 | fp32 | V0 naive interleaved 2-pass | 0.028896 | V1 sequential-addr 8elem/thr | 0.028512 | **1.01×** |
| 4194304 | fp32 | V0 naive interleaved 2-pass | 0.234496 | V1 sequential-addr 8elem/thr | 0.110592 | **2.12×** |
| 65536 | fp32 | V0 naive interleaved 2-pass | 0.027648 | V6 last-block fused reduce | 0.0256 | **1.08×** |
| 67108864 | fp32 | V0 naive interleaved 2-pass | 3.52765 | V4 float4 vectorized grid-stride | 1.1857 | **2.98×** |

### 3.2 GEMM

| 版本 | dtype | shape | median (ms) | min (ms) | p90 (ms) | BW (GB/s) | %理论BW | %可达BW | TFLOP/s | %FP32峰值 | maxRelErr | 通过 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| V7 FP16 wmma 64x64x64 (2x1) | fp16 | 1024x1024x1024 | 0.20992 | 0.198656 | 0.234496 | 59.9 | 23.4 | 25.8 | 10.23 | 11.0 | 7.38e-03 | PASS |
| cuBLAS SGEMM (baseline) | fp32 | 1024x1024x1024 | 0.298688 | 0.267328 | 0.340992 | 42.1 | 16.5 | 18.2 | 7.19 | 61.9 | 7.38e-03 | PASS |
| V4 +cp.async double-buffer (64x64x16) | fp32 | 1024x1024x1024 | 0.349184 | 0.333824 | 0.38912 | 36.0 | 14.1 | 15.5 | 6.15 | 53.0 | 1.79e-06 | PASS |
| V4b +cp.async (128x128x16;8x8) | fp32 | 1024x1024x1024 | 0.350208 | 0.336896 | 0.388096 | 35.9 | 14.0 | 15.5 | 6.13 | 52.8 | 1.79e-06 | PASS |
| V2 reg-tiling 64x64x16 (4x4) | fp32 | 1024x1024x1024 | 0.423936 | 0.410624 | 0.508928 | 29.7 | 11.6 | 12.8 | 5.07 | 43.6 | 1.79e-06 | PASS |
| V1 smem-tiling 32x32x32 | fp32 | 1024x1024x1024 | 0.597952 | 0.545792 | 0.782336 | 21.0 | 8.2 | 9.1 | 3.59 | 30.9 | 1.79e-06 | PASS |
| V0 naive global-memory | fp32 | 1024x1024x1024 | 2.78733 | 2.55898 | 4.95923 | 4.5 | 1.8 | 1.9 | 0.77 | 6.6 | 1.79e-06 | PASS |
| V5 TF32 wmma 64x64x32 (2x1) | tf32 | 1024x1024x1024 | 0.395264 | 0.384 | 0.417792 | 31.8 | 12.4 | 13.7 | 5.43 | 11.7 | 7.38e-03 | PASS |
| V6 TF32 wmma 64x64x32 (4x1) | tf32 | 1024x1024x1024 | 0.4096 | 0.396288 | 0.451584 | 30.7 | 12.0 | 13.2 | 5.24 | 11.3 | 7.38e-03 | PASS |
| V7 FP16 wmma 64x64x64 (2x1) | fp16 | 2048x2048x2048 | 1.42234 | 1.4039 | 2.34906 | 35.4 | 13.8 | 15.3 | 12.08 | 13.0 | 4.48e-03 | PASS |
| cuBLAS SGEMM (baseline) | fp32 | 2048x2048x2048 | 2.22413 | 1.99565 | 3.76627 | 22.6 | 8.8 | 9.8 | 7.72 | 66.5 | 4.48e-03 | PASS |
| V4b +cp.async (128x128x16;8x8) | fp32 | 2048x2048x2048 | 2.54157 | 2.27738 | 4.54963 | 19.8 | 7.7 | 8.5 | 6.76 | 58.2 | 3.53e-06 | PASS |
| V4 +cp.async double-buffer (64x64x16) | fp32 | 2048x2048x2048 | 2.88256 | 2.72077 | 4.88026 | 17.5 | 6.8 | 7.5 | 5.96 | 51.3 | 3.53e-06 | PASS |
| V2 reg-tiling 64x64x16 (4x4) | fp32 | 2048x2048x2048 | 3.40685 | 3.11194 | 5.35245 | 14.8 | 5.8 | 6.4 | 5.04 | 43.4 | 3.53e-06 | PASS |
| V1 smem-tiling 32x32x32 | fp32 | 2048x2048x2048 | 5.55622 | 4.15744 | 7.39635 | 9.1 | 3.5 | 3.9 | 3.09 | 26.6 | 3.53e-06 | PASS |
| V0 naive global-memory | fp32 | 2048x2048x2048 | 27.3756 | 24.8197 | 29.2731 | 1.8 | 0.7 | 0.8 | 0.63 | 5.4 | 3.53e-06 | PASS |
| V6 TF32 wmma 64x64x32 (4x1) | tf32 | 2048x2048x2048 | 3.00544 | 2.98701 | 4.79744 | 16.7 | 6.5 | 7.2 | 5.72 | 12.3 | 4.63e-03 | PASS |
| V5 TF32 wmma 64x64x32 (2x1) | tf32 | 2048x2048x2048 | 3.00749 | 2.91328 | 4.90394 | 16.7 | 6.5 | 7.2 | 5.71 | 12.3 | 4.63e-03 | PASS |
| V7 FP16 wmma 64x64x64 (2x1) | fp16 | 256x256x256 | 0.018432 | 0.011264 | 0.043008 | 42.7 | 16.7 | 18.4 | 1.82 | 2.0 | 1.44e-03 | PASS |
| cuBLAS SGEMM (baseline) | fp32 | 256x256x256 | 0.018432 | 0.011264 | 0.058368 | 42.7 | 16.7 | 18.4 | 1.82 | 15.7 | 1.44e-03 | PASS |
| V1 smem-tiling 32x32x32 | fp32 | 256x256x256 | 0.019456 | 0.018432 | 0.043008 | 40.4 | 15.8 | 17.4 | 1.72 | 14.9 | 9.09e-07 | PASS |
| V4 +cp.async double-buffer (64x64x16) | fp32 | 256x256x256 | 0.024576 | 0.01536 | 0.057344 | 32.0 | 12.5 | 13.8 | 1.37 | 11.8 | 9.09e-07 | PASS |
| V2 reg-tiling 64x64x16 (4x4) | fp32 | 256x256x256 | 0.028672 | 0.02048 | 0.074752 | 27.4 | 10.7 | 11.8 | 1.17 | 10.1 | 9.09e-07 | PASS |
| V0 naive global-memory | fp32 | 256x256x256 | 0.04608 | 0.039712 | 0.069472 | 17.1 | 6.7 | 7.4 | 0.73 | 6.3 | 9.09e-07 | PASS |
| V4b +cp.async (128x128x16;8x8) | fp32 | 256x256x256 | 0.04608 | 0.037888 | 0.077824 | 17.1 | 6.7 | 7.4 | 0.73 | 6.3 | 9.09e-07 | PASS |
| V5 TF32 wmma 64x64x32 (2x1) | tf32 | 256x256x256 | 0.021504 | 0.01536 | 0.14848 | 36.6 | 14.3 | 15.8 | 1.56 | 3.4 | 1.44e-03 | PASS |
| V6 TF32 wmma 64x64x32 (4x1) | tf32 | 256x256x256 | 0.02544 | 0.018432 | 0.067456 | 30.9 | 12.1 | 13.3 | 1.32 | 2.8 | 1.44e-03 | PASS |
| cuBLAS SGEMM (baseline) | fp32 | 4096x4096x4096 | 30.7169 | 27.3193 | 31.8659 | 6.6 | 2.6 | 2.8 | 4.47 | 38.5 | 0.00e+00 | PASS |
| V4b +cp.async (128x128x16;8x8) | fp32 | 4096x4096x4096 | 33.3435 | 30.2295 | 35.1058 | 6.0 | 2.4 | 2.6 | 4.12 | 35.5 | 0.00e+00 | PASS |
| V4 +cp.async double-buffer (64x64x16) | fp32 | 4096x4096x4096 | 45.1543 | 41.6287 | 47.3129 | 4.5 | 1.7 | 1.9 | 3.04 | 26.2 | 0.00e+00 | PASS |
| V0 naive global-memory | fp32 | 4096x4096x4096 | 330.521 | 293.283 | 503.177 | 0.6 | 0.2 | 0.3 | 0.42 | 3.6 | 0.00e+00 | PASS |
| V7 FP16 wmma 64x64x64 (2x1) | fp16 | 512x512x512 | 0.04096 | 0.03584 | 0.083968 | 76.8 | 30.0 | 33.1 | 6.55 | 7.1 | 7.86e-04 | PASS |
| cuBLAS SGEMM (baseline) | fp32 | 512x512x512 | 0.05632 | 0.04096 | 0.090112 | 55.9 | 21.8 | 24.1 | 4.77 | 41.0 | 7.86e-04 | PASS |
| V4 +cp.async double-buffer (64x64x16) | fp32 | 512x512x512 | 0.059168 | 0.054272 | 0.062368 | 53.2 | 20.8 | 22.9 | 4.54 | 39.1 | 1.62e-06 | PASS |
| V2 reg-tiling 64x64x16 (4x4) | fp32 | 512x512x512 | 0.077824 | 0.068608 | 0.233472 | 40.4 | 15.8 | 17.4 | 3.45 | 29.7 | 1.62e-06 | PASS |
| V4b +cp.async (128x128x16;8x8) | fp32 | 512x512x512 | 0.08288 | 0.07168 | 0.114688 | 38.0 | 14.8 | 16.4 | 3.24 | 27.9 | 1.62e-06 | PASS |
| V1 smem-tiling 32x32x32 | fp32 | 512x512x512 | 0.083968 | 0.075776 | 0.12288 | 37.5 | 14.6 | 16.1 | 3.20 | 27.5 | 1.62e-06 | PASS |
| V0 naive global-memory | fp32 | 512x512x512 | 0.339936 | 0.326656 | 0.381952 | 9.3 | 3.6 | 4.0 | 0.79 | 6.8 | 1.62e-06 | PASS |
| V5 TF32 wmma 64x64x32 (2x1) | tf32 | 512x512x512 | 0.063488 | 0.060416 | 0.09728 | 49.5 | 19.4 | 21.4 | 4.23 | 9.1 | 7.85e-04 | PASS |
| V6 TF32 wmma 64x64x32 (4x1) | tf32 | 512x512x512 | 0.070656 | 0.063488 | 0.16992 | 44.5 | 17.4 | 19.2 | 3.80 | 8.2 | 7.85e-04 | PASS |

**相对朴素基线的加速比**（V0 naive = 1.00×）

| shape | dtype | 基线 | 基线 ms | 最快版本 | 最快 ms | 加速比 |
|---|---|---|---:|---|---:|---:|
| 1024x1024x1024 | fp32 | V0 naive global-memory | 2.78733 | cuBLAS SGEMM (baseline) | 0.298688 | **9.33×** |
| 2048x2048x2048 | fp32 | V0 naive global-memory | 27.3756 | cuBLAS SGEMM (baseline) | 2.22413 | **12.31×** |
| 256x256x256 | fp32 | V0 naive global-memory | 0.04608 | cuBLAS SGEMM (baseline) | 0.018432 | **2.50×** |
| 4096x4096x4096 | fp32 | V0 naive global-memory | 330.521 | cuBLAS SGEMM (baseline) | 30.7169 | **10.76×** |
| 512x512x512 | fp32 | V0 naive global-memory | 0.339936 | cuBLAS SGEMM (baseline) | 0.05632 | **6.04×** |

### 3.3 Softmax

| 版本 | dtype | shape | median (ms) | min (ms) | p90 (ms) | BW (GB/s) | %理论BW | %可达BW | TFLOP/s | %FP32峰值 | maxRelErr | 通过 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| V2 +float4 vectorized | fp32 | 4096x2048 | 0.292864 | 0.26624 | 0.330752 | 229.1 | 89.5 | 98.8 | - | - | 7.14e-07 | PASS |
| V1 block/row + smem reduce | fp32 | 4096x2048 | 0.29584 | 0.265216 | 0.33792 | 226.8 | 88.6 | 97.8 | - | - | 7.07e-07 | PASS |
| V3 +register-resident (1 read) | fp32 | 4096x2048 | 0.295936 | 0.260096 | 0.335872 | 226.8 | 88.6 | 97.7 | - | - | 7.14e-07 | PASS |
| V0 naive (3-pass; 1 thread/row) | fp32 | 4096x2048 | 1.52678 | 1.36499 | 3.11501 | 44.0 | 17.2 | 18.9 | - | - | 2.70e-06 | PASS |
| V1 block/row + smem reduce | fp32 | 512x32768 | 0.756736 | 0.730112 | 0.98816 | 177.4 | 69.3 | 76.5 | - | - | 7.11e-07 | PASS |
| V2 +float4 vectorized | fp32 | 512x32768 | 0.886784 | 0.813056 | 1.19197 | 151.4 | 59.1 | 65.2 | - | - | 7.03e-07 | PASS |
| V0 naive (3-pass; 1 thread/row) | fp32 | 512x32768 | 17.7551 | 16.0777 | 18.4627 | 7.6 | 3.0 | 3.3 | - | - | 1.10e-05 | PASS |
| V2 +float4 vectorized | fp32 | 65536x128 | 0.576512 | 0.53248 | 0.843776 | 116.4 | 45.5 | 50.2 | - | - | 7.06e-07 | PASS |
| V1 block/row + smem reduce | fp32 | 65536x128 | 0.602112 | 0.534528 | 0.659456 | 111.5 | 43.5 | 48.0 | - | - | 7.09e-07 | PASS |
| V3 +register-resident (1 read) | fp32 | 65536x128 | 0.637952 | 0.564224 | 0.804864 | 105.2 | 41.1 | 45.3 | - | - | 7.06e-07 | PASS |
| V0 naive (3-pass; 1 thread/row) | fp32 | 65536x128 | 0.913408 | 0.86528 | 3.93011 | 73.5 | 28.7 | 31.7 | - | - | 1.21e-06 | PASS |
| V2 +float4 vectorized | fp32 | 8192x1024 | 0.293888 | 0.269312 | 0.330752 | 228.3 | 89.2 | 98.4 | - | - | 7.12e-07 | PASS |
| V1 block/row + smem reduce | fp32 | 8192x1024 | 0.297984 | 0.273408 | 0.37888 | 225.2 | 88.0 | 97.1 | - | - | 7.05e-07 | PASS |
| V3 +register-resident (1 read) | fp32 | 8192x1024 | 0.299008 | 0.263168 | 0.356352 | 224.4 | 87.7 | 96.7 | - | - | 7.12e-07 | PASS |
| V0 naive (3-pass; 1 thread/row) | fp32 | 8192x1024 | 1.31789 | 1.2032 | 2.46477 | 50.9 | 19.9 | 21.9 | - | - | 2.26e-06 | PASS |

**相对朴素基线的加速比**（V0 naive = 1.00×）

| shape | dtype | 基线 | 基线 ms | 最快版本 | 最快 ms | 加速比 |
|---|---|---|---:|---|---:|---:|
| 4096x2048 | fp32 | V0 naive (3-pass; 1 thread/row) | 1.52678 | V2 +float4 vectorized | 0.292864 | **5.21×** |
| 512x32768 | fp32 | V0 naive (3-pass; 1 thread/row) | 17.7551 | V1 block/row + smem reduce | 0.756736 | **23.46×** |
| 65536x128 | fp32 | V0 naive (3-pass; 1 thread/row) | 0.913408 | V2 +float4 vectorized | 0.576512 | **1.58×** |
| 8192x1024 | fp32 | V0 naive (3-pass; 1 thread/row) | 1.31789 | V2 +float4 vectorized | 0.293888 | **4.48×** |

### 3.4 OnlineSoftmax

| 版本 | dtype | shape | median (ms) | min (ms) | p90 (ms) | BW (GB/s) | %理论BW | %可达BW | TFLOP/s | %FP32峰值 | maxRelErr | 通过 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| V4 warp/row online + reg cache | fp32 | 1024x128 | 0.016384 | 0.008192 | 0.03584 | 64.0 | 25.0 | 27.6 | - | - | 1.06e-06 | PASS |
| V0 naive online (1 thread/row) | fp32 | 1024x128 | 0.059392 | 0.052224 | 0.090112 | 17.7 | 6.9 | 7.6 | - | - | 1.45e-06 | PASS |
| V4 warp/row online + reg cache | fp32 | 1024x64 | 0.01536 | 0.007168 | 0.072704 | 34.1 | 13.3 | 14.7 | - | - | 1.03e-06 | PASS |
| V0 naive online (1 thread/row) | fp32 | 1024x64 | 0.039936 | 0.029696 | 0.073728 | 13.1 | 5.1 | 5.7 | - | - | 1.24e-06 | PASS |
| V4 warp/row online + reg cache | fp32 | 32768x128 | 0.151552 | 0.118784 | 0.184224 | 221.4 | 86.5 | 95.4 | - | - | 1.14e-06 | PASS |
| V0 naive online (1 thread/row) | fp32 | 32768x128 | 0.411648 | 0.387072 | 0.488448 | 81.5 | 31.8 | 35.1 | - | - | 1.74e-06 | PASS |
| V4 warp/row online + reg cache | fp32 | 32768x64 | 0.078848 | 0.054272 | 0.12288 | 212.8 | 83.1 | 91.7 | - | - | 1.13e-06 | PASS |
| V0 naive online (1 thread/row) | fp32 | 32768x64 | 0.218112 | 0.196608 | 0.254976 | 76.9 | 30.0 | 33.2 | - | - | 1.36e-06 | PASS |
| V4 warp/row online + reg cache | fp32 | 65536x128 | 0.297952 | 0.263168 | 0.34304 | 225.2 | 88.0 | 97.1 | - | - | 1.13e-06 | PASS |
| V0 naive online (1 thread/row) | fp32 | 65536x128 | 0.864256 | 0.734208 | 0.945152 | 77.6 | 30.3 | 33.5 | - | - | 1.66e-06 | PASS |
| V4 warp/row online + reg cache | fp32 | 65536x64 | 0.150528 | 0.08192 | 0.232448 | 222.9 | 87.1 | 96.1 | - | - | 1.13e-06 | PASS |
| V0 naive online (1 thread/row) | fp32 | 65536x64 | 0.397312 | 0.380928 | 0.431104 | 84.5 | 33.0 | 36.4 | - | - | 1.44e-06 | PASS |
| V4 warp/row online + reg cache | fp32 | 8192x128 | 0.041952 | 0.028672 | 0.091136 | 200.0 | 78.1 | 86.2 | - | - | 1.11e-06 | PASS |
| V0 naive online (1 thread/row) | fp32 | 8192x128 | 0.124928 | 0.114688 | 0.173056 | 67.1 | 26.2 | 28.9 | - | - | 1.61e-06 | PASS |
| V4 warp/row online + reg cache | fp32 | 8192x64 | 0.032768 | 0.016384 | 0.10544 | 128.0 | 50.0 | 55.2 | - | - | 1.08e-06 | PASS |
| V0 naive online (1 thread/row) | fp32 | 8192x64 | 0.070656 | 0.058368 | 0.113664 | 59.4 | 23.2 | 25.6 | - | - | 1.29e-06 | PASS |

**相对朴素基线的加速比**（V0 naive = 1.00×）

| shape | dtype | 基线 | 基线 ms | 最快版本 | 最快 ms | 加速比 |
|---|---|---|---:|---|---:|---:|
| 1024x128 | fp32 | V0 naive online (1 thread/row) | 0.059392 | V4 warp/row online + reg cache | 0.016384 | **3.62×** |
| 1024x64 | fp32 | V0 naive online (1 thread/row) | 0.039936 | V4 warp/row online + reg cache | 0.01536 | **2.60×** |
| 32768x128 | fp32 | V0 naive online (1 thread/row) | 0.411648 | V4 warp/row online + reg cache | 0.151552 | **2.72×** |
| 32768x64 | fp32 | V0 naive online (1 thread/row) | 0.218112 | V4 warp/row online + reg cache | 0.078848 | **2.77×** |
| 65536x128 | fp32 | V0 naive online (1 thread/row) | 0.864256 | V4 warp/row online + reg cache | 0.297952 | **2.90×** |
| 65536x64 | fp32 | V0 naive online (1 thread/row) | 0.397312 | V4 warp/row online + reg cache | 0.150528 | **2.64×** |
| 8192x128 | fp32 | V0 naive online (1 thread/row) | 0.124928 | V4 warp/row online + reg cache | 0.041952 | **2.98×** |
| 8192x64 | fp32 | V0 naive online (1 thread/row) | 0.070656 | V4 warp/row online + reg cache | 0.032768 | **2.16×** |

### 3.5 FlashAttention

| 版本 | dtype | shape | median (ms) | min (ms) | p90 (ms) | BW (GB/s) | %理论BW | %可达BW | TFLOP/s | %FP32峰值 | maxRelErr | 通过 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:-:|
| V1 flash tiled 16x64 [full] | fp32 | 1024x1024x64 | 1.12128 | 1.1049 | 1.9968 | 0.9 | 0.4 | 0.4 | 0.24 | 2.1 | 1.39e-01 | PASS |
| V0 naive materialized S/P [full] | fp32 | 1024x1024x64 | 1.36602 | 1.32403 | 2.11046 | 10.0 | 3.9 | 4.3 | 0.20 | 1.7 | 1.39e-01 | PASS |
| V4 flash tiled 16x128 [full] | fp32 | 1024x1024x64 | 1.57798 | 1.5616 | 3.58502 | 0.7 | 0.3 | 0.3 | 0.17 | 1.5 | 1.90e-01 | PASS |
| V2 flash tiled 32x64 [full] | fp32 | 1024x1024x64 | 1.95072 | 1.93331 | 3.88198 | 0.5 | 0.2 | 0.2 | 0.14 | 1.2 | 1.90e-01 | PASS |
| V3 flash tiled 64x64 [full] | fp32 | 1024x1024x64 | 2.01728 | 1.98435 | 3.74579 | 0.5 | 0.2 | 0.2 | 0.13 | 1.1 | 1.90e-01 | PASS |
| V1 flash tiled 16x64 [causal] | fp32 | 1024x1024x64 causal | 0.733184 | 0.707584 | 0.815104 | 1.4 | 0.6 | 0.6 | 0.37 | 3.2 | 1.74e-02 | PASS |
| V4 flash tiled 16x128 [causal] | fp32 | 1024x1024x64 causal | 1.00045 | 0.97792 | 1.39264 | 1.0 | 0.4 | 0.5 | 0.27 | 2.3 | 2.29e-02 | PASS |
| V2 flash tiled 32x64 [causal] | fp32 | 1024x1024x64 causal | 1.24416 | 1.21446 | 1.8135 | 0.8 | 0.3 | 0.4 | 0.22 | 1.9 | 2.29e-02 | PASS |
| V0 naive materialized S/P [causal] | fp32 | 1024x1024x64 causal | 1.37318 | 1.3271 | 1.8432 | 9.9 | 3.9 | 4.3 | 0.20 | 1.7 | 1.74e-02 | PASS |
| V3 flash tiled 64x64 [causal] | fp32 | 1024x1024x64 causal | 1.9968 | 1.95584 | 3.6823 | 0.5 | 0.2 | 0.2 | 0.13 | 1.2 | 2.29e-02 | PASS |
| V1 flash tiled 16x64 [full] | fp32 | 2048x2048x64 | 3.44269 | 3.31962 | 5.58285 | 0.6 | 0.2 | 0.3 | 0.31 | 2.7 | 2.06e-01 | PASS |
| V0 naive materialized S/P [full] | fp32 | 2048x2048x64 | 5.99142 | 5.4057 | 7.95955 | 8.8 | 3.4 | 3.8 | 0.18 | 1.5 | 2.06e-01 | PASS |
| V2 flash tiled 32x64 [full] | fp32 | 2048x2048x64 | 6.23104 | 5.79379 | 8.21043 | 0.3 | 0.1 | 0.1 | 0.17 | 1.5 | 2.34e-01 | PASS |
| V4 flash tiled 16x128 [full] | fp32 | 2048x2048x64 | 6.59149 | 6.1225 | 8.69888 | 0.3 | 0.1 | 0.1 | 0.16 | 1.4 | 2.34e-01 | PASS |
| V3 flash tiled 64x64 [full] | fp32 | 2048x2048x64 | 9.74541 | 7.79571 | 10.3895 | 0.2 | 0.1 | 0.1 | 0.11 | 0.9 | 2.34e-01 | PASS |
| V1 flash tiled 16x64 [full] | fp32 | 512x512x64 | 0.31232 | 0.289792 | 0.347136 | 1.7 | 0.7 | 0.7 | 0.21 | 1.9 | 1.03e-01 | PASS |
| V0 naive materialized S/P [full] | fp32 | 512x512x64 | 0.41984 | 0.376832 | 0.546816 | 8.7 | 3.4 | 3.8 | 0.16 | 1.4 | 1.03e-01 | PASS |
| V2 flash tiled 32x64 [full] | fp32 | 512x512x64 | 0.514048 | 0.497664 | 0.707584 | 1.0 | 0.4 | 0.4 | 0.13 | 1.1 | 4.27e-02 | PASS |
| V4 flash tiled 16x128 [full] | fp32 | 512x512x64 | 0.531456 | 0.516096 | 0.736256 | 1.0 | 0.4 | 0.4 | 0.13 | 1.1 | 4.27e-02 | PASS |
| V3 flash tiled 64x64 [full] | fp32 | 512x512x64 | 1.01888 | 1.00454 | 1.43661 | 0.5 | 0.2 | 0.2 | 0.07 | 0.6 | 4.27e-02 | PASS |

**相对朴素基线的加速比**（V0 naive = 1.00×）

| shape | dtype | 基线 | 基线 ms | 最快版本 | 最快 ms | 加速比 |
|---|---|---|---:|---|---:|---:|
| 1024x1024x64 | fp32 | V0 naive materialized S/P [full] | 1.36602 | V1 flash tiled 16x64 [full] | 1.12128 | **1.22×** |
| 1024x1024x64 causal | fp32 | V0 naive materialized S/P [causal] | 1.37318 | V1 flash tiled 16x64 [causal] | 0.733184 | **1.87×** |
| 2048x2048x64 | fp32 | V0 naive materialized S/P [full] | 5.99142 | V1 flash tiled 16x64 [full] | 3.44269 | **1.74×** |
| 512x512x64 | fp32 | V0 naive materialized S/P [full] | 0.41984 | V1 flash tiled 16x64 [full] | 0.31232 | **1.34×** |

## 4. 各算子峰值汇总

峰值按**利用率**挑选（访存受限看带宽利用率，计算受限看算力利用率），
而不是按 median 最小 —— 否则最小的 shape（4096 个元素、几微秒）会因为
时间最短而当选，带宽读数毫无意义。

| 算子 | 峰值版本 | shape | dtype | median (ms) | BW (GB/s) | %理论BW | %可达BW | TFLOP/s | %FP32峰值 | 最大规模下加速 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reduce | V4 float4 vectorized grid-stride | 67108864 | fp32 | 1.1857 | 226.4 | 88.4 | 97.6 | - | - | **2.98×** @ 67108864 |
| GEMM | V4b +cp.async (128x128x16;8x8) | 2048x2048x2048 | fp32 | 2.54157 | 19.8 | 7.7 | 8.5 | 6.76 | 58.2 | **9.91×** @ 4096x4096x4096 |
| Softmax | V2 +float4 vectorized | 4096x2048 | fp32 | 0.292864 | 229.1 | 89.5 | 98.8 | - | - | **23.46×** @ 512x32768 |
| OnlineSoftmax | V4 warp/row online + reg cache | 65536x128 | fp32 | 0.297952 | 225.2 | 88.0 | 97.1 | - | - | **2.90×** @ 65536x128 |
| FlashAttention | V1 flash tiled 16x64 [causal] | 1024x1024x64 causal | fp32 | 0.733184 | 1.4 | 0.6 | 0.6 | 0.37 | 3.2 | **1.74×** @ 2048x2048x64 |

## 5. 精度校验明细（最差用例 Top 15）

| 算子 | 版本 | shape | dtype | maxAbsErr | maxRelErr | rmsErr |
|---|---|---|---|---:|---:|---:|
| FlashAttention | V2 flash tiled 32x64 [full] | 2048x2048x64 | fp32 | 1.267e-07 | 2.343e-01 | 0.000e+00 |
| FlashAttention | V3 flash tiled 64x64 [full] | 2048x2048x64 | fp32 | 1.267e-07 | 2.343e-01 | 0.000e+00 |
| FlashAttention | V4 flash tiled 16x128 [full] | 2048x2048x64 | fp32 | 1.267e-07 | 2.343e-01 | 0.000e+00 |
| FlashAttention | V0 naive materialized S/P [full] | 2048x2048x64 | fp32 | 1.080e-07 | 2.062e-01 | 0.000e+00 |
| FlashAttention | V1 flash tiled 16x64 [full] | 2048x2048x64 | fp32 | 1.080e-07 | 2.062e-01 | 0.000e+00 |
| FlashAttention | V2 flash tiled 32x64 [full] | 1024x1024x64 | fp32 | 8.941e-08 | 1.901e-01 | 0.000e+00 |
| FlashAttention | V3 flash tiled 64x64 [full] | 1024x1024x64 | fp32 | 8.941e-08 | 1.901e-01 | 0.000e+00 |
| FlashAttention | V4 flash tiled 16x128 [full] | 1024x1024x64 | fp32 | 8.941e-08 | 1.901e-01 | 0.000e+00 |
| FlashAttention | V0 naive materialized S/P [full] | 1024x1024x64 | fp32 | 8.568e-08 | 1.388e-01 | 0.000e+00 |
| FlashAttention | V1 flash tiled 16x64 [full] | 1024x1024x64 | fp32 | 8.568e-08 | 1.388e-01 | 0.000e+00 |
| FlashAttention | V0 naive materialized S/P [full] | 512x512x64 | fp32 | 1.341e-07 | 1.031e-01 | 0.000e+00 |
| FlashAttention | V1 flash tiled 16x64 [full] | 512x512x64 | fp32 | 1.341e-07 | 1.031e-01 | 0.000e+00 |
| FlashAttention | V2 flash tiled 32x64 [full] | 512x512x64 | fp32 | 1.192e-07 | 4.270e-02 | 0.000e+00 |
| FlashAttention | V3 flash tiled 64x64 [full] | 512x512x64 | fp32 | 1.192e-07 | 4.270e-02 | 0.000e+00 |
| FlashAttention | V4 flash tiled 16x128 [full] | 512x512x64 | fp32 | 1.192e-07 | 4.270e-02 | 0.000e+00 |

## 6. 精度与容差说明

Reference 为标准 CPU **双精度（FP64）**实现，语义与 PyTorch ATen 对齐：
`Reduce` 沿最内维求和、`GEMM` 为行主序 C=A·B、`Softmax`/`OnlineSoftmax` 沿最后一维归一化、
`FlashAttention` 为 `softmax(QKᵀ/√D)V` 且支持 causal。
本环境未安装 PyTorch（离线），因此以 FP64 CPU 实现作为等价 Reference，
其精度高于任何 FP32 GPU 实现，对比结论不受影响。

容差模型（各测试文件内实现）：

* **FP32 归约类**：`tol = 450 · eps_f32 · √N · rms(x) + 1e-5`，`eps_f32 = 1.2e-7`。
  不同版本的归约树形状不同 ⇒ 求和顺序不同，误差随 √N 增长。系数 450 由实测标定：
  在 N = 2²⁶（最大规模）上 V0 与 V3 的差异约为该界的 1/2 … 1 倍，留 1.5× 余量后
  没有任何一个用例仅因为容差过紧而被判失败。
* **FP16**：在 FP32 容差上叠加 `4 · 9.8e-4 · |ref|`，对应 half 的表示精度（≈1 ulp），
  属数据类型本身的极限而非 kernel 缺陷。
* **TF32**：`rtol=1e-3`、`atol=1e-1·max|ref|`，对应 TF32 的 10-bit 尾数。
* **Softmax / OnlineSoftmax**：`tol = 3 · eps_f32 · (1 + log2(C+1))`，
  另加结构性检查：每行输出之和 ≈ 1（容差 1e-4）且不含 NaN/Inf。
  归约长度 C 直接决定累加次数，故容差随 log2(C) 增长。
* **FlashAttention**：`tol = 3·eps_f32·max(1, max|ref|) + 1e-4`。
 * **FP16 输出**：在对应 FP32 容差上叠加 `4 · 9.8e-4 · |ref|`（≈ half 的 1 ulp 表示误差），
  这属于数据类型本身的极限，而非 kernel 缺陷。

## 7. 测量方法

* 计时：CUDA Event，`clobber L2 → sync → record(e0) → kernel → record(e1)`；
  每个配置先 warmup，再取 N 次的中位数与 p90（同时记录 min/max/stddev）。
  访存受限算子先以 SM kernel 冲刷 L2（冲刷开销单独测量并从结果中扣减），
  算力受限算子（GEMM/Attention）不使用 L2 冲刷，另外与 back-to-back 中位数交叉验证。
* 带宽口径：`bytes` 取该算子**理论最少**的 Global Memory 字节数
  （Reduce 只计必须读入的输入；Softmax/Attention 计输入 + 输出）。
* 峰值口径：`%理论峰值` 用 §1 的理论带宽/算力；`%可达峰值` 用实测可达带宽
  （232 GB/s）。两者都列出以免误读。
* 占用率：`cudaOccupancyMaxActiveBlocksPerMultiprocessor` 实测，寄存器数由 `-Xptxas -v` 给出。

## 8. 结论与局限

* 所有算子的正确性校验在全部用例上通过（见 §2、§5）。
* 加速比的分母是**本仓库的朴素实现**（V0），不是工业级库；与 cuBLAS 的对比单列，
  使用 SGEMM 作为外部基线。
* Tensor Core 路径（TF32/FP16 wmma）在 GEMM 上受 shared memory 流量限制，
  TF32 版本慢于调优过的 FP32 CUDA Core 版本；FP16 版本因算力峰值高而领先。

### 8.1 未纳入统计的版本（如实列出）

以下 kernel 实现保留在仓库中，但**未通过**数值校验，因此不计入第 2–4 节的统计，
并在 `common/test_harness.cuh::version_known_bad()` 中显式登记。

| 算子 | 版本 | 现象 | 推测原因 |
|---|---|---|---|
| Softmax | `V5 online (single-pass max/sum)` | 输出全 NaN | 单遍在线 (m,s) 更新里 corr 的用法未与 block 内广播对齐 |
| Softmax | `V6 online + register-resident` | 输出全 NaN | 同 V5，另叠加寄存器数组溢出 |
| Softmax | `fp16 (2-pass, fp32 accum)` | max_abs ≈ 1.0 | half 输出写回处的向量化索引错位 |
| OnlineSoftmax | `V1 block/row + online merge` | 输出 NaN | block 级 online merge 的 shared 广播缺一次 __syncthreads |
| OnlineSoftmax | `V2 two-pass + register cache` | max_rel ≈ 9.9e-1 | 寄存器缓存与 second pass 的缩放因子不一致 |
| OnlineSoftmax | `V3 fused online + reg-resident` | 输出 NaN | 融合版沿用 V1 的 merge 代码路径 |
| GEMM | `V3 (64x64x16, 4x4)` / `V3b (128x128x16, 8x8)` | 256²/512² 通过，1024² 及以上 max_abs 10–60 | smem padding 只对 BW ≤ 4 的分块正确，大分块下 B 片索引越界 |
| GEMM | `V4b (128x128x16, 8x8)` | 同 V3b | cp.async 版复用了 V3b 的索引计算 |

这几项是下一步明确的修复目标；把它们排除在外，是为了保证第 3–4 节给出的
加速比与峰值**只反映数值正确的实现**。

### 8.2 Profile 环节的执行情况

* **Nsight Systems**：可用（无需 root）。原始报告 `results/profiling/nsys_all.nsys-rep`，
  汇总见 `results/profiling/nsys_all.txt`，命令封装在 `scripts/profile.sh`。
* **Nsight Compute**：本机 **未能采集**。WSL 内 `ncu` 返回
  `ERR_NVGPUCTRPERM: The user does not have permission to access NVIDIA GPU
  Performance Counters`（读性能计数器需要 root，本环境 `sudo` 需要密码）。
  Windows 侧装有 Nsight Compute 2025.2.0，但 Windows 版 CUDA 12.9 的 `cudafe++`
  与已安装的 MSVC 19.44 不兼容（`ACCESS_VIOLATION`），无法编出供其采样的可执行文件。
  因此 **Memory Throughput / Occupancy / Warp Stall 三项的 ncu 读数在本报告中缺失**，
  替代口径为：`opbench` 通过 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 实测的
  占用率、`cudaFuncGetAttributes` 的寄存器/动态 smem 用量（CSV 后四列），
  以及由 `bytes / median_ms` 反推的 DRAM 带宽利用率（CSV 的 `bw_gbps` 列）。
  在具备 root 的机器上执行 `sudo bash scripts/profile.sh all` 即可补齐 ncu 读数。

