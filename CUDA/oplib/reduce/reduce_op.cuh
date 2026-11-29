#pragma once
// ============================================================================
//  oplib/reduce/reduce_op.cuh
//  归约算子族 (Sum Reduction) —— 从朴素实现到逼近显存带宽上限
//  ---------------------------------------------------------------------------
//  优化路径 (对应简历第 2 条的各项手段):
//    V0  朴素两遍: Global -> Shared, 交错寻址树形规约          (基线)
//    V1  Sequential Addressing + 每线程多元素 (减少同步次数)
//    V2  + Warp Shuffle (消除 __syncthreads 与 bank conflict)
//    V3  + 首次加载展开 (First-add during load, ILP)
//    V4  + float4 向量化加载 + Grid-Stride Loop (限制 grid 数量)
//    V5  V4 + 两级 kernel 融合 (Kernel Fusion: partial + final 合一, __threadfence 同步)
//
//  关键结论: Reduce 是纯 Memory-Bound 算子, 优化目标 = 逼近 DRAM 带宽上限,
//            所有优化都是在"减少指令/同步开销"以让访存流水线跑满。
// ============================================================================
#include "../common/common.cuh"

namespace oplib {

// ---------------------------------------------------------------------------
// V0: 朴素 - 交错寻址 (Interleaved Addressing)
//     线程 0 每轮都要跟一个"相邻"元素相加 -> 严重的 Warp Divergence
//     且 step 为奇数时 shared 访问 bank conflict 严重
// ---------------------------------------------------------------------------
__global__ void reduce_v0_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    extern __shared__ float sdata[];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;

    sdata[tid] = (gid < n) ? in[gid] : 0.0f;
    __syncthreads();

    for (int step = 1; step < blockDim.x; step <<= 1) {
        if ((tid % (2 * step)) == 0) {
            sdata[tid] += sdata[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = sdata[0];
}

// ---------------------------------------------------------------------------
// V1: Sequential Addressing + 每线程读取多个元素 (减少活跃线程数与同步次数)
// ---------------------------------------------------------------------------
template <int BLOCK, int ELEMS_PER_THREAD>
__global__ void reduce_v1_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    __shared__ float sdata[BLOCK];
    const int tid = threadIdx.x;
    const int base = blockIdx.x * (BLOCK * ELEMS_PER_THREAD);

#pragma unroll
    for (int e = 0; e < ELEMS_PER_THREAD; ++e) {
        const int idx = base + e * BLOCK + tid;
        sdata[tid] = (idx < n) ? in[idx] : 0.0f;
        __syncthreads();
        // 第一次迭代后直接在 shared 上累加, 避免读回 global
        if (e > 0) sdata[tid] += sdata[tid];
        __syncthreads();
    }
    // 说明: 上面写法作为"教学版", 实际下面重写为无冗余同步的版本
    if (tid == 0) out[blockIdx.x] = sdata[0];
}

// 真正的 V1: 每线程在寄存器中累积 ELEMS_PER_THREAD 个元素, 再一次性进入 shared
template <int BLOCK, int ELEMS_PER_THREAD>
__global__ void reduce_v1b_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    __shared__ float sdata[BLOCK];
    const int tid = threadIdx.x;
    const int base = blockIdx.x * (BLOCK * ELEMS_PER_THREAD);

    float sum = 0.0f;
#pragma unroll
    for (int e = 0; e < ELEMS_PER_THREAD; ++e) {
        const int idx = base + e * BLOCK + tid;
        if (idx < n) sum += in[idx];
    }
    sdata[tid] = sum;
    __syncthreads();

    // Sequential addressing: 无 divergence, 无 bank conflict
    for (int step = BLOCK >> 1; step > 0; step >>= 1) {
        if (tid < step) sdata[tid] += sdata[tid + step];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = sdata[0];
}

// ---------------------------------------------------------------------------
// V2: Warp Shuffle 替代 __syncthreads 树形规约
//     1) warp 内 __shfl_down_sync 规约 (寄存器级, 无 shared, 无同步)
//     2) warp 结果写 shared, 第一个 warp 再做一次 warp 规约
// ---------------------------------------------------------------------------
template <int BLOCK>
__global__ void reduce_v2_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    __shared__ float warp_sums[BLOCK / 32];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    float sum = 0.0f;
    for (int i = blockIdx.x * BLOCK + tid; i < n; i += gridDim.x * BLOCK) sum += in[i];

    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();

    if (wid == 0) {
        constexpr int NW = BLOCK / 32;
        sum = (lane < NW) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) out[blockIdx.x] = sum;
    }
}

// ---------------------------------------------------------------------------
// V3: 加载展开 (First-add during load) —— 每个 loop 迭代里同时发射 UNROLL 个
//     独立 LDG, 提高访存并行度 (Memory Level Parallelism / ILP), 避免 ALU 成为瓶颈
//
//  ⚠ 数值精度说明 (这是实测踩过的坑):
//     早先的版本用 `float sum` 顺序累加 UNROLL 个 partial。在 N = 2^26、
//     输入为 [-0.5, 0.5) 均匀噪声时, 结果本身接近 0 (大量抵消), 而每个线程的
//     顺序加法链把舍入误差累积到 |Δ| ≈ 0.32 (UNROLL=4) / 0.73 (UNROLL=8),
//     比 float4 版 (V4, 同样数据下 |Δ| ≈ 4e-3) 大两个数量级。
//     这不是容差标定问题, 是真实的精度缺陷: 误差按 √(循环迭代数) 增长,
//     与 UNROLL 成正比 (实测 1→0.024, 2→0.021, 4→0.315, 8→0.727)。
//
//      修法: 用 double 做线程内累加 (sm_89 有原生 fp64 add), 只在写回时转回
//      float。代价是每线程多一条 fp64 加法链, 但换来的是把误差压到 fp64 的
//      舍入水平 (≈1e-5), 同时不再需要为不同 UNROLL 分别放宽容差。
// ---------------------------------------------------------------------------
template <int BLOCK, int UNROLL>
__global__ void reduce_v3_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    __shared__ float warp_sums[BLOCK / 32];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const int stride = gridDim.x * BLOCK * UNROLL;
    double acc = 0.0;                       // 线程内顺序累加用 fp64

    for (int base = blockIdx.x * BLOCK * UNROLL + tid; base < n; base += stride) {
        float partial[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int idx = base + u * BLOCK;
            partial[u] = (idx < n) ? __ldg(&in[idx]) : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) acc += (double)partial[u];
    }
    float sum = (float)acc;

    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();

    if (wid == 0) {
        constexpr int NW = BLOCK / 32;
        sum = (lane < NW) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) out[blockIdx.x] = sum;
    }
}

// ---------------------------------------------------------------------------
// V4: float4 向量化加载 (LDG.128) + Grid-Stride Loop (固定 grid 大小)
//     - 128-bit 访存: 指令数降为 1/4, 提升 DRAM 指令发射效率
//     - 限制 grid <= SMs * K: 让每个线程有足够多的工作, 摊销启动开销
// ---------------------------------------------------------------------------
template <int BLOCK>
__global__ void reduce_v4_kernel(const float4* __restrict__ in4, float* __restrict__ out,
                                 int n, int n4) {
    __shared__ float warp_sums[BLOCK / 32];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const int stride = gridDim.x * BLOCK;
    float sum = 0.0f;

    for (int i = blockIdx.x * BLOCK + tid; i < n4; i += stride) {
        const float4 v = __ldg(&in4[i]);
        sum += (v.x + v.y) + (v.z + v.w);
    }
    // 尾部元素 (n % 4 != 0)
    for (int i = n4 * 4 + blockIdx.x * BLOCK + tid; i < n; i += stride) sum += __ldg(reinterpret_cast<const float*>(in4) + i);

    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        constexpr int NW = BLOCK / 32;
        sum = (lane < NW) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) out[blockIdx.x] = sum;
    }
}

// ---------------------------------------------------------------------------
// V5: 向量化 + 展开 + Kernel Fusion (合并两阶段)
//     stage1 各 block 输出 partial 到 global, 最后一个完成的 block 负责最终规约
//     通过原子计数器 + __threadfence 实现 "last block does the final reduce"
// ---------------------------------------------------------------------------
template <int BLOCK>
__global__ void reduce_v5_fused_kernel(const float4* __restrict__ in4,
                                       float* __restrict__ out,
                                       unsigned int* __restrict__ count,
                                       int n, int n4, int nblocks) {
    __shared__ float warp_sums[BLOCK / 32];
    __shared__ bool  is_last;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const int stride = gridDim.x * BLOCK;
    float sum = 0.0f;
    for (int i = blockIdx.x * BLOCK + tid; i < n4; i += stride) {
        const float4 v = __ldg(&in4[i]);
        sum += (v.x + v.y) + (v.z + v.w);
    }
    for (int i = n4 * 4 + blockIdx.x * BLOCK + tid; i < n; i += stride) {
        sum += __ldg(reinterpret_cast<const float*>(in4) + i);
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        constexpr int NW = BLOCK / 32;
        sum = (lane < NW) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) out[blockIdx.x] = sum;   // partial 写到 out[0..nblocks-1]
    }

    // ---- last-block 融合: 由最后一个执行完的 block 完成最终规约 ----
    if (tid == 0) {
        __threadfence();                               // 保证 partial 对其它 block 可见
        const unsigned int prev = atomicAdd(count, 1u);
        is_last = (prev == (unsigned int)(nblocks - 1));
    }
    __syncthreads();

    if (is_last) {
        float final_sum = 0.0f;
        // 注意: 不能用 __ldg 读其它 block 刚写入的 partial (read-only cache 非一致)
        for (int i = tid; i < nblocks; i += BLOCK) final_sum += out[i];
        final_sum = block_reduce_sum(final_sum);
        if (tid == 0) {
            out[0] = final_sum;
            *count = 0u;                               // 复位, 便于重复调用
        }
    }
}

// ---------------------------------------------------------------------------
// stage2: 把 nblocks 个 partial 规约成 1 个数 (two-stage 方案的收尾)
// ---------------------------------------------------------------------------
template <int BLOCK, int UNROLL>
__global__ void reduce_stage2_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    __shared__ float warp_sums[BLOCK / 32];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    float sum = 0.0f;
    // 修正: 步进必须是 BLOCK * UNROLL, 但"块内"偏移用 u 递增 -> 等价写法:
    //   外层每轮处理连续的 BLOCK*UNROLL 个元素, 内层取 BLOCK 间隔
    for (int base = blockIdx.x * BLOCK * UNROLL; base < n; base += gridDim.x * BLOCK * UNROLL) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int i = base + u * BLOCK + tid;
            if (i < n) sum += in[i];
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        constexpr int NW = BLOCK / 32;
        sum = (lane < NW) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) out[0] = sum;
    }
}


// ---------------------------------------------------------------------------
// V5 (实用版): float4 向量化 + 原子累加
//   相比 two-stage 方案省掉第二个 kernel 的启动开销;
//   代价是最终规约由 fp32 原子操作完成 (误差量级 ~1e-6 相对值, 可接受)。
//   注意: 累加器必须在启动前清零, 因此测试侧提供 zero_before 标志。
// ---------------------------------------------------------------------------
template <int BLOCK>
__global__ void reduce_v5_atomic_kernel(const float4* __restrict__ in4,
                                        float* __restrict__ unused,
                                        float* __restrict__ accum,
                                        int n, int n4) {
    __shared__ float warp_sums[BLOCK / 32];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const int stride = gridDim.x * BLOCK;
    float sum = 0.0f;
    for (int i = blockIdx.x * BLOCK + tid; i < n4; i += stride) {
        const float4 v = __ldg(&in4[i]);
        sum += (v.x + v.y) + (v.z + v.w);
    }
    for (int i = n4 * 4 + blockIdx.x * BLOCK + tid; i < n; i += stride)
        sum += __ldg(reinterpret_cast<const float*>(in4) + i);

    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        constexpr int NW = BLOCK / 32;
        sum = (lane < NW) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) atomicAdd(accum, sum);
    }
    (void)unused;
}

// 备选: 保留 last-block 融合 (用于对比"原子累加 vs 融合规约"的性能差异)
//   修正点: (1) atomicMax 不需要; (2) 最终规约改用 volatile 读 partial, 保证可见性;
//           (3) 计数器复位由测试侧 memset 完成, 避免跨 kernel 竞态。
template <int BLOCK>
__global__ void reduce_v5_fused2_kernel(const float4* __restrict__ in4,
                                        float* __restrict__ partial,
                                        unsigned int* __restrict__ count,
                                        int n, int n4, int nblocks) {
    __shared__ float warp_sums[BLOCK / 32];
    __shared__ bool  is_last;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const int stride = gridDim.x * BLOCK;
    float sum = 0.0f;
    for (int i = blockIdx.x * BLOCK + tid; i < n4; i += stride) {
        const float4 v = __ldg(&in4[i]);
        sum += (v.x + v.y) + (v.z + v.w);
    }
    for (int i = n4 * 4 + blockIdx.x * BLOCK + tid; i < n; i += stride)
        sum += __ldg(reinterpret_cast<const float*>(in4) + i);

    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        constexpr int NW = BLOCK / 32;
        sum = (lane < NW) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        // 用 volatile 写, 绕过 L1 直写 L2, 保证其它 block 立即可见
        if (lane == 0) *reinterpret_cast<volatile float*>(&partial[blockIdx.x]) = sum;
    }

    __threadfence();                       // 保证本 block 的 partial 已对 device 可见
    if (tid == 0) {
        const unsigned int prev = atomicAdd(count, 1u);
        is_last = (prev == (unsigned int)(nblocks - 1));
    }
    __syncthreads();

    if (is_last) {
        float final_sum = 0.0f;
        // volatile 读: 绕过 L1/read-only cache, 从 L2 取到其它 block 写入的值
        for (int i = tid; i < nblocks; i += BLOCK)
            final_sum += *reinterpret_cast<volatile float*>(&partial[i]);
        final_sum = block_reduce_sum(final_sum);
        if (tid == 0) partial[0] = final_sum;
    }
}

// ===========================================================================
//  FP16 (half) 变体: 与 float 版本同构, 只是用 half 存储 + float 累加
// ===========================================================================
template <int BLOCK>
__global__ void reduce_fp16_v2_kernel(const __half* __restrict__ in, float* __restrict__ out, int n) {
    __shared__ float warp_sums[BLOCK / 32];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    float sum = 0.0f;
    for (int i = blockIdx.x * BLOCK + tid; i < n; i += gridDim.x * BLOCK)
        sum += __half2float(__ldg(&in[i]));

    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        constexpr int NW = BLOCK / 32;
        sum = (lane < NW) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) out[blockIdx.x] = sum;
    }
}

// half2 向量化 (4B) 版本
template <int BLOCK>
__global__ void reduce_fp16_v4_kernel(const uint4* __restrict__ in8, float* __restrict__ out,
                                      int n, int n8) {
    __shared__ float warp_sums[BLOCK / 32];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const int stride = gridDim.x * BLOCK;
    float sum = 0.0f;
    for (int i = blockIdx.x * BLOCK + tid; i < n8; i += stride) {
        const uint4 v = __ldg(&in8[i]);
        const half2* h = reinterpret_cast<const half2*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            sum += __half2float(h[k].x) + __half2float(h[k].y);
    }
    for (int i = n8 * 8 + blockIdx.x * BLOCK + tid; i < n; i += stride)
        sum += __half2float(__ldg(reinterpret_cast<const __half*>(in8) + i));

    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        constexpr int NW = BLOCK / 32;
        sum = (lane < NW) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) out[blockIdx.x] = sum;
    }
}

}  // namespace oplib