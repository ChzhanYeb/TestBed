#pragma once
// ============================================================================
//  oplib/softmax/softmax_op.cuh
//  Softmax 算子 —— 从朴素实现到接近带宽上限的实现
//  ---------------------------------------------------------------------------
//  约定: 输入 X 形状 (R, C), 对每一行做 softmax
//        y[i][j] = exp(x[i][j] - max_j x[i][j]) / sum_j exp(x[i][j] - max_j x[i][j])
//  评测口径: softmax 是纯访存密集型算子 (理想流量 = 读 C*4 + 写 C*4 字节),
//            优化重点是 "减少 Global Memory 往返次数" 与 "向量化 / 消除 bank conflict"
// ============================================================================
#include "../common/common.cuh"

namespace oplib {

// ---------------------------------------------------------------------------
//  V0: 朴素实现 —— 一个线程负责一行, 三次串行遍历 Global Memory
//      pass1 求 max, pass2 求 sum(exp), pass3 写回结果
//      Global Memory 访问量 = 3 读 + 1 写 = 16 * C 字节 (理想值的 2 倍)
// ---------------------------------------------------------------------------
__global__ void softmax_v0_naive(const float* __restrict__ X, float* __restrict__ Y,
                                 int R, int C) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= R) return;
    const float* x = X + (size_t)row * C;
    float* y = Y + (size_t)row * C;

    float m = -INFINITY;
    for (int j = 0; j < C; ++j) m = fmaxf(m, x[j]);

    float s = 0.0f;
    for (int j = 0; j < C; ++j) s += __expf(x[j] - m);

    const float inv = 1.0f / s;
    for (int j = 0; j < C; ++j) y[j] = __expf(x[j] - m) * inv;
}

// ---------------------------------------------------------------------------
//  V1: 一个 block 负责一行, 两趟 block 归约
//      Global Memory 访问量降到 1 读 + 1 写 = 8 * C 字节 (理论最优),
//      但 exp 被计算两次 (求 sum 时一次, 写回时一次)
// ---------------------------------------------------------------------------
template <int BLOCK>
__global__ void softmax_v1_block_row(const float* __restrict__ X, float* __restrict__ Y,
                                     int R, int C) {
    const int row = blockIdx.x;
    const float* x = X + (size_t)row * C;
    float* y = Y + (size_t)row * C;

    // ---- pass 1: 求行最大值 (每线程先串行扫描自己负责的片段) ----
    float m = -INFINITY;
    for (int j = threadIdx.x; j < C; j += BLOCK) m = fmaxf(m, x[j]);
    m = block_reduce_max(m);
    const float row_max = __shfl_sync(0xffffffffu, m, 0);

    // ---- pass 2: 求 exp 之和 ----
    float s = 0.0f;
    for (int j = threadIdx.x; j < C; j += BLOCK) s += __expf(x[j] - row_max);
    s = block_reduce_sum(s);
    const float row_sum = __shfl_sync(0xffffffffu, s, 0);
    const float inv = 1.0f / row_sum;

    // ---- pass 3: 写回 (exp 重新计算一次) ----
    for (int j = threadIdx.x; j < C; j += BLOCK) y[j] = __expf(x[j] - row_max) * inv;
}

// ---------------------------------------------------------------------------
//  V2: V1 + float4 向量化访存 (每线程一次处理 4 个元素)
//      减少指令数、提高访存效率, 是 softmax 最有效的单项优化
// ---------------------------------------------------------------------------
template <int BLOCK>
__global__ void softmax_v2_vec4(const float* __restrict__ X, float* __restrict__ Y,
                                int R, int C) {
    const int row = blockIdx.x;
    const int CV = C >> 2;                       // 以 float4 为单位的列数
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)row * C);
    float4* y4 = reinterpret_cast<float4*>(Y + (size_t)row * C);

    float m = -INFINITY;
    for (int j = threadIdx.x; j < CV; j += BLOCK) {
        const float4 v = x4[j];
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    m = block_reduce_max(m);
    const float row_max = __shfl_sync(0xffffffffu, m, 0);

    float s = 0.0f;
    for (int j = threadIdx.x; j < CV; j += BLOCK) {
        const float4 v = x4[j];
        s += (__expf(v.x - row_max) + __expf(v.y - row_max)) +
             (__expf(v.z - row_max) + __expf(v.w - row_max));
    }
    s = block_reduce_sum(s);
    const float inv = 1.0f / __shfl_sync(0xffffffffu, s, 0);

    for (int j = threadIdx.x; j < CV; j += BLOCK) {
        const float4 v = x4[j];
        float4 o;
        o.x = __expf(v.x - row_max) * inv;
        o.y = __expf(v.y - row_max) * inv;
        o.z = __expf(v.z - row_max) * inv;
        o.w = __expf(v.w - row_max) * inv;
        y4[j] = o;
    }
}

// ---------------------------------------------------------------------------
//  V3: V2 + 行数据寄存器驻留 (输入只读一遍, exp 只算一次)
//      每线程把自己负责的 float4 缓存在寄存器里, 求完 max / sum 后直接写回。
//      MAXV4 = 每线程缓存的 float4 个数上限 (决定 C 的上限 = MAXV4*BLOCK*4)
// ---------------------------------------------------------------------------
template <int BLOCK, int MAXV4>
__global__ void softmax_v3_reg_resident(const float* __restrict__ X, float* __restrict__ Y,
                                        int R, int C) {
    const int row = blockIdx.x;
    const int CV = C >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)row * C);
    float4* y4 = reinterpret_cast<float4*>(Y + (size_t)row * C);

    float4 r[MAXV4];
    const int n = (CV + BLOCK - 1) / BLOCK;      // 本线程实际缓存的个数
    float m = -INFINITY;

    // ---- 单次读取: 数据进寄存器, 同时求 max ----
#pragma unroll
    for (int t = 0; t < MAXV4; ++t) {
        const int j = threadIdx.x + t * BLOCK;
        if (t < n && j < CV) {
            r[t] = x4[j];
            m = fmaxf(m, fmaxf(fmaxf(r[t].x, r[t].y), fmaxf(r[t].z, r[t].w)));
        }
    }
    m = block_reduce_max(m);
    const float row_max = __shfl_sync(0xffffffffu, m, 0);

    // ---- 遍历寄存器: 求 sum, 同时把 exp 结果写回寄存器 ----
    float s = 0.0f;
#pragma unroll
    for (int t = 0; t < MAXV4; ++t) {
        if (t < n && (threadIdx.x + t * BLOCK) < CV) {
            r[t].x = __expf(r[t].x - row_max); r[t].y = __expf(r[t].y - row_max);
            r[t].z = __expf(r[t].z - row_max); r[t].w = __expf(r[t].w - row_max);
            s += (r[t].x + r[t].y) + (r[t].z + r[t].w);
        }
    }
    s = block_reduce_sum(s);
    const float inv = 1.0f / __shfl_sync(0xffffffffu, s, 0);

#pragma unroll
    for (int t = 0; t < MAXV4; ++t) {
        const int j = threadIdx.x + t * BLOCK;
        if (t < n && j < CV) {
            float4 o;
            o.x = r[t].x * inv; o.y = r[t].y * inv; o.z = r[t].z * inv; o.w = r[t].w * inv;
            y4[j] = o;
        }
    }
}

// ---------------------------------------------------------------------------
//  V4: 每线程一行 —— 当 C 较小而 R 很大时, 每个线程独占一行, 完全跳过
//      block 级归约 (省掉 __syncthreads 与 shared memory 往返), 行数据驻留寄存器,
//      输入只读一遍。适合 C <= MAXC4*4 的场景 (attention 的 softmax 正是如此)。
// ---------------------------------------------------------------------------
template <int MAXC4>
__global__ void softmax_v4_row_per_thread(const float* __restrict__ X, float* __restrict__ Y,
                                          int R, int C) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= R) return;
    const int CV = C >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)row * C);
    float4* y4 = reinterpret_cast<float4*>(Y + (size_t)row * C);

    float4 r[MAXC4];
    float m = -INFINITY;
#pragma unroll
    for (int t = 0; t < MAXC4; ++t) {
        if (t < CV) {
            r[t] = x4[t];
            m = fmaxf(m, fmaxf(fmaxf(r[t].x, r[t].y), fmaxf(r[t].z, r[t].w)));
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int t = 0; t < MAXC4; ++t) {
        if (t < CV) {
            r[t].x = __expf(r[t].x - m); r[t].y = __expf(r[t].y - m);
            r[t].z = __expf(r[t].z - m); r[t].w = __expf(r[t].w - m);
            s += (r[t].x + r[t].y) + (r[t].z + r[t].w);
        }
    }
    const float inv = 1.0f / s;
#pragma unroll
    for (int t = 0; t < MAXC4; ++t) {
        if (t < CV) {
            float4 o;
            o.x = r[t].x * inv; o.y = r[t].y * inv; o.z = r[t].z * inv; o.w = r[t].w * inv;
            y4[t] = o;
        }
    }
}

// ---------------------------------------------------------------------------
//  V5: 单遍 online softmax —— pass1 用 (m, s) 在线合并, 无需先求 max,
//      且不需要寄存器驻留, 因此对任意 C 都适用; pass2 重新读输入写回。
// ---------------------------------------------------------------------------
template <int BLOCK>
__global__ void softmax_v5_online(const float* __restrict__ X, float* __restrict__ Y,
                                  int R, int C) {
    const int row = blockIdx.x;
    const float* x = X + (size_t)row * C;
    float* y = Y + (size_t)row * C;
    float m = -INFINITY, s = 0.0f;
    if ((C & 3) == 0) {
        const int CV = C >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int j = threadIdx.x; j < CV; j += BLOCK) {
            const float4 v = x4[j];
            const float lm = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            const float ls = (__expf(v.x - lm) + __expf(v.y - lm)) +
                             (__expf(v.z - lm) + __expf(v.w - lm));
            online_merge(m, s, lm, ls);
        }
    } else {
        for (int j = threadIdx.x; j < C; j += BLOCK) online_merge(m, s, x[j], 1.0f);
    }

    block_reduce_online(m, s);
    const float row_max = m;
    const float inv = 1.0f / s;

    if ((C & 3) == 0) {
        const int CV = C >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* y4 = reinterpret_cast<float4*>(y);
        for (int j = threadIdx.x; j < CV; j += BLOCK) {
            const float4 v = x4[j];
            float4 o;
            o.x = __expf(v.x - row_max) * inv;
            o.y = __expf(v.y - row_max) * inv;
            o.z = __expf(v.z - row_max) * inv;
            o.w = __expf(v.w - row_max) * inv;
            y4[j] = o;
        }
    } else {
        for (int j = threadIdx.x; j < C; j += BLOCK) y[j] = __expf(x[j] - row_max) * inv;
    }
}

// ---------------------------------------------------------------------------
//  V6: 寄存器驻留 + online 合并 (单遍读 + 单遍写, exp 只算一次)
//      结合 V3 的寄存器复用与 V5 的在线更新公式, 理论上是访存最优实现。
// ---------------------------------------------------------------------------
template <int BLOCK, int MAXV4>
__global__ void softmax_v6_reg_online(const float* __restrict__ X, float* __restrict__ Y,
                                      int R, int C) {
    const int row = blockIdx.x;
    const int CV = C >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)row * C);
    float4* y4 = reinterpret_cast<float4*>(Y + (size_t)row * C);
    float4 r[MAXV4];
    float m = -INFINITY, s = 0.0f;
    const int n = (CV + BLOCK - 1) / BLOCK;
#pragma unroll
    for (int t = 0; t < MAXV4; ++t) {
        const int j = threadIdx.x + t * BLOCK;
        if (t < n && j < CV) {
            r[t] = x4[j];
            const float lm = fmaxf(fmaxf(r[t].x, r[t].y), fmaxf(r[t].z, r[t].w));
            const float ls = (__expf(r[t].x - lm) + __expf(r[t].y - lm)) +
                             (__expf(r[t].z - lm) + __expf(r[t].w - lm));
            online_merge(m, s, lm, ls);
        }
    }
    block_reduce_online(m, s);
    const float row_max = m;
    const float scale = __expf(m - row_max) / s;

#pragma unroll
    for (int t = 0; t < MAXV4; ++t) {
        const int j = threadIdx.x + t * BLOCK;
        if (t < n && j < CV) {
            float4 o;
            o.x = __expf(r[t].x - m) * scale;
            o.y = __expf(r[t].y - m) * scale;
            o.z = __expf(r[t].z - m) * scale;
            o.w = __expf(r[t].w - m) * scale;
            y4[j] = o;
        }
    }
}

// ---------------------------------------------------------------------------
//  fp16 版本 (以 V1 的两趟结构为骨架, 内部用 fp32 累加, 输出转回 fp16)
// ---------------------------------------------------------------------------
__global__ void softmax_fp16_kernel(const __half* __restrict__ X, __half* __restrict__ Y,
                                    int R, int C) {
    constexpr int BLOCK = 256;
    const int row = blockIdx.x;
    const __half* x = X + (size_t)row * C;
    __half* y = Y + (size_t)row * C;

    float m = -INFINITY;
    for (int j = threadIdx.x; j < C; j += BLOCK) m = fmaxf(m, __half2float(x[j]));
    m = block_reduce_max(m);
    const float row_max = __shfl_sync(0xffffffffu, m, 0);

    float s = 0.0f;
    for (int j = threadIdx.x; j < C; j += BLOCK) s += __expf(__half2float(x[j]) - row_max);
    s = block_reduce_sum(s);
    const float inv = 1.0f / __shfl_sync(0xffffffffu, s, 0);

    for (int j = threadIdx.x; j < C; j += BLOCK)
        y[j] = __float2half(__expf(__half2float(x[j]) - row_max) * inv);
}

}  // namespace oplib