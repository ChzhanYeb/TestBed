#pragma once
// ============================================================================
//  oplib/online_softmax/online_softmax_op.cuh
//  Online Softmax —— 单遍流式 softmax (FlashAttention 的数值核心)
//  ---------------------------------------------------------------------------
//  背景:
//    标准 softmax 需要先看完整行才能求 max, 再做 exp 归一化。Online Softmax
//    用一个可结合的 (m, s) 状态替代它:
//        m_new = max(m_old, x)
//        s_new = s_old * exp(m_old - m_new) + exp(x - m_new)
//    这样只需**一遍**扫描就能得到精确的 (max, sum), 且中间结果对任意分块顺序
//    都成立 —— 这正是 FlashAttention 能把 attention 融进一个 kernel 的前提。
//
//  约定: 输入 X 形状 (R, C), 对每一行做 softmax, 输出 Y 形状相同。
//        V0-V2 是"标准 softmax 的等价实现"(作为基线), V3 起才是单遍在线算法。
// ============================================================================
#include "../common/common.cuh"

namespace oplib {

// ---------------------------------------------------------------------------
//  V0: 朴素在线 —— 每线程一行, 先在线求 (m, s), 再读第二遍写回
//      与 softmax V0 的区别: 求 max 与 sum 合并为一趟, 少一趟 Global 往返
// ---------------------------------------------------------------------------
__global__ void online_softmax_v0_naive(const float* __restrict__ X, float* __restrict__ Y,
                                        int R, int C) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= R) return;
    const float* x = X + (size_t)row * C;
    float* y = Y + (size_t)row * C;

    float m = -INFINITY, s = 0.0f;
    for (int j = 0; j < C; ++j) {                       // 单遍: 在线合并
        const float xv = x[j];
        const float mn = fmaxf(m, xv);
        s = s * __expf(m - mn) + __expf(xv - mn);
        m = mn;
    }
    const float inv = 1.0f / s;
    for (int j = 0; j < C; ++j) y[j] = __expf(x[j] - m) * inv;
}

// ---------------------------------------------------------------------------
//  V1: block/row, online 合并 + float4 向量化 + 两趟写回
// ---------------------------------------------------------------------------
template <int BLOCK>
__global__ void online_softmax_v1_block(const float* __restrict__ X, float* __restrict__ Y,
                                        int R, int C) {
    const int row = blockIdx.x;
    const float* x = X + (size_t)row * C;
    float* y = Y + (size_t)row * C;
    const int CV = C >> 2;

    float m = -INFINITY, s = 0.0f;
    if ((C & 3) == 0) {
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
//  V2: block/row, 每线程缓存 4 个 float4 —— 但**不做**在线合并,
//      先求 max 再求 sum (对照组, 用于说明在线算法在"单遍"上的优势)
// ---------------------------------------------------------------------------
template <int BLOCK>
__global__ void online_softmax_v2_twopass(const float* __restrict__ X, float* __restrict__ Y,
                                          int R, int C) {
    const int row = blockIdx.x;
    const float* x = X + (size_t)row * C;
    float* y = Y + (size_t)row * C;
    const int CV = C >> 2;

    float4 r[4];
    int idx[4];
    float m = -INFINITY;
    const int per = (CV + BLOCK - 1) / BLOCK;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int j = threadIdx.x + t * BLOCK;
        if (t < per) {
            r[t] = reinterpret_cast<const float4*>(x)[j];
            idx[t] = j;
            m = fmaxf(m, fmaxf(fmaxf(r[t].x, r[t].y), fmaxf(r[t].z, r[t].w)));
        }
    }
    m = block_reduce_max(m);
    const float row_max = __shfl_sync(0xffffffffu, m, 0);

    float s = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < per) {
            r[t].x = __expf(r[t].x - row_max); r[t].y = __expf(r[t].y - row_max);
            r[t].z = __expf(r[t].z - row_max); r[t].w = __expf(r[t].w - row_max);
            s += (r[t].x + r[t].y) + (r[t].z + r[t].w);
        }
    }
    s = block_reduce_sum(s);
    const float inv = 1.0f / __shfl_sync(0xffffffffu, s, 0);

#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < per) {
            float4 o;
            o.x = r[t].x * inv; o.y = r[t].y * inv; o.z = r[t].z * inv; o.w = r[t].w * inv;
            if ((threadIdx.x + t * BLOCK) < CV) reinterpret_cast<float4*>(y)[idx[t]] = o;
        }
    }
}

// ---------------------------------------------------------------------------
//  V3: 寄存器驻留 + 在线合并 (真正的单遍读 / 单遍写 / exp 只算一次)
//      第一趟: 数据进寄存器 + 在线合并 (m, s)
//      第二趟: 只遍历寄存器, 把 exp 结果归一化后写出
// ---------------------------------------------------------------------------
template <int BLOCK, int MAXV4>
__global__ void online_softmax_v3_fused(const float* __restrict__ X, float* __restrict__ Y,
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
    // 本线程的 (m, s) 归一到全局 (row_max, ·) 后的总缩放系数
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
//  V4: attention 场景 (D 固定且很小, 如 64/128): 一个 warp 处理一个 query,
//      无需 block 归约; 用 online 合并 + 寄存器驻留。
//      这是 FlashAttention 内层循环使用的策略。
// ---------------------------------------------------------------------------
template <int MAXV4>
__global__ void online_softmax_v4_warp(const float* __restrict__ X, float* __restrict__ Y,
                                       int R, int C) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= R) return;
    const int row = warp_global;
    const int CV = C >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)row * C);
    float4* y4 = reinterpret_cast<float4*>(Y + (size_t)row * C);

    float4 r[MAXV4];
    float m = -INFINITY, s = 0.0f;
#pragma unroll
    for (int t = 0; t < MAXV4; ++t) {
        const int j = lane + t * 32;
        if (j < CV) {
            r[t] = x4[j];
            const float lm = fmaxf(fmaxf(r[t].x, r[t].y), fmaxf(r[t].z, r[t].w));
            const float ls = (__expf(r[t].x - lm) + __expf(r[t].y - lm)) +
                             (__expf(r[t].z - lm) + __expf(r[t].w - lm));
            online_merge(m, s, lm, ls);
        }
    }
    warp_reduce_online(m, s);                     // warp 内 (m,s) 全归约 (shfl_down 后 lane0 持有)
    const float row_max = __shfl_sync(0xffffffffu, m, 0);
    const float inv_sum = 1.0f / __shfl_sync(0xffffffffu, s, 0);
    const float scale = __expf(m - row_max) * inv_sum;
#pragma unroll
    for (int t = 0; t < MAXV4; ++t) {
        const int j = lane + t * 32;
        if (j < CV) {
            float4 o;
            o.x = __expf(r[t].x - m) * scale;
            o.y = __expf(r[t].y - m) * scale;
            o.z = __expf(r[t].z - m) * scale;
            o.w = __expf(r[t].w - m) * scale;
            y4[j] = o;
        }
    }
}

}  // namespace oplib