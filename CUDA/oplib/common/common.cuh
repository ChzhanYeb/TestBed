#pragma once
// ============================================================================
//  oplib/common.cuh
//  CUDA 高性能算子库 - 公共基础设施
//  ---------------------------------------------------------------------------
//  统一提供:
//    * CUDA 错误检查 / 断言宏
//    * half(FP16) 与 float(FP32) 的类型转换与向量类型别名
//    * Warp / Block 级规约原语 (max / sum / online-merge)
//    * Ampere+ 的 cp.async 异步拷贝原语 (sm_80+)
//    * Shared Memory Bank Conflict 友好的静态布局辅助
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>

// ---------------------------------------------------------------------------
// 1. 错误检查
// ---------------------------------------------------------------------------
#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t _e = (expr);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "[CUDA ERROR] %s:%d  %s -> %s\n",                    \
                    __FILE__, __LINE__, #expr, cudaGetErrorString(_e));         \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CUDA_CHECK_LAST()                                                       \
    do {                                                                        \
        cudaError_t _e = cudaGetLastError();                                    \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "[CUDA LAUNCH ERROR] %s:%d -> %s\n",                 \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#ifndef OP_MIN
#define OP_MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef OP_MAX
#define OP_MAX(a, b) ((a) > (b) ? (a) : (b))
#endif

namespace oplib {

// ---------------------------------------------------------------------------
// 2. 类型工具
// ---------------------------------------------------------------------------
constexpr int kWarpSize = 32;

template <typename T> struct TypeInfo;

template <> struct TypeInfo<float> {
    static constexpr const char* name = "fp32";
    static constexpr int bytes = 4;
    // 128-bit 向量化宽度
    static constexpr int vec_width = 4;
    using Vec = float4;
};

template <> struct TypeInfo<__half> {
    static constexpr const char* name = "fp16";
    static constexpr int bytes = 2;
    static constexpr int vec_width = 8;
    using Vec = uint4;   // 8 x half = 16B
};

__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_float(half2 v) { return __half2float(v.x) + __half2float(v.y); }

__device__ __forceinline__ float from_float(float v) { return v; }
__device__ __forceinline__ __half from_float_h(float v) { return __float2half(v); }

// 类型无关的 128-bit 向量读取
template <typename T> struct VecIO;

template <> struct VecIO<float> {
    using VecT = float4;
    static constexpr int N = 4;
    __device__ __forceinline__ static float4 load(const float* p) {
        return *reinterpret_cast<const float4*>(p);
    }
    __device__ __forceinline__ static void store(float* p, float4 v) {
        *reinterpret_cast<float4*>(p) = v;
    }
    __device__ __forceinline__ static float sum(float4 v) { return (v.x + v.y) + (v.z + v.w); }
    __device__ __forceinline__ static float max(float v) { return v; }
};

template <> struct VecIO<__half> {
    using VecT = uint4;
    static constexpr int N = 8;
    __device__ __forceinline__ static uint4 load(const __half* p) {
        return *reinterpret_cast<const uint4*>(p);
    }
    __device__ __forceinline__ static void store(__half* p, uint4 v) {
        *reinterpret_cast<uint4*>(p) = v;
    }
    __device__ __forceinline__ static float sum(uint4 v) {
        const half2* h = reinterpret_cast<const half2*>(&v);
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) s += to_float(h[i]);
        return s;
    }
};

// ---------------------------------------------------------------------------
// 3. Warp 级规约原语 (Warp Shuffle, 无 Shared Memory / 无 __syncthreads)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_reduce_prod(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v *= __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_broadcast(float v, int src) {
    return __shfl_sync(0xffffffffu, v, src);
}

// Online Softmax 的 (m, d) 合并原语:
//   m = max(m, m2)
//   d = d * exp(m_old - m) + d2 * exp(m2 - m)
__device__ __forceinline__ void online_merge(float& m, float& d, float m2, float d2) {
    const float m_new = fmaxf(m, m2);
    d = d * __expf(m - m_new) + d2 * __expf(m2 - m_new);
    m = m_new;
}

__device__ __forceinline__ void warp_reduce_online(float& m, float& d) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float m2 = __shfl_down_sync(0xffffffffu, m, off);
        const float d2 = __shfl_down_sync(0xffffffffu, d, off);
        online_merge(m, d, m2, d2);
    }
}

// ---------------------------------------------------------------------------
// 4. Block 级规约 (两级: Warp Shuffle -> Shared Memory -> Warp Shuffle)
// ---------------------------------------------------------------------------
// 结果对 block 内所有线程可见 (通过 shared 广播), 无返回值歧义
__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[kWarpSize];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();

    v = (lane < nwarps) ? smem[lane] : 0.0f;
    if (wid == 0) v = warp_reduce_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float smem[kWarpSize];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();

    v = (lane < nwarps) ? smem[lane] : -INFINITY;
    if (wid == 0) v = warp_reduce_max(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void block_reduce_online(float& m, float& d) {
    __shared__ float sm[kWarpSize];
    __shared__ float sd[kWarpSize];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    warp_reduce_online(m, d);
    if (lane == 0) { sm[wid] = m; sd[wid] = d; }
    __syncthreads();

    if (wid == 0) {
        m = (lane < nwarps) ? sm[lane] : -INFINITY;
        d = (lane < nwarps) ? sd[lane] : 0.0f;
        warp_reduce_online(m, d);
    }
    if (threadIdx.x == 0) { sm[0] = m; sd[0] = d; }
    __syncthreads();
    m = sm[0];
    d = sd[0];
}

// ---------------------------------------------------------------------------
// 5. cp.async 异步拷贝 (Ampere / Ada: sm_80+)
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define OPLIB_HAS_CP_ASYNC 1
#else
#define OPLIB_HAS_CP_ASYNC 0
#endif

__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src) {
#if OPLIB_HAS_CP_ASYNC
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_src));
#else
    *reinterpret_cast<float4*>(smem_dst) = *reinterpret_cast<const float4*>(gmem_src);
#endif
}

// 越界保护版本: 越界时填 0
__device__ __forceinline__ void cp_async_16_guard(void* smem_dst, const void* gmem_src, bool pred) {
#if OPLIB_HAS_CP_ASYNC
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    const int p = pred ? 1 : 0;
    asm volatile(
        "{\n\t"
        ".reg .pred %%px;\n\t"
        "setp.ne.b32 %%px, %2, 0;\n\t"
        "@%%px cp.async.cg.shared.global [%0], [%1], 16;\n\t"
        "@!%%px st.shared.v4.u32 [%0], {%3, %3, %3, %3};\n\t"
        "}\n" ::"r"(s),
        "l"(gmem_src), "r"(p), "r"(0));
#else
    if (pred) *reinterpret_cast<float4*>(smem_dst) = *reinterpret_cast<const float4*>(gmem_src);
    else      *reinterpret_cast<float4*>(smem_dst) = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if OPLIB_HAS_CP_ASYNC
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if OPLIB_HAS_CP_ASYNC
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// ---------------------------------------------------------------------------
// 6. 小工具
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fast_exp(float x) { return __expf(x); }

// 极简 xorshift, 用于 device 端造数据 (避免依赖 curand)
__device__ __forceinline__ unsigned rand_xorshift(unsigned& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

__host__ __device__ __forceinline__ int ceil_div(int a, int b) { return (a + b - 1) / b; }

}  // namespace oplib