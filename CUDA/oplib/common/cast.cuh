#pragma once
// ============================================================================
//  oplib/common/cast.cuh
//  数据类型转换 kernel (fp32 <-> fp16 <-> tf32), 被多个算子的测试共用
// ============================================================================
#include "common.cuh"

namespace oplib {

__global__ void f32_to_f16_kernel(const float* __restrict__ in, __half* __restrict__ out,
                                  size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

__global__ void f16_to_f32_kernel(const __half* __restrict__ in, float* __restrict__ out,
                                  size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}

}  // namespace oplib
