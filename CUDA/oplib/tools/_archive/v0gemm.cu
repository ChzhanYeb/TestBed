#include "../common/common.cuh"
#include "../common/reference.h"
#include "../common/resource.cuh"
#include "../gemm/gemm_op.cuh"
#include <cstdio>
#include <vector>
using namespace oplib;
int main() {
    const int M = 256, N = 256, K = 256;
    std::vector<float> hA((size_t)M*K), hB((size_t)K*N), hC((size_t)M*N, 0.f);
    uint32_t seed = 7919u + 256u;
    auto nx = [&]{ seed = seed*1664525u + 1013904223u; return ((float)(seed>>8)/(float)(1<<24))*2.f - 1.f; };
    for (auto& v : hA) v = nx();
    for (auto& v : hB) v = nx();
    ref::gemm(hA.data(), hB.data(), hC.data(), M, N, K);
    printf("ref[0..2] = %.7g %.7g %.7g   ref[64203] = %.7g\n", hC[0], hC[1], hC[2], hC[64203]);

    DevBufPtr b = make_buffers();
    float *dA=(float*)b->alloc((size_t)M*K*4), *dB=(float*)b->alloc((size_t)K*N*4), *dC=(float*)b->alloc((size_t)M*N*4);
    CUDA_CHECK(cudaMemcpy(dA,hA.data(),(size_t)M*K*4,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB,hB.data(),(size_t)K*N*4,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dC, 0, (size_t)M*N*4));
    const int total = M*N, BLK = 256;
    dim3 grid((total+BLK-1)/BLK);
    printf("grid=(%u,%u,%u) block=(%u,%u,%u)\n", grid.x,grid.y,grid.z, BLK,1,1);
    gemm_v0_naive<<<grid, BLK>>>(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> out((size_t)M*N);
    CUDA_CHECK(cudaMemcpy(out.data(), dC, (size_t)M*N*4, cudaMemcpyDeviceToHost));
    printf("got[0..2] = %.7g %.7g %.7g   got[64203] = %.7g\n", out[0], out[1], out[2], out[64203]);
    size_t zeros = 0; for (float v : out) if (v == 0.f) ++zeros;
    printf("zero count = %zu / %d\n", zeros, total);
    // 第二种映射: grid-stride
    CUDA_CHECK(cudaMemset(dC, 0, (size_t)M*N*4));

    return 0;
}