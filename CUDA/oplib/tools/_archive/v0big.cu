#include "../common/common.cuh"
#include "../common/reference.h"
#include "../common/resource.cuh"
#include "../gemm/gemm_op.cuh"
#include <cstdio>
#include <vector>
using namespace oplib;
int main(int argc, char** argv) {
    const int M = 1024, N = 1024, K = 1024;
    const int CALLS = (argc > 1) ? atoi(argv[1]) : 1;
    std::vector<float> hA((size_t)M*K), hB((size_t)K*N), hC((size_t)M*N, 0.f);
    uint32_t seed = 7919u + (uint32_t)M;
    auto nx = [&]{ seed = seed*1664525u + 1013904223u; return ((float)(seed>>8)/(float)(1<<24))*2.f - 1.f; };
    for (auto& v : hA) v = nx();
    for (auto& v : hB) v = nx();
    ref::gemm(hA.data(), hB.data(), hC.data(), M, N, K);

    DevBufPtr b = make_buffers();
    float *dA=(float*)b->alloc((size_t)M*K*4), *dB=(float*)b->alloc((size_t)K*N*4), *dC=(float*)b->alloc((size_t)M*N*4);
    CUDA_CHECK(cudaMemcpy(dA,hA.data(),(size_t)M*K*4,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB,hB.data(),(size_t)K*N*4,cudaMemcpyHostToDevice));
    const int total = M*N, BLK = 256;
    dim3 grid((total+BLK-1)/BLK);
    printf("grid=(%u,1,1) calls=%d\n", grid.x, CALLS);
    for (int c = 0; c < CALLS; ++c) {
        CUDA_CHECK(cudaMemset(dC, 0, (size_t)M*N*4));
        gemm_v0_naive<<<grid, BLK>>>(dA, dB, dC, M, N, K);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { printf("launch err: %s\n", cudaGetErrorString(e)); break; }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> out((size_t)M*N);
        CUDA_CHECK(cudaMemcpy(out.data(), dC, (size_t)M*N*4, cudaMemcpyDeviceToHost));
        size_t zc=0; for (float v : out) if (v==0.f) ++zc;
        printf("  call %d: got[0..2]=(%.6g,%.6g,%.6g) ref[0..2]=(%.6g,%.6g,%.6g) zeros=%zu\n",
               c, out[0], out[1], out[2], hC[0], hC[1], hC[2], zc);
    }
    return 0;
}