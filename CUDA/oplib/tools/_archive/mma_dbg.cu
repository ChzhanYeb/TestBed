#include "../common/common.cuh"
#include "../common/reference.h"
#include "../common/resource.cuh"
#include "../gemm/gemm_op.cuh"
#include <cstdio>
#include <vector>
using namespace oplib;
static void run(const char* tag, int M, int N, int K,
                const float* dA, const float* dB, float* dC, const std::vector<float>& ref) {
    std::vector<float> got((size_t)M*N);
    CUDA_CHECK(cudaMemcpy(got.data(), dC, (size_t)M*N*4, cudaMemcpyDeviceToHost));
    double ma = 0; size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        double d = std::fabs((double)got[i] - ref[i]);
        if (d > ma) ma = d;
        if (d > 1e-2) ++bad;
    }
    printf("%-28s max_abs=%.6g bad=%zu/%zu\n", tag, ma, bad, got.size());
}
static void run_tc(const char* tag, int M, int N, int K,
                   const float* dA, const float* dB, float* dC, const std::vector<float>& ref) {
    std::vector<float> got((size_t)M*N);
    CUDA_CHECK(cudaMemcpy(got.data(), dC, (size_t)M*N*4, cudaMemcpyDeviceToHost));
    double ma = 0; size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        double d = std::fabs((double)got[i] - ref[i]);
        if (d > ma) ma = d;
        if (d > 0.5) ++bad;
    }
    printf("%-28s max_abs=%.6g bad=%zu/%zu  got[0]=%.4f ref[0]=%.4f\n", tag, ma, bad, got.size(), (double)got[0], (double)ref[0]);
}
int main(int argc, char** argv) {
    const int SZ = (argc > 1) ? atoi(argv[1]) : 256;
    const int M = SZ, N = SZ, K = SZ; constexpr int RB = 64, CB = 64;
    std::vector<float> hA((size_t)M*K), hB((size_t)K*N), hC((size_t)M*N, 0.f);
    uint32_t seed = 7919u + (uint32_t)M;
    auto nx = [&]{ seed = seed*1664525u + 1013904223u; return ((float)(seed>>8)/(float)(1<<24))*2.f - 1.f; };
    for (auto& v : hA) v = nx();
    for (auto& v : hB) v = nx();
    ref::gemm(hA.data(), hB.data(), hC.data(), M, N, K);
    DevBufPtr b = make_buffers();
    float *dA=(float*)b->alloc((size_t)M*K*4), *dB=(float*)b->alloc((size_t)K*N*4), *dC=(float*)b->alloc((size_t)M*N*4);
    float *dAt=(float*)b->alloc((size_t)M*K*4), *dBt=(float*)b->alloc((size_t)K*N*4);
    CUDA_CHECK(cudaMemcpy(dA,hA.data(),(size_t)M*K*4,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB,hB.data(),(size_t)K*N*4,cudaMemcpyHostToDevice));
    f32_to_tf32_kernel<<<(int)(((size_t)M*K+255)/256),256>>>(dA,dAt,(size_t)M*K);
    f32_to_tf32_kernel<<<(int)(((size_t)K*N+255)/256),256>>>(dB,dBt,(size_t)K*N);
    CUDA_CHECK(cudaDeviceSynchronize());

    {
        dim3 grid((N+RB-1)/RB, (M+CB-1)/CB);
        gemm_v0_naive<<<(M*N+255)/256,256>>>(dA,dB,dC,M,N,K);
        CUDA_CHECK(cudaDeviceSynchronize());
        run("V0 naive (fp32 exact)", M,N,K,dA,dB,dC,hC);
    }
    {
        constexpr int BM=128,BN=128,BK=32,RM=4,RN=8,ST=1;
        dim3 grid((N+BN-1)/BN, (M+BM-1)/BM);
        Tf32MmaLauncher<BM,BN,BK,RM,RN,ST>::launch(grid, dAt, dBt, dC, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        run_tc("V7 128x128 (4x8) ST1", M,N,K,dAt,dBt,dC,hC);
    }
    {
        constexpr int BM=64,BN=64,BK=32,RM=2,RN=4,ST=2;
        dim3 grid((N+BN-1)/BN, (M+BM-1)/BM);
        Tf32MmaLauncher<BM,BN,BK,RM,RN,ST>::launch(grid, dAt, dBt, dC, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        run_tc("V5 64x64 (2x4) ST2", M,N,K,dAt,dBt,dC,hC);
    }
    {
        constexpr int BM=128,BN=128,BK=32,RM=4,RN=8,ST=2;
        dim3 grid((N+BN-1)/BN, (M+BM-1)/BM);
        Tf32MmaLauncher<BM,BN,BK,RM,RN,ST>::launch(grid, dAt, dBt, dC, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        run_tc("V7b 128x128 (4x8) ST2", M,N,K,dAt,dBt,dC,hC);
    }
    return 0;
}