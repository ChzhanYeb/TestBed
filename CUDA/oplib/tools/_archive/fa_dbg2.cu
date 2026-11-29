#include "../oplib/flash_attention/flash_attention_op.cuh"
#include "../oplib/common/reference.h"
#include "../oplib/common/test_harness.cuh"
#include "../oplib/common/resource.cuh"
#include <cstdio>
#include <cmath>
#include <vector>
using namespace oplib;

int main() {
    const int M = 256, N = 256, D = 64;
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<float> hQ(M*D), hK(N*D), hV(N*D), hRef(M*D, 0.f);
    uint32_t sd = 20240607u + (uint32_t)(M*7 + N*13 + D);
    auto nx = [&]{ sd = sd*1664525u + 1013904223u; return (float)((sd>>8)/(double)(1<<24)); };
    for (auto&v:hQ) v = nx()*2.f-1.f;
    for (auto&v:hK) v = nx()*2.f-1.f;
    for (auto&v:hV) v = nx()*2.f-1.f;
    ref::attention(hQ.data(), hK.data(), hV.data(), hRef.data(), M, N, D, false, 0, scale);
    printf("ref[0..3] = %.6g %.6g %.6g %.6g\n", hRef[0],hRef[1],hRef[2],hRef[3]);

    // === 完全复刻 harness 的分配顺序 ===
    auto bufs = make_buffers();
    float* dQ = (float*)bufs->alloc((size_t)M*D*4);
    float* dK = (float*)bufs->alloc((size_t)N*D*4);
    float* dV = (float*)bufs->alloc((size_t)N*D*4);
    float* dO = (float*)bufs->alloc((size_t)M*D*4);
    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), (size_t)M*D*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK.data(), (size_t)N*D*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV.data(), (size_t)N*D*4, cudaMemcpyHostToDevice));
    float* dS = (float*)bufs->alloc((size_t)M*N*4);
    printf("ptrs: dQ=%p dK=%p dV=%p dO=%p dS=%p\n", (void*)dQ,(void*)dK,(void*)dV,(void*)dO,(void*)dS);

    // 复刻 run_one 的前置动作
    prewarm_context();
    printf("prewarm done, err=%s\n", cudaGetErrorString(cudaGetLastError()));

    dim3 qk_grid((N+255)/256, M);
    const int qk_blk = 256;
    dim3 pv_blk(std::min(256, D));
    dim3 pv_grid((D + pv_blk.x - 1) / pv_blk.x, M);

    auto launch = [&]{
        attn_qk_kernel<<<qk_grid, qk_blk>>>(dQ, dK, dS, M, N, D, scale);
        attn_softmax_rows_kernel<<<M, 256, 256/32*4>>>(dS, N);
        attn_pv_kernel<<<pv_grid, pv_blk>>>(dS, dV, dO, M, N, D);
    };

    // memset 后 launch (复刻 launch_once)
    CUDA_CHECK(cudaMemsetAsync(dO, 0, (size_t)M*D*4));
    launch();
    printf("launch err = %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
    std::vector<float> got(M*D);
    cudaMemcpy(got.data(), dO, (size_t)M*D*4, cudaMemcpyDeviceToHost);
    double s=0; for(float v:got) s+=v;
    printf("O sum=%.6g  O[0..3]=%.6g %.6g %.6g %.6g\n", s, got[0],got[1],got[2],got[3]);

    // 第二遍
    CUDA_CHECK(cudaMemsetAsync(dO, 0, (size_t)M*D*4));
    launch();
    cudaDeviceSynchronize();
    cudaMemcpy(got.data(), dO, (size_t)M*D*4, cudaMemcpyDeviceToHost);
    s=0; for(float v:got) s+=v;
    printf("2nd O sum=%.6g  O[0..3]=%.6g %.6g %.6g %.6g\n", s, got[0],got[1],got[2],got[3]);
    return 0;
}