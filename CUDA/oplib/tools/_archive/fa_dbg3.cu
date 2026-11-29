#include "../oplib/flash_attention/flash_attention_op.cuh"
#include "../oplib/common/reference.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
using namespace oplib;

static double run_and_check(const char* name, int M, int N, int D, bool causal,
                            const std::vector<float>& hQ, const std::vector<float>& hK,
                            const std::vector<float>& hV, const std::vector<float>& hRef,
                            float scale, int iters) {
    float *dQ, *dK, *dV, *dO;
    cudaMalloc(&dQ, (size_t)M*D*4); cudaMalloc(&dK, (size_t)N*D*4);
    cudaMalloc(&dV, (size_t)N*D*4); cudaMalloc(&dO, (size_t)M*D*4);
    cudaMemcpy(dQ, hQ.data(), (size_t)M*D*4, cudaMemcpyHostToDevice);
    cudaMemcpy(dK, hK.data(), (size_t)N*D*4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, hV.data(), (size_t)N*D*4, cudaMemcpyHostToDevice);
    cudaMemset(dO, 0, (size_t)M*D*4);

    auto launch = [&]() {
        if (D == 64) {
            constexpr int BR=64, BC=64, Dv=64, NW=1, SM = (BR*(Dv+4)+BC*(Dv+4)+Dv*(BC+4)+BR*(BC+4))*4;
            flash_attn_prepare<BR,BC,Dv,NW,false>();
            dim3 g((M+BR-1)/BR);
            flash_attn_kernel<BR,BC,Dv,NW,false><<<g, NW*32, SM>>>(dQ,dK,dV,dO,M,N,scale,0);
        }
    };
    // 预热 + 第一次结果
    for (int i = 0; i < 4; ++i) {
        cudaMemset(dO, 0, (size_t)M*D*4);
        launch();
        cudaError_t ee = cudaDeviceSynchronize();
        std::vector<float> gg(M*D);
        cudaMemcpy(gg.data(), dO, (size_t)M*D*4, cudaMemcpyDeviceToHost);
        double mm = 0; for (size_t k = 0; k < gg.size(); ++k) mm = std::max(mm, std::fabs((double)gg[k]-(double)hRef[k]));
        double ss = 0; for (float v : gg) ss += v;
        printf("   pass%d: sync=%s sum=%.6g maxabs=%.6g got0=%.6g\n", i, cudaGetErrorString(ee), ss, mm, gg[0]);
    }
    cudaError_t e = cudaDeviceSynchronize();
    printf("[%s] sync=%s\n", name, cudaGetErrorString(e));
    std::vector<float> got(M*D);
    cudaMemcpy(got.data(), dO, (size_t)M*D*4, cudaMemcpyDeviceToHost);
    double ma = 0; int bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        double d = std::fabs((double)got[i] - (double)hRef[i]);
        if (d > ma) ma = d;
        if (d > 1e-4) ++bad;
    }
    printf("   max_abs=%.6g  bad=%d/%zu  got[0..3]=(%.6g %.6g %.6g %.6g) ref=(%.6g %.6g %.6g %.6g)\n",
           ma, bad, got.size(), got[0],got[1],got[2],got[3], hRef[0],hRef[1],hRef[2],hRef[3]);

    // --------- 计时: 事件 + 显式同步 ---------
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    std::vector<float> ts;
    for (int it = 0; it < 0; ++it) {
        cudaEventRecord(e0);
        launch();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
        ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    printf("   (timing skipped) %zu", ts.size());
    for (int i = 0; i < std::min<int>(5, ts.size()); ++i) printf(" %.6f", ts[i]);
    printf("\n");
    // 计时: 无事件 (仅同步), 用 wall clock
    struct timespec a, b; (void)a; (void)b;
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    return ma;
}

int main(int argc, char** argv) {
    int M = 512, N = 512, D = 64;
    if (argc > 1) M = atoi(argv[1]);
    if (argc > 2) N = atoi(argv[2]);
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<float> hQ((size_t)M*D), hK((size_t)N*D), hV((size_t)N*D), hRef((size_t)M*D, 0.f);
    uint32_t sd = 20240607u + (uint32_t)(M*7 + N*13 + D);
    auto nx = [&]{ sd = sd*1664525u + 1013904223u; return (float)((sd>>8)/(double)(1<<24)); };
    for (auto&v:hQ) v = nx()*2.f-1.f;
    for (auto&v:hK) v = nx()*2.f-1.f;
    for (auto&v:hV) v = nx()*2.f-1.f;
    ref::attention(hQ.data(), hK.data(), hV.data(), hRef.data(), M, N, D, false, 0, scale);
    printf("M=%d N=%d D=%d\n", M, N, D);
    run_and_check("V1 64x64", M, N, D, false, hQ, hK, hV, hRef, scale, 20);
    return 0;
}