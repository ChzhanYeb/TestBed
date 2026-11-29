#include "../oplib/flash_attention/flash_attention_op.cuh"
#include "../oplib/common/reference.h"
#include <cstdio>
#include <cmath>
#include <vector>
using namespace oplib;

int main() {
    const int M = 256, N = 256, D = 64;
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<float> hQ(M*D), hK(N*D), hV(N*D), hO(M*D, -99.f);
    std::vector<float> hRef(M*D, 0.f);
    uint32_t sd = 20240607u;
    auto nx = [&]{ sd = sd*1664525u + 1013904223u; return (float)((sd>>8)/(double)(1<<24)); };
    for (auto&v:hQ) v = nx()*2.f-1.f;
    for (auto&v:hK) v = nx()*2.f-1.f;
    for (auto&v:hV) v = nx()*2.f-1.f;
    ref::attention(hQ.data(), hK.data(), hV.data(), hRef.data(), M, N, D, false, 0, scale);
    printf("ref[0..3] = %.6g %.6g %.6g %.6g\n", hRef[0], hRef[1], hRef[2], hRef[3]);

    float *dQ,*dK,*dV,*dO,*dS;
    cudaMalloc(&dQ, (size_t)M*D*4); cudaMalloc(&dK, (size_t)N*D*4);
    cudaMalloc(&dV, (size_t)N*D*4); cudaMalloc(&dO, (size_t)M*D*4);
    cudaMalloc(&dS, (size_t)M*N*4);
    cudaMemcpy(dQ, hQ.data(), (size_t)M*D*4, cudaMemcpyHostToDevice);
    cudaMemcpy(dK, hK.data(), (size_t)N*D*4, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, hV.data(), (size_t)N*D*4, cudaMemcpyHostToDevice);
    cudaMemset(dO, 0, (size_t)M*D*4);
    printf("after memcpy: %s\n", cudaGetErrorString(cudaGetLastError()));

    // 1) QK^T
    dim3 g1((N+255)/256, M);
    attn_qk_kernel<<<g1, 256>>>(dQ, dK, dS, M, N, D, scale);
    printf("qk launch: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
    std::vector<float> hS(M*N);
    cudaMemcpy(hS.data(), dS, (size_t)M*N*4, cudaMemcpyDeviceToHost);
    printf("S[0..3] = %.6g %.6g %.6g %.6g (expect ~ %.6g)\n", hS[0],hS[1],hS[2],hS[3], 0.f);

    // 2) softmax
    attn_softmax_rows_kernel<<<M, 256, 256/32*4>>>(dS, N);
    printf("sm launch: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
    cudaMemcpy(hS.data(), dS, (size_t)M*N*4, cudaMemcpyDeviceToHost);
    double row0 = 0; for (int j=0;j<N;++j) row0 += hS[j];
    printf("row0 sum = %.8f  P[0..3]=%.6g %.6g %.6g %.6g\n", row0, hS[0],hS[1],hS[2],hS[3]);

    // 3) PV
    dim3 g2((D+63)/64, M);
    attn_pv_kernel<<<g2, 64>>>(dS, dV, dO, M, N, D);
    printf("pv launch: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
    cudaMemcpy(hO.data(), dO, (size_t)M*D*4, cudaMemcpyDeviceToHost);
    printf("O[0..3] = %.6g %.6g %.6g %.6g\n", hO[0],hO[1],hO[2],hO[3]);
    printf("ref    = %.6g %.6g %.6g %.6g\n", hRef[0],hRef[1],hRef[2],hRef[3]);
    return 0;
}