// ---------------------------------------------------------------------------
//  tools/prof_driver.cu —— Windows 侧 Nsight Compute 采样驱动
//
//  背景: WSL 内运行 ncu 会报 ERR_NVGPUCTRPERM (读 GPU 性能计数器需要 root)。
//  所以用 Windows 版 nvcc 在这里编出一个最小驱动, 每个算子重复跑若干次,
//  再交给 Windows 版 ncu 采集 SpeedOfLight / Occupancy / WarpStateStats。
//
//  编译 (Windows):
//    nvcc -O3 -std=c++14 -arch=sm_89 --use_fast_math -Xcompiler /EHsc ^
//         -I. -Icommon tools/prof_driver.cu -o build/prof_driver.exe
//  采样:
//    ncu --launch-count 1 --launch-skip 4 --section SpeedOfLight ^
//        --section Occupancy --section WarpStateStats build/prof_driver.exe all
// ---------------------------------------------------------------------------
#include "../common/common.cuh"
#include "../common/device_info.cuh"
#include "../reduce/reduce_op.cuh"
#include "../gemm/gemm_op.cuh"
#include "../softmax/softmax_op.cuh"
#include "../online_softmax/online_softmax_op.cuh"
#include "../flash_attention/flash_attention_op.cuh"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <cstdint>

using namespace oplib;

static std::vector<float> rnd(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; v[i] = (float)((s >> 8) / (double)(1 << 24)) * 2.f - 1.f; }
    return v;
}

template <class F>
static void run(const char* label, int reps, F f) {
    for (int i = 0; i < reps; ++i) f();
    cudaError_t e = cudaDeviceSynchronize();
    printf("[%s] %s x%d\n", e == cudaSuccess ? "done" : "ERR", label, reps);
    if (e != cudaSuccess) printf("   -> %s\n", cudaGetErrorString(e));
    fflush(stdout);
}

int main(int argc, char** argv) {
    const std::string which = (argc > 1) ? argv[1] : "all";
    auto want = [&](const char* n) { return which == "all" || which == n; };

    // ---------------- Reduce: V4 float4, N = 2^26 ----------------
    if (want("reduce")) {
        const int N = 1 << 26, BLK = 256;
        auto h = rnd((size_t)N, 11);
        float4* d = nullptr; float *dpart = nullptr, *dsum = nullptr;
        cudaMalloc(&d, (size_t)N * 4);
        cudaMemcpy(d, h.data(), (size_t)N * 4, cudaMemcpyHostToDevice);
        const int grid = (N / 4 + BLK - 1) / BLK;
        cudaMalloc(&dpart, (size_t)grid * 4); cudaMalloc(&dsum, 4);
        run("reduce_v4_float4_f32_2^26", 8, [&] {
            reduce_v4_kernel<<<grid, BLK>>>(d, dpart, N, N / 4);
            reduce_stage2_kernel<<<1, 256>>>(dpart, dsum, grid);
        });
        cudaFree(d); cudaFree(dpart); cudaFree(dsum);
    }

    // ---------------- GEMM 2048^3 fp32: V4b (cp.async 双缓冲) ----------------
    if (want("gemm2048")) {
        const int M = 2048, K = 2048, N = 2048;
        auto a = rnd((size_t)M * K, 21), b = rnd((size_t)K * N, 22);
        float *dA, *dB, *dC;
        cudaMalloc(&dA, (size_t)M * K * 4); cudaMalloc(&dB, (size_t)K * N * 4);
        cudaMalloc(&dC, (size_t)M * N * 4);
        cudaMemcpy(dA, a.data(), (size_t)M * K * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, b.data(), (size_t)K * N * 4, cudaMemcpyHostToDevice);
        run("gemm_v4b_cpasync_128x128x16_2048", 8, [&] {
            gemm_v4_pipelined<128, 128, 16, 8, 8>
                <<<dim3(N / 128, M / 128), 256>>>(dA, dB, dC, M, N, K);
        });
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }

    // ---------------- GEMM 1024^3 fp32 朴素 V0 (对照) ----------------
    if (want("gemm1024naive")) {
        const int M = 1024, K = 1024, N = 1024;
        auto a = rnd((size_t)M * K, 23), b = rnd((size_t)K * N, 24);
        float *dA, *dB, *dC;
        cudaMalloc(&dA, (size_t)M * K * 4); cudaMalloc(&dB, (size_t)K * N * 4);
        cudaMalloc(&dC, (size_t)M * N * 4);
        cudaMemcpy(dA, a.data(), (size_t)M * K * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, b.data(), (size_t)K * N * 4, cudaMemcpyHostToDevice);
        run("gemm_v0_naive_1024", 4, [&] {
            gemm_v0_naive<<<dim3(N / 32, M / 32), dim3(32, 32)>>>(dA, dB, dC, M, N, K);
        });
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }

    // ---------------- Softmax 8192x1024: V3 寄存器驻留 ----------------
    if (want("softmax")) {
        const int R = 8192, C = 1024, BLK = 256, MAXV4 = 4;
        auto x = rnd((size_t)R * C, 41);
        float *dX, *dY;
        cudaMalloc(&dX, (size_t)R * C * 4); cudaMalloc(&dY, (size_t)R * C * 4);
        cudaMemcpy(dX, x.data(), (size_t)R * C * 4, cudaMemcpyHostToDevice);
        run("softmax_v3_reg_resident_8192x1024", 8, [&] {
            softmax_v3_reg_resident<BLK, MAXV4><<<R, BLK, BLK / 32 * 4>>>(dX, dY, R, C);
        });
        cudaFree(dX); cudaFree(dY);
    }

    // ---------------- OnlineSoftmax 65536x128: V4 warp/row ----------------
    if (want("osm")) {
        const int R = 65536, C = 128, MAXV4 = 4;
        auto x = rnd((size_t)R * C, 51);
        float *dX, *dY;
        cudaMalloc(&dX, (size_t)R * C * 4); cudaMalloc(&dY, (size_t)R * C * 4);
        cudaMemcpy(dX, x.data(), (size_t)R * C * 4, cudaMemcpyHostToDevice);
        run("osm_v4_warp_row_65536x128", 8, [&] {
            online_softmax_v4_warp<MAXV4><<<dim3(R, C / (32 * MAXV4)), 32>>>(dX, dY, R, C);
        });
        cudaFree(dX); cudaFree(dY);
    }

    // ---------------- FlashAttention 2048x2048x64: tiled 16x64 ----------------
    if (want("attn")) {
        const int M = 2048, N = 2048, D = 64;
        const int BR = 16, BC = 64, NW = 1;
        auto q = rnd((size_t)M * D, 61), k = rnd((size_t)N * D, 62), v = rnd((size_t)N * D, 63);
        float *dQ, *dK, *dV, *dO;
        cudaMalloc(&dQ, (size_t)M * D * 4); cudaMalloc(&dK, (size_t)N * D * 4);
        cudaMalloc(&dV, (size_t)N * D * 4); cudaMalloc(&dO, (size_t)M * D * 4);
        cudaMemcpy(dQ, q.data(), (size_t)M * D * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dK, k.data(), (size_t)N * D * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dV, v.data(), (size_t)N * D * 4, cudaMemcpyHostToDevice);
        const int SMEM = flash_attn_smem_bytes<BR, BC, D>();
        flash_attn_prepare<BR, BC, D, NW, false>();
        const float scale = 1.0f / std::sqrt((float)D);
        run("flash_attn_tiled_16x64_2048", 4, [&] {
            flash_attn_kernel<BR, BC, D, NW, false>
                <<<dim3((M + BR - 1) / BR), NW * 32, SMEM>>>(dQ, dK, dV, dO, M, N, scale, 0);
        });
        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    }

    printf("[prof_driver] done\n");
    return 0;
}