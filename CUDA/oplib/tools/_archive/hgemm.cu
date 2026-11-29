#include "../common/test_harness.cuh"
#include "../common/resource.cuh"
#include "../common/reference.h"
#include "../gemm/gemm_op.cuh"
#include <cstdio>
#include <vector>
using namespace oplib;

static float *gA = nullptr, *gB = nullptr, *gC = nullptr, *gRef = nullptr;
static int   gM = 0;

static void add_naive(const char* name) {
    const int M = gM, N = gM, K = gM;
    const int total = M * N;
    TestCase tc;
    tc.op = "G"; tc.version = name; tc.dtype = "fp32";
    tc.shape = Shape::mk3(M, N, K);
    tc.block_threads = 256; tc.compute_bound = true; tc.flush_l2 = false;
    tc.warmup = 2; tc.iters = 5;
    dim3 grid((total + 255) / 256);
    tc.launch = [grid, M, N, K](bool) { gemm_v0_naive<<<grid, 256>>>(gA, gB, gC, M, N, K); };
    tc.check = [name, M, N](const void*) -> bool {
        const size_t n = (size_t)M * N;
        float p[3] = {0, 0, 0};
        cudaMemcpy(p, gC, sizeof(p), cudaMemcpyDeviceToHost);
        std::vector<float> got(n), ref(n);
        cudaMemcpy(got.data(), gC, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ref.data(), gRef, n * 4, cudaMemcpyDeviceToHost);
        size_t zc = 0; for (float v : got) if (v == 0.f) ++zc;
        double ma = 0; for (size_t i = 0; i < n; ++i) ma = std::max(ma, std::fabs((double)got[i] - ref[i]));
        fprintf(stderr, "   [CHECK %s] probe=(%.6g,%.6g,%.6g) zeros=%zu/%zu max_abs=%.6g\n",
                name, p[0], p[1], p[2], zc, n, ma);
        g_last_abs() = ma; g_last_rel() = ma;
        return ma < 1e-2;
    };
    add_case(std::move(tc));
}

int main(int argc, char** argv) {
    gM = (argc > 1) ? atoi(argv[1]) : 512;
    const int M = gM, N = gM, K = gM;
    std::vector<float> hA((size_t)M * K), hB((size_t)K * N), hC((size_t)M * N, 0.f);
    uint32_t seed = 7919u + (uint32_t)M;
    auto nx = [&] { seed = seed * 1664525u + 1013904223u; return ((float)(seed >> 8) / (float)(1 << 24)) * 2.f - 1.f; };
    for (auto& v : hA) v = nx();
    for (auto& v : hB) v = nx();
    ref::gemm(hA.data(), hB.data(), hC.data(), M, N, K);

    DevBufPtr b = make_buffers();
    gA = (float*)b->alloc((size_t)M * K * 4);
    gB = (float*)b->alloc((size_t)K * N * 4);
    gC = (float*)b->alloc((size_t)M * N * 4);
    gRef = (float*)b->alloc((size_t)M * N * 4);
    CUDA_CHECK(cudaMemcpy(gA, hA.data(), (size_t)M * K * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gB, hB.data(), (size_t)K * N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gRef, hC.data(), (size_t)M * N * 4, cudaMemcpyHostToDevice));

    add_naive("naive-A");
    add_naive("naive-B");

    L2Flusher fl;
    print_header();
    for (auto& p : registry()) { run_one(*p, fl); print_result(*p); }
    cleanup();
    return 0;
}