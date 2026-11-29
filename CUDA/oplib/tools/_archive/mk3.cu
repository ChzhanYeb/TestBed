#include "../common/test_harness.cuh"
#include "../common/resource.cuh"
#include "../common/reference.h"
#include "../gemm/gemm_op.cuh"
#include <cstdio>
#include <vector>
using namespace oplib;
static float *gA, *gB, *gC, *gRef;
static void add(const char* name, void (*fn)(const float*, const float*, float*, int, int, int)) {
    const int M = 1024, N = 1024, K = 1024;
    TestCase tc;
    tc.op = "G"; tc.version = name; tc.dtype = "fp32";
    tc.shape = Shape::mk3(M, N, K);
    tc.block_threads = 256; tc.compute_bound = true; tc.flush_l2 = false;
    tc.warmup = 1; tc.iters = 3;
    dim3 grid((M * N + 255) / 256);
    tc.launch = [grid, M, N, K](bool) { fn<<<grid, 256>>>(gA, gB, gC, M, N, K); };
    tc.check = [name, M, N](const void*) -> bool {
        std::vector<float> got((size_t)M*N), ref((size_t)M*N);
        cudaMemcpy(got.data(), gC, (size_t)M*N*4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ref.data(), gRef, (size_t)M*N*4, cudaMemcpyDeviceToHost);
        size_t zc = 0; for (float v : got) if (v == 0.f) ++zc;
        double ma = 0; for (size_t i = 0; i < got.size(); ++i) ma = std::max(ma, std::fabs((double)got[i]-ref[i]));
        fprintf(stderr, "   [%s] zeros=%zu max_abs=%.6g\n", name, zc, ma);
        return ma < 1e-2;
    };
    add_case(std::move(tc));
}
int main() {
    const int M = 1024, N = 1024, K = 1024;
    std::vector<float> hA((size_t)M*K), hB((size_t)K*N), hC((size_t)M*N, 0.f);
    uint32_t seed = 7919u + (uint32_t)M;
    auto nx = [&]{ seed = seed*1664525u + 1013904223u; return ((float)(seed>>8)/(float)(1<<24))*2.f - 1.f; };
    for (auto& v : hA) v = nx();
    for (auto& v : hB) v = nx();
    ref::gemm(hA.data(), hB.data(), hC.data(), M, N, K);
    DevBufPtr b = make_buffers();
    gA=(float*)b->alloc((size_t)M*K*4); gB=(float*)b->alloc((size_t)K*N*4);
    gC=(float*)b->alloc((size_t)M*N*4); gRef=(float*)b->alloc((size_t)M*N*4);
    CUDA_CHECK(cudaMemcpy(gA,hA.data(),(size_t)M*K*4,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gB,hB.data(),(size_t)K*N*4,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(gRef,hC.data(),(size_t)M*N*4,cudaMemcpyHostToDevice));
    add("v0-first",  gemm_v0_naive);
    add("v0-second", gemm_v0_naive);
    add("mirror",    gemm_v0_naive_mirror);
    L2Flusher fl;
    print_header();
    for (auto& p : registry()) { run_one(*p, fl); print_result(*p); }
    cleanup();
    return 0;
}