#include "../common/test_harness.cuh"
#include "../common/resource.cuh"
#include "../gemm/gemm_op.cuh"
#include <cstdio>
using namespace oplib;
static float* gC = nullptr;
__global__ void marker_kernel(float* p) { p[threadIdx.x] = 1234.5f; }
int main() {
    DevBufPtr b = make_buffers();
    gC = (float*)b->alloc(1024 * 4);
    TestCase tc;
    tc.op = "G"; tc.version = "marker"; tc.dtype = "fp32";
    tc.shape = Shape::mk1(1024);
    tc.block_threads = 256; tc.compute_bound = true; tc.flush_l2 = false;
    tc.warmup = 2; tc.iters = 5;
    tc.launch = [](bool) { marker_kernel<<<1, 256>>>(gC); };
    tc.check = [](const void*) -> bool {
        float p[3] = {0,0,0};
        cudaMemcpy(p, gC, sizeof(p), cudaMemcpyDeviceToHost);
        fprintf(stderr, "   [MARKER CHECK] p=(%.6g,%.6g,%.6g)\n", p[0], p[1], p[2]);
        return p[0] == 1234.5f;
    };
    add_case(std::move(tc));
    L2Flusher fl;
    print_header();
    for (auto& p : registry()) { run_one(*p, fl); print_result(*p); }
    cleanup();
    return 0;
}