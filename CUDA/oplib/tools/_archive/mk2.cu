#include "../common/test_harness.cuh"
#include "../common/resource.cuh"
#include <cstdio>
using namespace oplib;
static float* gC = nullptr;
__global__ void marker_kernel(float* p) { p[threadIdx.x] = 1234.5f; }

static bool g_useharness = true;
static bool g_useflusher = true;

static void run_marker() {
    TestCase tc;
    tc.op = "G"; tc.version = "marker"; tc.dtype = "fp32";
    tc.shape = Shape::mk1(1024);
    tc.block_threads = 256; tc.compute_bound = true; tc.flush_l2 = false;
    tc.warmup = 2; tc.iters = 5;
    tc.launch = [](bool) { marker_kernel<<<1, 256>>>(gC); };
    tc.check = [](const void*) -> bool {
        float p[3] = {0,0,0};
        cudaMemcpy(p, gC, sizeof(p), cudaMemcpyDeviceToHost);
        fprintf(stderr, "   [MARKER] p=(%.6g,%.6g,%.6g)\n", p[0], p[1], p[2]);
        return p[0] == 1234.5f;
    };
    add_case(std::move(tc));
}

int main(int argc, char** argv) {
    bool prewarm = (argc > 1 && std::string(argv[1]) == "prewarm");
    bool noflush = (argc > 1 && std::string(argv[1]) == "noflush");
    DevBufPtr b = make_buffers();
    gC = (float*)b->alloc(1024 * 4);
    if (prewarm) { marker_kernel<<<1, 256>>>(gC); CUDA_CHECK(cudaDeviceSynchronize());
                   fprintf(stderr, "   [prewarm done]\n"); }
    run_marker();
    print_header();
    if (noflush) {
        for (auto& p : registry()) { run_one(*p, *(L2Flusher*)nullptr); }
    } else {
        L2Flusher fl;
        for (auto& p : registry()) { run_one(*p, fl); print_result(*p); }
    }
    cleanup();
    return 0;
}