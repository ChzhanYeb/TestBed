#include "../common/test_harness.cuh"
#include "../common/resource.cuh"
#include "../reduce/reduce_op.cuh"
#include <cstdio>
#include <vector>

using namespace oplib;

static float* d_in_g;
__global__ void late_write_kernel(float* p) { if (threadIdx.x == 0) p[0] = 42.0f; }

int main() {
    const int N = 4096, cap = N / 4 + 8192;
    std::vector<float> h(N);
    uint32_t seed = 11;
    for (int i = 0; i < N; ++i) { seed = seed * 1664525u + 1013904223u;
        h[i] = ((float)(seed >> 8) / (float)(1 << 24)) * 2.0f - 1.0f; }
    double ref = 0; for (int i = 0; i < N; ++i) ref += (double)h[i];
    printf("ref=%.9g\n", ref);

    DevBufPtr bufs = make_buffers();
    float* d_in = (float*)bufs->alloc((size_t)N * 4);
    d_in_g = d_in;
    CUDA_CHECK(cudaMemcpy(d_in, h.data(), (size_t)N * 4, cudaMemcpyHostToDevice));

    L2Flusher flusher;

    {
        float* out = (float*)bufs->alloc(sizeof(float));
        TestCase tc; tc.op="T"; tc.version="A immediate launch+read"; tc.dtype="fp32";
        tc.shape = Shape::mk1(N); tc.block_threads = 256; tc.warmup = 1; tc.iters = 2;
        tc.owner = bufs;
        tc.launch = [](bool){};
        tc.check = [out](const void*) -> bool {
            late_write_kernel<<<1, 32>>>(out);
            CUDA_CHECK(cudaDeviceSynchronize());
            float v = 0; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost));
            printf("   A read = %.4f  (out=%p)\n", v, (void*)out);
            return v == 42.0f;
        };
        add_case(std::move(tc));
    }
    {
        float* part = (float*)bufs->alloc((size_t)cap * 4);
        float* out  = (float*)bufs->alloc(sizeof(float));
        const int grid = (N + 255) / 256;
        TestCase tc; tc.op="T"; tc.version="B reduce_v0 two-stage"; tc.dtype="fp32";
        tc.shape = Shape::mk1(N); tc.block_threads = 256; tc.warmup = 1; tc.iters = 2;
        tc.owner = bufs;
        tc.launch = [=](bool){ reduce_v0_kernel<<<grid,256,256*4>>>(d_in, part, N);
                               reduce_stage2_kernel<256,8><<<1,256>>>(part, out, grid); };
        tc.check = [=](const void*) -> bool {
            reduce_v0_kernel<<<grid,256,256*4>>>(d_in, part, N);
            reduce_stage2_kernel<256,8><<<1,256>>>(part, out, grid);
            CUDA_CHECK(cudaDeviceSynchronize());
            float v = 0; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost));
            printf("   B read = %.6f (ref %.6f) out=%p part=%p\n", v, ref, (void*)out, (void*)part);
            return true;
        };
        add_case(std::move(tc));
    }
    {
        float* part = (float*)bufs->alloc((size_t)cap * 4);
        const int grid = (N + 255) / 256;
        TestCase tc; tc.op="T"; tc.version="C reduce_v0 stage1 only"; tc.dtype="fp32";
        tc.shape = Shape::mk1(N); tc.block_threads = 256; tc.warmup = 1; tc.iters = 2;
        tc.owner = bufs;
        tc.launch = [=](bool){ reduce_v0_kernel<<<grid,256,256*4>>>(d_in, part, N); };
        tc.check = [=](const void*) -> bool {
            reduce_v0_kernel<<<grid,256,256*4>>>(d_in, part, N);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> p(grid);
            CUDA_CHECK(cudaMemcpy(p.data(), part, grid*4, cudaMemcpyDeviceToHost));
            double s = 0; for (float q : p) s += q;
            printf("   C sum(partials) = %.6f (ref %.6f)\n", s, ref);
            return true;
        };
        add_case(std::move(tc));
    }

    print_header();
    for (auto& p : registry()) { run_one(*p, flusher); print_result(*p); }
    cleanup();
    return 0;
}