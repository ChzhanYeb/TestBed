// ============================================================================
//  oplib/tools/v5_check.cu  --  验证 V5 fused + 原子累加版本的重复调用一致性
// ============================================================================
#include "../common/common.cuh"
#include "../common/timer.cuh"
#include "../reduce/reduce_op.cuh"
#include <cstdio>
#include <vector>
#include <cmath>

using namespace oplib;

int main() {
    const int N = 1 << 20;
    std::vector<float> h(N);
    uint32_t seed = 12345u + (uint32_t)N;
    for (int i = 0; i < N; ++i) { seed = seed * 1664525u + 1013904223u;
        h[i] = ((float)(seed >> 8) / (float)(1 << 24)) * 2.0f - 1.0f; }
    double ref = 0.0; for (int i = 0; i < N; ++i) ref += (double)h[i];
    printf("N=%d ref=%.9g\n", N, ref);

    float* d_in; float* d_part; float* d_out; unsigned int* d_cnt;
    CUDA_CHECK(cudaMalloc(&d_in, (size_t)N * 4));
    CUDA_CHECK(cudaMalloc(&d_part, (size_t)(N / 4 + 8192) * 4));
    CUDA_CHECK(cudaMalloc(&d_out, 4));
    CUDA_CHECK(cudaMalloc(&d_cnt, 4));
    CUDA_CHECK(cudaMemcpy(d_in, h.data(), (size_t)N * 4, cudaMemcpyHostToDevice));

    const int BLOCK = 256, n4 = N / 4;
    const int grid = std::min((long long)24 * 32, (long long)((n4 + BLOCK - 1) / BLOCK));
    L2Flusher flusher;

    auto run = [&] {
        CUDA_CHECK(cudaMemsetAsync(d_part, 0, sizeof(float)));   // 清零累加器
        reduce_v5_atomic_kernel<BLOCK><<<grid, BLOCK>>>(
            reinterpret_cast<const float4*>(d_in), d_out, d_part, N, n4);
    };

    printf("[1] 单次正确性\n");
    run(); CUDA_CHECK(cudaDeviceSynchronize());
    { float o; CUDA_CHECK(cudaMemcpy(&o, d_part, 4, cudaMemcpyDeviceToHost));
      printf("    out=%.6f rel=%.3e\n", o, std::fabs((double)o - ref)/std::fabs(ref)); }

    printf("[2] 连续 10 次 (检查清零/多次调用一致性)\n");
    for (int k = 0; k < 10; ++k) {
        run(); CUDA_CHECK(cudaDeviceSynchronize());
        float o; CUDA_CHECK(cudaMemcpy(&o, d_part, 4, cudaMemcpyDeviceToHost));
        printf("    run%-2d out=%.6f rel=%.3e\n", k, o, std::fabs((double)o - ref)/std::fabs(ref));
    }

    printf("[3] 模拟 harness: 计时循环后立即校验\n");
    auto st = time_kernel_flush([&] { run(); }, flusher, 5, 50);
    printf("    median=%.5f ms  noflush: ", st.median_ms);
    auto st2 = time_kernel([&] { run(); }, 5, 50);
    printf("median=%.5f ms\n", st2.median_ms);
    run(); CUDA_CHECK(cudaDeviceSynchronize());
    { float o; CUDA_CHECK(cudaMemcpy(&o, d_part, 4, cudaMemcpyDeviceToHost));
      printf("    after-timing out=%.6f rel=%.3e\n", o, std::fabs((double)o - ref)/std::fabs(ref)); }

    cudaFree(d_in); cudaFree(d_part); cudaFree(d_out); cudaFree(d_cnt);
    return 0;
}