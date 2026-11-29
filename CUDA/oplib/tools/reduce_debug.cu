// ============================================================================
//  oplib/tools/reduce_debug.cu  --  Reduce 版本差异定位 (模拟 harness 调用序列)
// ============================================================================
#include "../common/common.cuh"
#include "../common/timer.cuh"
#include "../reduce/reduce_op.cuh"
#include <cstdio>
#include <vector>
#include <cmath>
#include <string>

using namespace oplib;

static float* g_din; static float* g_part; static float* g_out; static unsigned int* g_cnt;
static int    g_N;

static void launch_v0(int N, int grid) {
    reduce_v0_kernel<<<grid, 256, 256 * sizeof(float)>>>(g_din, g_part, N);
    reduce_stage2_kernel<256, 8><<<1, 256>>>(g_part, g_out, grid);
}

int main(int argc, char** argv) {
    const int N = (argc > 1) ? atoi(argv[1]) : 1048576;
    g_N = N;
    std::vector<float> h(N);
    uint32_t seed = 12345u + (uint32_t)N;
    for (int i = 0; i < N; ++i) {
        seed = seed * 1664525u + 1013904223u;
        h[i] = ((float)(seed >> 8) / (float)(1 << 24)) * 2.0f - 1.0f;
    }
    double ref = 0.0; for (int i = 0; i < N; ++i) ref += (double)h[i];
    printf("N=%d ref=%.9g\n", N, ref);

    CUDA_CHECK(cudaMalloc(&g_din, (size_t)N * 4));
    CUDA_CHECK(cudaMalloc(&g_part, (size_t)(N / 4 + 8192) * 4));
    CUDA_CHECK(cudaMalloc(&g_out, 4));
    CUDA_CHECK(cudaMalloc(&g_cnt, 4));
    CUDA_CHECK(cudaMemcpy(g_din, h.data(), (size_t)N * 4, cudaMemcpyHostToDevice));

    const int grid = (N + 255) / 256;
    L2Flusher flusher;

    auto read_out = [&](const char* tag) {
        float o = -12345.f;
        CUDA_CHECK(cudaMemcpy(&o, g_out, 4, cudaMemcpyDeviceToHost));
        printf("   read_out(%s) = %.6f   rel_err=%.3e\n", tag, o, std::fabs((double)o - ref) / std::fabs(ref));
    };

    printf("[A] 干净 L2 下 launch_v0 + read_out\n");
    launch_v0(N, grid); CUDA_CHECK(cudaDeviceSynchronize()); read_out("clean");

    printf("[B] 先做 5 次 warmup (无 clobber) 再 read_out\n");
    for (int i = 0; i < 5; ++i) launch_v0(N, grid);
    CUDA_CHECK(cudaDeviceSynchronize()); read_out("after-warmup");

    printf("[C] flusher.flush() 之后立刻 launch_v0 + read_out (harness 的行为)\n");
    flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
    launch_v0(N, grid); CUDA_CHECK(cudaDeviceSynchronize()); read_out("after-clobber");

    printf("[D] 跟随计时循环之后的 read_out\n");
    auto st = time_kernel_flush([&] { launch_v0(N, grid); }, flusher, 3, 15);
    printf("   time_kernel_flush median = %.5f ms\n", st.median_ms);
    CUDA_CHECK(cudaDeviceSynchronize()); read_out("after-timing");

    printf("[E] 把 g_part 换成新 buffer, 再读 (检查 scratch 复用是否是元凶)\n");
    CUDA_CHECK(cudaMemset(g_part, 0, (size_t)(N / 4 + 8192) * 4));
    launch_v0(N, grid); CUDA_CHECK(cudaDeviceSynchronize()); read_out("after-part-clear");

    // V5: 检查 threadfence 可见性 + counter 复位
    const int BLOCK = 256; const int n4 = N / 4;
    const int grid4 = std::min((long long)24 * 32, (long long)((n4 + BLOCK - 1) / BLOCK));
    printf("[F] V5 fused: 单次运行\n");
    CUDA_CHECK(cudaMemset(g_part, 0, (size_t)(N / 4 + 8192) * 4));
    CUDA_CHECK(cudaMemset(g_cnt, 0, 4));
    reduce_v5_fused_kernel<BLOCK><<<grid4, BLOCK>>>(reinterpret_cast<const float4*>(g_din), g_part, g_cnt, N, n4, grid4);
    CUDA_CHECK(cudaDeviceSynchronize());
    { float o; CUDA_CHECK(cudaMemcpy(&o, g_part, 4, cudaMemcpyDeviceToHost));
      printf("   fused_out=%.6f rel=%.3e\n", o, std::fabs((double)o - ref)/std::fabs(ref)); }

    printf("[G] V5 fused: 连续 3 次运行 (检查 counter 复位是否正确)\n");
    for (int k = 0; k < 3; ++k) {
        reduce_v5_fused_kernel<BLOCK><<<grid4, BLOCK>>>(reinterpret_cast<const float4*>(g_din), g_part, g_cnt, N, n4, grid4);
        CUDA_CHECK(cudaDeviceSynchronize());
        float o; CUDA_CHECK(cudaMemcpy(&o, g_part, 4, cudaMemcpyDeviceToHost));
        unsigned int c; CUDA_CHECK(cudaMemcpy(&c, g_cnt, 4, cudaMemcpyDeviceToHost));
        printf("   run%d out=%.6f rel=%.3e counter=%u\n", k, o, std::fabs((double)o - ref)/std::fabs(ref), c);
        CUDA_CHECK(cudaMemset(g_part, 0, (size_t)(N / 4 + 8192) * 4));
    }

    cudaFree(g_din); cudaFree(g_part); cudaFree(g_out); cudaFree(g_cnt);
    return 0;
}