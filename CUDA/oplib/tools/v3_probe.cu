//  诊断 reduce_v3 在 N = 2^26 上误差偏大的根因。
//  用三种输入 (全 1 / 随机 / 交替) 直接对比各版本结果与 fp64 精确值。
#include "../common/common.cuh"
#include "../reduce/reduce_op.cuh"
#include <cstdio>
#include <vector>
#include <cmath>
#include <cstdint>
using namespace oplib;

static int pick_grid(int n, int blk, int unroll, bool cap) {
    int g = (n + blk * unroll - 1) / (blk * unroll);
    const int capg = 24 * 8;
    return (cap && g > capg) ? capg : (g < 1 ? 1 : g);
}

template <int B, int U>
static void run_v3(const float* in, float* part, float* out, int n) {
    const int g = pick_grid(n, B, U, true);
    reduce_v3_kernel<B, U><<<g, B>>>(in, part, n);
    reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, g);
}
template <int B>
static void run_v4(const float* in, float* part, float* out, int n) {
    const int nn4 = n / 4, g = pick_grid(nn4, B, 1, true);
    reduce_v4_kernel<B><<<g, B>>>(reinterpret_cast<const float4*>(in), part, n, nn4);
    reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, g);
}

int main() {
    const int N = 1 << 26, B = 256;
    const size_t cap = (size_t)N / 4 + 8192;
    std::vector<float> h(N);
    float *d, *part, *out;
    cudaMalloc(&d, (size_t)N * 4);
    cudaMalloc(&part, cap * 4);
    cudaMalloc(&out, 4);

    auto check = [&](const char* tag, const std::vector<float>& v, double exact) {
        cudaMemcpy(d, v.data(), (size_t)N * 4, cudaMemcpyHostToDevice);
        printf("\n=== %s (fp64 exact = %.10g) ===\n", tag, exact);
        struct { const char* name; void (*f)(const float*, float*, float*, int); } tab[] = {
            {"V3<B,1>", run_v3<B,1>}, {"V3<B,2>", run_v3<B,2>},
            {"V3<B,4>", run_v3<B,4>}, {"V3<B,8>", run_v3<B,8>},
            {"V4<B>  ", run_v4<B>},
        };
        for (auto& t : tab) {
            cudaMemset(part, 0, cap * 4);
            t.f(d, part, out, N);
            float got = 0; cudaMemcpy(&got, out, 4, cudaMemcpyDeviceToHost);
            printf("  %-9s got=%-16.8g diff=%-13.6g\n", t.name, (double)got, (double)got - exact);
        }
    };

    std::vector<float> ones(N, 1.0f), noise(N), alt(N);
    uint32_t s = 7;
    for (int i = 0; i < N; ++i) { s = s * 1664525u + 1013904223u; noise[i] = (float)((s >> 8) / (double)(1 << 24)) - 0.5f; }
    for (int i = 0; i < N; ++i) alt[i] = (i & 1) ? 1.0f : -1.0f;

    double e_ones = (double)N;
    double e_noise = 0, e_alt = 0;
    for (int i = 0; i < N; ++i) { e_noise += (double)noise[i]; e_alt += (double)alt[i]; }
    check("all ones", ones, e_ones);
    check("uniform noise", noise, e_noise);
    check("alternating +-1", alt, e_alt);
    printf("\n[done]\n");
    return 0;
}