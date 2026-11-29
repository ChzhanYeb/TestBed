#pragma once
// ============================================================================
//  oplib/tools/bw_probe.cu
//  显存带宽标定: 给出该 GPU 上"实测可达带宽"的上下界, 用于校准 %of Peak
//    1) cudaMemcpy DtoD (2N 流量)   2) memset/纯写   3) 纯读   4) read+write 1:1
// ============================================================================
#include "../common/common.cuh"
#include "../common/device_info.cuh"
#include "../common/timer.cuh"

using namespace oplib;

__global__ void read_only_kernel(const float4* __restrict__ in, float4* __restrict__ sink, long long n4) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    float acc = 0.f;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = __ldg(&in[i]);
        acc += (v.x + v.y) + (v.z + v.w);
    }
    if (acc == 1234567.891f) sink[0] = make_float4(acc, acc, acc, acc);   // 永不成立, 防止 DCE
}

__global__ void rw_kernel(const float4* __restrict__ in, float4* __restrict__ out, long long n4) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 v = __ldg(&in[i]);
        v.x += 1.f; v.y += 1.f; v.z += 1.f; v.w += 1.f;
        out[i] = v;
    }
}

__global__ void write_only_kernel(float4* __restrict__ out, long long n4) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    const float4 v = make_float4(1.f, 2.f, 3.f, 4.f);
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) out[i] = v;
}

int main() {
    print_device_info();
    const DeviceInfo& d = device_info();
    const long long N = 64LL << 20;            // 64M floats = 256 MB
    const size_t bytes = (size_t)N * 4;
    const long long n4 = N / 4;

    float4 *a = nullptr, *b = nullptr, *sink = nullptr;
    CUDA_CHECK(cudaMalloc(&a, bytes));
    CUDA_CHECK(cudaMalloc(&b, bytes));
    CUDA_CHECK(cudaMalloc(&sink, 16));
    CUDA_CHECK(cudaMemset(a, 1, bytes));
    CUDA_CHECK(cudaMemset(b, 0, bytes));

    L2Flusher flusher;
    const int grid = d.sm_count * 32, block = 256;

    auto report = [&](const char* name, double secs, double traffic) {
        const double gbs = traffic / secs / 1e9;
        printf("  %-26s %8.3f ms   %8.1f GB/s   %6.1f%% of %.0f GB/s\n",
               name, secs * 1e3, gbs, 100.0 * gbs / d.peak_bw_gbps, d.peak_bw_gbps);
    };

    {
        auto st = time_kernel_flush([&] { cudaMemcpyAsync(b, a, bytes, cudaMemcpyDeviceToDevice); }, flusher, 3, 20);
        report("cudaMemcpy DtoD (2x)", st.median_ms * 1e-3, 2.0 * bytes);
    }
    {
        auto st = time_kernel_flush([&] { write_only_kernel<<<grid, block>>>(b, n4); }, flusher, 3, 20);
        report("write-only kernel", st.median_ms * 1e-3, (double)bytes);
    }
    {
        auto st = time_kernel_flush([&] { read_only_kernel<<<grid, block>>>(a, sink, n4); }, flusher, 3, 20);
        report("read-only kernel", st.median_ms * 1e-3, (double)bytes);
    }
    {
        auto st = time_kernel_flush([&] { rw_kernel<<<grid, block>>>(a, b, n4); }, flusher, 3, 20);
        report("read+write 1:1 kernel", st.median_ms * 1e-3, 2.0 * bytes);
    }
    for (int g : {d.sm_count * 8, d.sm_count * 16, d.sm_count * 32, d.sm_count * 64, d.sm_count * 128, d.sm_count * 256}) {
        auto st = time_kernel_flush([&] { read_only_kernel<<<g, block>>>(a, sink, n4); }, flusher, 3, 20);
        char nm[64]; snprintf(nm, sizeof(nm), "read-only grid=%d", g);
        report(nm, st.median_ms * 1e-3, (double)bytes);
    }

    cudaFree(a); cudaFree(b); cudaFree(sink);
    return 0;
}