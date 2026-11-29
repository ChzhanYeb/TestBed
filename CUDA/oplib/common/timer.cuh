#pragma once
// ============================================================================
//  oplib/common/timer.cuh
//  高精度计时 + L2 Cache Clobber
//  ---------------------------------------------------------------------------
//  测量方法学 (关键):
//    1) 用 SM kernel 而非 cudaMemsetAsync 来污染 L2 —— memcpy/memset 会走拷贝引擎,
//       与后续 kernel 在不同 stream 上重叠执行, 导致 event 计时被污染甚至出现负值。
//    2) 计时流程: clobber L2 -> cudaDeviceSynchronize (让 L2 状态稳定) ->
//       event record -> kernel -> event record。这样每次都是"冷 L2"启动,
//       符合真实推理场景 (每层输入都是新产生的), 也与 nvbench 的冷缓存模式一致。
//    3) 报告同时给出 back-to-back (无 clobber) 的中位数, 用于交叉验证。
// ============================================================================
#include "common.cuh"
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>

namespace oplib {

__global__ void l2_clobber_kernel(float4* __restrict__ buf, long long n4) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    const float4 v = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) buf[i] = v;
}

struct TimingStats {
    double mean_ms   = 0.0;
    double median_ms = 0.0;
    double min_ms    = 0.0;
    double max_ms    = 0.0;
    double p90_ms    = 0.0;
    double stddev_ms = 0.0;
    int    iters     = 0;
};

inline TimingStats summarize(std::vector<float>& t) {
    TimingStats s;
    s.iters = (int)t.size();
    if (t.empty()) return s;
    std::sort(t.begin(), t.end());
    s.min_ms    = t.front();
    s.max_ms    = t.back();
    s.median_ms = t[t.size() / 2];
    const size_t i90 = (size_t)(t.size() * 0.9);
    s.p90_ms    = t[i90 < t.size() ? i90 : t.size() - 1];
    const double sum = std::accumulate(t.begin(), t.end(), 0.0);
    s.mean_ms = sum / (double)t.size();
    double var = 0.0;
    for (float x : t) var += (x - s.mean_ms) * (x - s.mean_ms);
    s.stddev_ms = std::sqrt(var / (double)t.size());
    return s;
}

// --------------------------------------------------------------------------
class L2Flusher {
public:
    explicit L2Flusher(size_t bytes = 0) {
        int l2 = 0;
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0);
        int sm = 0; cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
        l2_bytes_ = (size_t)l2;
        size_t want = bytes ? bytes : (l2_bytes_ * 2 + (size_t)(1 << 20));
        want = ((want + 511) / 512) * 512;
        CUDA_CHECK(cudaMalloc(&buf_, want));
        CUDA_CHECK(cudaMemset(buf_, 0, want));
        n4_   = (long long)(want / 16);
        grid_ = sm * 32;
        block_ = 256;
        bytes_ = want;
    }
    ~L2Flusher() { if (buf_) cudaFree(buf_); }
    L2Flusher(const L2Flusher&) = delete;
    L2Flusher& operator=(const L2Flusher&) = delete;

    void flush(cudaStream_t s = 0) const {
        if (!buf_) return;
        l2_clobber_kernel<<<grid_, block_, 0, s>>>(reinterpret_cast<float4*>(buf_), n4_);
    }
    size_t bytes() const { return bytes_; }
    size_t l2_bytes() const { return l2_bytes_; }

private:
    void*  buf_ = nullptr;
    size_t bytes_ = 0;
    size_t l2_bytes_ = 0;
    long long n4_ = 0;
    int grid_ = 0, block_ = 256;
};

// 纯 kernel 计时 (back-to-back, 适合 compute-bound 或超大数组)
template <typename LaunchFn>
TimingStats time_kernel(LaunchFn&& launch, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> t(iters);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaEventRecord(e0));
        launch();
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        CUDA_CHECK(cudaEventElapsedTime(&t[i], e0, e1));
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return summarize(t);
}

// 冷 L2 计时: clobber -> sync -> event 包围 kernel
template <typename LaunchFn>
TimingStats time_kernel_flush(LaunchFn&& launch, const L2Flusher& flusher, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) { flusher.flush(); launch(); }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> t(iters);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < iters; ++i) {
        flusher.flush();
        CUDA_CHECK(cudaDeviceSynchronize());   // 确保 clobber 完全结束, 且 event 区间只含 kernel
        CUDA_CHECK(cudaEventRecord(e0));
        launch();
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        CUDA_CHECK(cudaEventElapsedTime(&t[i], e0, e1));
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return summarize(t);
}

// clobber 自身耗时 (仅用于报告, 不参与 kernel 时间)
template <typename Dummy>
TimingStats time_flush_overhead(const L2Flusher& flusher, int iters) {
    return time_kernel([&] { flusher.flush(); }, 3, iters);
}

}  // namespace oplib