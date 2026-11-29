#pragma once
// ============================================================================
//  oplib/common/device_info.cuh
//  设备规格与理论峰值性能 (用于计算 % of Peak)
// ---------------------------------------------------------------------------
//  兼容性: CUDA 13 已移除 cudaDeviceProp::clockRate / memoryClockRate,
//          因此统一改用 cudaDeviceGetAttribute + cudaDevAttrClockRate /
//          cudaDevAttrMemoryClockRate 获取频率。
// ============================================================================
#include "common.cuh"
#include <string>

namespace oplib {

struct DeviceInfo {
    std::string name;
    int    sm_count      = 0;
    int    cc_major      = 0;
    int    cc_minor      = 0;
    double sm_clock_ghz  = 0.0;
    double mem_clock_ghz = 0.0;
    int    mem_bus_bits  = 0;
    int    l2_bytes      = 0;
    size_t smem_per_sm   = 0;
    int    regs_per_sm   = 0;
    int    max_threads_per_sm = 0;
    int    max_threads_per_block = 0;
    size_t smem_per_block_optin  = 0;

    // 理论峰值
    double peak_bw_gbps     = 0.0;
    double peak_fp32_tflops = 0.0;   // CUDA Core FP32 (FMA 计 2 FLOP)
    double peak_tf32_tflops = 0.0;   // 张量核 TF32 (FP32 累加), Ada ~ 4x FP32
    double peak_fp16_tflops = 0.0;   // 张量核 FP16 (FP32 累加), Ada ~ 8x FP32
};

inline int dev_attr(cudaDeviceAttr a) {
    int v = 0;
    cudaDeviceGetAttribute(&v, a, 0);
    return v;
}

inline const DeviceInfo& device_info() {
    static DeviceInfo d = [] {
        DeviceInfo x;
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
        x.name        = p.name;
        x.cc_major    = p.major;
        x.cc_minor    = p.minor;
        x.sm_count    = p.multiProcessorCount;
        x.mem_bus_bits = p.memoryBusWidth;
        x.l2_bytes    = (int)p.l2CacheSize;
        x.smem_per_sm = p.sharedMemPerMultiprocessor;
        x.regs_per_sm = p.regsPerMultiprocessor;
        x.max_threads_per_sm    = p.maxThreadsPerMultiProcessor;
        x.max_threads_per_block = p.maxThreadsPerBlock;
        x.smem_per_block_optin  = p.sharedMemPerBlockOptin;

        // 频率 (kHz) -> GHz
        x.sm_clock_ghz  = dev_attr(cudaDevAttrClockRate) * 1e-6;
        x.mem_clock_ghz = dev_attr(cudaDevAttrMemoryClockRate) * 1e-6;
        if (x.sm_clock_ghz <= 0.0)  x.sm_clock_ghz  = 2.0;   // 兜底
        if (x.mem_clock_ghz <= 0.0) x.mem_clock_ghz = 8.0;

        // 显存带宽 = 2 (DDR) x mem_clock x bus_width/8
        x.peak_bw_gbps = 2.0 * (x.mem_clock_ghz * 1e9) * (x.mem_bus_bits / 8.0) / 1e9;
        // FP32: 每 SM 128 个 FMA/clk
        x.peak_fp32_tflops = 2.0 * x.sm_count * 128.0 * (x.sm_clock_ghz * 1e9) / 1e12;
        x.peak_tf32_tflops = x.peak_fp32_tflops * 4.0;
        x.peak_fp16_tflops = x.peak_fp32_tflops * 8.0;
        return x;
    }();
    return d;
}

inline void print_device_info() {
    const DeviceInfo& d = device_info();
    printf("==============================================================================\n");
    printf(" Device            : %s (sm_%d%d, %d SMs)\n", d.name.c_str(), d.cc_major, d.cc_minor, d.sm_count);
    printf(" Clock             : SM %.0f MHz | Mem %.0f MHz x %d-bit\n",
           d.sm_clock_ghz * 1000.0, d.mem_clock_ghz * 1000.0, d.mem_bus_bits);
    printf(" L2 / Smem / Regs  : %.1f MB | %zu KB/SM | %d regs/SM\n",
           d.l2_bytes / 1048576.0, d.smem_per_sm / 1024, d.regs_per_sm);
    printf(" Theoretical peak  : %.1f GB/s | FP32 %.2f | TF32 %.2f | FP16 %.2f TFLOP/s\n",
           d.peak_bw_gbps, d.peak_fp32_tflops, d.peak_tf32_tflops, d.peak_fp16_tflops);
    printf("==============================================================================\n");
}

}  // namespace oplib