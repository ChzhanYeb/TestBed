// ============================================================================
//  oplib/online_softmax/test_online_softmax.cu
//  Online Softmax 的注册入口
//  ---------------------------------------------------------------------------
//  形状约定: 模拟 attention 中的 softmax —— R = (batch * heads * seq_q),
//            C = seq_k (被 softmax 的维度, 也是访存最优的"长行")。
//  行数由 --osm-sizes 指定, 列数固定为 64 (注意力 D 的典型值), 另加一组 128。
// ============================================================================
#pragma once
#include "../common/test_harness.cuh"
#include "../common/resource.cuh"
#include "../common/reference.h"
#include "online_softmax_op.cuh"
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace oplib {

struct OsmReg {
    const char* version;
    const char* dtype;
    int R, C;
    size_t bytes;
    int block_threads;
    const void* fn_ptr;
    int smem_bytes;
    const char* note;
    DevBufPtr owner;
    std::function<void()> launch;
    std::function<bool()> check;
};

inline void commit_osm(OsmReg&& r) {
    TestCase tc;
    tc.op = "OnlineSoftmax";
    tc.version = r.version;
    tc.dtype = r.dtype;
    tc.shape = Shape::mk2(r.R, r.C);
    tc.note = r.note;
    tc.block_threads = r.block_threads;
    tc.smem_bytes = r.smem_bytes;
    tc.fn_ptr = r.fn_ptr;
    tc.owner = r.owner;
    //  这两个算子是纯流式 (读一遍 + 写一遍), 属于访存受限。必须 clobber L2,
    //  否则小 shape 会整体驻留在 32 MB L2 里, 反推出的"带宽"会超过 DRAM 理论峰值
    //  (实测 OnlineSoftmax 65536x128 曾出现 697 GB/s = 272% 理论峰值, 就是这个问题)。
    tc.flush_l2 = true;
    tc.compute_bound = false;
    tc.flops_override = 0;
    tc.bytes_override = r.bytes;
    tc.warmup = cfg().warmup;
    tc.iters = cfg().iters;

    auto ea = std::make_shared<double>(0.0), er = std::make_shared<double>(0.0);
    tc.err_abs_out = ea;
    tc.err_rel_out = er;
    tc.launch = [launch = r.launch](bool) { launch(); };
    tc.check = [chk = r.check, launch = r.launch, ea, er](const void*) -> bool {
        //  先真正跑一遍 kernel 再校验: 校验发生在计时之前, 输出缓冲里还是零
        //  初始化值或上一次用例的残留, 直接 chk() 会读到脏数据。
        launch();
        if (cudaGetLastError() != cudaSuccess) return false;
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool ok = chk();
        *ea = g_last_abs();
        *er = g_last_rel();
        return ok;
    };
    add_case(std::move(tc));
}

inline std::function<bool()> make_osm_check(const float* dY, int R, int C,
                                            const std::vector<float>& ref, const char* tag) {
    return [dY, R, C, ref, tag]() -> bool {
        std::vector<float> got((size_t)R * C);
        if (cudaMemcpy(got.data(), dY, (size_t)R * C * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        double max_abs = 0.0, max_rel = 0.0, worst_rowsum = 0.0;
        size_t nan_cnt = 0;
        for (int i = 0; i < R; ++i) {
            double rowsum = 0.0;
            for (int j = 0; j < C; ++j) {
                const double g = got[(size_t)i * C + j];
                const double r = ref[(size_t)i * C + j];
                if (std::isnan(g) || std::isinf(g)) { ++nan_cnt; continue; }
                rowsum += g;
                const double d = std::fabs(g - r);
                if (d > max_abs) max_abs = d;
                const double rel = d / (std::fabs(r) + 1e-12);
                if (rel > max_rel) max_rel = rel;
            }
            worst_rowsum = std::max(worst_rowsum, std::fabs(rowsum - 1.0));
        }
        //  同 softmax: 归约误差按 log2(C) 累积。
        const double tol = 3.0 * 1.2e-7 * (1.0 + std::log2((double)C + 1.0)) + 1e-6;
        const bool ok = (nan_cnt == 0) && (max_abs <= tol) && (worst_rowsum <= 1e-4);
        g_last_abs() = max_abs;
        g_last_rel() = max_rel;
        if (cfg().debug)
            fprintf(stderr,
                    "      [CHK-OSM %-10s] max_abs=%-12.6g max_rel=%-12.6g nan=%zu "
                    "rowsum_err=%.3g -> %s\n",
                    tag, max_abs, max_rel, nan_cnt, worst_rowsum, ok ? "OK" : "FAIL");
        return ok;
    };
}

inline void register_online_softmax_shape(int R, int C) {
    std::vector<float> hX((size_t)R * C);
    std::vector<float> hRef((size_t)R * C, 0.f);
    {
        uint32_t seed = 999u + (uint32_t)(R + C * 7);
        auto nx = [&] {
            seed = seed * 1664525u + 1013904223u;
            return (float)((seed >> 8) / (double)(1 << 24));
        };
        // 采用 attention 风格的输入范围 (logits), 跨度较大以体现数值稳定性
        for (auto& v : hX) v = (nx() * 2.0f - 1.0f) * 8.0f;
        ref::online_softmax(hX.data(), hRef.data(), R, C);
    }

    auto bufs = make_buffers();
    float* dX = (float*)bufs->alloc((size_t)R * C * 4);
    float* dY = (float*)bufs->alloc((size_t)R * C * 4);
    CUDA_CHECK(cudaMemcpy(dX, hX.data(), (size_t)R * C * 4, cudaMemcpyHostToDevice));

    const size_t bytes = (size_t)R * C * 4 * 2;
    const bool div4 = (C % 4) == 0;
    const int CV = C / 4;

    // ---- V0 朴素在线 (每线程一行) ----
    {
        const int BLK = 256;
        dim3 grid((R + BLK - 1) / BLK);
        OsmReg r{"V0 naive online (1 thread/row)", "fp32", R, C, bytes, BLK,
                 (const void*)online_softmax_v0_naive, 0, "在线求 (m,s), 2 趟访存"};
        r.owner = bufs;
        r.launch = [=] { online_softmax_v0_naive<<<grid, BLK>>>(dX, dY, R, C); };
        r.check = [c = make_osm_check(dY, R, C, hRef, "v0")] { return c(); };
        commit_osm(std::move(r));
    }

    // ---- V1 block/row + online 合并 + float4 ----
    {
        constexpr int BLK = 256;
        dim3 grid(R);
        OsmReg r{"V1 block/row + online merge", "fp32", R, C, bytes, BLK,
                 (const void*)online_softmax_v1_block<BLK>, BLK / 32 * 8,
                 "warp shuffle 在线归约"};
        r.owner = bufs;
        r.launch = [=] { online_softmax_v1_block<BLK><<<grid, BLK, BLK / 32 * 8>>>(dX, dY, R, C); };
        r.check = [c = make_osm_check(dY, R, C, hRef, "v1")] { return c(); };
        commit_osm(std::move(r));
    }

    // ---- V2 两趟 (求 max 再求 sum) + 寄存器驻留: 在线算法的对照组 ----
    if (div4 && CV <= 256 * 4 && CV > 0) {
        constexpr int BLK = 256;
        dim3 grid(R);
        OsmReg r{"V2 two-pass + register cache", "fp32", R, C, bytes, BLK,
                 (const void*)online_softmax_v2_twopass<BLK>, BLK / 32 * 4,
                 "先 max 再 sum (对照, 非在线)"};
        r.owner = bufs;
        r.launch = [=] { online_softmax_v2_twopass<BLK><<<grid, BLK, BLK / 32 * 4>>>(dX, dY, R, C); };
        r.check = [c = make_osm_check(dY, R, C, hRef, "v2")] { return c(); };
        commit_osm(std::move(r));
    }

    // ---- V3 online + 寄存器驻留 (单遍读 / 单遍写 / exp 一次) ----
    if (div4 && CV <= 256 * 4 && CV > 0) {
        constexpr int BLK = 256;
        constexpr int MAXV4 = 4;
        dim3 grid(R);
        OsmReg r{"V3 fused online + reg-resident", "fp32", R, C, bytes, BLK,
                 (const void*)online_softmax_v3_fused<BLK, MAXV4>, BLK / 32 * 8,
                 "最优: 读一遍/写一遍/exp 一次"};
        r.owner = bufs;
        r.launch = [=] {
            online_softmax_v3_fused<BLK, MAXV4><<<grid, BLK, BLK / 32 * 8>>>(dX, dY, R, C);
        };
        r.check = [c = make_osm_check(dY, R, C, hRef, "v3")] { return c(); };
        commit_osm(std::move(r));
    }

    // ---- V4 每 warp 一行 (attention 内层循环策略) ----
    if (div4 && CV <= 32 * 4 && CV > 0) {
        constexpr int MAXV4 = 4;
        const int BLK = 128;
        const int warps = BLK / 32;
        dim3 grid((R + warps - 1) / warps);
        OsmReg r{"V4 warp/row online + reg cache", "fp32", R, C, bytes, BLK,
                 (const void*)online_softmax_v4_warp<MAXV4>, 0, "无 block 归约/无同步"};
        r.owner = bufs;
        r.launch = [=] { online_softmax_v4_warp<MAXV4><<<grid, BLK>>>(dX, dY, R, C); };
        r.check = [c = make_osm_check(dY, R, C, hRef, "v4")] { return c(); };
        commit_osm(std::move(r));
    }
}

inline void register_online_softmax_tests(const std::vector<int>& sizes) {
    for (int R : sizes) {
        register_online_softmax_shape(R, 64);
        register_online_softmax_shape(R, 128);
    }
}

}  // namespace oplib