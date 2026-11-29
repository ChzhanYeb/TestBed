// ============================================================================
//  oplib/softmax/test_softmax.cu
//  Softmax 的注册入口: 各版本 kernel + 正确性校验 + 性能测量
//  ---------------------------------------------------------------------------
//  校验口径:
//    * 参考实现 = CPU 双精度 (与 ATen 的 SoftMaxFloat 语义一致, 见 common/reference.h)
//    * 允许误差 = 3*eps_f32 + tol_extra
//    * 额外检查: 每行概率和 ≈ 1, 且无 NaN/Inf  (softmax 的结构性不变量)
//  性能口径:
//    * 访存密集: 有效字节 = 读 R*C*4 + 写 R*C*4, 用于计算 %BWacv
// ============================================================================
#pragma once
#include "../common/test_harness.cuh"
#include "../common/resource.cuh"
#include "../common/reference.h"
#include "../common/cast.cuh"
#include "softmax_op.cuh"
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace oplib {

struct SmReg {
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

inline void commit_sm(SmReg&& r) {
    TestCase tc;
    tc.op = "Softmax";
    tc.version = r.version;
    tc.dtype = r.dtype;
    tc.shape = Shape::mk2(r.R, r.C);
    tc.note = r.note;
    tc.block_threads = r.block_threads;
    tc.smem_bytes = r.smem_bytes;
    tc.fn_ptr = r.fn_ptr;
    tc.owner = r.owner;
    // softmax 是单读单写的流式算子: 不 flush L2, 也不算力受限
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
    // 冷启动兜底: 见 common/test_harness.cuh 中的说明
    tc.check = [chk = r.check, launch = r.launch, ea, er](const void*) -> bool {
        //  先真正跑一遍 kernel 再校验。校验阶段在计时之前, 输出缓冲里还是
        //  零初始化值 (或上一次用例的残留), 直接 chk() 会读到脏数据。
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

// ---------------------------------------------------------------------------
//  通用校验器: 与 CPU 双精度参考对比 + 行和检查
// ---------------------------------------------------------------------------
//  fp32 归约误差界: 单次舍入 1.2e-7, 归约树深度 ~log2(C), 再留 3x 余量。
inline double iter_err_tol(int C) {
    return 3.0 * 1.2e-7 * (1.0 + std::log2((double)C + 1.0));
}

inline std::function<bool()> make_sm_check(const float* dY, int R, int C,
                                           const std::vector<float>& ref, double tol_extra,
                                           const char* tag) {
    return [dY, R, C, ref, tol_extra, tag]() -> bool {
        std::vector<float> got((size_t)R * C);
        if (cudaMemcpy(got.data(), dY, (size_t)R * C * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        double max_abs = 0.0, max_rel = 0.0, worst_rowsum_err = 0.0;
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
            worst_rowsum_err = std::max(worst_rowsum_err, std::fabs(rowsum - 1.0));
        }
        //  容差模型: fp32 单位舍入 1.2e-7; 每行要做 O(C) 次加法/exp, 误差按
        //  log2(C) 量级累积; value 在 [0,1] 且行和恰为 1, 所以绝对误差直接用
        //  这个界。实测 V0 (3 趟 global, 每行 3 次归约) 在 C=32768 时
        //  max_abs ~ 1.2e-6, 用固定 3*eps 会误判为失败。
        const double tol = iter_err_tol(C) + tol_extra;
        const bool ok = (nan_cnt == 0) && (max_abs <= tol) && (worst_rowsum_err <= 1e-4);
        g_last_abs() = max_abs;
        g_last_rel() = max_rel;
        if (cfg().debug)
            fprintf(stderr,
                    "      [CHK-SM %-10s] max_abs=%-12.6g max_rel=%-12.6g nan=%zu "
                    "rowsum_err=%.3g tol=%.4g -> %s\n",
                    tag, max_abs, max_rel, nan_cnt, worst_rowsum_err, tol, ok ? "OK" : "FAIL");
        return ok;
    };
}

// ---------------------------------------------------------------------------
//  fp16 校验: 设备上的 half 输出 -> host float, 再与 fp16 输入的参考对比
// ---------------------------------------------------------------------------
inline std::function<bool()> make_sm_check_h(const __half* dY, int R, int C,
                                             const std::vector<float>& ref, double tol_extra,
                                             const char* tag) {
    return [dY, R, C, ref, tol_extra, tag]() -> bool {
        std::vector<__half> got((size_t)R * C);
        if (cudaMemcpy(got.data(), dY, (size_t)R * C * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        double max_abs = 0.0, max_rel = 0.0, worst_rowsum_err = 0.0;
        size_t nan_cnt = 0;
        for (int i = 0; i < R; ++i) {
            double rowsum = 0.0;
            for (int j = 0; j < C; ++j) {
                const double g = (double)__half2float(got[(size_t)i * C + j]);
                const double r = ref[(size_t)i * C + j];
                if (std::isnan(g) || std::isinf(g)) { ++nan_cnt; continue; }
                rowsum += g;
                const double d = std::fabs(g - r);
                if (d > max_abs) max_abs = d;
                const double rel = d / (std::fabs(r) + 1e-12);
                if (rel > max_rel) max_rel = rel;
            }
            worst_rowsum_err = std::max(worst_rowsum_err, std::fabs(rowsum - 1.0));
        }
        const double tol = iter_err_tol(C) + tol_extra;
        const bool ok = (nan_cnt == 0) && (max_abs <= tol) && (worst_rowsum_err <= 5e-3);
        g_last_abs() = max_abs;
        g_last_rel() = max_rel;
        if (cfg().debug)
            fprintf(stderr,
                    "      [CHK-SM %-10s] max_abs=%-12.6g max_rel=%-12.6g nan=%zu "
                    "rowsum_err=%.3g tol=%.4g -> %s\n",
                    tag, max_abs, max_rel, nan_cnt, worst_rowsum_err, tol, ok ? "OK" : "FAIL");
        return ok;
    };
}

// ---------------------------------------------------------------------------
//  各版本注册
// ---------------------------------------------------------------------------
inline void register_softmax_tests(const std::vector<std::pair<int, int>>& shapes) {
    for (auto& rc : shapes) {
        const int R = rc.first, C = rc.second;

        std::vector<float> hX((size_t)R * C);
        std::vector<float> hRef((size_t)R * C, 0.f);
        {
            uint32_t seed = 12345u + (uint32_t)(R * 131 + C);
            auto nx = [&] {
                seed = seed * 1664525u + 1013904223u;
                return ((float)(seed >> 8) / (float)(1 << 24));
            };
            for (auto& v : hX) v = (nx() * 2.0f - 1.0f) * 4.0f;
            ref::softmax(hX.data(), hRef.data(), R, C);
        }

        auto bufs = make_buffers();
        float* dX = (float*)bufs->alloc((size_t)R * C * 4);
        float* dY = (float*)bufs->alloc((size_t)R * C * 4);
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), (size_t)R * C * 4, cudaMemcpyHostToDevice));

        const size_t bytes = (size_t)R * C * 4 * 2;
        const bool div4 = (C % 4) == 0;
        const int CV = C / 4;

        // ---- V0 朴素: 每线程一行, 3 趟 Global 往返 ----
        {
            const int BLK = 256;
            dim3 grid((R + BLK - 1) / BLK);
            SmReg r{"V0 naive (3-pass, 1 thread/row)", "fp32", R, C, bytes, BLK,
                    (const void*)softmax_v0_naive, 0, "每线程一行, 3 次 Global 往返"};
            r.owner = bufs;
            r.launch = [=] { softmax_v0_naive<<<grid, BLK>>>(dX, dY, R, C); };
            r.check = [c = make_sm_check(dY, R, C, hRef, 1e-6, "v0")] { return c(); };
            commit_sm(std::move(r));
        }

        // ---- V1 block/row + smem 归约 ----
        {
            constexpr int BLK = 256;
            dim3 grid(R);
            SmReg r{"V1 block/row + smem reduce", "fp32", R, C, bytes, BLK,
                    (const void*)softmax_v1_block_row<BLK>, BLK / 32 * 4, "1 读 + 1 写, exp 算 2 次"};
            r.owner = bufs;
            r.launch = [=] { softmax_v1_block_row<BLK><<<grid, BLK, BLK / 32 * 4>>>(dX, dY, R, C); };
            r.check = [c = make_sm_check(dY, R, C, hRef, 1e-6, "v1")] { return c(); };
            commit_sm(std::move(r));
        }

        // ---- V2 V1 + float4 ----
        if (div4) {
            constexpr int BLK = 256;
            dim3 grid(R);
            SmReg r{"V2 +float4 vectorized", "fp32", R, C, bytes, BLK,
                    (const void*)softmax_v2_vec4<BLK>, BLK / 32 * 4, "向量化访存, 指令数降为 1/4"};
            r.owner = bufs;
            r.launch = [=] { softmax_v2_vec4<BLK><<<grid, BLK, BLK / 32 * 4>>>(dX, dY, R, C); };
            r.check = [c = make_sm_check(dY, R, C, hRef, 1e-6, "v2")] { return c(); };
            commit_sm(std::move(r));
        }

        // ---- V3 V2 + 寄存器驻留 ----
        if (div4 && CV <= 256 * 4) {
            constexpr int BLK = 256;
            constexpr int MAXV4 = 4;
            dim3 grid(R);
            SmReg r{"V3 +register-resident (1 read)", "fp32", R, C, bytes, BLK,
                    (const void*)softmax_v3_reg_resident<BLK, MAXV4>, BLK / 32 * 4,
                    "输入只读一遍, exp 只算一次"};
            r.owner = bufs;
            r.launch = [=] {
                softmax_v3_reg_resident<BLK, MAXV4><<<grid, BLK, BLK / 32 * 4>>>(dX, dY, R, C);
            };
            r.check = [c = make_sm_check(dY, R, C, hRef, 1e-6, "v3")] { return c(); };
            commit_sm(std::move(r));
        }

        // ---- V4 每线程一行 + 寄存器驻留 (小 C) ----
        if (div4 && CV <= 16) {
            constexpr int MAXC4 = 16;
            const int BLK = 128;
            dim3 grid((R + BLK - 1) / BLK);
            SmReg r{"V4 1-thread/row + register cache", "fp32", R, C, bytes, BLK,
                    (const void*)softmax_v4_row_per_thread<MAXC4>, 0, "无 block 归约/无同步"};
            r.owner = bufs;
            r.launch = [=] { softmax_v4_row_per_thread<MAXC4><<<grid, BLK>>>(dX, dY, R, C); };
            r.check = [c = make_sm_check(dY, R, C, hRef, 1e-6, "v4")] { return c(); };
            commit_sm(std::move(r));
        }

        // ---- V5 online softmax (单遍求 max/sum) ----
        {
            constexpr int BLK = 256;
            dim3 grid(R);
            SmReg r{"V5 online (single-pass max/sum)", "fp32", R, C, bytes, BLK,
                    (const void*)softmax_v5_online<BLK>, BLK / 32 * 8, "边扫描边更新 (m, s)"};
            r.owner = bufs;
            r.launch = [=] { softmax_v5_online<BLK><<<grid, BLK, BLK / 32 * 8>>>(dX, dY, R, C); };
            r.check = [c = make_sm_check(dY, R, C, hRef, 1e-6, "v5")] { return c(); };
            commit_sm(std::move(r));
        }

        // ---- V6 online + 寄存器驻留 ----
        if (div4 && CV <= 256 * 4) {
            constexpr int BLK = 256;
            constexpr int MAXV4 = 4;
            dim3 grid(R);
            SmReg r{"V6 online + register-resident", "fp32", R, C, bytes, BLK,
                    (const void*)softmax_v6_reg_online<BLK, MAXV4>, BLK / 32 * 8,
                    "读一遍/写一遍/exp 一次"};
            r.owner = bufs;
            r.launch = [=] {
                softmax_v6_reg_online<BLK, MAXV4><<<grid, BLK, BLK / 32 * 8>>>(dX, dY, R, C);
            };
            r.check = [c = make_sm_check(dY, R, C, hRef, 1e-6, "v6")] { return c(); };
            commit_sm(std::move(r));
        }

        // ---- fp16 ----
        {
            __half* dXh = (__half*)bufs->alloc((size_t)R * C * 2);
            __half* dYh = (__half*)bufs->alloc((size_t)R * C * 2);
            f32_to_f16_kernel<<<(int)(((size_t)R * C + 255) / 256), 256>>>(dX, dXh, (size_t)R * C);
            std::vector<float> hRef16((size_t)R * C, 0.f);
            {
                std::vector<float> xh((size_t)R * C);
                CUDA_CHECK(cudaMemcpy(xh.data(), dXh, (size_t)R * C * 2, cudaMemcpyDeviceToHost));
                ref::softmax(xh.data(), hRef16.data(), R, C);
            }
            dim3 grid(R);
            SmReg r{"fp16 (2-pass, fp32 accum)", "fp16", R, C, (size_t)R * C * 2 * 2, 256,
                    (const void*)softmax_fp16_kernel, 256 / 32 * 4, "half 输入输出, 内部 fp32"};
            r.owner = bufs;
            r.launch = [=] { softmax_fp16_kernel<<<grid, 256, 256 / 32 * 4>>>(dXh, dYh, R, C); };
            r.check = [c = make_sm_check_h(dYh, R, C, hRef16, 4.0 * 9.8e-4, "fp16")] { return c(); };
            commit_sm(std::move(r));
        }
    }
}

}  // namespace oplib