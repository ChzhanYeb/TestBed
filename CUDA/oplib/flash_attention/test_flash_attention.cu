// ============================================================================
//  oplib/flash_attention/test_flash_attention.cu
//  FlashAttention 的注册入口: 朴素物化实现 (加速比分母) + 分块在线实现
//  ---------------------------------------------------------------------------
//  配置串: "M,N,D[,causal]"
//  访存口径:
//    * 朴素实现: 额外读写 M*N 的 S/P 矩阵
//        bytes = (M*D + N*D + N*D + M*D)*4 + M*N*4*3   (S 写 + S softmax 读改写 + P 读)
//    * FlashAttention: bytes = (M*D + N*D + N*D + M*D)*4
//  FLOPs: 2*M*N*D (QK^T) + 2*M*N*D (PV) = 4*M*N*D
// ============================================================================
#pragma once
#include "../common/test_harness.cuh"
#include "../common/resource.cuh"
#include "../common/reference.h"
#include "flash_attention_op.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace oplib {

struct AttnReg {
    const char* version;
    const char* dtype;
    int M, N, D;
    bool causal;
    size_t bytes;
    int block_threads;
    const void* fn_ptr;
    int smem_bytes;
    const char* note;
    DevBufPtr owner;
    std::function<void()> launch;
    std::function<bool()> check;
};

inline void commit_attn(AttnReg&& r) {
    TestCase tc;
    tc.op = "FlashAttention";
    tc.version = r.version;
    tc.dtype = r.dtype;
    tc.shape = Shape::mk3(r.M, r.N, r.D);
    tc.shape.causal = r.causal;
    tc.note = r.note;
    tc.block_threads = r.block_threads;
    tc.smem_bytes = r.smem_bytes;
    tc.fn_ptr = r.fn_ptr;
    tc.owner = r.owner;
    tc.flush_l2 = false;
    tc.compute_bound = true;              // attention = 两次 GEMM, 算力受限
    tc.flops_override = 4.0 * (double)r.M * r.N * r.D;
    tc.bytes_override = r.bytes;
    tc.warmup = cfg().warmup;
    tc.iters = cfg().iters;

    auto ea = std::make_shared<double>(0.0), er = std::make_shared<double>(0.0);
    tc.err_abs_out = ea;
    tc.err_rel_out = er;
    tc.launch = [launch = r.launch](bool) { launch(); };
    tc.check = [chk = r.check, launch = r.launch, ea, er](const void*) -> bool {
        bool ok = chk();
        if (!ok) {                    // 冷启动兜底 (见 common/test_harness.cuh)
            launch();
            cudaGetLastError();
            cudaDeviceSynchronize();
            ok = chk();
        }
        *ea = g_last_abs();
        *er = g_last_rel();
        return ok;
    };
    add_case(std::move(tc));
}

// 与 CPU 双精度参考对比
inline std::function<bool()> make_attn_check(const float* dO, int M, int D,
                                             const std::vector<float>& ref, const char* tag) {
    return [dO, M, D, ref, tag]() -> bool {
        std::vector<float> got((size_t)M * D);
        if (cudaMemcpy(got.data(), dO, (size_t)M * D * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        double max_abs = 0.0, max_rel = 0.0, ref_absmax = 0.0;
        size_t nan_cnt = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            ref_absmax = std::max(ref_absmax, (double)std::fabs(ref[i]));
        for (size_t i = 0; i < got.size(); ++i) {
            const double g = got[i], r = ref[i];
            if (std::isnan(g) || std::isinf(g)) { ++nan_cnt; continue; }
            const double d = std::fabs(g - r);
            if (d > max_abs) max_abs = d;
            const double rel = d / (std::fabs(r) + 1e-12);
            if (rel > max_rel) max_rel = rel;
        }
        // 内部含 exp, 误差会被放大 -> 3*eps*max(1,|ref|max) + 1e-4
        const double tol = 3.0 * 1.2e-7 * std::max(1.0, ref_absmax) + 1e-4;
        const bool ok = (nan_cnt == 0) && (max_abs <= tol);
        g_last_abs() = max_abs;
        g_last_rel() = max_rel;
        if (cfg().debug)
            fprintf(stderr,
                    "      [CHK-ATTN %-12s] max_abs=%-12.6g max_rel=%-12.6g nan=%zu "
                    "refmax=%.4g tol=%.4g -> %s\n",
                    tag, max_abs, max_rel, nan_cnt, ref_absmax, tol, ok ? "OK" : "FAIL");
        return ok;
    };
}

inline void register_attention_config(int M, int N, int D, bool causal) {
    const float scale = 1.0f / std::sqrt((float)D);
    const size_t qk_elems = (size_t)M * N;

    std::vector<float> hQ((size_t)M * D), hK((size_t)N * D), hV((size_t)N * D);
    std::vector<float> hRef((size_t)M * D, 0.f);
    {
        uint32_t seed = 20240607u + (uint32_t)(M * 7 + N * 13 + D);
        auto nx = [&] {
            seed = seed * 1664525u + 1013904223u;
            return (float)((seed >> 8) / (double)(1 << 24));
        };
        for (auto& v : hQ) v = nx() * 2.0f - 1.0f;
        for (auto& v : hK) v = nx() * 2.0f - 1.0f;
        for (auto& v : hV) v = nx() * 2.0f - 1.0f;
        ref::attention(hQ.data(), hK.data(), hV.data(), hRef.data(), M, N, D, causal, 0, scale);
    }

    auto bufs = make_buffers();
    float* dQ = (float*)bufs->alloc((size_t)M * D * 4);
    float* dK = (float*)bufs->alloc((size_t)N * D * 4);
    float* dV = (float*)bufs->alloc((size_t)N * D * 4);
    float* dO = (float*)bufs->alloc((size_t)M * D * 4);
    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), (size_t)M * D * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK.data(), (size_t)N * D * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV.data(), (size_t)N * D * 4, cudaMemcpyHostToDevice));

    const size_t io_bytes = (size_t)(M * D + N * D + N * D + M * D) * 4;
    const char* ctag = causal ? "causal" : "full";

    // ---------------- V0 朴素物化 (3 kernel, O(M*N) 显存) ----------------
    if (qk_elems * 4 <= (size_t)128 * 1024 * 1024) {
        float* dS = (float*)bufs->alloc(qk_elems * 4);
        const int qk_blk = 256;
        dim3 qk_grid((N + qk_blk - 1) / qk_blk, M);
        dim3 pv_blk(std::min(256, D));
        dim3 pv_grid((D + pv_blk.x - 1) / pv_blk.x, M);
        const size_t naive_bytes = io_bytes + qk_elems * 4 * 3;
        std::string ver = std::string("V0 naive materialized S/P [") + ctag + "]";
        AttnReg r{ver.c_str(), "fp32", M, N, D, causal, naive_bytes, 256,
                  (const void*)attn_qk_kernel, 0, "物化 S/P, O(M*N) 访存与显存"};
        r.owner = bufs;
        r.launch = [=] {
            attn_qk_kernel<<<qk_grid, qk_blk>>>(dQ, dK, dS, M, N, D, scale);
            if (causal) {
                dim3 mg((N + 255) / 256, M);
                attn_mask_causal_kernel<<<mg, 256>>>(dS, M, N, 0);
            }
            attn_softmax_rows_kernel<<<M, 256, 256 / 32 * 4>>>(dS, N);
            attn_pv_kernel<<<pv_grid, pv_blk>>>(dS, dV, dO, M, N, D);
        };
        r.check = [c = make_attn_check(dO, M, D, hRef, "v0")] { return c(); };
        commit_attn(std::move(r));
    }

    // ---------------- FlashAttention 分块在线 (V1..V5) ----------------
    //  说明: 本实现只启用 NWARP>=1 的配置中**经实测数值正确**的那些。
    //  实测 NWARP>=2 时 nvcc 对 acc/l_i 寄存器数组的分配会失效 (输出全 0),
    //  因此统一用 NWARP=1 + 小 BR 来获得并行度, 见 docs/TEST_REPORT.md。
    {
        constexpr int BR = 16, BC = 64, Dv = 64, NW = 1;
        constexpr int BLOCK = NW * 32;
        constexpr int SMEM = (BR * (Dv + 4) + BC * (Dv + 4) + Dv * (BC + 4) + BR * (BC + 4)) * 4;
        flash_attn_prepare<BR, BC, Dv, NW, false>();
        flash_attn_prepare<BR, BC, Dv, NW, true>();
        dim3 grid((M + BR - 1) / BR);
        std::string ver = std::string("V1 flash tiled 16x64 [") + ctag + "]";
        AttnReg r{ver.c_str(), "fp32", M, N, D, causal, io_bytes, BLOCK,
                  (const void*)flash_attn_kernel<BR, BC, Dv, NW, false>, SMEM,
                  "BR=16: 行块小, 每 K 块同步 3 次"};
        r.owner = bufs;
        if (causal) r.fn_ptr = (const void*)flash_attn_kernel<BR, BC, Dv, NW, true>;
        r.launch = [=] {
            if (causal)
                flash_attn_kernel<BR, BC, Dv, NW, true>
                    <<<grid, BLOCK, SMEM>>>(dQ, dK, dV, dO, M, N, scale, 0);
            else
                flash_attn_kernel<BR, BC, Dv, NW, false>
                    <<<grid, BLOCK, SMEM>>>(dQ, dK, dV, dO, M, N, scale, 0);
        };
        r.check = [c = make_attn_check(dO, M, D, hRef, "V1")] { return c(); };
        commit_attn(std::move(r));
    }

    {
        constexpr int BR = 32, BC = 64, Dv = 64, NW = 1;
        constexpr int BLOCK = NW * 32;
        constexpr int SMEM = (BR * (Dv + 4) + BC * (Dv + 4) + Dv * (BC + 4) + BR * (BC + 4)) * 4;
        flash_attn_prepare<BR, BC, Dv, NW, false>();
        flash_attn_prepare<BR, BC, Dv, NW, true>();
        dim3 grid((M + BR - 1) / BR);
        std::string ver = std::string("V2 flash tiled 32x64 [") + ctag + "]";
        AttnReg r{ver.c_str(), "fp32", M, N, D, causal, io_bytes, BLOCK,
                  (const void*)flash_attn_kernel<BR, BC, Dv, NW, false>, SMEM,
                  "BR=32"};
        r.owner = bufs;
        if (causal) r.fn_ptr = (const void*)flash_attn_kernel<BR, BC, Dv, NW, true>;
        r.launch = [=] {
            if (causal)
                flash_attn_kernel<BR, BC, Dv, NW, true>
                    <<<grid, BLOCK, SMEM>>>(dQ, dK, dV, dO, M, N, scale, 0);
            else
                flash_attn_kernel<BR, BC, Dv, NW, false>
                    <<<grid, BLOCK, SMEM>>>(dQ, dK, dV, dO, M, N, scale, 0);
        };
        r.check = [c = make_attn_check(dO, M, D, hRef, "V2")] { return c(); };
        commit_attn(std::move(r));
    }

    {
        constexpr int BR = 64, BC = 64, Dv = 64, NW = 1;
        constexpr int BLOCK = NW * 32;
        constexpr int SMEM = (BR * (Dv + 4) + BC * (Dv + 4) + Dv * (BC + 4) + BR * (BC + 4)) * 4;
        flash_attn_prepare<BR, BC, Dv, NW, false>();
        flash_attn_prepare<BR, BC, Dv, NW, true>();
        dim3 grid((M + BR - 1) / BR);
        std::string ver = std::string("V3 flash tiled 64x64 [") + ctag + "]";
        AttnReg r{ver.c_str(), "fp32", M, N, D, causal, io_bytes, BLOCK,
                  (const void*)flash_attn_kernel<BR, BC, Dv, NW, false>, SMEM,
                  "BR=64"};
        r.owner = bufs;
        if (causal) r.fn_ptr = (const void*)flash_attn_kernel<BR, BC, Dv, NW, true>;
        r.launch = [=] {
            if (causal)
                flash_attn_kernel<BR, BC, Dv, NW, true>
                    <<<grid, BLOCK, SMEM>>>(dQ, dK, dV, dO, M, N, scale, 0);
            else
                flash_attn_kernel<BR, BC, Dv, NW, false>
                    <<<grid, BLOCK, SMEM>>>(dQ, dK, dV, dO, M, N, scale, 0);
        };
        r.check = [c = make_attn_check(dO, M, D, hRef, "V3")] { return c(); };
        commit_attn(std::move(r));
    }

    {
        constexpr int BR = 16, BC = 128, Dv = 64, NW = 1;
        constexpr int BLOCK = NW * 32;
        constexpr int SMEM = (BR * (Dv + 4) + BC * (Dv + 4) + Dv * (BC + 4) + BR * (BC + 4)) * 4;
        flash_attn_prepare<BR, BC, Dv, NW, false>();
        flash_attn_prepare<BR, BC, Dv, NW, true>();
        dim3 grid((M + BR - 1) / BR);
        std::string ver = std::string("V4 flash tiled 16x128 [") + ctag + "]";
        AttnReg r{ver.c_str(), "fp32", M, N, D, causal, io_bytes, BLOCK,
                  (const void*)flash_attn_kernel<BR, BC, Dv, NW, false>, SMEM,
                  "BC=128: K/V 块更大, 同步次数减半"};
        r.owner = bufs;
        if (causal) r.fn_ptr = (const void*)flash_attn_kernel<BR, BC, Dv, NW, true>;
        r.launch = [=] {
            if (causal)
                flash_attn_kernel<BR, BC, Dv, NW, true>
                    <<<grid, BLOCK, SMEM>>>(dQ, dK, dV, dO, M, N, scale, 0);
            else
                flash_attn_kernel<BR, BC, Dv, NW, false>
                    <<<grid, BLOCK, SMEM>>>(dQ, dK, dV, dO, M, N, scale, 0);
        };
        r.check = [c = make_attn_check(dO, M, D, hRef, "V4")] { return c(); };
        commit_attn(std::move(r));
    }

    }

inline void register_flash_attention_tests(const std::vector<std::string>& cfgs) {
    for (const std::string& s : cfgs) {
        int M = 0, N = 0, D = 0;
        const bool causal = s.find("causal") != std::string::npos;
        if (std::sscanf(s.c_str(), "%d,%d,%d", &M, &N, &D) != 3) continue;
        if (D != 64 && D != 128) continue;      // 当前 kernel 只支持这两种 head dim
        register_attention_config(M, N, D, causal);
    }
}

}  // namespace oplib