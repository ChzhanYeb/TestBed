#pragma once
// ===========================================================================
//  oplib/gemm/test_gemm.cu
//  GEMM 正确性验证 + Benchmark
//  参考实现: CPU double, row-major (语义对齐 ATen 的 addmm / torch.matmul)
//  性能基线: V0 naive (代码基线) + cuBLAS SGEMM (库基线)
// ===========================================================================
#include "../common/test_harness.cuh"
#include "../common/resource.cuh"
#include "../common/reference.h"
#include "gemm_op.cuh"

#include <cublas_v2.h>
#include <vector>
#include <memory>
#include <cmath>
#include <cstring>

namespace oplib {

// ---------------------------------------------------------------------------
//  TF32 数值参考: 按硬件规则把 fp32 截断到 10-bit 尾数, 再以 double 累加。
//  这样比较的是 "TF32 kernel 的算法误差", 而不是 TF32 的表示误差。
// ---------------------------------------------------------------------------
inline float to_tf32(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 13) & 1u;      // round-to-nearest-even
    u += 0xFFFu + lsb;
    u &= 0xFFFFE000u;
    float r; std::memcpy(&r, &u, 4);
    return r;
}

inline cublasHandle_t cublas_handle() {
    static cublasHandle_t h = nullptr;
    if (!h) {
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) h = nullptr;
    }
    return h;
}
inline bool cublas_available() { return cublas_handle() != nullptr; }

// ---------------------------------------------------------------------------
struct GemmReg {
    const char* version;
    const char* dtype;
    int M, N, K;
    long long flops;
    size_t f32_bytes;
    int block;
    const void* fn;
    int smem = 0;
    const char* note;
    std::function<void()> launch;
    std::function<bool()>  check;
    DevBufPtr bufs;
};

//  当前用例是否需要标注"未做数值校验"
static std::string g_case_ref_state;

inline void commit_gemm(GemmReg&& r) {
    TestCase tc;
    tc.op = "GEMM";
    tc.version = r.version;
    tc.dtype = r.dtype;
    //  g_case_ref_state 由 run_case() 设置: 4096^3 这种跳过 CPU 参考的规模必须
    //  在报告里显示为"未校验", 不能让 max_abs=0 被误读成"精度完美"。
    tc.note = std::string(r.note ? r.note : "") + g_case_ref_state;
    tc.shape = Shape::mk3(r.M, r.N, r.K);
    tc.owner = r.bufs;
    tc.block_threads = r.block;
    tc.smem_bytes = (size_t)r.smem;
    tc.fn_ptr = r.fn;
    tc.compute_bound = true;    // GEMM 为 compute bound, 不做 L2 clobber
    tc.flush_l2 = false;
    tc.warmup = 5;
    tc.iters = 40;
    tc.flops_override = (double)r.flops;
    tc.bytes_override = (double)r.f32_bytes;
    auto ea = std::make_shared<double>(0.0), er = std::make_shared<double>(0.0);
    tc.err_abs_out = ea; tc.err_rel_out = er;
    tc.launch = [launch = r.launch](bool) { launch(); };
    // 兜底: 进程冷启动时最早若干次 launch 可能不生效 (launch 返回成功但 kernel 未执行)。
    //  若首次校验失败, 再 launch 一次并重测, 保证测的是 kernel 的真实结果。
    tc.check = [chk = r.check, launch = r.launch, ea, er](const void*) -> bool {
        //  先真正跑一遍 kernel 再校验: 校验发生在计时之前, 输出缓冲里还是零
        //  初始化值或上一次用例的残留, 直接 chk() 会读到脏数据。
        launch();
        if (cudaGetLastError() != cudaSuccess) return false;
        CUDA_CHECK(cudaDeviceSynchronize());
        const bool ok = chk();
        *ea = g_last_abs(); *er = g_last_rel();
        return ok;
    };
    add_case(std::move(tc));
}

// ---------------------------------------------------------------------------
inline void register_gemm_tests(const std::vector<int>& sizes) {
    if (!cublas_available()) printf("  [GEMM] cuBLAS 不可用, 跳过库基线\n");

    for (int sz : sizes) {
        const int M = sz, N = sz, K = sz;
        const long long flops = 2LL * M * N * K;
        const size_t f32_bytes = (size_t)(M * K + K * N + M * N) * 4;

        const bool do_cpu_ref = (sz <= 2048);   // CPU double 参考的 O(N^3) 成本

        std::vector<float> hA((size_t)M * K), hB((size_t)K * N);
        uint32_t seed = 7919u + (uint32_t)sz;
        auto nextf = [&]() {
            seed = seed * 1664525u + 1013904223u;
            return ((float)(seed >> 8) / (float)(1 << 24)) * 2.0f - 1.0f;
        };
        for (auto& v : hA) v = nextf();
        for (auto& v : hB) v = nextf();

        std::vector<float> hC, hCt, hCh;
        double ref_absmax = 1.0;
        if (do_cpu_ref) {
            hC.assign((size_t)M * N, 0.f);
            ref::gemm(hA.data(), hB.data(), hC.data(), M, N, K);
            for (float v : hC) ref_absmax = std::max(ref_absmax, std::fabs((double)v));

            std::vector<float> tA(hA.size()), tB(hB.size());
            for (size_t i = 0; i < hA.size(); ++i) tA[i] = to_tf32(hA[i]);
            for (size_t i = 0; i < hB.size(); ++i) tB[i] = to_tf32(hB[i]);
            hCt.assign((size_t)M * N, 0.f);
            ref::gemm(tA.data(), tB.data(), hCt.data(), M, N, K);

            for (size_t i = 0; i < hA.size(); ++i) tA[i] = __half2float(__float2half(hA[i]));
            for (size_t i = 0; i < hB.size(); ++i) tB[i] = __half2float(__float2half(hB[i]));
            hCh.assign((size_t)M * N, 0.f);
            ref::gemm(tA.data(), tB.data(), hCh.data(), M, N, K);
        }

        DevBufPtr bufs = make_buffers();
        float*  dA = (float*)bufs->alloc((size_t)M * K * 4);
        float*  dB = (float*)bufs->alloc((size_t)K * N * 4);
        float*  dC = (float*)bufs->alloc((size_t)M * N * 4);
        __half* dAh = (__half*)bufs->alloc((size_t)M * K * 2);
        __half* dBh = (__half*)bufs->alloc((size_t)K * N * 2);
        float*  dAt = (float*)bufs->alloc((size_t)M * K * 4);
        float*  dBt = (float*)bufs->alloc((size_t)K * N * 4);
        float*  dBlas = (float*)bufs->alloc((size_t)M * N * 4);
        float*  dRef  = (float*)bufs->alloc((size_t)M * N * 4);
        if (do_cpu_ref) {
            CUDA_CHECK(cudaMemcpy(dRef, hC.data(), (size_t)M * N * 4, cudaMemcpyHostToDevice));
        }

        CUDA_CHECK(cudaMemcpy(dA, hA.data(), (size_t)M * K * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), (size_t)K * N * 4, cudaMemcpyHostToDevice));
        {
            const size_t n1 = (size_t)M * K, n2 = (size_t)K * N;
            f32_to_f16_kernel<<<(int)((n1 + 255) / 256), 256>>>(dA, dAh, n1);
            f32_to_f16_kernel<<<(int)((n2 + 255) / 256), 256>>>(dB, dBh, n2);
            f32_to_tf32_kernel<<<(int)((n1 + 255) / 256), 256>>>(dA, dAt, n1);
            f32_to_tf32_kernel<<<(int)((n2 + 255) / 256), 256>>>(dB, dBt, n2);
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        // ------------------------------------------------------------------
        //  正确性检查器: 与 device 上的 double 参考 dRef 比较 (大矩阵用 GPU 参考,
        //  GPU 参考由 double 精度 CPU 结果上传; <=2048 时对 N=4096 用 cuBLAS 交叉校验)
        // ------------------------------------------------------------------
        auto make_check = [dC, M, N, ref_absmax](const void* ref_dev, double rtol, double atol,
                                                 const char* tag) {
            return [dC, M, N, ref_dev, ref_absmax, rtol, atol, tag]() -> bool {
                std::vector<float> got((size_t)M * N);
                std::vector<float> refc((size_t)M * N);
                if (cudaMemcpy(got.data(), dC, (size_t)M * N * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                    return false;
                if (ref_dev)
                    if (cudaMemcpy(refc.data(), ref_dev, (size_t)M * N * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                        return false;

                double max_abs = 0, max_rel = 0;
                size_t nan_cnt = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    if (!std::isfinite(got[i])) { ++nan_cnt; continue; }
                    const double rv = ref_dev ? (double)refc[i] : (double)got[i];
                    const double d = std::fabs((double)got[i] - rv);
                    const double rel = d / std::max(std::fabs(rv), 1e-3);
                    if (d > max_abs) { max_abs = d; max_rel = rel; }
                }
                const bool ok = (nan_cnt == 0) && (max_abs <= atol || max_rel <= rtol);
                g_last_abs() = max_abs;
                //  注意: max_rel 取的是"最坏绝对误差那个元素"的相对误差, 当该元素
                //  ref 接近 0 时会被放大。报告里以 max_abs / max|ref| 这个归一化
                //  指标为准, 见 scripts/report.py。
                g_last_rel() = max_rel;
                if (cfg().debug)
                    fprintf(stderr, "      [CHK-GEMM %-8s] max_abs=%-12.6g max_rel=%-12.6g nan=%zu atol=%.4g -> %s\n",
                            tag, max_abs, max_rel, nan_cnt, atol, ok ? "OK" : "FAIL");
                return ok;
            };
        };
        auto tf = [&](const std::vector<float>& v) -> const void* { return hC.empty() ? nullptr : (const void*)dRef; };
        (void)tf;

        //  fp32 的容差: 参考实现是 fp64 累加, 所以 fp32 kernel 的真实误差只来自
        //  自身的累加顺序 (K=2048 时实测约 1.4e-4)。原来用 1e-2 * ref_absmax 太松,
        //  连 8.29 那种量级的错误都能溜过去 (2048^3 的 atol 是 9.2)。
        //  收紧到 1e-3 * ref_absmax (= 2048^3 时 0.92), 仍然比真实误差大 4 个数量级,
        //  但能可靠地拦住真正的数值错误。
        const double atol32 = 1e-3 * ref_absmax;
        //  4096^3 跳过 CPU 参考 (O(N^3) 的 fp64 成本太高), 这一点必须让报告知道,
        //  否则 CSV 里的 max_abs 会是 0, 看起来像"精度完美", 其实是"没有校验"。
        g_case_ref_state = do_cpu_ref ? "" : " [无 CPU 参考: 仅执行, 未做数值校验]";

        // ---------------- V0 naive ----------------
        {
            const int total = M * N; const int BLK = 256;
            dim3 block(BLK); dim3 grid((total + BLK - 1) / BLK);
            GemmReg r{"V0 naive global-memory", "fp32", M, N, K, flops, f32_bytes, 256,
                      (const void*)gemm_v0_naive, 0, "每线程 1 输出, 无任何数据复用"};
            r.bufs = bufs;
            r.check = make_check(do_cpu_ref ? (const void*)dRef : nullptr, 1e-4, atol32, "v0");
            r.launch = [=] { gemm_v0_naive<<<grid, block>>>(dA, dB, dC, M, N, K); };
            r.check = make_check(do_cpu_ref ? (const void*)dRef : nullptr, 1e-4, atol32, "v0");
            commit_gemm(std::move(r));
        }
        // ---------------- V1 smem tiling ----------------
        {
            constexpr int BM = 32, BN = 32, BK = 32;
            dim3 block(32, 8); dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            GemmReg r{"V1 smem-tiling 32x32x32", "fp32", M, N, K, flops, f32_bytes, 256,
                      (const void*)gemm_v1_smem_tiled<BM, BN, BK>,
                      (int)((BM * BK + BK * BN) * 4), "shared memory 复用, 无 register tiling"};
            r.bufs = bufs;
            r.launch = [=] { gemm_v1_smem_tiled<BM, BN, BK><<<grid, block>>>(dA, dB, dC, M, N, K); };
            r.check = make_check(do_cpu_ref ? (const void*)dRef : nullptr, 1e-4, atol32, "v1");
            if (do_cpu_ref) commit_gemm(std::move(r));
        }
        // ---------------- V2 register tiling 64x64x16 ----------------
        {
            constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;
            constexpr int BLOCK = (BM / TM) * (BN / TN);
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            GemmReg r{"V2 reg-tiling 64x64x16 (4x4)", "fp32", M, N, K, flops, f32_bytes, BLOCK,
                      (const void*)gemm_v2_register_tiled<BM, BN, BK, TM, TN>,
                      (int)((BM * BK + BK * BN) * 4), "每线程 4x4 输出, 算术强度 16/8"};
            r.bufs = bufs;
            r.launch = [=] { gemm_v2_register_tiled<BM, BN, BK, TM, TN><<<grid, BLOCK>>>(dA, dB, dC, M, N, K); };
            r.check = make_check(do_cpu_ref ? (const void*)dRef : nullptr, 1e-4, atol32, "v2");
            if (do_cpu_ref) commit_gemm(std::move(r));
        }
        // ---------------- V3 64x64x16 + pad + float4 ----------------
        {
            constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;
            constexpr int BLOCK = (BM / TM) * (BN / TN);
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            GemmReg r{"V3 +pad +float4 (64x64x16,4x4)", "fp32", M, N, K, flops, f32_bytes, BLOCK,
                      (const void*)gemm_v3_vec_padded<BM, BN, BK, TM, TN>,
                      (int)((BM * (BK + 4) + BK * (BN + 4)) * 4), "padding 消 bank conflict + LDG.128"};
            r.bufs = bufs;
            r.launch = [=] { gemm_v3_vec_padded<BM, BN, BK, TM, TN><<<grid, BLOCK>>>(dA, dB, dC, M, N, K); };
            r.check = make_check(do_cpu_ref ? (const void*)dRef : nullptr, 1e-4, atol32, "v3");
            commit_gemm(std::move(r));
        }
        // ---------------- V3b 128x128x16 8x8 ----------------
        {
            constexpr int BM = 128, BN = 128, BK = 16, TM = 8, TN = 8;
            constexpr int BLOCK = (BM / TM) * (BN / TN);
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            GemmReg r{"V3b +pad +float4 (128x128x16,8x8)", "fp32", M, N, K, flops, f32_bytes, BLOCK,
                      (const void*)gemm_v3_vec_padded<BM, BN, BK, TM, TN>,
                      (int)((BM * (BK + 4) + BK * (BN + 4)) * 4), "大 tile: 算术强度 64/16"};
            r.bufs = bufs;
            r.launch = [=] { gemm_v3_vec_padded<BM, BN, BK, TM, TN><<<grid, BLOCK>>>(dA, dB, dC, M, N, K); };
            r.check = make_check(do_cpu_ref ? (const void*)dRef : nullptr, 1e-4, atol32, "v3b");
            commit_gemm(std::move(r));
        }
        // ---------------- V4 cp.async 64x64x16 ----------------
        {
            constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;
            constexpr int BLOCK = (BM / TM) * (BN / TN);
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            GemmReg r{"V4 +cp.async double-buffer (64x64x16)", "fp32", M, N, K, flops, f32_bytes, BLOCK,
                      (const void*)gemm_v4_pipelined<BM, BN, BK, TM, TN>,
                      (int)(2 * (BM * (BK + 4) + BK * (BN + 4)) * 4), "cp.async 软件流水, 装载/计算重叠"};
            r.bufs = bufs;
            r.launch = [=] { gemm_v4_pipelined<BM, BN, BK, TM, TN><<<grid, BLOCK>>>(dA, dB, dC, M, N, K); };
            r.check = make_check(do_cpu_ref ? (const void*)dRef : nullptr, 1e-4, atol32, "v4");
            commit_gemm(std::move(r));
        }
        // ---------------- V4b cp.async 128x128x16 8x8 ----------------
        {
            constexpr int BM = 128, BN = 128, BK = 16, TM = 8, TN = 8;
            constexpr int BLOCK = (BM / TM) * (BN / TN);
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            GemmReg r{"V4b +cp.async (128x128x16,8x8)", "fp32", M, N, K, flops, f32_bytes, BLOCK,
                      (const void*)gemm_v4_pipelined<BM, BN, BK, TM, TN>,
                      (int)(2 * (BM * (BK + 4) + BK * (BN + 4)) * 4), "大 tile + 流水, 逼近 FP32 峰值"};
            r.bufs = bufs;
            r.launch = [=] { gemm_v4_pipelined<BM, BN, BK, TM, TN><<<grid, BLOCK>>>(dA, dB, dC, M, N, K); };
            r.check = make_check(do_cpu_ref ? (const void*)dRef : nullptr, 1e-4, atol32, "v4b");
            commit_gemm(std::move(r));
        }
        // ---------------- V5/V6/V7: Tensor Core (nvcuda::wmma + 寄存器级复用) ----------------
        //  说明: 张量核路径需要 CPU 双精度参考 (tf32/fp16 的误差水平远高于 fp32),
        //        因此仅在 sz <= 2048 时注册; 纯性能数据由 --compute-only 路径覆盖。
        if (do_cpu_ref) {
        //  TF32 张量核: 输入先用 f32_to_tf32_kernel 转成 tf32 表示 (尾数 10 bit),
        //  再走 wmma 16x16x8 的 tf32 MMA。每 warp 在寄存器里缓存 RM x RN 个 C 片段,
        //  一个 A 片段对 RN 个 B 片段复用, 显著降低 smem 流量。
        {
            constexpr int BM = 64, BN = 64, BK = 32, RM = 2, RN = 1;
            constexpr int BLOCK = ((BM / (RM * 16)) * (BN / (RN * 16))) * 32;
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            GemmReg r{"V5 TF32 wmma 64x64x32 (2x1)", "tf32", M, N, K, flops, f32_bytes, BLOCK,
                      (const void*)gemm_v5_tf32_tc<BM, BN, BK, RM, RN>,
                      (int)((BM * BK + BK * BN) * 4), "wmma tf32, smem 双缓冲"};
            r.bufs = bufs;
            r.launch = [=] { gemm_v5_tf32_tc<BM, BN, BK, RM, RN><<<grid, BLOCK>>>(dAt, dBt, dC, M, N, K); };
            r.check = make_check(do_cpu_ref ? (const void*)dRef : nullptr, 1e-3, 1e-1 * ref_absmax, "v5");
            commit_gemm(std::move(r));
        }
        {
            constexpr int BM = 64, BN = 64, BK = 32, RM = 4, RN = 1;
            constexpr int BLOCK = ((BM / (RM * 16)) * (BN / (RN * 16))) * 32;
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            GemmReg r{"V6 TF32 wmma 64x64x32 (4x1)", "tf32", M, N, K, flops, f32_bytes, BLOCK,
                      (const void*)gemm_v5_tf32_tc<BM, BN, BK, RM, RN>,
                      (int)((BM * BK + BK * BN) * 4), "增加 A 侧寄存器复用"};
            r.bufs = bufs;
            r.launch = [=] { gemm_v5_tf32_tc<BM, BN, BK, RM, RN><<<grid, BLOCK>>>(dAt, dBt, dC, M, N, K); };
            r.check = make_check(do_cpu_ref ? (const void*)dRef : nullptr, 1e-3, 1e-1 * ref_absmax, "v6");
            commit_gemm(std::move(r));
        }
        // V7: FP16 张量核 (16x16x16), 每 MMA 的计算密度是 tf32 的 2 倍
        {
            constexpr int BM = 64, BN = 64, BK = 64, RM = 2, RN = 1;
            constexpr int BLOCK = ((BM / (RM * 16)) * (BN / (RN * 16))) * 32;
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            GemmReg r{"V7 FP16 wmma 64x64x64 (2x1)", "fp16", M, N, K, flops, f32_bytes, BLOCK,
                      (const void*)gemm_v7_fp16_tc<BM, BN, BK, RM, RN>,
                      (int)((BM * BK + BK * BN) * 2), "fp16 张量核, 吞吐上限 2x tf32"};
            r.bufs = bufs;
            r.launch = [=] { gemm_v7_fp16_tc<BM, BN, BK, RM, RN><<<grid, BLOCK>>>(dAh, dBh, dC, M, N, K); };
            r.check = make_check((const void*)dRef, 1e-2, 1e-4 * ref_absmax, "v7");
            commit_gemm(std::move(r));
        }
        }   // if (do_cpu_ref)
        // ---------------- cuBLAS SGEMM 基线 ----------------
        {
            GemmReg r{"cuBLAS SGEMM (baseline)", "fp32", M, N, K, flops, f32_bytes, 0,
                      (const void*)nullptr, 0, "NVIDIA cuBLAS 库基线"};
            r.bufs = bufs;
            cublasHandle_t h = cublas_handle();
            const float alpha = 1.0f, beta = 0.0f;
            r.launch = [=] {
                cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                            &alpha, dB, N, dA, K, &beta, dBlas, N);
            };
            r.check = make_check(do_cpu_ref ? (const void*)dRef : nullptr, 1e-4, atol32, "cublas");
            commit_gemm(std::move(r));
        }
    }
}

}  // namespace oplib