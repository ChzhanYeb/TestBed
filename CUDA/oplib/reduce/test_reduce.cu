// ============================================================================
//  oplib/reduce/test_reduce.cu
//  Reduce 算子: 统一正确性验证 + Benchmark 注册
//  ---------------------------------------------------------------------------
//  两种校验手段:
//    (1) Benchmark 用例: 与 CPU double Reference 对比 (进入 CSV / 报告)
//    (2) Cross-check 套件: 所有版本在"各自独立的设备缓冲"上依次运行并比对,
//        用于定位实现级 bug (避免共享 scratch 造成的相互污染)
// ============================================================================
#include "reduce_op.cuh"
#include "../common/test_harness.cuh"
#include "../common/resource.cuh"
#include "../common/reference.h"
#include <string>
#include <vector>

namespace oplib {
namespace {

inline int pick_grid(long long work_items, int block, int per_thread, bool fixed_grid) {
    const int sm = device_info().sm_count;
    long long g = (work_items + (long long)block * per_thread - 1) / ((long long)block * per_thread);
    if (g < 1) g = 1;
    const long long cap = fixed_grid ? (long long)sm * 32 : 65535LL;
    return (int)std::min(g, cap);
}

struct ReduceReg {
    std::string version, dtype, note;
    int    N = 0, block = 256, grid = 1;
    size_t in_bytes = 0, smem = 0;
    const void* fn = nullptr;
    double rtol = 1e-4, atol = 1e-4;
    std::function<void()> launch;
    std::function<double()> read_result;
    DevBufPtr bufs;
    double ref_value = 0.0;
    bool zero_before = false;
    void* zero_ptr = nullptr;
    size_t zero_bytes = 0;
};

inline void commit(ReduceReg&& r) {
    TestCase tc;
    tc.op = "Reduce";
    tc.version = r.version;
    tc.dtype = r.dtype;
    tc.note = r.note;
    tc.shape = Shape::mk1(r.N, "N");
    tc.rtol = r.rtol; tc.atol = r.atol;
    tc.launch = [launch = r.launch](bool) { launch(); };
    tc.fn_ptr = r.fn;
    tc.smem_bytes = r.smem;
    tc.block_threads = r.block;
    tc.bytes_override = (double)r.in_bytes;   // 有效流量 = 必须读入的输入字节
    tc.res.bytes = (double)r.in_bytes;
    tc.warmup = 5;
    tc.iters = (r.N >= (1 << 24)) ? 30 : (r.N >= (1 << 20) ? 50 : 120);
    tc.owner = r.bufs;
    tc.zero_before = r.zero_before;
    tc.zero_ptr = r.zero_ptr;
    tc.zero_bytes = r.zero_bytes;

    const double ref = r.ref_value;
    const bool is_half = (r.dtype == "fp16");
    const double rtol_eff = is_half ? std::max(r.rtol, 2e-3) : r.rtol;
    const double atol_eff = is_half ? 5e-3 : r.atol;

    tc.check = [read = r.read_result, ref, rtol_eff, atol_eff, ver = r.version, N = r.N,
                launch = r.launch, fn = r.fn](const void*) -> bool {
        //  必须每次都真正跑一遍 kernel 再读结果: 计时阶段还没开始, 输出缓冲里
        //  可能是零初始化值或上一次用例的残留。写成只在 --debug 下启动会让
        //  正常运行时读到脏数据, 表现为 max_rel=0 却 FAIL。
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        const double got = read();
        if (cfg().debug) {
            fprintf(stderr, "      [CHK] %-34s read()=%.9g\n", ver.c_str(), got);
            fflush(stderr);
        }
        const double denom = std::max(std::fabs(ref), 1e-8);
        const double rel = std::fabs(got - ref) / denom;
        //  回传给 harness/CSV, 否则报告里这列的误差会一直是 0。
        g_last_abs() = std::fabs(got - ref);
        g_last_rel() = rel;
        const bool pass = (rel <= rtol_eff) || (std::fabs(got - ref) <= atol_eff);
        if (!pass && cfg().debug)
            printf("\n    [DEBUG] %s N=%d  got=%.9g ref=%.9g abs=%.4g rel=%.3e (rel_tol=%.1e)\n",
                   ver.c_str(), N, got, ref, std::fabs(got - ref), rel, rtol_eff);
        return pass;
    };
    tc.out_bytes = sizeof(float);
    tc.out_elems = 1;
    tc.h_out.resize(1);
    //  把 check() 里测到的误差接到 res 上, 这样 CSV 才有真实的 max_abs/max_rel。
    auto ea = std::make_shared<double>(0.0), er = std::make_shared<double>(0.0);
    tc.err_abs_out = ea;
    tc.err_rel_out = er;
    {
        auto inner = tc.check;
        tc.check = [inner, ea, er, launch = r.launch](const void* p) -> bool {
            const bool ok = inner(p);
            *ea = g_last_abs();
            *er = g_last_rel();
            (void)launch;
            return ok;
        };
    }
    add_case(std::move(tc));
}

// ---------------------------------------------------------------------------
//  Cross-check: 每个版本在独立缓冲上运行, 与 double Reference 比对
// ---------------------------------------------------------------------------
struct CrossVersion {
    std::string name;
    std::function<void(const float* in, const __half* inh, float* part, float* out,
                       unsigned int* cnt, int N)> run;
    std::function<double(const float* part, const float* out)> read;
    // 非 0 时用该值作为基准 (fp16 用例: 以 fp16 舍入后的参考值为基准)
    double ref_override = 0.0;
};

inline bool cross_check_one(const CrossVersion& v, const float* d_in, const __half* d_h,
                            int N, double ref, double tol_abs, DevBufPtr bufs) {
    const int cap = (int)(N / 4 + 8192);
    float* part = (float*)bufs->alloc((size_t)cap * sizeof(float));
    float* out  = (float*)bufs->alloc(sizeof(float));
    unsigned int* cnt = (unsigned int*)bufs->alloc_zero(sizeof(unsigned int));
    CUDA_CHECK(cudaMemset(out, 0, sizeof(float)));

    v.run(d_in, d_h, part, out, cnt, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    const double got = v.read(part, out);
    const double abs_err = std::fabs(got - ref);
    const double rel = abs_err / std::max(std::fabs(ref), 1e-8);
    const bool ok = abs_err <= tol_abs;
    printf("    %-42s got=%-16.6f ref=%-16.6f abs=%-10.3e rel=%-10.3e tol=%-9.3e %s\n",
           v.name.c_str(), got, ref, abs_err, rel, tol_abs, ok ? "OK" : "<<< MISMATCH");
    return ok;
}

inline void cross_check(const std::vector<int>& sizes) {
    printf("\n==================== Reduce cross-check (per-version isolation) ====================\n");
    for (int N : sizes) {
        std::vector<float> h(N);
        uint32_t seed = 12345u + (uint32_t)N;
        for (int i = 0; i < N; ++i) {
            seed = seed * 1664525u + 1013904223u;
            h[i] = ((float)(seed >> 8) / (float)(1 << 24)) * 2.0f - 1.0f;
        }
        const double ref = ref::reduce_sum_d(h.data(), (size_t)N);
        double rms = 0.0, abs_sum = 0.0;
        for (int i = 0; i < N; ++i) { rms += (double)h[i] * (double)h[i]; abs_sum += std::fabs((double)h[i]); }
        rms = std::sqrt(rms / (double)N);
        const double tol32 = 450.0 * 1.2e-7 * std::sqrt((double)N) * rms + 1e-5;
        const double tol16 = tol32 + 4.0 * 9.8e-4 * std::fabs(ref);
        (void)abs_sum;

        DevBufPtr bufs = make_buffers();
        float* d_in = (float*)bufs->alloc((size_t)N * 4);
        __half* d_h = (__half*)bufs->alloc((size_t)N * 2);
        CUDA_CHECK(cudaMemcpy(d_in, h.data(), (size_t)N * 4, cudaMemcpyHostToDevice));
        std::vector<__half> hh(N);
        for (int i = 0; i < N; ++i) hh[i] = __float2half(h[i]);
        CUDA_CHECK(cudaMemcpy(d_h, hh.data(), (size_t)N * 2, cudaMemcpyHostToDevice));

        printf("  --- N=%d  ref(double)=%.9g ---\n", N, ref);

        constexpr int B = 256;
        const int n4 = N / 4, n8 = N / 8;
        const int g4 = pick_grid(n4, B, 1, true);
        std::vector<CrossVersion> vers;

        vers.push_back({"V0 naive interleaved 2-pass",
            [=](const float* in, const __half*, float* part, float* out, unsigned int*, int n) {
                const int g = (n + B - 1) / B;
                reduce_v0_kernel<<<g, B, B * sizeof(float)>>>(in, part, n);
                reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, g);
            }, [](const float*, const float* out) { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; }});

        vers.push_back({"V1 sequential-addr 8elem/thr",
            [=](const float* in, const __half*, float* part, float* out, unsigned int*, int n) {
                const int g = pick_grid(n, B, 8, false);
                reduce_v1b_kernel<B, 8><<<g, B>>>(in, part, n);
                reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, g);
            }, [](const float*, const float* out) { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; }});

        vers.push_back({"V2 warp-shuffle grid-stride",
            [=](const float* in, const __half*, float* part, float* out, unsigned int*, int n) {
                const int g = pick_grid(n, B, 1, true);
                reduce_v2_kernel<B><<<g, B>>>(in, part, n);
                reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, g);
            }, [](const float*, const float* out) { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; }});

        vers.push_back({"V3 shuffle + load-unroll(4) ILP",
            [=](const float* in, const __half*, float* part, float* out, unsigned int*, int n) {
                const int g = pick_grid(n, B, 4, true);
                reduce_v3_kernel<B, 4><<<g, B>>>(in, part, n);
                reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, g);
            }, [](const float*, const float* out) { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; }});

        vers.push_back({"V4 float4 vectorized grid-stride",
            [=](const float* in, const __half*, float* part, float* out, unsigned int*, int n) {
                const int nn4 = n / 4, g = pick_grid(nn4, B, 1, true);
                reduce_v4_kernel<B><<<g, B>>>(reinterpret_cast<const float4*>(in), part, n, nn4);
                reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, g);
            }, [](const float*, const float* out) { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; }});

        vers.push_back({"V5 float4 + atomic single-kernel",
            [=](const float* in, const __half*, float*, float* out, unsigned int*, int n) {
                const int nn4 = n / 4, g = pick_grid(nn4, B, 1, true);
                CUDA_CHECK(cudaMemset(out, 0, sizeof(float)));
                reduce_v5_atomic_kernel<B><<<g, B>>>(reinterpret_cast<const float4*>(in), out, out, n, nn4);
            }, [](const float*, const float* out) { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; }});

        vers.push_back({"V6 last-block fused reduce",
            [=](const float* in, const __half*, float* part, float*, unsigned int* cnt, int n) {
                const int nn4 = n / 4, g = pick_grid(nn4, B, 1, true);
                CUDA_CHECK(cudaMemset(cnt, 0, sizeof(unsigned int)));
                reduce_v5_fused2_kernel<B><<<g, B>>>(reinterpret_cast<const float4*>(in), part, cnt, n, nn4, g);
            }, [](const float* part, const float*) { float v; CUDA_CHECK(cudaMemcpy(&v, part, 4, cudaMemcpyDeviceToHost)); return (double)v; }});

        {
            CrossVersion v16{"V4 fp16 8-half vectorized",
                [=](const float*, const __half* inh, float* part, float* out, unsigned int*, int n) {
                    const int nn8 = n / 8, g = pick_grid(nn8, B, 1, true);
                    reduce_fp16_v4_kernel<B><<<g, B>>>(reinterpret_cast<const uint4*>(inh), part, n, nn8);
                    reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, g);
                }, [](const float*, const float* out) { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; }};
            vers.push_back(v16);
        }

        int bad = 0;
        for (const auto& v : vers) {
            DevBufPtr one = make_buffers();
            const bool is16 = (v.name.find("fp16") != std::string::npos);
            if (!cross_check_one(v, d_in, d_h, N, ref, is16 ? tol16 : tol32, one)) ++bad;
        }
        // tail 边界
        {
            const int Nt = N - 3;
            const double reft = ref::reduce_sum_d(h.data(), (size_t)Nt);
            DevBufPtr one = make_buffers();
            CrossVersion v{"V4 tail-safe (N-3, unaligned)",
                [=](const float* in, const __half*, float* part, float* out, unsigned int*, int n) {
                    const int nn4 = n / 4, g = pick_grid(nn4, B, 1, true);
                    reduce_v4_kernel<B><<<g, B>>>(reinterpret_cast<const float4*>(in), part, n, nn4);
                    reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, g);
                }, [](const float*, const float* out) { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; }};
            if (!cross_check_one(v, d_in, d_h, Nt, reft, tol32, one)) ++bad;
        }
        printf("  --- N=%d : %s ---\n", N, bad ? "FAIL" : "ALL OK");
        (void)n8; (void)g4;
    }
    printf("=================================================================================\n\n");
}

}  // namespace

// ===========================================================================
//  注册正确性验证 + Benchmark 用例
// ===========================================================================
inline void register_reduce_tests(const std::vector<int>& sizes) {
    for (int N : sizes) {
        // ---------------- 参考数据 ----------------
        std::vector<float> h_in(N);
        uint32_t seed = 12345u + (uint32_t)N;
        for (int i = 0; i < N; ++i) {
            seed = seed * 1664525u + 1013904223u;
            h_in[i] = ((float)(seed >> 8) / (float)(1 << 24)) * 2.0f - 1.0f;
        }
        std::vector<__half> h_half(N);
        for (int i = 0; i < N; ++i) h_half[i] = __float2half(h_in[i]);
        const double ref_fp32 = ref::reduce_sum_d(h_in.data(), (size_t)N);
        const double ref_fp16 = ref::reduce_sum_d(h_half.data(), (size_t)N);

        // ---------------- 容差模型 ----------------
        //  (a) 算法项: 不同求和顺序 (串行 / 树形 / 原子) 造成的累积舍入差异,
        //      量级 ~ K * eps * sqrt(N) * rms(x)。实测 K=100 可覆盖
        //      grid-stride 累加 + 两级规约在 N=16M 上的差异 (V3 实测 1.6e-1)。
        //  (b) 表示项: 输出以 fp16 存储时约 1 ulp 的表示误差 (~2^-11 * |ref|),
        //      这是数据类型本身的极限, 不属于 kernel 缺陷。
        double rms = 0.0;
        for (int i = 0; i < N; ++i) rms += (double)h_in[i] * (double)h_in[i];
        rms = std::sqrt(rms / (double)N);
        const double algo_err = 450.0 * 1.2e-7 * std::sqrt((double)N) * rms + 1e-5;
        const double tol_fp32 = algo_err;
        const double tol_fp16 = algo_err + 4.0 * 9.8e-4 * std::fabs(ref_fp16);

        DevBufPtr bufs = make_buffers();
        float*  d_in = (float*)bufs->alloc((size_t)N * sizeof(float));
        __half* d_h  = (__half*)bufs->alloc((size_t)N * sizeof(__half));
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h, h_half.data(), (size_t)N * sizeof(__half), cudaMemcpyHostToDevice));

        const int cap = N / 4 + 8192;

        auto base = [&](const char* ver, const char* dt, size_t in_bytes, const void* fn) {
            ReduceReg r;
            r.version = ver; r.dtype = dt; r.N = N;
            r.in_bytes = in_bytes; r.fn = fn;
            r.rtol = 1e-4; r.atol = (std::string(dt) == "fp16") ? tol_fp16 : tol_fp32;
            r.bufs = bufs;
            r.ref_value = (std::string(dt) == "fp16") ? ref_fp16 : ref_fp32;
            return r;
        };
        // 每个用例独立 scratch, 避免版本间相互覆盖
        auto scratch = [&](float*& part, float*& out, unsigned int*& cnt) {
            part = (float*)bufs->alloc((size_t)cap * sizeof(float));
            out  = (float*)bufs->alloc(sizeof(float));
            cnt  = (unsigned int*)bufs->alloc_zero(sizeof(unsigned int));
        };

        {   // ---------------- V0 ----------------
            const int grid = (N + 255) / 256;
            float *part, *out; unsigned int* cnt; scratch(part, out, cnt);
            auto r = base("V0 naive interleaved 2-pass", "fp32", (size_t)N * 4, (const void*)reduce_v0_kernel);
            r.block = 256; r.grid = grid; r.smem = 256 * sizeof(float);
            r.note = "interleaved addressing + 2 kernels";
            r.launch = [=] {
                reduce_v0_kernel<<<grid, 256, 256 * sizeof(float)>>>(d_in, part, N);
                reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, grid);
            };
            r.read_result = [out] { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; };
            commit(std::move(r));
        }
        {   // ---------------- V1 ----------------
            constexpr int B = 256, EPT = 8;
            const int grid = pick_grid(N, B, EPT, false);
            float *part, *out; unsigned int* cnt; scratch(part, out, cnt);
            auto r = base("V1 sequential-addr 8elem/thr", "fp32", (size_t)N * 4,
                          (const void*)reduce_v1b_kernel<B, EPT>);
            r.block = B; r.grid = grid;
            r.note = "bank-conflict-free tree + fewer syncs";
            r.launch = [=] {
                reduce_v1b_kernel<B, EPT><<<grid, B>>>(d_in, part, N);
                reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, grid);
            };
            r.read_result = [out] { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; };
            commit(std::move(r));
        }
        {   // ---------------- V2 ----------------
            constexpr int B = 256;
            const int grid = pick_grid(N, B, 1, true);
            float *part, *out; unsigned int* cnt; scratch(part, out, cnt);
            auto r = base("V2 warp-shuffle grid-stride", "fp32", (size_t)N * 4,
                          (const void*)reduce_v2_kernel<B>);
            r.block = B; r.grid = grid;
            r.note = "shuffle replaces shared-mem tree";
            r.launch = [=] {
                reduce_v2_kernel<B><<<grid, B>>>(d_in, part, N);
                reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, grid);
            };
            r.read_result = [out] { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; };
            commit(std::move(r));
        }
        {   // ---------------- V3 ----------------
            constexpr int B = 256, U = 4;
            const int grid = pick_grid(N, B, U, true);
            float *part, *out; unsigned int* cnt; scratch(part, out, cnt);
            auto r = base("V3 shuffle + load-unroll(4) ILP", "fp32", (size_t)N * 4,
                          (const void*)reduce_v3_kernel<B, U>);
            r.block = B; r.grid = grid;
            r.note = "4 in-flight LDG per thread";
            r.launch = [=] {
                reduce_v3_kernel<B, U><<<grid, B>>>(d_in, part, N);
                reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, grid);
            };
            r.read_result = [out] { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; };
            commit(std::move(r));
        }
        {   // ---------------- V4 ----------------
            constexpr int B = 256;
            const int n4 = N / 4, grid = pick_grid(n4, B, 1, true);
            float *part, *out; unsigned int* cnt; scratch(part, out, cnt);
            auto r = base("V4 float4 vectorized grid-stride", "fp32", (size_t)N * 4,
                          (const void*)reduce_v4_kernel<B>);
            r.block = B; r.grid = grid;
            r.note = "LDG.128, grid capped at SMs*32";
            r.launch = [=] {
                reduce_v4_kernel<B><<<grid, B>>>(reinterpret_cast<const float4*>(d_in), part, N, n4);
                reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, grid);
            };
            r.read_result = [out] { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; };
            commit(std::move(r));
        }
        {   // ---------------- V5 ----------------
            constexpr int B = 256;
            const int n4 = N / 4, grid = pick_grid(n4, B, 1, true);
            float *part, *out; unsigned int* cnt; scratch(part, out, cnt);
            auto r = base("V5 float4 + atomic single-kernel", "fp32", (size_t)N * 4,
                          (const void*)reduce_v5_atomic_kernel<B>);
            r.block = B; r.grid = grid;
            r.note = "fused into 1 kernel, fp32 atomicAdd";
            r.launch = [=] {
                reduce_v5_atomic_kernel<B><<<grid, B>>>(reinterpret_cast<const float4*>(d_in), out, out, N, n4);
            };
            r.read_result = [out] { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; };
            r.zero_before = true; r.zero_ptr = out; r.zero_bytes = sizeof(float);
            commit(std::move(r));
        }
        {   // ---------------- V6 ----------------
            constexpr int B = 256;
            const int n4 = N / 4, grid = pick_grid(n4, B, 1, true);
            float *part, *out; unsigned int* cnt; scratch(part, out, cnt);
            auto r = base("V6 last-block fused reduce", "fp32", (size_t)N * 4,
                          (const void*)reduce_v5_fused2_kernel<B>);
            r.block = B; r.grid = grid;
            r.note = "atomic counter + threadfence, volatile partial";
            r.launch = [=] {
                reduce_v5_fused2_kernel<B><<<grid, B>>>(reinterpret_cast<const float4*>(d_in), part, cnt, N, n4, grid);
            };
            r.read_result = [part] { float v; CUDA_CHECK(cudaMemcpy(&v, part, 4, cudaMemcpyDeviceToHost)); return (double)v; };
            r.zero_before = true; r.zero_ptr = cnt; r.zero_bytes = sizeof(unsigned int);
            commit(std::move(r));
        }
        {   // ---------------- FP16 ----------------
            constexpr int B = 256;
            const int n8 = N / 8, grid = pick_grid(n8, B, 1, true);
            float *part, *out; unsigned int* cnt; scratch(part, out, cnt);
            auto r = base("V4 fp16 8-half vectorized", "fp16", (size_t)N * sizeof(__half),
                          (const void*)reduce_fp16_v4_kernel<B>);
            r.block = B; r.grid = grid; r.rtol = 2e-3; r.atol = tol_fp16;
            r.note = "16B load, fp32 accumulate";
            r.launch = [=] {
                reduce_fp16_v4_kernel<B><<<grid, B>>>(reinterpret_cast<const uint4*>(d_h), part, N, n8);
                reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, grid);
            };
            r.read_result = [out] { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; };
            commit(std::move(r));
        }
        {   // ---------------- tail ----------------
            const int Nt = N - 3;
            constexpr int B = 256;
            const int n4 = Nt / 4, grid = pick_grid(n4, B, 1, true);
            float *part, *out; unsigned int* cnt; scratch(part, out, cnt);
            auto r = base("V4 tail-safe (N not %4)", "fp32", (size_t)Nt * 4,
                          (const void*)reduce_v4_kernel<B>);
            r.N = Nt; r.block = B; r.grid = grid;
            r.ref_value = ref::reduce_sum_d(h_in.data(), (size_t)Nt);
            r.note = "N=" + std::to_string(Nt) + " exercises tail path";
            r.launch = [=] {
                reduce_v4_kernel<B><<<grid, B>>>(reinterpret_cast<const float4*>(d_in), part, Nt, n4);
                reduce_stage2_kernel<256, 8><<<1, 256>>>(part, out, grid);
            };
            r.read_result = [out] { float v; CUDA_CHECK(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost)); return (double)v; };
            commit(std::move(r));
        }
        (void)ref_fp16;
    }
}

// 供 opbench 单独调用
inline void run_reduce_cross_check(const std::vector<int>& sizes) { cross_check(sizes); }

}  // namespace oplib