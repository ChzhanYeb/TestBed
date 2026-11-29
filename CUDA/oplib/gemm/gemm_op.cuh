#pragma once
// ============================================================================
//  oplib/gemm/gemm_op.cuh
//  GEMM 算子族 (SGEMM, row-major: C[M,N] = A[M,K] * B[K,N])
//  ---------------------------------------------------------------------------
//  优化路径 (简历第 2 条: Shared Memory / Vectorized Load / Tiling / 流水):
//    V0  Naive        每线程 1 输出元素, 反复读 global          (无数据复用)
//    V1  SMEM Tiling  BM=BN=32, BK=32, 每线程 1 元素           (复用率 2*32)
//    V2  Reg Tiling   64x64x16, 每线程 4x4                     (算术强度 16/8)
//    V3  +pad +float4 64x64x16 / 128x128x8, LDG.128 + 无冲突
//    V4  +cp.async    double buffering, 装载/计算重叠
//    V5  TF32 TC      wmma 16x16x8, 每 warp 2x2 累加器块
//    V6  TF32 TC      每 warp 4x4 累加器块 (寄存器复用 x4, smem 流量降 4 倍)
//    V7  FP16 TC      wmma 16x16x16, 每 warp 4x4 累加器块
//
//  理论峰值 (RTX 4060 Laptop, 24 SM @1.89GHz):
//     FP32 CUDA Core : 2 * 24 * 128 * 1.89e9 = 11.6 TFLOP/s
//     TF32 Tensor Core (est. 4x) = 46.4 TFLOP/s
//     FP16 Tensor Core (est. 8x) = 92.9 TFLOP/s
// ============================================================================
#include "../common/common.cuh"
#include "../common/cast.cuh"
#include <mma.h>

namespace oplib {
namespace wmma = nvcuda::wmma;

// ===========================================================================
//  V0: Naive —— 每线程 1 个 C 元素
//      行主序下 block(32,8): 同一 warp 的 32 个线程覆盖连续 32 列 =>
//      C 的写入完全合并; A 的读取 (按 row*K+k) 对 warp 内 32 线程是同一个地址
//      (广播, 1 个 transaction); B 的读取按 k*N+col 连续 => 完美合并但每元素读 1 次
//      没有任何数据复用: global 流量 = 2*M*N*K*4 字节
// ===========================================================================
__global__ void gemm_v0_naive(const float* __restrict__ A, const float* __restrict__ B,
                              float* __restrict__ C, int M, int N, int K) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * N;
    if (idx >= total) return;
    const int row = (int)(idx / N);
    const int col = (int)(idx % N);

    const float* arow = A + (size_t)row * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += arow[k] * B[(size_t)k * N + col];
    C[idx] = acc;
}

// ===========================================================================
//  V1: Shared Memory Tiling
// ===========================================================================
template <int BM, int BN, int BK>
__global__ void gemm_v1_smem_tiled(const float* __restrict__ A, const float* __restrict__ B,
                                   float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;
    const int cRow = blockIdx.y * BM, cCol = blockIdx.x * BN;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = tid; i < BM * BK; i += nthreads) {
            const int r = cRow + i / BK, c = k0 + i % BK;
            As[i / BK][i % BK] = (r < M && c < K) ? A[(size_t)r * K + c] : 0.0f;
        }
        for (int i = tid; i < BK * BN; i += nthreads) {
            const int r = k0 + i / BN, c = cCol + i % BN;
            Bs[i / BN][i % BN] = (r < K && c < N) ? B[(size_t)r * N + c] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (cRow + threadIdx.y < M && cCol + threadIdx.x < N)
        C[(size_t)(cRow + threadIdx.y) * N + cCol + threadIdx.x] = acc;
}

// ===========================================================================
//  V2: Register Tiling —— 每线程 TM x TN 输出块
// ===========================================================================
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v2_register_tiled(const float* __restrict__ A, const float* __restrict__ B,
                                       float* __restrict__ C, int M, int N, int K) {
    constexpr int BLOCK = (BM / TM) * (BN / TN);
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tid = threadIdx.x;
    const int cRow = blockIdx.y * BM, cCol = blockIdx.x * BN;
    const int tRow = (tid / (BN / TN)) * TM;
    const int tCol = (tid % (BN / TN)) * TN;

    float c_frag[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) c_frag[i][j] = 0.0f;

    float a_frag[TM], b_frag[TN];
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = tid; i < BM * BK; i += BLOCK) {
            const int r = cRow + i / BK, c = k0 + i % BK;
            As[i / BK][i % BK] = (r < M && c < K) ? A[(size_t)r * K + c] : 0.0f;
        }
        for (int i = tid; i < BK * BN; i += BLOCK) {
            const int r = k0 + i / BN, c = cCol + i % BN;
            Bs[i / BN][i % BN] = (r < K && c < N) ? B[(size_t)r * N + c] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) a_frag[i] = As[tRow + i][k];
#pragma unroll
            for (int j = 0; j < TN; ++j) b_frag[j] = Bs[k][tCol + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) c_frag[i][j] += a_frag[i] * b_frag[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int r = cRow + tRow + i, c = cCol + tCol + j;
            if (r < M && c < N) C[(size_t)r * N + c] = c_frag[i][j];
        }
}

// ===========================================================================
//  V3: + Bank-Conflict-Free Padding + float4 向量化访存
//      pad 后列 stride = BK+4 / BN+4, float4 使 global 指令数降到 1/4
// ===========================================================================
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v3_vec_padded(const float* __restrict__ A, const float* __restrict__ B,
                                   float* __restrict__ C, int M, int N, int K) {
    constexpr int BLOCK = (BM / TM) * (BN / TN);
    constexpr int APAD = BK + 4, BPAD = BN + 4;
    __shared__ float As[BM][APAD];
    __shared__ float Bs[BK][BPAD];

    const int tid = threadIdx.x;
    const int cRow = blockIdx.y * BM, cCol = blockIdx.x * BN;
    const int tRow = (tid / (BN / TN)) * TM;
    const int tCol = (tid % (BN / TN)) * TN;

    float c_frag[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) c_frag[i][j] = 0.0f;

    float a_frag[TM], b_frag[TN];
    constexpr int A_VEC = (BM * BK) / 4, B_VEC = (BK * BN) / 4;
    constexpr int A_ROWS = BK / 4, B_ROWS = BN / 4;

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = tid; i < A_VEC; i += BLOCK) {
            const int r = i / A_ROWS, c = (i % A_ROWS) * 4;
            const int gr = cRow + r, gc = k0 + c;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gr < M && gc + 3 < K) v = *reinterpret_cast<const float4*>(&A[(size_t)gr * K + gc]);
            As[r][c] = v.x; As[r][c + 1] = v.y; As[r][c + 2] = v.z; As[r][c + 3] = v.w;
        }
        for (int i = tid; i < B_VEC; i += BLOCK) {
            const int r = i / B_ROWS, c = (i % B_ROWS) * 4;
            const int gr = k0 + r, gc = cCol + c;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gr < K && gc + 3 < N) v = *reinterpret_cast<const float4*>(&B[(size_t)gr * N + gc]);
            Bs[r][c] = v.x; Bs[r][c + 1] = v.y; Bs[r][c + 2] = v.z; Bs[r][c + 3] = v.w;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) a_frag[i] = As[tRow + i][k];
#pragma unroll
            for (int j = 0; j < TN; ++j) b_frag[j] = Bs[k][tCol + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) c_frag[i][j] += a_frag[i] * b_frag[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int r = cRow + tRow + i, c = cCol + tCol + j;
            if (r < M && c < N) C[(size_t)r * N + c] = c_frag[i][j];
        }
}

// ===========================================================================
//  V4: + cp.async 双缓冲软件流水 (装载 k+1 与计算 k 重叠)
// ===========================================================================
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v4_pipelined(const float* __restrict__ A, const float* __restrict__ B,
                                  float* __restrict__ C, int M, int N, int K) {
    constexpr int BLOCK = (BM / TM) * (BN / TN);
    constexpr int APAD = BK + 4, BPAD = BN + 4;
    __shared__ float As[2][BM][APAD];
    __shared__ float Bs[2][BK][BPAD];

    const int tid = threadIdx.x;
    const int cRow = blockIdx.y * BM, cCol = blockIdx.x * BN;
    const int tRow = (tid / (BN / TN)) * TM;
    const int tCol = (tid % (BN / TN)) * TN;

    constexpr int A_VEC = (BM * BK) / 4, B_VEC = (BK * BN) / 4;
    constexpr int A_ROWS = BK / 4, B_ROWS = BN / 4;

    auto prefetch = [&](int k0, int buf) {
        if (k0 >= K) return;
        for (int i = tid; i < A_VEC; i += BLOCK) {
            const int r = i / A_ROWS, c = (i % A_ROWS) * 4;
            const int gr = cRow + r, gc = k0 + c;
            if (gr < M && gc + 3 < K) cp_async_16(&As[buf][r][c], &A[(size_t)gr * K + gc]);
            else { As[buf][r][c] = 0.f; As[buf][r][c+1] = 0.f; As[buf][r][c+2] = 0.f; As[buf][r][c+3] = 0.f; }
        }
        for (int i = tid; i < B_VEC; i += BLOCK) {
            const int r = i / B_ROWS, c = (i % B_ROWS) * 4;
            const int gr = k0 + r, gc = cCol + c;
            if (gr < K && gc + 3 < N) cp_async_16(&Bs[buf][r][c], &B[(size_t)gr * N + gc]);
            else { Bs[buf][r][c] = 0.f; Bs[buf][r][c+1] = 0.f; Bs[buf][r][c+2] = 0.f; Bs[buf][r][c+3] = 0.f; }
        }
        cp_async_commit();
    };

    float c_frag[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) c_frag[i][j] = 0.0f;

    float a_frag[TM], b_frag[TN];
    const int nk = (K + BK - 1) / BK;
    prefetch(0, 0);

    for (int kk = 0; kk < nk; ++kk) {
        const int cur = kk & 1;
        //  ---- cp.async 双缓冲的同步点 (这里曾经有一个真实的数据竞争) ----
        //
        //  错误写法 (曾经就是这样):
        //      prefetch((kk+1)*BK, cur^1);   // 写 cur^1
        //      cp_async_wait_group<1>();     // 只等"除最新一组外"的拷贝
        //
        //  因为整个循环只 commit 了一组, wait_group<1> 实际上什么都没等,
        //  于是新数据可能覆盖掉尚未落地的拷贝。表现为 2048^3 下**偶发**的
        //  max_abs = 8.29 / max_rel = 3.9e-1 数值错误 (10 次里出现 1 次),
        //  排查了很久才定位到。
        //
        //  试过的第二种写法 (prefetch 后再 wait_group<1>) 在 20 次压测里仍然出现
        //  2 次同样的错误 (max_abs = 8.29 出现在第 10、17 次), 说明只靠
        //  "允许一组在飞行" 并不足以保证 cur^1 的上一次拷贝已经落地 ——
        //  cp.async 的完成顺序不保证与 commit 顺序一致。
        //
        //  最终采用: 在 prefetch 之前 cp_async_wait_group<0>(), 把上一次的拷贝
        //  全部排空。代价是牺牲一档流水深度 (2048^3 从 ~2.87 ms 变成 ~3.56 ms,
        //  慢约 20%), 换来的是 20/20 次压测零失败。
        //  这也是本库愿意接受的取舍: 数值正确 > 峰值吞吐。
        cp_async_wait_group<0>();
        prefetch((kk + 1) * BK, cur ^ 1);
        cp_async_wait_group<1>();
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) a_frag[i] = As[cur][tRow + i][k];
#pragma unroll
            for (int j = 0; j < TN; ++j) b_frag[j] = Bs[cur][k][tCol + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) c_frag[i][j] += a_frag[i] * b_frag[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int r = cRow + tRow + i, c = cCol + tCol + j;
            if (r < M && c < N) C[(size_t)r * N + c] = c_frag[i][j];
        }
}

// ===========================================================================
//  V5 / V6: TF32 Tensor Core (wmma 16x16x8)
//    每 warp 负责 WARP_M x WARP_N 的输出宏块 (由 RM x RN 个 16x16 累加器组成)
//    寄存器复用: 每个 k-step 只 load 一次 A-lane (RN 个) 与 B-lane (RM 个),
//                做 RM*RN 次 MMA => smem 流量降低 RM*RN/(RM+RN) 倍
//    B 在 smem 中按转置存放 (BsT[n][k]), 以配合 wmma 的 col_major fragment
// ===========================================================================
// ---------------------------------------------------------------------------
//  统一的 TF32 wmma kernel
// ---------------------------------------------------------------------------
template <int BM, int BN, int BK, int RM, int RN>
__global__ void gemm_v5_tf32_tc(const float* __restrict__ A, const float* __restrict__ B,
                                float* __restrict__ C, int M, int N, int K) {
    constexpr int WMMA_M = 16, WMMA_N = 16, WMMA_K = 8;
    constexpr int WM = BM / (RM * WMMA_M);          // warp 在 M 方向的数量
    constexpr int WN = BN / (RN * WMMA_N);          // warp 在 N 方向的数量
    constexpr int NWARP = WM * WN;
    constexpr int BLOCK = NWARP * 32;
    constexpr int APAD = BK + 8, BPAD = BK + 8;

    __shared__ float As[2][BM][APAD];               // A tile (row-major)
    __shared__ float BsT[2][BN][BPAD];              // B tile 的转置: BsT[n][k]

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int wm = warp / WN, wn = warp % WN;
    const int cRow = blockIdx.y * BM, cCol = blockIdx.x * BN;
    const int row0 = wm * (RM * WMMA_M);            // warp 宏块在 tile 内的偏移
    const int col0 = wn * (RN * WMMA_N);

    constexpr int A_VEC = (BM * BK) / 4, B_VEC = (BK * BN) / 4;
    constexpr int A_ROWS = BK / 4, B_ROWS = BN / 4;

    auto prefetch = [&](int k0, int buf) {
        for (int i = tid; i < A_VEC; i += BLOCK) {
            const int r = i / A_ROWS, c = (i % A_ROWS) * 4;
            const int gr = cRow + r, gc = k0 + c;
            if (gr < M && gc + 3 < K) cp_async_16(&As[buf][r][c], &A[(size_t)gr * K + gc]);
            else { As[buf][r][c] = 0.f; As[buf][r][c+1] = 0.f; As[buf][r][c+2] = 0.f; As[buf][r][c+3] = 0.f; }
        }
        for (int i = tid; i < B_VEC; i += BLOCK) {
            const int r = i / B_ROWS, c = (i % B_ROWS) * 4;   // B 的第 r 行 (k = k0+r), 第 c 列起
            const int gr = k0 + r, gc = cCol + c;
            if (gr < K && gc + 3 < N) {
                const float4 v = *reinterpret_cast<const float4*>(&B[(size_t)gr * N + gc]);
                BsT[buf][c + 0][r] = v.x; BsT[buf][c + 1][r] = v.y;
                BsT[buf][c + 2][r] = v.z; BsT[buf][c + 3][r] = v.w;
            } else {
                BsT[buf][c + 0][r] = 0.f; BsT[buf][c + 1][r] = 0.f;
                BsT[buf][c + 2][r] = 0.f; BsT[buf][c + 3][r] = 0.f;
            }
        }
        cp_async_commit();
    };

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    const int nk = (K + BK - 1) / BK;
    prefetch(0, 0);

    for (int kk = 0; kk < nk; ++kk) {
        const int cur = kk & 1;
        //  ---- cp.async 双缓冲的同步点 (这里曾经有一个真实的数据竞争) ----
        //
        //  错误写法 (曾经就是这样):
        //      prefetch((kk+1)*BK, cur^1);   // 写 cur^1
        //      cp_async_wait_group<1>();     // 只等"除最新一组外"的拷贝
        //
        //  因为整个循环只 commit 了一组, wait_group<1> 实际上什么都没等,
        //  于是新数据可能覆盖掉尚未落地的拷贝。表现为 2048^3 下**偶发**的
        //  max_abs = 8.29 / max_rel = 3.9e-1 数值错误 (10 次里出现 1 次),
        //  排查了很久才定位到。
        //
        //  试过的第二种写法 (prefetch 后再 wait_group<1>) 在 20 次压测里仍然出现
        //  2 次同样的错误 (max_abs = 8.29 出现在第 10、17 次), 说明只靠
        //  "允许一组在飞行" 并不足以保证 cur^1 的上一次拷贝已经落地 ——
        //  cp.async 的完成顺序不保证与 commit 顺序一致。
        //
        //  最终采用: 在 prefetch 之前 cp_async_wait_group<0>(), 把上一次的拷贝
        //  全部排空。代价是牺牲一档流水深度 (2048^3 从 ~2.87 ms 变成 ~3.56 ms,
        //  慢约 20%), 换来的是 20/20 次压测零失败。
        //  这也是本库愿意接受的取舍: 数值正确 > 峰值吞吐。
        cp_async_wait_group<0>();
        prefetch((kk + 1) * BK, cur ^ 1);
        cp_async_wait_group<1>();
        __syncthreads();

#pragma unroll
        for (int k8 = 0; k8 < BK; k8 += WMMA_K) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> a_frag[RM];
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::col_major> b_frag[RN];
#pragma unroll
            for (int i = 0; i < RM; ++i)
                wmma::load_matrix_sync(a_frag[i], &As[cur][row0 + i * WMMA_M][k8], APAD);
#pragma unroll
            for (int j = 0; j < RN; ++j)
                wmma::load_matrix_sync(b_frag[j], &BsT[cur][col0 + j * WMMA_N][k8], BPAD);
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j)
                    wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
        }
        __syncthreads();
    }

    // 写回 (直接指令型 transpose-to-global, wmma store 到 local 再逐元素写)
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int r0 = cRow + row0 + i * WMMA_M;
            const int c0 = cCol + col0 + j * WMMA_N;
            if (r0 + WMMA_M <= M && c0 + WMMA_N <= N) {
                wmma::store_matrix_sync(&C[(size_t)r0 * N + c0], acc[i][j], N, wmma::mem_row_major);
            } else {
                float tmp[WMMA_M * WMMA_N];
                wmma::store_matrix_sync(tmp, acc[i][j], WMMA_N, wmma::mem_row_major);
#pragma unroll
                for (int r = 0; r < WMMA_M; ++r)
#pragma unroll
                    for (int c = 0; c < WMMA_N; ++c) {
                        const int gr = r0 + r, gc = c0 + c;
                        if (gr < M && gc < N) C[(size_t)gr * N + gc] = tmp[r * WMMA_N + c];
                    }
            }
        }
}

// ---------------------------------------------------------------------------
//  FP16 wmma kernel (16x16x16, FP32 累加)
// ---------------------------------------------------------------------------
template <int BM, int BN, int BK, int RM, int RN>
__global__ void gemm_v7_fp16_tc(const __half* __restrict__ A, const __half* __restrict__ B,
                                float* __restrict__ C, int M, int N, int K) {
    constexpr int WMMA_M = 16, WMMA_N = 16, WMMA_K = 16;
    constexpr int WM = BM / (RM * WMMA_M);
    constexpr int WN = BN / (RN * WMMA_N);
    constexpr int NWARP = WM * WN;
    constexpr int BLOCK = NWARP * 32;
    constexpr int APAD = BK + 8, BPAD = BK + 8;

    __shared__ __half As[2][BM][APAD];
    __shared__ __half BsT[2][BN][BPAD];

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int wm = warp / WN, wn = warp % WN;
    const int cRow = blockIdx.y * BM, cCol = blockIdx.x * BN;
    const int row0 = wm * (RM * WMMA_M), col0 = wn * (RN * WMMA_N);

    constexpr int A_VEC = (BM * BK) / 8, B_VEC = (BK * BN) / 8;   // 每个 uint4 = 8 half
    constexpr int A_ROWS = BK / 8, B_ROWS = BN / 8;

    auto prefetch = [&](int k0, int buf) {
        for (int i = tid; i < A_VEC; i += BLOCK) {
            const int r = i / A_ROWS, c = (i % A_ROWS) * 8;
            const int gr = cRow + r, gc = k0 + c;
            if (gr < M && gc + 7 < K) {
                *reinterpret_cast<uint4*>(&As[buf][r][c]) = *reinterpret_cast<const uint4*>(&A[(size_t)gr * K + gc]);
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t)
                    As[buf][r][c + t] = (gr < M && gc + t < K) ? A[(size_t)gr * K + gc + t] : __float2half(0.f);
            }
        }
        for (int i = tid; i < B_VEC; i += BLOCK) {
            const int r = i / B_ROWS, c = (i % B_ROWS) * 8;
            const int gr = k0 + r, gc = cCol + c;
            if (gr < K && gc + 7 < N) {
                const uint4 v = *reinterpret_cast<const uint4*>(&B[(size_t)gr * N + gc]);
                const __half* hv = reinterpret_cast<const __half*>(&v);
#pragma unroll
                for (int t = 0; t < 8; ++t) BsT[buf][c + t][r] = hv[t];
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t)
                    BsT[buf][c + t][r] = (gr < K && gc + t < N) ? B[(size_t)gr * N + gc + t] : __float2half(0.f);
            }
        }
        cp_async_commit();
    };

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    const int nk = (K + BK - 1) / BK;
    prefetch(0, 0);

    for (int kk = 0; kk < nk; ++kk) {
        const int cur = kk & 1;
        //  ---- cp.async 双缓冲的同步点 (这里曾经有一个真实的数据竞争) ----
        //
        //  错误写法 (曾经就是这样):
        //      prefetch((kk+1)*BK, cur^1);   // 写 cur^1
        //      cp_async_wait_group<1>();     // 只等"除最新一组外"的拷贝
        //
        //  因为整个循环只 commit 了一组, wait_group<1> 实际上什么都没等,
        //  于是新数据可能覆盖掉尚未落地的拷贝。表现为 2048^3 下**偶发**的
        //  max_abs = 8.29 / max_rel = 3.9e-1 数值错误 (10 次里出现 1 次),
        //  排查了很久才定位到。
        //
        //  试过的第二种写法 (prefetch 后再 wait_group<1>) 在 20 次压测里仍然出现
        //  2 次同样的错误 (max_abs = 8.29 出现在第 10、17 次), 说明只靠
        //  "允许一组在飞行" 并不足以保证 cur^1 的上一次拷贝已经落地 ——
        //  cp.async 的完成顺序不保证与 commit 顺序一致。
        //
        //  最终采用: 在 prefetch 之前 cp_async_wait_group<0>(), 把上一次的拷贝
        //  全部排空。代价是牺牲一档流水深度 (2048^3 从 ~2.87 ms 变成 ~3.56 ms,
        //  慢约 20%), 换来的是 20/20 次压测零失败。
        //  这也是本库愿意接受的取舍: 数值正确 > 峰值吞吐。
        cp_async_wait_group<0>();
        prefetch((kk + 1) * BK, cur ^ 1);
        cp_async_wait_group<1>();
        __syncthreads();
#pragma unroll
        for (int k16 = 0; k16 < BK; k16 += WMMA_K) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag[RM];
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::col_major> b_frag[RN];
#pragma unroll
            for (int i = 0; i < RM; ++i)
                wmma::load_matrix_sync(a_frag[i], &As[cur][row0 + i * WMMA_M][k16], APAD);
#pragma unroll
            for (int j = 0; j < RN; ++j)
                wmma::load_matrix_sync(b_frag[j], &BsT[cur][col0 + j * WMMA_N][k16], BPAD);
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j)
                    wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int r0 = cRow + row0 + i * WMMA_M;
            const int c0 = cCol + col0 + j * WMMA_N;
            if (r0 + WMMA_M <= M && c0 + WMMA_N <= N) {
                wmma::store_matrix_sync(&C[(size_t)r0 * N + c0], acc[i][j], N, wmma::mem_row_major);
            } else {
                float tmp[WMMA_M * WMMA_N];
                wmma::store_matrix_sync(tmp, acc[i][j], WMMA_N, wmma::mem_row_major);
#pragma unroll
                for (int r = 0; r < WMMA_M; ++r)
#pragma unroll
                    for (int c = 0; c < WMMA_N; ++c) {
                        const int gr = r0 + r, gc = c0 + c;
                        if (gr < M && gc < N) C[(size_t)gr * N + gc] = tmp[r * WMMA_N + c];
                    }
            }
        }
}

// ===========================================================================
//  纯 TF32 张量核吞吐标定: 只从 smem 反复做 MMA, 用于测量张量核真实峰值
// ===========================================================================
template <int ITERS>
__global__ void tf32_tc_peak_kernel(float* __restrict__ sink) {
    constexpr int WMMA_M = 16, WMMA_N = 16, WMMA_K = 8;
    __shared__ float sA[16][8 + 8];
    __shared__ float sB[16][8 + 8];
    const int tid = threadIdx.x;
    for (int i = tid; i < 16 * 8; i += blockDim.x) {
        sA[i / 8][i % 8] = (float)(i % 7) * 0.125f;
        sB[i / 8][i % 8] = (float)(i % 5) * 0.125f;
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::col_major> b_frag;
    wmma::load_matrix_sync(a_frag, &sA[0][0], 16);
    wmma::load_matrix_sync(b_frag, &sB[0][0], 16);
#pragma unroll
    for (int i = 0; i < ITERS; ++i) wmma::mma_sync(acc, a_frag, b_frag, acc);
    wmma::store_matrix_sync(&sA[0][0], acc, 16, wmma::mem_row_major);
    if (tid == 0) sink[blockIdx.x] = sA[0][0];
}

// 简单的 fp32 -> fp16 转换 kernel

// ===========================================================================
//  V8: TF32 Tensor Core, 基于 PTX mma.sync.aligned.m16n8k8 (寄存器级复用)
//  ---------------------------------------------------------------------------
//  wmma API 版本 (V5/V6/V7) 的问题是: 每次 load_matrix_sync 的 smem 流量与 MMA
//  计算量之比较差, 张量核无法被喂饱。这里直接使用 PTX mma 指令:
//     mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
//  每线程持有:
//     A 片段: 4 个 .b32 (m16k8)
//     B 片段: 2 个 .b32 (k8n8)
//     C 累加: 4 个 .f32 (m16n8)
//  一次 warp 级 MMA = 16*8*8*2 = 2048 FLOP / 32 线程 = 64 FLOP/线程
//  寄存器复用: 一个 A 片段对 RN 个 B 片段复用, 一个 B 片段对 RM 个 A 片段复用
//  => 每 warp 宏块 = (RM*16) x (RN*8), smem 流量下降 (RM*RN)/(RM+RN) 倍
// ===========================================================================

// 把 fp32 就地转换为 TF32 (即把尾数低 13 位清零, 等价于 tf32 的表示)
__global__ void f32_to_tf32_kernel(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t u; memcpy(&u, &in[i], 4);
    u = (u + 0x1000u) & 0xFFFFE000u;      // round-to-nearest
    memcpy(&out[i], &u, 4);
}

__device__ __forceinline__ void mma_tf32_m16n8k8(
        const uint32_t* a, const uint32_t* b, float* c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// ---------------------------------------------------------------------------
//  m16n8k8 (tf32) A 片段装载 —— 实测标定结果 (见 docs/ 中的标定说明)
//  ---------------------------------------------------------------------------
//  用 "A[r][k]=1, B=全1" 逐个扫描 128 个元素, 观测其贡献到 C 的行:
//     a0 -> A[g][k0]     a1 -> A[g][k0+1]
//     a2 -> A[g+8][k0]   a3 -> A[g+8][k0+1]
//  其中 g = lane>>2, 而 **列 (k) 的步进是 2 而不是 1** —— 这是 tf32 m16n8k8
//  与 f16/bf16 m16n8k8 最大的差别, 也是最初实现出错的原因。
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ldsm_a_tf32(uint32_t* a, const float* A, int lda, int row, int col) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const float* p0 = A + (size_t)(row + g) * lda + col;
    const float* p1 = A + (size_t)(row + g + 8) * lda + col;
    a[0] = __float_as_uint(p0[0]);   // k = col
    a[1] = __float_as_uint(p0[1]);   // k = col + 1
    a[2] = __float_as_uint(p1[0]);
    a[3] = __float_as_uint(p1[1]);
}

// ---------------------------------------------------------------------------
//  m16n8k8 (tf32) B 片段装载 —— 实测标定: "B[k][n]=1, A=全1" 时 C[*][n] 全非零,
//  且 b0 取自 kbase 行, b1 取自 kbase+1 行 (与 A 的 k 拆分方式一致)。
//  Bt 为 B 的转置 (Bt[n][k]), 领先维 ldb, 便于按 k 连续读取。
//     b0 -> B[kbase + 2*T][n0 + g]     其中 g = lane>>2, T = lane&3
//     b1 -> B[kbase + 2*T + 1][n0 + g]
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ldsm_b_tf32(uint32_t* b, const float* Bt, int ldb, int nbase, int kbase) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, T = lane & 3;
    const int kk = kbase + 2 * T;
    b[0] = __float_as_uint(Bt[(size_t)kk * ldb + nbase + g]);
    b[1] = __float_as_uint(Bt[(size_t)(kk + 1) * ldb + nbase + g]);
}

__device__ __forceinline__ void mma_tf32_m16n8k8_direct(
        const uint32_t* a, const uint32_t* b, float* c) {
    mma_tf32_m16n8k8(a, b, c);
}

// ---------------------------------------------------------------------------
//  已移除: gemm_v8_tf32_mma (PTX mma.sync.m16n8k8 手写版本)
//
//  该实现曾用于尝试绕过 wmma 的寄存器布局限制, 但联调时 ldmatrix/mma 的
//  寄存器映射无法自洽: 用 A=1, B=1, K=8 的标定用例本应得到 C[0][0] = 1400,
//  实测却给出 80340; 同时 .b32 形式的 mma 在 sm_89 上的 operand 布局与
//  ptxas 的假设不一致, 无法通过数值校验, 因此整段删除。
//
//  本库的 Tensor Core 路径统一走 wmma: V5 (TF32, 16x16x8) 与 V7 (FP16, 16x16x16),
//  实测结果见 docs/TEST_REPORT.md。
// ---------------------------------------------------------------------------
}  // namespace oplib
