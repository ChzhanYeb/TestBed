#pragma once
// ============================================================================
//  oplib/common/reference.h
//  CPU / PyTorch 语义参考实现 (统一 double 累加, 作为精度基准)
//  ---------------------------------------------------------------------------
//  语义与 ATen 对齐:
//    torch.sum(x)                    <-> reduce_sum / reduce_sum_d
//    torch.matmul(a, b)              <-> gemm
//    torch.softmax(x, -1)            <-> softmax
//    F.scaled_dot_product_attention  <-> attention (含 causal)
//  注: 本机未安装 PyTorch, 因此以 double 精度 CPU 实现作为 Reference;
//      report 中给出的 max_rel_err 即 "与 Reference 的最大相对误差"。
// ============================================================================
#include "../common/common.cuh"
#include <vector>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace oplib {
namespace ref {

// --------------------------------------------------------------------------
// Reduce
// --------------------------------------------------------------------------
template <typename T>
inline double reduce_sum_d(const T* x, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += (double)x[i];
    return s;
}
inline double reduce_sum_d(const __half* x, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += (double)__half2float(x[i]);
    return s;
}

// --------------------------------------------------------------------------
// GEMM: C[M,N] = A[M,K] * B[K,N]  (row-major, 同 torch.matmul)
//   分块 + i-k-j 顺序, 内层连续访问 C 行与 B 行, 便于自动向量化
// --------------------------------------------------------------------------
inline void gemm(const float* A, const float* B, float* C, int M, int N, int K) {
    const int MT = 32, NT = 256;
    std::vector<double> Cd((size_t)M * N, 0.0);
    for (int i0 = 0; i0 < M; i0 += MT) {
        const int imax = std::min(M, i0 + MT);
        for (int j0 = 0; j0 < N; j0 += NT) {
            const int jmax = std::min(N, j0 + NT);
            for (int i = i0; i < imax; ++i) {
                const float* arow = A + (size_t)i * K;
                double* crow = Cd.data() + (size_t)i * N;
                for (int k = 0; k < K; ++k) {
                    const double a = (double)arow[k];
                    if (a == 0.0) continue;
                    const float* brow = B + (size_t)k * N;
                    for (int j = j0; j < jmax; ++j) crow[j] += a * (double)brow[j];
                }
            }
        }
    }
    for (size_t i = 0; i < (size_t)M * N; ++i) C[i] = (float)Cd[i];
}

// --------------------------------------------------------------------------
// Softmax: 沿最后一维归一化 (数值稳定)
// --------------------------------------------------------------------------
inline void softmax(const float* x, float* y, int M, int N) {
    for (int m = 0; m < M; ++m) {
        const float* xr = x + (size_t)m * N;
        float* yr = y + (size_t)m * N;
        double mx = -INFINITY;
        for (int n = 0; n < N; ++n) mx = std::max(mx, (double)xr[n]);
        double sum = 0.0;
        for (int n = 0; n < N; ++n) { const double e = std::exp((double)xr[n] - mx); yr[n] = (float)e; sum += e; }
        const float inv = (float)(1.0 / sum);
        for (int n = 0; n < N; ++n) yr[n] *= inv;
    }
}

// --------------------------------------------------------------------------
// Online Softmax: 与 softmax 数学等价, 用于验证 online 递推正确性
//   m_new = max(m, x);  d = d*exp(m-m_new) + exp(x-m_new)
// --------------------------------------------------------------------------
inline void online_softmax(const float* x, float* y, int M, int N) {
    for (int m = 0; m < M; ++m) {
        const float* xr = x + (size_t)m * N;
        float* yr = y + (size_t)m * N;
        double mm = -INFINITY, dd = 0.0;
        for (int n = 0; n < N; ++n) {
            const double xv = (double)xr[n];
            const double mnew = std::max(mm, xv);
            dd = dd * std::exp(mm - mnew) + std::exp(xv - mnew);
            mm = mnew;
        }
        const double inv = (dd > 0.0) ? 1.0 / dd : 0.0;
        for (int n = 0; n < N; ++n) yr[n] = (float)(std::exp((double)xr[n] - mm) * inv);
    }
}

// --------------------------------------------------------------------------
// FlashAttention 前向: O = softmax(Q K^T / sqrt(D)) V
//   Q[M,D], K[N,D], V[N,D], O[M,D] (row-major)
// --------------------------------------------------------------------------
inline void attention(const float* Q, const float* K, const float* V, float* O,
                      int M, int N, int D, bool causal, int causal_offset = 0,
                      float scale = 0.0f) {
    const double sc = (scale != 0.0f) ? (double)scale : 1.0 / std::sqrt((double)D);
    std::vector<double> scores(N);
    for (int i = 0; i < M; ++i) {
        const float* q = Q + (size_t)i * D;
        double mx = -INFINITY, dsum = 0.0;
        std::vector<double> acc(D, 0.0);
        const int jmax = causal ? std::min(N - 1, i + causal_offset) : N - 1;
        for (int j = 0; j <= jmax; ++j) {
            const float* k = K + (size_t)j * D;
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += (double)q[d] * (double)k[d];
            scores[j] = dot * sc;
            if (scores[j] > mx) mx = scores[j];
        }
        for (int j = 0; j <= jmax; ++j) {
            const double p = std::exp(scores[j] - mx);
            dsum += p;
            const float* v = V + (size_t)j * D;
            for (int d = 0; d < D; ++d) acc[d] += p * (double)v[d];
        }
        const double inv = (dsum > 0.0) ? 1.0 / dsum : 0.0;
        float* o = O + (size_t)i * D;
        for (int d = 0; d < D; ++d) o[d] = (float)(acc[d] * inv);
    }
}

}  // namespace ref
}  // namespace oplib