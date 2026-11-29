#pragma once
// ============================================================================
//  oplib/flash_attention/flash_attention_op.cuh
//  FlashAttention (forward, 无 dropout, 可选 causal)
//  ---------------------------------------------------------------------------
//  数学定义 (单头):
//      S = Q K^T / sqrt(D)      (M x N)
//      P = softmax_rows(S)      (M x N)
//      O = P V                  (M x D)
//  Q (M,D)  K (N,D)  V (N,D)  O (M,D), row-major。
//
//  "朴素实现"把 S / P 物化到 Global Memory (M*N 个元素), 访存量与显存占用都是
//  O(M*N)。FlashAttention 的核心是**分块 + 在线 softmax**:
//      * Q 按 BR 行分块, K/V 按 BC 行分块
//      * 内层循环只保留 O(BR x D) 的累加器与每行 (m_i, l_i) 两个标量,
//        用 online softmax 的 rescale 把新块的贡献合并进来
//      * S / P 分块只活在 shared memory / 寄存器里, 从不写 Global Memory
//  于是 Global Memory 流量从 O(M*N) 降到 O((M+N)*D)。
// ============================================================================
#include "../common/common.cuh"

namespace oplib {

// ---------------------------------------------------------------------------
//  朴素实现 V0: 物化 S 和 P (3 个 kernel), 作为加速比的分母
// ---------------------------------------------------------------------------
__global__ void attn_qk_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                               float* __restrict__ S, int M, int N, int D, float scale) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    const float* q = Q + (size_t)row * D;
    const float* k = K + (size_t)col * D;
    float acc = 0.0f;
    for (int d = 0; d < D; ++d) acc += q[d] * k[d];
    S[(size_t)row * N + col] = acc * scale;
}

__global__ void attn_mask_causal_kernel(float* __restrict__ S, int M, int N, int causal_offset) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N || row >= M) return;
    if (col > row + causal_offset) S[(size_t)row * N + col] = -INFINITY;
}

__global__ void attn_softmax_rows_kernel(float* __restrict__ S, int N) {
    constexpr int BLOCK = 256;
    const int row = blockIdx.x;
    float* s = S + (size_t)row * N;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < N; j += BLOCK) m = fmaxf(m, s[j]);
    m = block_reduce_max(m);
    const float row_max = __shfl_sync(0xffffffffu, m, 0);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < N; j += BLOCK) {
        const float e = __expf(s[j] - row_max);
        s[j] = e;
        sum += e;
    }
    sum = block_reduce_sum(sum);
    const float inv = 1.0f / __shfl_sync(0xffffffffu, sum, 0);
    for (int j = threadIdx.x; j < N; j += BLOCK) s[j] *= inv;
}

__global__ void attn_pv_kernel(const float* __restrict__ P, const float* __restrict__ V,
                               float* __restrict__ O, int M, int N, int D) {
    const int row = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D || row >= M) return;
    const float* p = P + (size_t)row * N;
    float acc = 0.0f;
    for (int j = 0; j < N; ++j) acc += p[j] * V[(size_t)j * D + d];
    O[(size_t)row * D + d] = acc;
}

// ---------------------------------------------------------------------------
//  FlashAttention (分块 + 在线 softmax)
//  ---------------------------------------------------------------------------
//  线程组织 (以 BR=BC=64, BLOCK=128 / 4 warps 为例):
//     warp w 负责 Q 块内的 RPW = BR/NWARP 行
//     每 lane 负责:
//       * QK^T: 该行的 BC/32 个 S 元素 (列 jj = lane + t*32),
//               行最大值/exp 和通过 __shfl_xor 在 warp 内归约
//       * P@V : 该行的 D/4 个 float4 输出列 (列 c0 = (lane + c*32)*4)
//     注意 D/4 >= 32 要求 D >= 128; 对 D=64 的情况改用"每 lane 2 个 float2"…
//     因此这里用 ELEMS = D/32 个输出元素/行/lane, 并在 host 侧选择 BLOCK 使
//     32 * NWARP * ELEMS == D 成立 (D=64 -> NWARP=2, BLOCK=64; D=128 -> NWARP=4).
//
//  smem (动态分配, 由 host 端 flash_attn_smem_bytes() 计算):
//      Qs[BR][D+P]  Ks[BC][D+P]  VsT[D][BC+P]  Ss[BR][BC+P]
//  V 转置存放 (VsT) 是为了让 P@V 的内层对 j 连续 —— 否则每 lane 都要跨步 gather。
//  动态 smem 是必须的: BC=64/D=128 时需要 ~117 KB, 远超静态上限 48 KB。
// ---------------------------------------------------------------------------
//  设计要点 (踩过的坑, 见下方注释):
//   * 每线程的累加器必须是大小固定、下标为编译期常量的标量/小数组 —— 一旦
//     nvcc 决定把它放进 local memory, 写回会被静默破坏 (实测输出整块为 0)。
//   * S 分块放在 smem, P@V 从 smem 读, 因此寄存器压力与 BC 无关。
//  约束: BC == 32*NWARP, 于是 warp w 独占 S 的第 w 段 32 列, 且每个 lane
//  正好负责 1 个 S 元素和 OS 个输出列 —— 所有下标都是编译期常量, 寄存器占用
//  与 BC 无关。这样刻意避开 nvcc 在本文件上多次出现的 "寄存器数组够不到就静默
//  丢写回" 的坑。
// ---------------------------------------------------------------------------
//  分块在线 softmax FlashAttention (fp32)
//
//  实现要点 / 踩坑记录:
//    1) 在线 softmax 的缩放顺序: 必须先 acc *= exp(m_old - m_new) 再叠加本块
//       贡献。顺序写反会把上一块的贡献整体乘 0 (第一块 m_old = -inf, corr = 0),
//       实测表现为输出全 0 或整体差一个量级。
//    2) acc[RPW][OS] 的下标必须全是编译期常量, 保证落在寄存器里。一旦 nvcc
//       把它溢出到 local memory, 写回会被**静默**破坏 (输出整块为 0, 不报错)。
//       因此这里限定 OS <= 2。
//    3) 屏障 (__syncthreads) 必须放在行的外层: 早期版本把 3 个屏障放在 RPW 行
//       的循环里面, 每个 K 块要同步 3*RPW 次, 性能掉到 0.05 TFLOP/s。现在每个
//       K 块只同步 3 次 (load / S / softmax+P@V), 快了约一个量级。
//    4) D=64 时 warp 数与 D 的整除关系: 32*NWARP 必须整除 D, 于是
//       (D=64,NWARP=1|2), (D=128,NWARP=2|4)。
// ---------------------------------------------------------------------------
template <int BR, int BC, int D, int NWARP, bool CAUSAL, int PAD = 4>
__global__ void __launch_bounds__(NWARP * 32)
flash_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                  const float* __restrict__ V, float* __restrict__ O,
                  int M, int N, float scale, int causal_offset) {
    constexpr int BLOCK = NWARP * 32;
    static_assert(BR % NWARP == 0, "BR must be a multiple of NWARP");
    constexpr int RPW = BR / NWARP;
    static_assert(BC % 32 == 0, "BC must be a multiple of 32");
    constexpr int JS = BC / 32;
    static_assert(D % (32 * NWARP) == 0, "D must be divisible by 32*NWARP");
    constexpr int OS = D / (32 * NWARP);
    static_assert(OS >= 1 && OS <= 2, "OS must be in 1..2");

    extern __shared__ float smem[];
    float (*Qs)[D + PAD]   = reinterpret_cast<float (*)[D + PAD]>(smem);
    float (*Ks)[D + PAD]   = reinterpret_cast<float (*)[D + PAD]>(smem + BR * (D + PAD));
    float (*VsT)[BC + PAD] = reinterpret_cast<float (*)[BC + PAD]>(smem + (BR + BC) * (D + PAD));
    float (*Ss)[BC + PAD]  = reinterpret_cast<float (*)[BC + PAD]>(
        smem + (BR + BC) * (D + PAD) + D * (BC + PAD));

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * BR;
    //  输出列划分: warp w 负责 [w*32*OS, (w+1)*32*OS), 其内 lane l 负责
    //  [l*OS, l*OS+OS)。漏掉 warp 这一项就只剩 warp 0 的列被写对。
    const int cbase = warp * (32 * OS) + lane * OS;

    for (int i = tid; i < BR * D; i += BLOCK) {
        const int r = i / D, d = i % D;
        const int gr = row0 + r;
        Qs[r][d] = (gr < M) ? Q[(size_t)gr * D + d] : 0.0f;
    }

    float acc[RPW][2];
    float m_i[RPW], l_i[RPW];
#pragma unroll
    for (int a = 0; a < RPW; ++a) {
        acc[a][0] = 0.0f; acc[a][1] = 0.0f;
        m_i[a] = -INFINITY; l_i[a] = 0.0f;
    }
    __syncthreads();

    const int jmax = CAUSAL ? (row0 + BR - 1 + causal_offset) : (N - 1);

    for (int j0 = 0; j0 <= jmax; j0 += BC) {
        // ================= 屏障 1: 载入 K (行主序) 与 V (转置) =================
        for (int i = tid; i < BC * D; i += BLOCK) {
            const int r = i / D, d = i % D;
            const int gr = j0 + r;
            const bool ok = (gr < N);
            Ks[r][d]  = ok ? K[(size_t)gr * D + d] : 0.0f;
            VsT[d][r] = ok ? V[(size_t)gr * D + d] : 0.0f;
        }
        __syncthreads();

        // ================= 阶段 1: 整个 S 分块 (RPW x BC) =================
#pragma unroll 4
        for (int a = 0; a < RPW; ++a) {
            const int gi = row0 + warp * RPW + a;
            const float* q = Qs[warp * RPW + a];
#pragma unroll 4
            for (int t = 0; t < JS; ++t) {
                const int jj = lane + t * 32;
                const int gj = j0 + jj;
                float dot;
                if (gi < M && gj < N && (!CAUSAL || gj <= gi + causal_offset)) {
                    const float* k = Ks[jj];
                    float s = 0.0f;
#pragma unroll 4
                    for (int d = 0; d < D; ++d) s += q[d] * k[d];
                    dot = s * scale;
                } else {
                    dot = -INFINITY;
                }
                Ss[warp * RPW + a][jj] = dot;
            }
        }
        __syncthreads();

        // ================= 阶段 2: 在线 softmax (整个分块一次做完) =================
        //  屏障只出现在 S 之后与 P 写回之间各一次, 不再按行同步。
#pragma unroll 4
        for (int a = 0; a < RPW; ++a) {
            float* srow = Ss[warp * RPW + a];
            float mx = -INFINITY;
#pragma unroll 4
            for (int t = 0; t < JS; ++t) mx = fmaxf(mx, srow[lane + t * 32]);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float m_new = fmaxf(m_i[a], mx);
            //  关键: corr 用"本块之前的 m"算, 且必须在叠加本块贡献**之前**
            //  重缩放已有累加器。
            const float corr = (m_i[a] == -INFINITY) ? 0.0f : __expf(m_i[a] - m_new);

            float lsum = 0.0f;
#pragma unroll 4
            for (int t = 0; t < JS; ++t) {
                const int jj = lane + t * 32;
                const float e = __expf(srow[jj] - m_new);
                srow[jj] = e;
                lsum += e;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
            l_i[a] = l_i[a] * corr + lsum;
            m_i[a] = m_new;
            acc[a][0] *= corr; acc[a][1] *= corr;
        }
        __syncthreads();

        // ================= 阶段 3: P @ V =================
#pragma unroll 4
        for (int a = 0; a < RPW; ++a) {
            const float* prow = Ss[warp * RPW + a];
            const float* v0 = VsT[cbase + 0];
            const float* v1 = VsT[cbase + 1];
#pragma unroll 4
            for (int j = 0; j < BC; ++j) {
                const float p = prow[j];
                acc[a][0] += p * v0[j];
                if (OS > 1) acc[a][1] += p * v1[j];
            }
        }
        __syncthreads();
    }

    // ================= 写回 O = acc / l_i =================
#pragma unroll 4
    for (int a = 0; a < RPW; ++a) {
        const int gi = row0 + warp * RPW + a;
        if (gi >= M) continue;
        const float inv = 1.0f / l_i[a];
        O[(size_t)gi * D + cbase + 0] = acc[a][0] * inv;
        if (OS > 1) O[(size_t)gi * D + cbase + 1] = acc[a][1] * inv;
    }
}
// ---------------------------------------------------------------------------
//  host 侧: 计算 flash_attn_kernel 所需的动态 shared memory 字节数
// ---------------------------------------------------------------------------
template <int BR, int BC, int D, int PAD = 4>
inline int flash_attn_smem_bytes() {
    return (BR * (D + PAD) + BC * (D + PAD) + D * (BC + PAD) + BR * (BC + PAD)) * (int)sizeof(float);
}

// 动态 smem 超过 48 KB 时必须显式申请 (只需设置一次, 每次调用都设也无害)
template <int BR, int BC, int D, int NWARP, bool CAUSAL, int PAD = 4>
inline void flash_attn_prepare() {
    const void* f = (const void*)flash_attn_kernel<BR, BC, D, NWARP, CAUSAL, PAD>;
    cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         flash_attn_smem_bytes<BR, BC, D, PAD>());
}

}  // namespace oplib