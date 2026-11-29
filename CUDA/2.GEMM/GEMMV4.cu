#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                               \
    do {                                                               \
        cudaError_t err = call;                                       \
        if (err != cudaSuccess) {                                      \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)     \
                      << " at line " << __LINE__ << std::endl;         \
            exit(EXIT_FAILURE);                                        \
        }                                                              \
    } while (0)

// ============================================================================
// V3.1: 向量化访存优化 (Vectorized Memory Access using float4)
// 核心思想：一次读取 128-bit (4个 float)，将指令数减少 75%，提升 DRAM 指令发射效率
// ============================================================================
template <int BM = 128, int BN = 128, int BK = 8, int TM = 8, int TN = 8>
__global__ void sgemm_v3_1_vectorized(const float* A, const float* B, float* C,
                                      int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int tid = threadIdx.x;
    int by = blockIdx.y, bx = blockIdx.x;

    // 线程组分配 (256 线程)
    int thread_row = (tid / (BN / TN)) * TM;
    int thread_col = (tid % (BN / TN)) * TN;

    // 协作加载 A (BM x BK = 128 x 8 = 1024 float = 256 个 float4)
    // 每个线程只需加载 1 个 float4！
    int a_row = tid / (BK / 4);
    int a_col = (tid % (BK / 4)) * 4;

    // 协作加载 B (BK x BN = 8 x 128 = 1024 float = 256 个 float4)
    int b_row = tid / (BN / 4);
    int b_col = (tid % (BN / 4)) * 4;

    float a_frag[TM];
    float b_frag[TN];
    float c_frag[TM][TN] = {0.0f};

    for (int bk = 0; bk < K; bk += BK) {
        // 使用 float4 向量化加载 A 到 As
        int g_a_row = by * BM + a_row;
        int g_a_col = bk + a_col;
        if (g_a_row < M && g_a_col + 3 < K) {
            float4 tmp = *reinterpret_cast<const float4*>(&A[g_a_row * K + g_a_col]);
            As[a_row][a_col + 0] = tmp.x;
            As[a_row][a_col + 1] = tmp.y;
            As[a_row][a_col + 2] = tmp.z;
            As[a_row][a_col + 3] = tmp.w;
        } else {
            for (int i = 0; i < 4; ++i)
                As[a_row][a_col + i] = (g_a_row < M && g_a_col + i < K) ? A[g_a_row * K + g_a_col + i] : 0.0f;
        }

        // 使用 float4 向量化加载 B 到 Bs
        int g_b_row = bk + b_row;
        int g_b_col = bx * BN + b_col;
        if (g_b_row < K && g_b_col + 3 < N) {
            float4 tmp = *reinterpret_cast<const float4*>(&B[g_b_row * N + g_b_col]);
            Bs[b_row][b_col + 0] = tmp.x;
            Bs[b_row][b_col + 1] = tmp.y;
            Bs[b_row][b_col + 2] = tmp.z;
            Bs[b_row][b_col + 3] = tmp.w;
        } else {
            for (int i = 0; i < 4; ++i)
                Bs[b_row][i] = (g_b_row < K && g_b_col + i < N) ? B[g_b_row * N + g_b_col + i] : 0.0f;
        }

        __syncthreads();

        // 寄存器外积计算
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            #pragma unroll
            for (int i = 0; i < TM; i++) a_frag[i] = As[thread_row + i][k];
            #pragma unroll
            for (int j = 0; j < TN; j++) b_frag[j] = Bs[k][thread_col + j];

            #pragma unroll
            for (int i = 0; i < TM; i++) {
                #pragma unroll
                for (int j = 0; j < TN; j++) {
                    c_frag[i][j] += a_frag[i] * b_frag[j];
                }
            }
        }
        __syncthreads();
    }

    // 结果写回
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        #pragma unroll
        for (int j = 0; j < TN; j += 4) {
            int g_row = by * BM + thread_row + i;
            int g_col = bx * BN + thread_col + j;
            if (g_row < M && g_col + 3 < N) {
                float4 tmp;
                tmp.x = c_frag[i][j + 0];
                tmp.y = c_frag[i][j + 1];
                tmp.z = c_frag[i][j + 2];
                tmp.w = c_frag[i][j + 3];
                *reinterpret_cast<float4*>(&C[g_row * N + g_col]) = tmp;
            }
        }
    }
}

// ============================================================================
// V4: Bank Conflict 消除 (Shared Memory Padding)
// 核心思想：增加列 Padding [BK + PADDING]，错开 32 个 Bank，消除冲突
// ============================================================================
template <int BM = 128, int BN = 128, int BK = 8, int TM = 8, int TN = 8>
__global__ void sgemm_v4_bank_conflict_free(const float* A, const float* B, float* C,
                                            int M, int N, int K) {
    // 关键改变：列维度 +4 字节 (1个 float) Padding，打破 32-Bank 的对齐周期
    constexpr int APAD = 4;
    constexpr int BPAD = 4;
    __shared__ float As[BM][BK + APAD];
    __shared__ float Bs[BK][BN + BPAD];

    int tid = threadIdx.x;
    int by = blockIdx.y, bx = blockIdx.x;

    int thread_row = (tid / (BN / TN)) * TM;
    int thread_col = (tid % (BN / TN)) * TN;

    int a_row = tid / (BK / 4), a_col = (tid % (BK / 4)) * 4;
    int b_row = tid / (BN / 4), b_col = (tid % (BN / 4)) * 4;

    float a_frag[TM];
    float b_frag[TN];
    float c_frag[TM][TN] = {0.0f};

    for (int bk = 0; bk < K; bk += BK) {
        int g_a_row = by * BM + a_row, g_a_col = bk + a_col;
        if (g_a_row < M && g_a_col + 3 < K) {
            float4 tmp = *reinterpret_cast<const float4*>(&A[g_a_row * K + g_a_col]);
            As[a_row][a_col + 0] = tmp.x; As[a_row][a_col + 1] = tmp.y;
            As[a_row][a_col + 2] = tmp.z; As[a_row][a_col + 3] = tmp.w;
        }

        int g_b_row = bk + b_row, g_b_col = bx * BN + b_col;
        if (g_b_row < K && g_b_col + 3 < N) {
            float4 tmp = *reinterpret_cast<const float4*>(&B[g_b_row * N + g_b_col]);
            Bs[b_row][b_col + 0] = tmp.x; Bs[b_row][b_col + 1] = tmp.y;
            Bs[b_row][b_col + 2] = tmp.z; Bs[b_row][b_col + 3] = tmp.w;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            #pragma unroll
            for (int i = 0; i < TM; i++) a_frag[i] = As[thread_row + i][k];
            #pragma unroll
            for (int j = 0; j < TN; j++) b_frag[j] = Bs[k][thread_col + j];

            #pragma unroll
            for (int i = 0; i < TM; i++) {
                #pragma unroll
                for (int j = 0; j < TN; j++) {
                    c_frag[i][j] += a_frag[i] * b_frag[j];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; i++) {
        #pragma unroll
        for (int j = 0; j < TN; j += 4) {
            int g_row = by * BM + thread_row + i;
            int g_col = bx * BN + thread_col + j;
            if (g_row < M && g_col + 3 < N) {
                float4 tmp = {c_frag[i][j], c_frag[i][j+1], c_frag[i][j+2], c_frag[i][j+3]};
                *reinterpret_cast<float4*>(&C[g_row * N + g_col]) = tmp;
            }
        }
    }
}

// ============================================================================
// V5: 双缓冲与流水线 (Double Buffering)
// 核心思想：开辟 2 组 Shared Memory，第 k 次迭代计算的同时预取第 k+1 次的数据
// ============================================================================
template <int BM = 128, int BN = 128, int BK = 8, int TM = 8, int TN = 8>
__global__ void sgemm_v5_double_buffering(const float* A, const float* B, float* C,
                                          int M, int N, int K) {
    constexpr int APAD = 4, BPAD = 4;
    // 双缓冲：维度第一维为 2
    __shared__ float As[2][BM][BK + APAD];
    __shared__ float Bs[2][BK][BN + BPAD];

    int tid = threadIdx.x;
    int by = blockIdx.y, bx = blockIdx.x;

    int thread_row = (tid / (BN / TN)) * TM;
    int thread_col = (tid % (BN / TN)) * TN;

    int a_row = tid / (BK / 4), a_col = (tid % (BK / 4)) * 4;
    int b_row = tid / (BN / 4), b_col = (tid % (BN / 4)) * 4;

    float a_frag[TM];
    float b_frag[TN];
    float c_frag[TM][TN] = {0.0f};

    // 1. 预加载第 0 块数据到 Buffer 0
    int write_idx = 0;
    {
        int g_a_row = by * BM + a_row, g_a_col = a_col;
        if (g_a_row < M && g_a_col + 3 < K) {
            float4 tmp = *reinterpret_cast<const float4*>(&A[g_a_row * K + g_a_col]);
            As[write_idx][a_row][a_col + 0] = tmp.x; As[write_idx][a_row][a_col + 1] = tmp.y;
            As[write_idx][a_row][a_col + 2] = tmp.z; As[write_idx][a_row][a_col + 3] = tmp.w;
        }
        int g_b_row = b_row, g_b_col = bx * BN + b_col;
        if (g_b_row < K && g_b_col + 3 < N) {
            float4 tmp = *reinterpret_cast<const float4*>(&B[g_b_row * N + g_b_col]);
            Bs[write_idx][b_row][b_col + 0] = tmp.x; Bs[write_idx][b_row][b_col + 1] = tmp.y;
            Bs[write_idx][b_row][b_col + 2] = tmp.z; Bs[write_idx][b_row][b_col + 3] = tmp.w;
        }
    }
    __syncthreads();

    // 2. 主 K 循环流水线
    for (int bk = BK; bk < K; bk += BK) {
        int read_idx = write_idx;
        write_idx ^= 1; // 切换写入缓冲屏

        // 异步/重叠：发起下一个 Tile 的 Global Memory 加载 (写入 write_idx Buffer)
        int g_a_row = by * BM + a_row, g_a_col = bk + a_col;
        float4 tmp_a = (g_a_row < M && g_a_col + 3 < K) ?
            *reinterpret_cast<const float4*>(&A[g_a_row * K + g_a_col]) : make_float4(0,0,0,0);

        int g_b_row = bk + b_row, g_b_col = bx * BN + b_col;
        float4 tmp_b = (g_b_row < K && g_b_col + 3 < N) ?
            *reinterpret_cast<const float4*>(&B[g_b_row * N + g_b_col]) : make_float4(0,0,0,0);

        // 计算当前 Tile 数据 (读取 read_idx Buffer)
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            #pragma unroll
            for (int i = 0; i < TM; i++) a_frag[i] = As[read_idx][thread_row + i][k];
            #pragma unroll
            for (int j = 0; j < TN; j++) b_frag[j] = Bs[read_idx][k][thread_col + j];

            #pragma unroll
            for (int i = 0; i < TM; i++) {
                #pragma unroll
                for (int j = 0; j < TN; j++) {
                    c_frag[i][j] += a_frag[i] * b_frag[j];
                }
            }
        }

        // 将预取到的 tmp 存入新 Buffer
        As[write_idx][a_row][a_col + 0] = tmp_a.x; As[write_idx][a_row][a_col + 1] = tmp_a.y;
        As[write_idx][a_row][a_col + 2] = tmp_a.z; As[write_idx][a_row][a_col + 3] = tmp_a.w;

        Bs[write_idx][b_row][b_col + 0] = tmp_b.x; Bs[write_idx][b_row][b_col + 1] = tmp_b.y;
        Bs[write_idx][b_row][b_col + 2] = tmp_b.z; Bs[write_idx][b_row][b_col + 3] = tmp_b.w;

        __syncthreads();
    }

    // 3. 计算最后一个 Tile 的数据
    int read_idx = write_idx;
    #pragma unroll
    for (int k = 0; k < BK; k++) {
        #pragma unroll
        for (int i = 0; i < TM; i++) a_frag[i] = As[read_idx][thread_row + i][k];
        #pragma unroll
        for (int j = 0; j < TN; j++) b_frag[j] = Bs[read_idx][k][thread_col + j];

        #pragma unroll
        for (int i = 0; i < TM; i++) {
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                c_frag[i][j] += a_frag[i] * b_frag[j];
            }
        }
    }

    // 写回
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        #pragma unroll
        for (int j = 0; j < TN; j += 4) {
            int g_row = by * BM + thread_row + i;
            int g_col = bx * BN + thread_col + j;
            if (g_row < M && g_col + 3 < N) {
                float4 tmp = {c_frag[i][j], c_frag[i][j+1], c_frag[i][j+2], c_frag[i][j+3]};
                *reinterpret_cast<float4*>(&C[g_row * N + g_col]) = tmp;
            }
        }
    }
}

// ============================================================================
// V6: Ampere 硬件级异步拷贝 (cp.async Pipeline)
// 核心思想：直接用 PTX 内嵌指令，绕过寄存器实现 Global Mem -> Shared Mem 的 DMA 式传输
// ============================================================================
// 16 字节 (4个 float) PTX 异步拷贝函数包装
__device__ __forceinline__ void cp_async_cg(void* smem_ptr, const void* global_ptr, bool valid) {
    unsigned smem_int_ptr = __cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %2, 0;\n"
        "  @p cp.async.cg.shared.global [%0], [%1], 16;\n"
        "}\n"
        :: "r"(smem_int_ptr), "l"(global_ptr), "r"((int)valid)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template<int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

template <int BM = 128, int BN = 128, int BK = 8, int TM = 8, int TN = 8>
__global__ void sgemm_v6_ampere_async(const float* A, const float* B, float* C,
                                       int M, int N, int K) {
    constexpr int APAD = 4, BPAD = 4;
    __shared__ float As[2][BM][BK + APAD];
    __shared__ float Bs[2][BK][BN + BPAD];

    int tid = threadIdx.x;
    int by = blockIdx.y, bx = blockIdx.x;

    int thread_row = (tid / (BN / TN)) * TM;
    int thread_col = (tid % (BN / TN)) * TN;

    int a_row = tid / (BK / 4), a_col = (tid % (BK / 4)) * 4;
    int b_row = tid / (BN / 4), b_col = (tid % (BN / 4)) * 4;

    float a_frag[TM];
    float b_frag[TN];
    float c_frag[TM][TN] = {0.0f};

    int write_idx = 0;

    // 预加载第 0 块
    {
        int g_a_row = by * BM + a_row, g_a_col = a_col;
        bool a_valid = (g_a_row < M && g_a_col + 3 < K);
        cp_async_cg(&As[write_idx][a_row][a_col], &A[g_a_row * K + g_a_col], a_valid);

        int g_b_row = b_row, g_b_col = bx * BN + b_col;
        bool b_valid = (g_b_row < K && g_b_col + 3 < N);
        cp_async_cg(&Bs[write_idx][b_row][b_col], &B[g_b_row * N + g_b_col], b_valid);

        cp_async_commit();
    }

    // 等待所有异步拷贝组完成
    cp_async_wait_group<0>();
    __syncthreads();

    for (int bk = BK; bk < K; bk += BK) {
        int read_idx = write_idx;
        write_idx ^= 1;

        // 发起下一次的 cp.async (不占用 ALU 指令)
        int g_a_row = by * BM + a_row, g_a_col = bk + a_col;
        bool a_valid = (g_a_row < M && g_a_col + 3 < K);
        cp_async_cg(&As[write_idx][a_row][a_col], &A[g_a_row * K + g_a_col], a_valid);

        int g_b_row = bk + b_row, g_b_col = bx * BN + b_col;
        bool b_valid = (g_b_row < K && g_b_col + 3 < N);
        cp_async_cg(&Bs[write_idx][b_row][b_col], &B[g_b_row * N + g_b_col], b_valid);

        cp_async_commit();

        // 计算上一步异步下载完的数据
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            #pragma unroll
            for (int i = 0; i < TM; i++) a_frag[i] = As[read_idx][thread_row + i][k];
            #pragma unroll
            for (int j = 0; j < TN; j++) b_frag[j] = Bs[read_idx][k][thread_col + j];

            #pragma unroll
            for (int i = 0; i < TM; i++) {
                #pragma unroll
                for (int j = 0; j < TN; j++) {
                    c_frag[i][j] += a_frag[i] * b_frag[j];
                }
            }
        }

        // 等待新的数据进入 Stage
        cp_async_wait_group<0>();
        __syncthreads();
    }

    // 计算最后一个缓冲 Tile
    int read_idx = write_idx;
    #pragma unroll
    for (int k = 0; k < BK; k++) {
        #pragma unroll
        for (int i = 0; i < TM; i++) a_frag[i] = As[read_idx][thread_row + i][k];
        #pragma unroll
        for (int j = 0; j < TN; j++) b_frag[j] = Bs[read_idx][k][thread_col + j];

        #pragma unroll
        for (int i = 0; i < TM; i++) {
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                c_frag[i][j] += a_frag[i] * b_frag[j];
            }
        }
    }

    // 写回 Global Memory
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        #pragma unroll
        for (int j = 0; j < TN; j += 4) {
            int g_row = by * BM + thread_row + i;
            int g_col = bx * BN + thread_col + j;
            if (g_row < M && g_col + 3 < N) {
                float4 tmp = {c_frag[i][j], c_frag[i][j+1], c_frag[i][j+2], c_frag[i][j+3]};
                *reinterpret_cast<float4*>(&C[g_row * N + g_col]) = tmp;
            }
        }
    }
}

// ============================================================================
// 测试与基准测量主函数
// ============================================================================
int main() {
    const int M = 4096, N = 4096, K = 4096;
    const int num_iterations = 10;

    size_t size_A = (size_t)M * K * sizeof(float);
    size_t size_B = (size_t)K * N * sizeof(float);
    size_t size_C = (size_t)M * N * sizeof(float);

    std::cout << "==================================================" << std::endl;
    std::cout << "SGEMM Progressive Optimization Benchmark (4096x4096x4096)" << std::endl;
    std::cout << "==================================================" << std::endl;

    std::vector<float> h_A(M * K), h_B(K * N), h_C(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) h_A[i] = static_cast<float>(rand()) / RAND_MAX;
    for (int i = 0; i < K * N; ++i) h_B[i] = static_cast<float>(rand()) / RAND_MAX;

    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, size_A));
    CHECK_CUDA(cudaMalloc(&d_B, size_B));
    CHECK_CUDA(cudaMalloc(&d_C, size_C));

    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), size_A, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), size_B, cudaMemcpyHostToDevice));

    dim3 blockDim(256);
    dim3 gridDim((N + 128 - 1) / 128, (M + 128 - 1) / 128);

    auto test_kernel = [&](const char* name, auto kernel_func) {
        // Warmup
        kernel_func<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
        CHECK_CUDA(cudaDeviceSynchronize());

        cudaEvent_t start, stop;
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));

        CHECK_CUDA(cudaEventRecord(start));
        for (int i = 0; i < num_iterations; ++i) {
            kernel_func<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
        }
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float ms = 0;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        float avg_ms = ms / num_iterations;
        double gflops = (2.0 * M * N * K * 1e-9) / (avg_ms * 1e-3);

        std::cout << std::left;
        std::cout.width(32);
        std::cout << name << ": " << avg_ms << " ms | " << gflops / 1000.0 << " TFLOPS" << std::endl;

        CHECK_CUDA(cudaEventDestroy(start));
        CHECK_CUDA(cudaEventDestroy(stop));
    };

    test_kernel("V3.1 Vectorized (float4)", sgemm_v3_1_vectorized<>);
    test_kernel("V4 Bank Conflict Free", sgemm_v4_bank_conflict_free<>);
    test_kernel("V5 Double Buffering", sgemm_v5_double_buffering<>);
    test_kernel("V6 Ampere Async Copy", sgemm_v6_ampere_async<>);

    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));

    return 0;
}