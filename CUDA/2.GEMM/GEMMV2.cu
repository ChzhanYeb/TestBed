#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

// CUDA 错误检查宏
#define CHECK_CUDA(call)                                               \
    do {                                                               \
        cudaError_t err = call;                                       \
        if (err != cudaSuccess) {                                      \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)     \
                      << " at line " << __LINE__ << std::endl;         \
            exit(EXIT_FAILURE);                                        \
        }                                                              \
    } while (0)

// -------------------------------------------------------------
// 1. 补全协同加载函数（与线程数相匹配）
// -------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN>
__device__ void load_tile_A(const float* A, float As[BM][BK], int by, int bk, int tid, int M, int K) {
    constexpr int num_threads = (BM / TM) * (BN / TN); // = 256
    // 每个线程协同加载 A 矩阵 Tile (BM x BK)
    for (int i = tid; i < BM * BK; i += num_threads) {
        int r = i / BK;
        int c = i % BK;
        int g_row = by * BM + r;
        int g_col = bk + c;
        As[r][c] = (g_row < M && g_col < K) ? A[g_row * K + g_col] : 0.0f;
    }
}

template <int BM, int BN, int BK, int TM, int TN>
__device__ void load_tile_B(const float* B, float Bs[BK][BN], int bx, int bk, int tid, int K, int N) {
    constexpr int num_threads = (BM / TM) * (BN / TN); // = 256
    // 每个线程协同加载 B 矩阵 Tile (BK x BN)
    for (int i = tid; i < BK * BN; i += num_threads) {
        int r = i / BN;
        int c = i % BN;
        int g_row = bk + r;
        int g_col = bx * BN + c;
        Bs[r][c] = (g_row < K && g_col < N) ? B[g_row * N + g_col] : 0.0f;
    }
}

// -------------------------------------------------------------
// 2. 待测 Kernel：Thread Tiling SGEMM
// -------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN>
__global__ void sgemm_thread_tiling(const float* A, const float* B, float* C,
                                    int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    // 每个线程在 C 中负责 TM×TN 的子块
    int tid = threadIdx.x;
    int thread_row = (tid / (BN / TN)) * TM;
    int thread_col = (tid % (BN / TN)) * TN;

    // 寄存器存储
    float a_frag[TM];
    float b_frag[TN];
    float c_frag[TM][TN] = {0.0f};

    int by = blockIdx.y, bx = blockIdx.x;

    for (int bk = 0; bk < K; bk += BK) {
        // 协同加载 A、B 到 Shared Memory
        load_tile_A<BM, BN, BK, TM, TN>(A, As, by, bk, tid, M, K);
        load_tile_B<BM, BN, BK, TM, TN>(B, Bs, bx, bk, tid, K, N);
        __syncthreads();

        // 外积累加
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            // 从 Shared Memory 加载到寄存器
            #pragma unroll
            for (int i = 0; i < TM; i++)
                a_frag[i] = As[thread_row + i][k];
            #pragma unroll
            for (int j = 0; j < TN; j++)
                b_frag[j] = Bs[k][thread_col + j];

            // 寄存器上做外积
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < TN; j++)
                    c_frag[i][j] += a_frag[i] * b_frag[j];
        }
        __syncthreads();
    }

    // 写回 Global Memory
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        for (int j = 0; j < TN; j++) {
            int g_row = by * BM + thread_row + i;
            int g_col = bx * BN + thread_col + j;
            if (g_row < M && g_col < N) {
                C[g_row * N + g_col] = c_frag[i][j];
            }
        }
    }
}

// -------------------------------------------------------------
// 3. 正确性校验逻辑
// -------------------------------------------------------------
bool verify_result(const std::vector<float>& h_A,
                   const std::vector<float>& h_B,
                   const std::vector<float>& h_C,
                   int M, int K, int N) {
    std::cout << "Running CPU verification check..." << std::endl;
    for (int sample = 0; sample < 100; ++sample) {
        int r = rand() % M;
        int c = rand() % N;
        float expected = 0.0f;
        for (int k = 0; k < K; ++k) {
            expected += h_A[r * K + k] * h_B[k * N + c];
        }
        float actual = h_C[r * N + c];
        if (std::abs(actual - expected) > 1e-2f) {
            std::cerr << "Verification FAILED at (" << r << ", " << c << "): "
                      << "Expected " << expected << ", got " << actual << std::endl;
            return false;
        }
    }
    std::cout << "Verification PASSED!" << std::endl;
    return true;
}

// -------------------------------------------------------------
// 4. 主测试程序
// -------------------------------------------------------------
int main() {
    // 经典参数配置 (128x128 Tile, 8x8 Thread Tiling, BlockSize=256)
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 8;
    constexpr int TM = 8;
    constexpr int TN = 8;

    constexpr int threads_per_block = (BM / TM) * (BN / TN); // 256 线程

    // 矩阵大小配置
    const int M = 4096;
    const int N = 4096;
    const int K = 4096;
    const int num_iterations = 10;

    size_t size_A = (size_t)M * K * sizeof(float);
    size_t size_B = (size_t)K * N * sizeof(float);
    size_t size_C = (size_t)M * N * sizeof(float);

    std::cout << "==================================================" << std::endl;
    std::cout << "SGEMM Thread-Tiling Benchmark Setup:" << std::endl;
    std::cout << "Matrix Dimensions : M = " << M << ", N = " << N << ", K = " << K << std::endl;
    std::cout << "Tile Specs        : BM=" << BM << ", BN=" << BN << ", BK=" << BK << std::endl;
    std::cout << "Thread Tiling     : TM=" << TM << ", TN=" << TN << std::endl;
    std::cout << "Threads per Block : " << threads_per_block << std::endl;
    std::cout << "==================================================" << std::endl;

    // Host 内存分配与初始化
    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::vector<float> h_C(M * N, 0.0f);

    for (int i = 0; i < M * K; ++i) h_A[i] = static_cast<float>(rand()) / RAND_MAX;
    for (int i = 0; i < K * N; ++i) h_B[i] = static_cast<float>(rand()) / RAND_MAX;

    // Device 内存分配
    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, size_A));
    CHECK_CUDA(cudaMalloc(&d_B, size_B));
    CHECK_CUDA(cudaMalloc(&d_C, size_C));

    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), size_A, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), size_B, cudaMemcpyHostToDevice));

    // 执行网格维度 (1D Block, 2D Grid)
    dim3 blockDim(threads_per_block);
    dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);

    // Warmup 预热
    sgemm_thread_tiling<BM, BN, BK, TM, TN>
        <<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 结果校验
    CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, size_C, cudaMemcpyDeviceToHost));
    if (!verify_result(h_A, h_B, h_C, M, K, N)) {
        return -1;
    }

    // 计时测速
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < num_iterations; ++i) {
        sgemm_thread_tiling<BM, BN, BK, TM, TN>
            <<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
    float avg_time_ms = milliseconds / num_iterations;

    // 计算吞吐量 (GFLOPS & TFLOPS)
    double total_flops = 2.0 * (double)M * (double)N * (double)K;
    double gflops = (total_flops * 1e-9) / (avg_time_ms * 1e-3);
    double tflops = gflops / 1000.0;

    std::cout << "--------------------------------------------------" << std::endl;
    std::cout << "Performance Results:" << std::endl;
    std::cout << "Average Time   : " << avg_time_ms << " ms" << std::endl;
    std::cout << "Throughput     : " << gflops << " GFLOPS (" << tflops << " TFLOPS)" << std::endl;
    std::cout << "==================================================" << std::endl;

    // 清理资源
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    return 0;
}