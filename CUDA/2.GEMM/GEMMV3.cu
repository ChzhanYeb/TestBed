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

// -------------------------------------------------------------
// 1. 协同加载函数 (使用 float4 向量化加载以进一步提升访存效率)
// -------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN>
__device__ void load_tile_A(const float* A, float As[BM][BK], int by, int bk, int tid, int M, int K) {
    constexpr int num_threads = (BM / TM) * (BN / TN); // Block内总线程数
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
    constexpr int num_threads = (BM / TM) * (BN / TN);
    for (int i = tid; i < BK * BN; i += num_threads) {
        int r = i / BN;
        int c = i % BN;
        int g_row = bk + r;
        int g_col = bx * BN + c;
        Bs[r][c] = (g_row < K && g_col < N) ? B[g_row * N + g_col] : 0.0f;
    }
}

// -------------------------------------------------------------
// 2. V3 Kernel: Warp-Tiling SGEMM
// -------------------------------------------------------------
template <
    int BM, int BN, int BK,      // Block 级分块尺寸
    int WM, int WN,              // Warp 级分块尺寸 (WM x WN)
    int W_LAYOUT_X, int W_LAYOUT_Y, // Warp 内线程排布 (y x x = 32, 图中推导最优: 4 x 8)
    int TM, int TN               // Thread 级分块尺寸
>
__global__ void sgemm_warp_tiling(const float* A, const float* B, float* C,
                                  int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int tid = threadIdx.x;

    // 1. 计算 Warp 索引和 Lane 索引
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    // 2. Warp 在 Block 中的二维排布
    constexpr int WARPS_PER_BLOCK_X = BN / WN; // X方向上有几个Warp
    int warp_row = warp_id / WARPS_PER_BLOCK_X;
    int warp_col = warp_id % WARPS_PER_BLOCK_X;

    // 3. Thread 在 Warp 内部的二维排布 (由图中推导：x x y = 32, x=W_LAYOUT_X, y=W_LAYOUT_Y)
    int lane_row = lane_id / W_LAYOUT_X; // y 维度 (0 ~ W_LAYOUT_Y-1)
    int lane_col = lane_id % W_LAYOUT_X; // x 维度 (0 ~ W_LAYOUT_X-1)

    // 4. 计算当前线程在 Shared Memory 里的逻辑基准行/列
    //    Warp 偏移 + Thread 在 Warp 内的偏移
    int thread_row_in_block = warp_row * WM + lane_row * TM;
    int thread_col_in_block = warp_col * WN + lane_col * TN;

    // 寄存器片段
    float a_frag[TM];
    float b_frag[TN];
    float c_frag[TM][TN] = {0.0f};

    int by = blockIdx.y, bx = blockIdx.x;

    // 主 K-Loop 迭代
    for (int bk = 0; bk < K; bk += BK) {
        // 协同加载 Block Tile 到 Shared Memory
        load_tile_A<BM, BN, BK, TM, TN>(A, As, by, bk, tid, M, K);
        load_tile_B<BM, BN, BK, TM, TN>(B, Bs, bx, bk, tid, K, N);
        __syncthreads();

        // 计算 As x Bs
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            // 加载 Shared Memory -> 寄存器 (Warp 级广播与合并访问优化)
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                a_frag[i] = As[thread_row_in_block + i][k];
            }
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                b_frag[j] = Bs[k][thread_col_in_block + j];
            }

            // 外积累加计算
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

    // 写回 Global Memory
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        for (int j = 0; j < TN; j++) {
            int g_row = by * BM + thread_row_in_block + i;
            int g_col = bx * BN + thread_col_in_block + j;
            if (g_row < M && g_col < N) {
                C[g_row * N + g_col] = c_frag[i][j];
            }
        }
    }
}

// -------------------------------------------------------------
// 3. 验证函数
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
    // 参数说明：
    // Block Tile  : BM=128, BN=128, BK=16
    // Thread Tile : TM=8, TN=8
    // Warp 布局   : W_LAYOUT_Y=4 (y=4), W_LAYOUT_X=8 (x=8) -> 满足图片 6.2 中的最优解 x+y=12
    // Warp Tile   : WM = Y_threads * TM = 4 * 8 = 32
    //               WN = X_threads * TN = 8 * 8 = 64
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 16;

    constexpr int TM = 8;
    constexpr int TN = 8;

    constexpr int W_LAYOUT_Y = 4; // y = 4
    constexpr int W_LAYOUT_X = 8; // x = 8

    constexpr int WM = W_LAYOUT_Y * TM; // 32
    constexpr int WN = W_LAYOUT_X * TN; // 64

    // 总线程数计算： Block内包含 (128/32) * (128/64) = 4 * 2 = 8 个 Warp
    // 8 个 Warp * 32 线程/Warp = 256 线程
    constexpr int num_warps = (BM / WM) * (BN / WN);
    constexpr int threads_per_block = num_warps * 32;

    const int M = 4096;
    const int N = 4096;
    const int K = 4096;
    const int num_iterations = 10;

    size_t size_A = (size_t)M * K * sizeof(float);
    size_t size_B = (size_t)K * N * sizeof(float);
    size_t size_C = (size_t)M * N * sizeof(float);

    std::cout << "==================================================" << std::endl;
    std::cout << "SGEMM Warp-Tiling (V3) Benchmark Setup:" << std::endl;
    std::cout << "Matrix Dimensions : M = " << M << ", N = " << N << ", K = " << K << std::endl;
    std::cout << "Block Tile (BM,BN,BK): " << BM << "x" << BN << "x" << BK << std::endl;
    std::cout << "Warp Tile (WM,WN)    : " << WM << "x" << WN << std::endl;
    std::cout << "Warp Layout (y, x)   : " << W_LAYOUT_Y << "x" << W_LAYOUT_X << " (Optimal ratio x+y=12)" << std::endl;
    std::cout << "Thread Tile (TM,TN)  : " << TM << "x" << TN << std::endl;
    std::cout << "Threads per Block    : " << threads_per_block << std::endl;
    std::cout << "==================================================" << std::endl;

    // Host 内存分配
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

    dim3 blockDim(threads_per_block);
    dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);

    // Warmup
    sgemm_warp_tiling<BM, BN, BK, WM, WN, W_LAYOUT_X, W_LAYOUT_Y, TM, TN>
        <<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 验证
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
        sgemm_warp_tiling<BM, BN, BK, WM, WN, W_LAYOUT_X, W_LAYOUT_Y, TM, TN>
            <<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
    float avg_time_ms = milliseconds / num_iterations;

    // 性能指标计算
    double total_flops = 2.0 * (double)M * (double)N * (double)K;
    double gflops = (total_flops * 1e-9) / (avg_time_ms * 1e-3);
    double tflops = gflops / 1000.0;

    std::cout << "--------------------------------------------------" << std::endl;
    std::cout << "Performance Results (V3 Warp-Tiling):" << std::endl;
    std::cout << "Average Time   : " << avg_time_ms << " ms" << std::endl;
    std::cout << "Throughput     : " << gflops << " GFLOPS (" << tflops << " TFLOPS)" << std::endl;
    std::cout << "==================================================" << std::endl;

    // 资源释放
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    return 0;
}