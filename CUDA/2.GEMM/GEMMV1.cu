#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

// -------------------------------------------------------------
// 1. 待测试的 Block Tiling SGEMM Kernel
// -------------------------------------------------------------
template <int BM, int BN, int BK, int BLOCK_SIZE>
__global__ void sgemm_block_tiling(float* A, float* B, float* C,
                                   int M, int K, int N) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int r0 = blockIdx.y * BM;
    int c0 = blockIdx.x * BN;
    int tid = threadIdx.x;

    // 加载 tileA 时的线程重排
    constexpr int A_BLOCK_X = BK;                      // = 8
    constexpr int A_BLOCK_Y = BLOCK_SIZE / A_BLOCK_X;  // = 32
    int a_thread_x = tid % A_BLOCK_X;
    int a_thread_y = tid / A_BLOCK_X;

    // 加载 tileB 时的线程重排
    constexpr int B_BLOCK_X = 32;
    constexpr int B_BLOCK_Y = BLOCK_SIZE / B_BLOCK_X;  // = 8
    int b_thread_x = tid % B_BLOCK_X;
    int b_thread_y = tid / B_BLOCK_X;

    // 计算 tileC 时的线程排布（16×16）
    constexpr int C_BLOCK_X = 16;
    constexpr int C_BLOCK_Y = BLOCK_SIZE / C_BLOCK_X;  // = 16
    int c_thread_x = tid % C_BLOCK_X;
    int c_thread_y = tid / C_BLOCK_X;

    // 每个线程负责 Tm×Tn 个输出元素
    constexpr int Tm = BM / C_BLOCK_Y;  // = 8
    constexpr int Tn = BN / C_BLOCK_X;  // = 8
    float Ct[Tm][Tn] = {0.0f};

    // K-Loop
    for (int k = 0; k < K; k += BK) {
        // 协作加载 tileA（使用跨步循环覆盖 BM 行）
        #pragma unroll
        for (int i = a_thread_y; i < BM; i += A_BLOCK_Y) {
            int r = r0 + i, c = k + a_thread_x;
            As[i][a_thread_x] = (r < M && c < K) ? A[r * K + c] : 0.0f;
        }

        // 协作加载 tileB（使用跨步循环覆盖 BN 列）
        #pragma unroll
        for (int j = b_thread_x; j < BN; j += B_BLOCK_X) {
            int r = k + b_thread_y, c = c0 + j;
            Bs[b_thread_y][j] = (r < K && c < N) ? B[r * N + c] : 0.0f;
        }

        __syncthreads();

        // 外积方式计算 As × Bs
        #pragma unroll
        for (int p = 0; p < BK; p++) {
            for (int i = 0; i < Tm; i++) {
                int row = c_thread_y + i * C_BLOCK_Y;
                for (int j = 0; j < Tn; j++) {
                    int col = c_thread_x + j * C_BLOCK_X;
                    Ct[i][j] += As[row][p] * Bs[p][col];
                }
            }
        }

        __syncthreads();
    }

    // 写回结果
    for (int i = 0; i < Tm; i++) {
        int r = r0 + c_thread_y + i * C_BLOCK_Y;
        for (int j = 0; j < Tn; j++) {
            int c = c0 + c_thread_x + j * C_BLOCK_X;
            if (r < M && c < N) C[r * N + c] = Ct[i][j];
        }
    }
}

// -------------------------------------------------------------
// 2. 辅助宏与 CPU 验证函数
// -------------------------------------------------------------
#define CHECK_CUDA(call)                                               \
    do {                                                               \
        cudaError_t err = call;                                       \
        if (err != cudaSuccess) {                                      \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)     \
                      << " at line " << __LINE__ << std::endl;         \
            exit(EXIT_FAILURE);                                        \
        }                                                              \
    } while (0)

// 简单的 CPU 验证逻辑（仅核对部分元素以节省 CPU 时间）
bool verify_result(const std::vector<float>& h_A,
                   const std::vector<float>& h_B,
                   const std::vector<float>& h_C,
                   int M, int K, int N) {
    std::cout << "Verifying result with CPU sample check..." << std::endl;
    // 随机抽样检查 100 个位置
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
// 3. 主测试函数
// -------------------------------------------------------------
int main() {
    // 1. 确定超参数（必须与你 Kernel 的假设匹配：BLOCK_SIZE=256, BM=128, BN=128, BK=8）
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 8;
    constexpr int BLOCK_SIZE = 256;

    // 2. 矩阵规模设置
    const int M = 4096;
    const int N = 4096;
    const int K = 4096;
    const int num_iterations = 10;

    size_t size_A = (size_t)M * K * sizeof(float);
    size_t size_B = (size_t)K * N * sizeof(float);
    size_t size_C = (size_t)M * N * sizeof(float);

    std::cout << "==================================================" << std::endl;
    std::cout << "SGEMM Block-Tiling Benchmark Setup:" << std::endl;
    std::cout << "Matrix Dimensions : M = " << M << ", N = " << N << ", K = " << K << std::endl;
    std::cout << "Tile Dimensions   : BM=" << BM << ", BN=" << BN << ", BK=" << BK << std::endl;
    std::cout << "Threads/Block     : " << BLOCK_SIZE << std::endl;
    std::cout << "Memory Alloc      : A=" << size_A / (1024 * 1024) << "MB, "
              << "B=" << size_B / (1024 * 1024) << "MB, "
              << "C=" << size_C / (1024 * 1024) << "MB" << std::endl;
    std::cout << "==================================================" << std::endl;

    // 3. 初始化 Host 内存
    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::vector<float> h_C(M * N, 0.0f);

    for (int i = 0; i < M * K; ++i) h_A[i] = static_cast<float>(rand()) / RAND_MAX;
    for (int i = 0; i < K * N; ++i) h_B[i] = static_cast<float>(rand()) / RAND_MAX;

    // 4. 分配 Device 内存并传输数据
    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, size_A));
    CHECK_CUDA(cudaMalloc(&d_B, size_B));
    CHECK_CUDA(cudaMalloc(&d_C, size_C));

    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), size_A, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), size_B, cudaMemcpyHostToDevice));

    // 5. 配置线程块与网格维度 (1D Block, 2D Grid)
    dim3 blockDim(BLOCK_SIZE); 
    dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);

    // 6. Warmup 预热
    sgemm_block_tiling<BM, BN, BK, BLOCK_SIZE>
        <<<gridDim, blockDim>>>(d_A, d_B, d_C, M, K, N);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 7. 正确性校验
    CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, size_C, cudaMemcpyDeviceToHost));
    if (!verify_result(h_A, h_B, h_C, M, K, N)) {
        return -1;
    }

    // 8. 精确计时循环
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < num_iterations; ++i) {
        sgemm_block_tiling<BM, BN, BK, BLOCK_SIZE>
            <<<gridDim, blockDim>>>(d_A, d_B, d_C, M, K, N);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
    float avg_time_ms = milliseconds / num_iterations;

    // 9. 计算性能指标 (GFLOPS & TFLOPS)
    double total_flops = 2.0 * (double)M * (double)N * (double)K;
    double gflops = (total_flops * 1e-9) / (avg_time_ms * 1e-3);
    double tflops = gflops / 1000.0;

    std::cout << "--------------------------------------------------" << std::endl;
    std::cout << "Performance Metrics:" << std::endl;
    std::cout << "Average Time   : " << avg_time_ms << " ms" << std::endl;
    std::cout << "Throughput     : " << gflops << " GFLOPS (" << tflops << " TFLOPS)" << std::endl;
    std::cout << "==================================================" << std::endl;

    // 10. 清理资源
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    return 0;
}