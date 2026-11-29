#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

// 1. 待测试的 Naive SGEMM Kernel
__global__ void sgemm(const float* A, const float* B, float* C,
                            int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// 检查 CUDA 错误宏
#define CHECK_CUDA(call)                                               \
    do {                                                               \
        cudaError_t err = call;                                       \
        if (err != cudaSuccess) {                                      \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)     \
                      << " at line " << __LINE__ << std::endl;         \
            exit(EXIT_FAILURE);                                        \
        }                                                              \
    } while (0)

int main() {
    // -------------------------------------------------------------
    // 参数配置：选择 4096x4096x4096 以极大化拉开性能差距
    // -------------------------------------------------------------
    const int M = 4096;
    const int N = 4096;
    const int K = 4096;
    const int num_iterations = 10; // 测试循环次数取平均

    size_t size_A = (size_t)M * K * sizeof(float);
    size_t size_B = (size_t)K * N * sizeof(float);
    size_t size_C = (size_t)M * N * sizeof(float);

    std::cout << "==================================================" << std::endl;
    std::cout << "SGEMM Benchmark Setup:" << std::endl;
    std::cout << "Matrix Dimensions: M = " << M << ", N = " << N << ", K = " << K << std::endl;
    std::cout << "Memory Usage: A=" << size_A / (1024 * 1024) << "MB, "
              << "B=" << size_B / (1024 * 1024) << "MB, "
              << "C=" << size_C / (1024 * 1024) << "MB" << std::endl;
    std::cout << "==================================================" << std::endl;

    // 分配 Host 内存
    std::vector<float> h_A(M * K, 1.0f);
    std::vector<float> h_B(K * N, 2.0f);
    std::vector<float> h_C(M * N, 0.0f);

    // 分配 Device 内存
    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, size_A));
    CHECK_CUDA(cudaMalloc(&d_B, size_B));
    CHECK_CUDA(cudaMalloc(&d_C, size_C));

    // 数据拷贝到 Device
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), size_A, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), size_B, cudaMemcpyHostToDevice));

    // 网格与线程块大小配置
    dim3 blockDim(32, 32); // 32x32 = 1024 threads per block
    dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
                 (M + blockDim.y - 1) / blockDim.y);

    // 预热 (Warmup)
    sgemm<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 计时器设置
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // 开始精确计时
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < num_iterations; ++i) {
        sgemm<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
    float avg_time_ms = milliseconds / num_iterations;

    // -------------------------------------------------------------
    // 计算关键性能指标
    // -------------------------------------------------------------
    // FLOPs: 每一个 C(i,j) 需要 K 次乘法和 K 次加法 = 2 * K 次浮点运算
    double total_flops = 2.0 * (double)M * (double)N * (double)K;
    double gflops = (total_flops * 1e-9) / (avg_time_ms * 1e-3);
    double tflops = gflops / 1000.0;

    // Memory Access (Bytes):
    // Naive 每次 k 循环都去全局内存读取 A 和 B
    double bytes_accessed = (double)M * N * K * 2.0 * sizeof(float) + (double)M * N * sizeof(float);
    double bandwidth_gbps = (bytes_accessed * 1e-9) / (avg_time_ms * 1e-3);

    // 输出指标
    std::cout << "Performance Metrics:" << std::endl;
    std::cout << "Average Time   : " << avg_time_ms << " ms" << std::endl;
    std::cout << "Throughput     : " << gflops << " GFLOPS (" << tflops << " TFLOPS)" << std::endl;
    std::cout << "Req Bandwidth  : " << bandwidth_gbps << " GB/s" << std::endl;
    std::cout << "==================================================" << std::endl;

    // 释放资源
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    return 0;
}