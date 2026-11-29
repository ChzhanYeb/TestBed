#include <iostream>
#include <vector>
#include <numeric>
#include <cmath>
#include <cuda_runtime.h>

// CUDA 错误检查宏
#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at line " << __LINE__ << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// 待测试的 Reduce V0 Kernel (朴素版本)
__global__ void reduce(float* input, float* output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // 将全局内存数据加载到共享内存
    smem[tid] = (gid < n) ? input[gid] : 0.0f;
    __syncthreads();

    // 树形规约：步长从 1 开始逐步翻倍 (会产生严重的 Warp Divergence)
    for (int step = 1; step < blockDim.x; step *= 2) {
        if (tid % (2 * step) == 0) {
            smem[tid] += smem[tid + step];
        }
        __syncthreads();
    }

    // 每个 Block 的结果写回全局内存
    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

int main() {
    // 1. 统一测试规模至 64M 个 float 元素 (256 MB)
    const int N = 1 << 26; // 67,108,864 个元素
    const int block_size = 256;
    
    // v0 版本每个 Block 严格对应 block_size 个元素
    const int grid_size = (N + block_size - 1) / block_size;

    size_t input_bytes = N * sizeof(float);
    size_t output_bytes = grid_size * sizeof(float);

    std::cout << "=================== CUDA Benchmarking (Reduce V0) ===================" << std::endl;
    std::cout << "Data size   : " << N << " elements (" << input_bytes / (1024.0 * 1024.0) << " MB)" << std::endl;
    std::cout << "Block size  : " << block_size << std::endl;
    std::cout << "Grid size   : " << grid_size << std::endl;

    // 2. 主机端 (CPU) 内存分配与初始化
    std::vector<float> h_input(N, 1.0f); // 填充全 1，预期总和为 N
    std::vector<float> h_output(grid_size, 0.0f);

    // 3. 设备端 (GPU) 内存分配与数据传输
    float *d_input = nullptr;
    float *d_output = nullptr;
    CHECK_CUDA(cudaMalloc(&d_input, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_output, output_bytes));
    CHECK_CUDA(cudaMemcpy(d_input, h_input.data(), input_bytes, cudaMemcpyHostToDevice));

    size_t shared_mem_size = block_size * sizeof(float);

    // 4. Warm-up 预热（消除 GPU 升频与 Context 建立干扰）
    for (int i = 0; i < 5; ++i) {
        reduce<<<grid_size, block_size, shared_mem_size>>>(d_input, d_output, N);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // 5. 使用 CUDA Event 进行高精度计时（循环 100 次）
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    const int iterations = 100;
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        reduce<<<grid_size, block_size, shared_mem_size>>>(d_input, d_output, N);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_time_ms = 0;
    CHECK_CUDA(cudaEventElapsedTime(&total_time_ms, start, stop));
    float avg_time_ms = total_time_ms / iterations;

    // 计算有效内存吞吐带宽 (GB/s)
    double bandwidth_GBs = (input_bytes + output_bytes) / (avg_time_ms / 1000.0) / 1e9;

    // 6. 结果校验
    CHECK_CUDA(cudaMemcpy(h_output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost));
    
    // CPU 端进行第二阶段累加 (使用 double 预防浮点精度丢失)
    double gpu_result = 0.0;
    for (int i = 0; i < grid_size; ++i) {
        gpu_result += h_output[i];
    }

    std::cout << "---------------------------------------------------------------------" << std::endl;
    std::cout << "Avg Kernel Time : " << avg_time_ms << " ms" << std::endl;
    std::cout << "Effective B/W   : " << bandwidth_GBs << " GB/s" << std::endl;
    std::cout << "GPU Reduce Result: " << gpu_result << " (Reference: " << N << ")" << std::endl;

    if (std::abs(gpu_result - (double)N) < 1e-1) {
        std::cout << "Validation      : PASSED!" << std::endl;
    } else {
        std::cout << "Validation      : FAILED!" << std::endl;
    }

    // 7. 资源清理
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));

    return 0;
}