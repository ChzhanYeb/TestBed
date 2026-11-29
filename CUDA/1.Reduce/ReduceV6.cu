#include <iostream>
#include <vector>
#include <numeric>
#include <cmath>
#include <cuda_runtime.h>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at line " << __LINE__ << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

__device__ float warpReduceSum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// 示例：利用 Warp Shuffle + 单线程加载 2 元素的 Kernel (V4/高级版)
__global__ void reduce_advanced(float* input, float* output, int n) {
    int tid = threadIdx.x;
    // 关键修正：每个 Block 处理 2 * blockDim.x 个元素
    int gid = blockIdx.x * (blockDim.x * 2) + threadIdx.x;
    int lane = tid % 32;
    int wid  = tid / 32;

    float val = 0.0f;
    if (gid < n)              val += input[gid];
    if (gid + blockDim.x < n) val += input[gid + blockDim.x];

    val = warpReduceSum(val);

    __shared__ float warp_results[32];
    if (lane == 0) {
        warp_results[wid] = val;
    }
    __syncthreads();

    int num_warps = blockDim.x / 32;
    if (wid == 0) {
        val = (lane < num_warps) ? warp_results[lane] : 0.0f;
        val = warpReduceSum(val);
    }

    if (tid == 0) output[blockIdx.x] = val;
}

int main() {
    // 1. 扩大数据规模至 64M 个 float (256 MB)，大幅拉开带宽差距
    const int N = 1 << 26; // 67,108,864 个元素
    const int block_size = 256;
    
    // 关键修正：每个 Block 处理 2 * block_size 个元素
    const int elements_per_block = block_size * 2; 
    const int grid_size = (N + elements_per_block - 1) / elements_per_block;

    size_t input_bytes = N * sizeof(float);
    size_t output_bytes = grid_size * sizeof(float);

    std::cout << "=================== CUDA Benchmarking ===================" << std::endl;
    std::cout << "Data size   : " << N << " elements (" << input_bytes / (1024.0 * 1024.0) << " MB)" << std::endl;
    std::cout << "Block size  : " << block_size << std::endl;
    std::cout << "Grid size   : " << grid_size << std::endl;

    // 2. 内存分配与初始化
    std::vector<float> h_input(N, 1.0f);
    std::vector<float> h_output(grid_size, 0.0f);

    float *d_input = nullptr, *d_output = nullptr;
    CHECK_CUDA(cudaMalloc(&d_input, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_output, output_bytes));
    CHECK_CUDA(cudaMemcpy(d_input, h_input.data(), input_bytes, cudaMemcpyHostToDevice));

    // 3. Warm-up 预热（排除 CUDA Context 初始化和 GPU 频率抖动）
    for (int i = 0; i < 5; ++i) {
        reduce_advanced<<<grid_size, block_size>>>(d_input, d_output, N);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // 4. 使用 CUDA Event 进行高精度计时（循环执行 100 次）
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    const int iterations = 100;
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        reduce_advanced<<<grid_size, block_size>>>(d_input, d_output, N);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_time_ms = 0;
    CHECK_CUDA(cudaEventElapsedTime(&total_time_ms, start, stop));
    float avg_time_ms = total_time_ms / iterations;

    // 计算有效内存吞吐带宽 (GB/s)
    // Reduce 是 Memory-Bound 任务，读取 256MB，写入 grid_size * 4 B
    double bandwidth_GBs = (input_bytes + output_bytes) / (avg_time_ms / 1000.0) / 1e9;

    // 5. 结果校验
    CHECK_CUDA(cudaMemcpy(h_output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost));
    double gpu_result = 0.0;
    for (int i = 0; i < grid_size; ++i) {
        gpu_result += h_output[i];
    }

    std::cout << "--------------------------------------------------------" << std::endl;
    std::cout << "Avg Kernel Time : " << avg_time_ms << " ms" << std::endl;
    std::cout << "Effective B/W   : " << bandwidth_GBs << " GB/s" << std::endl;
    std::cout << "GPU Result      : " << gpu_result << " (Ref: " << N << ")" << std::endl;
    
    if (std::abs(gpu_result - (double)N) < 1e-1) {
        std::cout << "Validation      : PASSED!" << std::endl;
    } else {
        std::cout << "Validation      : FAILED!" << std::endl;
    }

    // 清理
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));

    return 0;
}