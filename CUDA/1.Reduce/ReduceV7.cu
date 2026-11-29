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

// 优化后的 Warp 内规约
__device__ __forceinline__ float warpReduceSum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// 终极性能版：float4 向量化 + 限制 Grid Size 的 Grid-Stride Loop
__global__ void reduce_vectorized_grid_stride(const float* __restrict__ input, float* __restrict__ output, int n) {
    int tid = threadIdx.x;
    int lane = tid % 32;
    int wid  = tid / 32;

    // 将输入指针断言/转换为 float4 向量化指针
    const float4* input4 = reinterpret_cast<const float4*>(input);
    int n4 = n / 4;

    float sum = 0.0f;

    // Grid-Stride Loop: 限制 Grid 数量后，线程在此密集循环吞吐数据
    int start_idx = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    for (int idx = start_idx; idx < n4; idx += stride) {
        float4 data = input4[idx]; // 编译为 LDG.128 向量化加载
        sum += data.x + data.y + data.z + data.w;
    }

    // 处理 tail 尾部元素（若 n 不能被 4 整除）
    for (int idx = n4 * 4 + start_idx; idx < n; idx += stride) {
        sum += input[idx];
    }

    // 1. Warp 内规约
    sum = warpReduceSum(sum);

    // 2. Block 内 Warp 间规约
    __shared__ float warp_results[32];
    if (lane == 0) {
        warp_results[wid] = sum;
    }
    __syncthreads();

    int num_warps = blockDim.x / 32;
    if (wid == 0) {
        sum = (lane < num_warps) ? warp_results[lane] : 0.0f;
        sum = warpReduceSum(sum);
    }

    // 3. 写回 Block 局部和
    if (tid == 0) {
        output[blockIdx.x] = sum;
    }
}

int main() {
    const int N = 1 << 26; // 67,108,864 个元素 (256 MB)
    const int block_size = 256;
    
    // 关键修正 1：将 Grid Size 限制在 256 个 Block！
    // 彻底解放 GPU 硬件 wave 调度，并让每个线程循环处理 256 个元素
    const int grid_size = 256; 

    size_t input_bytes = N * sizeof(float);
    size_t output_bytes = grid_size * sizeof(float);

    std::cout << "=================== CUDA Benchmarking (Optimized) ===================" << std::endl;
    std::cout << "Data size   : " << N << " elements (" << input_bytes / (1024.0 * 1024.0) << " MB)" << std::endl;
    std::cout << "Block size  : " << block_size << std::endl;
    std::cout << "Grid size   : " << grid_size << " (Fixed Grid-Stride)" << std::endl;

    std::vector<float> h_input(N, 1.0f);
    std::vector<float> h_output(grid_size, 0.0f);

    float *d_input = nullptr, *d_output = nullptr;
    CHECK_CUDA(cudaMalloc(&d_input, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_output, output_bytes));
    CHECK_CUDA(cudaMemcpy(d_input, h_input.data(), input_bytes, cudaMemcpyHostToDevice));

    // Warm-up 预热
    for (int i = 0; i < 5; ++i) {
        reduce_vectorized_grid_stride<<<grid_size, block_size>>>(d_input, d_output, N);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // 计时
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    const int iterations = 100;
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        reduce_vectorized_grid_stride<<<grid_size, block_size>>>(d_input, d_output, N);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_time_ms = 0;
    CHECK_CUDA(cudaEventElapsedTime(&total_time_ms, start, stop));
    float avg_time_ms = total_time_ms / iterations;

    // 带宽计算：读 256MB + 写 grid_size * 4 B
    double bandwidth_GBs = (input_bytes + output_bytes) / (avg_time_ms / 1000.0) / 1e9;

    // 校验
    CHECK_CUDA(cudaMemcpy(h_output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost));
    double gpu_result = 0.0;
    for (int i = 0; i < grid_size; ++i) {
        gpu_result += h_output[i];
    }

    std::cout << "---------------------------------------------------------------------" << std::endl;
    std::cout << "Avg Kernel Time : " << avg_time_ms << " ms" << std::endl;
    std::cout << "Effective B/W   : " << bandwidth_GBs << " GB/s" << std::endl;
    std::cout << "GPU Result      : " << gpu_result << " (Ref: " << N << ")" << std::endl;
    
    if (std::abs(gpu_result - (double)N) < 1e-1) {
        std::cout << "Validation      : PASSED!" << std::endl;
    } else {
        std::cout << "Validation      : FAILED!" << std::endl;
    }

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));

    return 0;
}