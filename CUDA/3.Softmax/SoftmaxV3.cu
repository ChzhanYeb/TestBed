#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <cuda_runtime.h>

// -----------------------------------------------------------------------------
// 待测试 Kernel: V3 (向量化加载 float4)
// -----------------------------------------------------------------------------

// Warp 内规约：Max
__device__ float warpReduceMax(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// Warp 内规约：Sum
__device__ float warpReduceSum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// 两级规约：Block 内 Max
__device__ float blockReduceMaxShuffle(float val) {
    __shared__ float warp_max[32];

    int lane = threadIdx.x % 32;
    int wid  = threadIdx.x / 32;

    val = warpReduceMax(val);

    if (lane == 0) warp_max[wid] = val;
    __syncthreads();

    int num_warps = blockDim.x / 32;
    val = (lane < num_warps) ? warp_max[lane] : -INFINITY;
    if (wid == 0) val = warpReduceMax(val);

    // 广播结果给所有线程
    __shared__ float block_result;
    if (threadIdx.x == 0) block_result = val;
    __syncthreads();
    return block_result;
}

// 两级规约：Block 内 Sum
__device__ float blockReduceSumShuffle(float val) {
    __shared__ float warp_sum[32];

    int lane = threadIdx.x % 32;
    int wid  = threadIdx.x / 32;

    val = warpReduceSum(val);

    if (lane == 0) warp_sum[wid] = val;
    __syncthreads();

    int num_warps = blockDim.x / 32;
    val = (lane < num_warps) ? warp_sum[lane] : 0.0f;
    if (wid == 0) val = warpReduceSum(val);

    __shared__ float block_result;
    if (threadIdx.x == 0) block_result = val;
    __syncthreads();
    return block_result;
}

// V3: float4 向量化加载
__global__ void softmax(float* input, float* output, int M, int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    float* x = input  + row * N;
    float* y = output + row * N;

    // 向量化指针
    float4* x4 = reinterpret_cast<float4*>(x);
    float4* y4 = reinterpret_cast<float4*>(y);
    int N4 = N / 4;

    // Pass 1: 向量化求最大值
    float local_max = -INFINITY;
    for (int i = tid; i < N4; i += blockDim.x)
    {
        float4 data = x4[i];
        local_max = fmaxf(local_max, fmaxf(fmaxf(data.x,data.y), fmaxf(data.z, data.w)));
    }

    // 处理尾部元素
    for (int i = N4 * 4 + tid; i < N; i += blockDim.x)
    {
        local_max = fmaxf(local_max, x[i]);
    }
    float max_val = blockReduceMaxShuffle(local_max);
    
    // Pass 2: 向量化求指数和
    float local_sum = 0.0f;
    for (int i = tid; i < N4; i += blockDim.x)
    {
        float4 data = x4[i];
        local_sum += expf(data.x - max_val) + expf(data.y - max_val)
                   + expf(data.z - max_val) + expf(data.w - max_val);
    }
    for (int i = N4 * 4 + tid; i < N; i += blockDim.x)
    {
        local_sum += expf(x[i] - max_val);
    }
    float sum = blockReduceSumShuffle(local_sum);

    // Pass 3: 向量化归一
    float inv_sum = 1.0f / sum;
    for (int i = tid; i < N4; i += blockDim.x)
    {
        float4 result, data = x4[i];
        result.x = expf(data.x - max_val) * inv_sum;
        result.y = expf(data.y - max_val) * inv_sum;
        result.z = expf(data.z - max_val) * inv_sum;
        result.w = expf(data.w - max_val) * inv_sum;
        y4[i] = result;
    }
    for (int i = N4 * 4 + tid; i < N; i += blockDim.x)
    {
        y[i] = expf(x[i] - max_val) * inv_sum;
    }
}


// -----------------------------------------------------------------------------
// CPU 参考实现 (基准线)
// -----------------------------------------------------------------------------
void softmax_cpu(const float* input, float* output, int M, int N) {
    for (int m = 0; m < M; ++m) {
        const float* x = input + m * N;
        float* y = output + m * N;

        float max_val = -INFINITY;
        for (int n = 0; n < N; ++n) max_val = std::max(max_val, x[n]);

        float sum = 0.0f;
        for (int n = 0; n < N; ++n) {
            y[n] = std::exp(x[n] - max_val);
            sum += y[n];
        }

        float inv_sum = 1.0f / sum;
        for (int n = 0; n < N; ++n) y[n] *= inv_sum;
    }
}

// 精度比对函数
bool check_correctness(const float* cpu_out, const float* gpu_out, int size, float atol = 1e-5f, float rtol = 1e-4f) {
    for (int i = 0; i < size; ++i) {
        float diff = std::abs(cpu_out[i] - gpu_out[i]);
        float max_val = std::max(std::abs(cpu_out[i]), std::abs(gpu_out[i]));
        if (diff > atol && diff > rtol * max_val) {
            std::cout << "[ERROR] Check failed at index " << i 
                      << ": CPU=" << cpu_out[i] << ", GPU=" << gpu_out[i] 
                      << ", Diff=" << diff << std::endl;
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// V1 专属测试基准函数
// -----------------------------------------------------------------------------
void run_benchmark(int M, int N, int warmup_iters = 5, int test_iters = 20) {
    size_t num_elements = (size_t)M * N;
    size_t bytes = num_elements * sizeof(float);

    std::cout << "========================================================\n";
    std::cout << " Testing Softmax V3 | M = " << M << ", N = " << N 
              << " (" << (bytes * 2.0 / 1024 / 1024) << " MB Data Traffic)\n";
    std::cout << "========================================================\n";

    // 1. 数据准备
    std::vector<float> h_in(num_elements);
    std::vector<float> h_out_cpu(num_elements);
    std::vector<float> h_out_gpu(num_elements);

    for (size_t i = 0; i < num_elements; ++i) {
        h_in[i] = static_cast<float>(rand()) / RAND_MAX * 10.0f - 5.0f;
    }

    softmax_cpu(h_in.data(), h_out_cpu.data(), M, N);

    float *d_in = nullptr, *d_out = nullptr;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);
    cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice);

    // 2. V1 的 Execution Configuration 计算
    // 选择适合 N 维度的 threads_per_block（要求 2 的幂次）
    int threads_per_block = 256;
    if (N <= 64)        threads_per_block = 32;
    else if (N <= 256)   threads_per_block = 128;
    else if (N <= 1024)  threads_per_block = 256;
    else                threads_per_block = 1024; // 硬件单 Block 线程上限

    // 一个 Block 处理一行，Grid 大小直接设为 M
    dim3 grid_dim(M);
    dim3 block_dim(threads_per_block);
    size_t smem_bytes = threads_per_block * sizeof(float);

    std::cout << " Launch Config     : Grid(" << M << "), Block(" << threads_per_block 
              << "), SharedMem(" << smem_bytes << " Bytes)\n";

    // 3. 正确性校验
    softmax<<<grid_dim, block_dim, smem_bytes>>>(d_in, d_out, M, N);
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cout << "[CUDA ERROR] " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_in);
        cudaFree(d_out);
        return;
    }

    cudaMemcpy(h_out_gpu.data(), d_out, bytes, cudaMemcpyDeviceToHost);
    bool is_correct = check_correctness(h_out_cpu.data(), h_out_gpu.data(), num_elements);
    std::cout << " Correctness Check : " << (is_correct ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m") << "\n";

    if (!is_correct) {
        cudaFree(d_in);
        cudaFree(d_out);
        return;
    }

    // 4. Warmup 阶段
    for (int i = 0; i < warmup_iters; ++i) {
        softmax<<<grid_dim, block_dim, smem_bytes>>>(d_in, d_out, M, N);
    }
    cudaDeviceSynchronize();

    // 5. 性能测量
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < test_iters; ++i) {
        softmax<<<grid_dim, block_dim, smem_bytes>>>(d_in, d_out, M, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float total_time_ms = 0.0f;
    cudaEventElapsedTime(&total_time_ms, start, stop);
    float avg_time_ms = total_time_ms / test_iters;

    // 有效带宽计算 (理论最小读写数据量: 读 1 次 x + 写 1 次 y)
    double min_io_bytes = 2.0 * bytes; 
    double bandwidth_gb_s = (min_io_bytes / (avg_time_ms / 1000.0)) / 1e9;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << " Average Latency   : " << avg_time_ms << " ms\n";
    std::cout << " Effective Bandwidth: " << bandwidth_gb_s << " GB/s\n\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_in);
    cudaFree(d_out);
    
}

// -----------------------------------------------------------------------------
// Main 函数
// -----------------------------------------------------------------------------
int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Device: " << prop.name << "\n\n";

    // 常见 Shape 测试
    run_benchmark(65536, 128);   // Large M, Small N
    run_benchmark(8192, 1024);   // Balanced Shape (典型的 Transformer Head/Seq)
    run_benchmark(512, 32768);  // Small M, Large N (跨步遍历极大 N)

    return 0;
}
