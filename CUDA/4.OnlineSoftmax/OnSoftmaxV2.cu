#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <cuda_runtime.h>

// -----------------------------------------------------------------------------
// 待测试 Kernel: V2
// -----------------------------------------------------------------------------
// Warp 内 Online 合并规约
__device__ void warpReduceOnline(float& m, float& d) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m2 = __shfl_down_sync(0xffffffff, m, offset);
        float d2 = __shfl_down_sync(0xffffffff, d, offset);

        float m_new = fmaxf(m, m2);
        d = d * expf(m - m_new) + d2 * expf(m2 - m_new);
        m = m_new;
    }
}

// V2: float4 向量化加载 + Online Softmax
__global__ void softmax(float* input, float* output, int M, int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % 32;
    int wid  = tid / 32;

    float* x = input  + row * N;
    float* y = output + row * N;

    float4* x4 = reinterpret_cast<float4*>(x);
    float4* y4 = reinterpret_cast<float4*>(y);
    int N4 = N / 4;

    // 第 1 遍：向量化 Online 递推
    float local_m = -INFINITY;
    float local_d = 0.0f;

    for (int i = tid; i < N4; i += blockDim.x) {
        float4 data = x4[i];

        // 对 4 个元素依次更新 (m, d)
        float vals[4] = {data.x, data.y, data.z, data.w};
        for (int k = 0; k < 4; k++) {
            float m_new = fmaxf(local_m, vals[k]);
            local_d = local_d * expf(local_m - m_new) + expf(vals[k] - m_new);
            local_m = m_new;
        }
    }
    // 尾部处理
    for (int i = N4 * 4 + tid; i < N; i += blockDim.x) {
        float xi = x[i];
        float m_new = fmaxf(local_m, xi);
        local_d = local_d * expf(local_m - m_new) + expf(xi - m_new);
        local_m = m_new;
    }

    // 两级 Warp Shuffle 合并（与 V1 相同）
    warpReduceOnline(local_m, local_d);

    __shared__ float warp_m[32];
    __shared__ float warp_d[32];
    if (lane == 0) {
        warp_m[wid] = local_m;
        warp_d[wid] = local_d;
    }
    __syncthreads();

    int num_warps = blockDim.x / 32;
    if (wid == 0) {
        local_m = (lane < num_warps) ? warp_m[lane] : -INFINITY;
        local_d = (lane < num_warps) ? warp_d[lane] : 0.0f;
        warpReduceOnline(local_m, local_d);
    }

    __shared__ float final_m, final_d;
    if (tid == 0) {
        final_m = local_m;
        final_d = local_d;
    }
    __syncthreads();

    float row_max = final_m;
    float inv_sum = 1.0f / final_d;

    // 第 2 遍：向量化归一化
    for (int i = tid; i < N4; i += blockDim.x) {
        float4 data = x4[i];
        float4 result;
        result.x = expf(data.x - row_max) * inv_sum;
        result.y = expf(data.y - row_max) * inv_sum;
        result.z = expf(data.z - row_max) * inv_sum;
        result.w = expf(data.w - row_max) * inv_sum;
        y4[i] = result;
    }
    for (int i = N4 * 4 + tid; i < N; i += blockDim.x) {
        y[i] = expf(x[i] - row_max) * inv_sum;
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
// 测试基准函数
// -----------------------------------------------------------------------------
void run_benchmark(int M, int N, int warmup_iters = 5, int test_iters = 20) {
    size_t num_elements = (size_t)M * N;
    size_t bytes = num_elements * sizeof(float);

    std::cout << "========================================================\n";
    std::cout << " Testing Online Softmax V2 | M = " << M << ", N = " << N 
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
