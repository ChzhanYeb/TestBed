#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <cuda_runtime.h>

// -----------------------------------------------------------------------------
// 待测试 Kernel: V0 朴素实现
// -----------------------------------------------------------------------------
__global__ void softmax(const float* input, float* output, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    const float* x = input  + row * N;
    float* y       = output + row * N;

    // Pass 1: 求最大值
    float max_val = -INFINITY;
    for (int i = 0; i < N; i++) {
        max_val = fmaxf(max_val, x[i]);
    }

    // Pass 2: 指数求和
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum += expf(x[i] - max_val);
    }

    // Pass 3: 归一化
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < N; i++) {
        y[i] = expf(x[i] - max_val) * inv_sum;
    }
}

// -----------------------------------------------------------------------------
// CPU Benchmark & 正确性参考实现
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

// 精度比对函数 (包含绝对误差与相对误差)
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
// 测试主基准函数
// -----------------------------------------------------------------------------
void run_benchmark(int M, int N, int warmup_iters = 5, int test_iters = 20) {
    size_t num_elements = (size_t)M * N;
    size_t bytes = num_elements * sizeof(float);

    std::cout << "========================================================\n";
    std::cout << " Testing Matrix Shape: M = " << M << ", N = " << N 
              << " (" << (bytes * 2.0 / 1024 / 1024) << " MB Read/Write Data)\n";
    std::cout << "========================================================\n";

    // 1. 数据初始化
    std::vector<float> h_in(num_elements);
    std::vector<float> h_out_cpu(num_elements);
    std::vector<float> h_out_gpu(num_elements);

    // 充入非正规数据测试稳定性，含正负数
    for (size_t i = 0; i < num_elements; ++i) {
        h_in[i] = static_cast<float>(rand()) / RAND_MAX * 10.0f - 5.0f;
    }

    // 2. CPU 结果计算（用于校验）
    softmax_cpu(h_in.data(), h_out_cpu.data(), M, N);

    // 3. GPU 内存分配
    float *d_in = nullptr, *d_out = nullptr;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);
    cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice);

    // 4. Kernel 配置参数计算
    int threads_per_block = 256;
    int blocks_per_grid = (M + threads_per_block - 1) / threads_per_block;

    // 5. 正确性校验
    softmax<<<blocks_per_grid, threads_per_block>>>(d_in, d_out, M, N);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out_gpu.data(), d_out, bytes, cudaMemcpyDeviceToHost);

    bool is_correct = check_correctness(h_out_cpu.data(), h_out_gpu.data(), num_elements);
    std::cout << " Correctness Check : " << (is_correct ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m") << "\n";

    if (!is_correct) {
        cudaFree(d_in);
        cudaFree(d_out);
        return;
    }

    // 6. Warmup 阶段 (摒弃驱动/硬件状态切换干扰)
    for (int i = 0; i < warmup_iters; ++i) {
        softmax<<<blocks_per_grid, threads_per_block>>>(d_in, d_out, M, N);
    }
    cudaDeviceSynchronize();

    // 7. 精确计时 (使用 cudaEvent)
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < test_iters; ++i) {
        softmax<<<blocks_per_grid, threads_per_block>>>(d_in, d_out, M, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float total_time_ms = 0.0f;
    cudaEventElapsedTime(&total_time_ms, start, stop);
    float avg_time_ms = total_time_ms / test_iters;

    // 8. 性能计算 (Bandwidth & Flops)
    // 内存吞吐计算：理论最小访存量为 1 次读 input + 1 次写 output = 2 * bytes
    // (注意：V0 实际上重复读取了 input 3 次，但这属于算法实现缺陷，计算吞吐效率时应按理论最小所需访存量算)
    double min_io_bytes = 2.0 * bytes; 
    double bandwidth_gb_s = (min_io_bytes / (avg_time_ms / 1000.0)) / 1e9;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << " Average Latency   : " << avg_time_ms << " ms\n";
    std::cout << " Effective Bandwidth: " << bandwidth_gb_s << " GB/s\n\n";

    // 清理资源
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_in);
    cudaFree(d_out);
}

// -----------------------------------------------------------------------------
// Main: 跑多组典型维度，全面把不同实现的差距拉开
// -----------------------------------------------------------------------------
int main() {
    // 打印 GPU 基本信息
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Device: " << prop.name << "\n\n";

    // Case 1: 行数多，列数极小 (LLM 常见的 Head 维度，如 M=65536, N=128)
    // V0 的内存访问非连续性/未合并访问极其致命
    run_benchmark(65536, 128);

    // Case 2: 典型标准尺寸 (M=8192, N=1024)
    // Warp-level / Block-level reduction 的竞技场
    run_benchmark(8192, 1024);

    // Case 3: 行数少，列数极大 (M=512, N=32768)
    // 需要单个 Row 跨多 Block / 多 Thread 协作，V0 极易暴露出串行循环超长的劣势
    run_benchmark(512, 32768);

    return 0;
}