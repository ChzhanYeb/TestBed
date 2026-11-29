#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <cuda_runtime.h>

// -----------------------------------------------------------------------------
// 待测试 Kernel: FlashAttention V1
// -----------------------------------------------------------------------------

// ============================================================================
// V5 - RTX 4060 Laptop / Ada SM89
//
// Strategy:
//
// N <= 128:
//     Single-warp softmax
//     - 1 warp / row
//     - 全部数据 register
//     - 无 shared-memory reduction
//
// N <= 1024:
//     Multi-warp softmax
//     - 一个 block / row
//     - 每线程少量 register
//     - warp -> shared -> warp reduction
//
// N > 1024:
//     Tiled online softmax
//     - 不再缓存整行
//     - 限制 register pressure
//     - 第一遍 online max/sum
//     - 第二遍重新读取 input 写 output
//
// 你的 run_benchmark() 完全不用修改。
// ============================================================================


// ----------------------------------------------------------------------------
// Warp reduction: max
// ----------------------------------------------------------------------------
__device__ __forceinline__
float warp_reduce_max(float v)
{
    constexpr unsigned MASK = 0xffffffffu;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(
            v,
            __shfl_down_sync(MASK, v, offset)
        );
    }

    return v;
}


// ----------------------------------------------------------------------------
// Warp reduction: sum
// ----------------------------------------------------------------------------
__device__ __forceinline__
float warp_reduce_sum(float v)
{
    constexpr unsigned MASK = 0xffffffffu;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(MASK, v, offset);
    }

    return v;
}


// ----------------------------------------------------------------------------
// Warp broadcast
// ----------------------------------------------------------------------------
__device__ __forceinline__
float warp_broadcast(float v)
{
    return __shfl_sync(
        0xffffffffu,
        v,
        0
    );
}


// ============================================================================
// V5 Softmax
// ============================================================================

__global__
__launch_bounds__(1024, 1)
void softmax(float* __restrict__ input,
             float* __restrict__ output,
             int M,
             int N)
{
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int row = blockIdx.x;

    if (row >= M)
        return;

    float* __restrict__ x =
        input + static_cast<size_t>(row) * N;

    float* __restrict__ y =
        output + static_cast<size_t>(row) * N;


    // =========================================================================
    // PATH 1
    //
    // N <= 128
    //
    // 一个 warp 处理一整行。
    //
    // 你的 N=128 case:
    //
    //     32 threads
    //     每线程 4 elements
    //
    // 不需要 shared memory。
    // =========================================================================

    if (N <= 128)
    {
        // ------------------------------------------------------------
        // register cache
        // ------------------------------------------------------------

        float v0 = -INFINITY;
        float v1 = -INFINITY;
        float v2 = -INFINITY;
        float v3 = -INFINITY;

        if (lane < N)
            v0 = x[lane];

        if (lane + 32 < N)
            v1 = x[lane + 32];

        if (lane + 64 < N)
            v2 = x[lane + 64];

        if (lane + 96 < N)
            v3 = x[lane + 96];


        // ------------------------------------------------------------
        // local max
        // ------------------------------------------------------------

        float local_max = fmaxf(
            fmaxf(v0, v1),
            fmaxf(v2, v3)
        );

        float row_max =
            warp_reduce_max(local_max);

        row_max =
            warp_broadcast(row_max);


        // ------------------------------------------------------------
        // local sum
        // ------------------------------------------------------------

        float local_sum = 0.0f;

        if (lane < N)
            local_sum += __expf(v0 - row_max);

        if (lane + 32 < N)
            local_sum += __expf(v1 - row_max);

        if (lane + 64 < N)
            local_sum += __expf(v2 - row_max);

        if (lane + 96 < N)
            local_sum += __expf(v3 - row_max);


        float row_sum =
            warp_reduce_sum(local_sum);

        row_sum =
            warp_broadcast(row_sum);

        float inv_sum = 1.0f / row_sum;


        // ------------------------------------------------------------
        // write
        // ------------------------------------------------------------

        if (lane < N)
            y[lane] = __expf(v0 - row_max) * inv_sum;

        if (lane + 32 < N)
            y[lane + 32] =
                __expf(v1 - row_max) * inv_sum;

        if (lane + 64 < N)
            y[lane + 64] =
                __expf(v2 - row_max) * inv_sum;

        if (lane + 96 < N)
            y[lane + 96] =
                __expf(v3 - row_max) * inv_sum;

        return;
    }


    // =========================================================================
    // PATH 2
    //
    // 128 < N <= 1024
    //
    // 你的 N=1024 case:
    //
    //     block = 256
    //     8 warps
    //     4 elements/thread
    //
    // 不缓存整行，只缓存少量 register。
    // =========================================================================

    if (N <= 1024)
    {
        // ------------------------------------------------------------
        // local max
        // ------------------------------------------------------------

        float local_max = -INFINITY;

        for (int i = tid;
             i < N;
             i += blockDim.x)
        {
            local_max =
                fmaxf(local_max, x[i]);
        }


        // ------------------------------------------------------------
        // warp max
        // ------------------------------------------------------------

        local_max =
            warp_reduce_max(local_max);


        // ------------------------------------------------------------
        // warp result
        // ------------------------------------------------------------

        __shared__ float warp_max[32];

        if (lane == 0)
            warp_max[warp] = local_max;

        __syncthreads();


        // ------------------------------------------------------------
        // first warp reduces warp maxima
        // ------------------------------------------------------------

        float row_max = -INFINITY;

        if (warp == 0)
        {
            const int num_warps =
                (blockDim.x + 31) >> 5;

            row_max =
                (lane < num_warps)
                ? warp_max[lane]
                : -INFINITY;

            row_max =
                warp_reduce_max(row_max);

            row_max =
                warp_broadcast(row_max);
        }


        // ------------------------------------------------------------
        // broadcast row_max
        // ------------------------------------------------------------

        __shared__ float shared_row_max;

        if (tid == 0)
            shared_row_max = row_max;

        __syncthreads();

        row_max = shared_row_max;


        // ------------------------------------------------------------
        // local sum
        // ------------------------------------------------------------

        float local_sum = 0.0f;

        for (int i = tid;
             i < N;
             i += blockDim.x)
        {
            local_sum +=
                __expf(x[i] - row_max);
        }


        // ------------------------------------------------------------
        // warp sum
        // ------------------------------------------------------------

        local_sum =
            warp_reduce_sum(local_sum);


        __shared__ float warp_sum[32];

        if (lane == 0)
            warp_sum[warp] = local_sum;

        __syncthreads();


        // ------------------------------------------------------------
        // final sum
        // ------------------------------------------------------------

        float row_sum = 0.0f;

        if (warp == 0)
        {
            const int num_warps =
                (blockDim.x + 31) >> 5;

            row_sum =
                (lane < num_warps)
                ? warp_sum[lane]
                : 0.0f;

            row_sum =
                warp_reduce_sum(row_sum);

            row_sum =
                warp_broadcast(row_sum);
        }


        // ------------------------------------------------------------
        // broadcast inverse sum
        // ------------------------------------------------------------

        __shared__ float shared_inv_sum;

        if (tid == 0)
            shared_inv_sum = 1.0f / row_sum;

        __syncthreads();

        const float inv_sum =
            shared_inv_sum;


        // ------------------------------------------------------------
        // final write
        //
        // 第二次读取 input。
        //
        // 对 N=1024，这通常比维持大 register cache 更划算。
        // ------------------------------------------------------------

        for (int i = tid;
             i < N;
             i += blockDim.x)
        {
            y[i] =
                __expf(x[i] - row_max)
                * inv_sum;
        }

        return;
    }


    // =========================================================================
    // PATH 3
    //
    // N > 1024
    //
    // Large-N tiled online softmax
    //
    // 关键变化：
    //
    // 不再：
    //
    //     float reg_cache[32]
    //
    // 对 1024 threads 来说，这会产生非常高的 register pressure。
    //
    // 改成：
    //
    //     tile -> online max/sum
    //
    // 第一遍：
    //
    //     global -> registers -> online reduction
    //
    // 第二遍：
    //
    //     global -> output
    //
    // 牺牲一次 input load，换取更好的 occupancy / 避免 spilling。
    // =========================================================================


    // -------------------------------------------------------------------------
    // 每个 thread 负责一个连续 tile。
    //
    // tile size 根据 blockDim.x 自动决定。
    // 对你的 N=32768 / block=1024：
    //
    // 每线程：
    //     32 global loads
    //
    // 但是每次只使用一个 register。
    // -------------------------------------------------------------------------

    float thread_max = -INFINITY;


    // -------------------------------------------------------------------------
    // PASS 1
    //
    // local max
    // -------------------------------------------------------------------------

    for (int i = tid;
         i < N;
         i += blockDim.x)
    {
        thread_max =
            fmaxf(thread_max, x[i]);
    }


    // -------------------------------------------------------------------------
    // warp max
    // -------------------------------------------------------------------------

    thread_max =
        warp_reduce_max(thread_max);


    __shared__ float smem_max[32];

    if (lane == 0)
        smem_max[warp] = thread_max;

    __syncthreads();


    // -------------------------------------------------------------------------
    // final max
    // -------------------------------------------------------------------------

    float row_max = -INFINITY;

    if (warp == 0)
    {
        const int num_warps =
            (blockDim.x + 31) >> 5;

        row_max =
            (lane < num_warps)
            ? smem_max[lane]
            : -INFINITY;

        row_max =
            warp_reduce_max(row_max);

        row_max =
            warp_broadcast(row_max);
    }


    __shared__ float final_max;

    if (tid == 0)
        final_max = row_max;

    __syncthreads();

    row_max = final_max;


    // -------------------------------------------------------------------------
    // PASS 2
    //
    // sum(exp(x-max))
    // -------------------------------------------------------------------------

    float thread_sum = 0.0f;

    for (int i = tid;
         i < N;
         i += blockDim.x)
    {
        thread_sum +=
            __expf(x[i] - row_max);
    }


    // -------------------------------------------------------------------------
    // warp sum
    // -------------------------------------------------------------------------

    thread_sum =
        warp_reduce_sum(thread_sum);


    __shared__ float smem_sum[32];

    if (lane == 0)
        smem_sum[warp] = thread_sum;

    __syncthreads();


    // -------------------------------------------------------------------------
    // final sum
    // -------------------------------------------------------------------------

    float row_sum = 0.0f;

    if (warp == 0)
    {
        const int num_warps =
            (blockDim.x + 31) >> 5;

        row_sum =
            (lane < num_warps)
            ? smem_sum[lane]
            : 0.0f;

        row_sum =
            warp_reduce_sum(row_sum);

        row_sum =
            warp_broadcast(row_sum);
    }


    __shared__ float final_inv_sum;

    if (tid == 0)
        final_inv_sum = 1.0f / row_sum;

    __syncthreads();

    const float inv_sum =
        final_inv_sum;


    // -------------------------------------------------------------------------
    // PASS 3
    //
    // output
    //
    // N=32768:
    //
    //     每个线程顺序读取 32 个 float
    //     然后立即写出
    //
    // 没有 32-float register array。
    // -------------------------------------------------------------------------

    for (int i = tid;
         i < N;
         i += blockDim.x)
    {
        y[i] =
            __expf(x[i] - row_max)
            * inv_sum;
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
    std::cout << " Testing FlashSoftmax V1 | M = " << M << ", N = " << N 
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
              << ")\n";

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
