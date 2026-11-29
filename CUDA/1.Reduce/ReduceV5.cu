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

__device__ void warpReduce(volatile float* smem, int tid)
{
    smem[tid] += smem[tid+32];
    smem[tid] += smem[tid+16];
    smem[tid] += smem[tid+8];
    smem[tid] += smem[tid+4];
    smem[tid] += smem[tid+2];
    smem[tid] += smem[tid+1];
}

// 待测试的 Reduce Kernel
template <int BLOCK_SIZE>
__global__ void reduce(float* input, float* output, int n) {
    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * (BLOCK_SIZE * 2) + threadIdx.x;

    // 每个线程加载 2 个相距 blockDim.x 的元素并求和
    float val = 0.0f;
    if (gid < n)              val += input[gid];
    if (gid + BLOCK_SIZE < n) val += input[gid + BLOCK_SIZE];
    smem[tid] = val;
    __syncthreads();

    // 编译期展开：BLOCK_SIZE 已知，不满足的分支会被编译器直接删除
    if (BLOCK_SIZE >= 512) { if (tid < 256) smem[tid] += smem[tid + 256]; __syncthreads(); }
    if (BLOCK_SIZE >= 256) { if (tid < 128) smem[tid] += smem[tid + 128]; __syncthreads(); }
    if (BLOCK_SIZE >= 128) { if (tid <  64) smem[tid] += smem[tid +  64]; __syncthreads(); }

    // 最后 Warp 内展开
    if (tid < 32) {
        volatile float* vsmem = smem;
        if (BLOCK_SIZE >= 64) vsmem[tid] += vsmem[tid + 32];
        vsmem[tid] += vsmem[tid + 16];
        vsmem[tid] += vsmem[tid +  8];
        vsmem[tid] += vsmem[tid +  4];
        vsmem[tid] += vsmem[tid +  2];
        vsmem[tid] += vsmem[tid +  1];
    }  

    if (tid == 0) {
        output[blockIdx.x] = smem[0];
    }
}

int main() {
    // 1. 定义数据规模
    const int N = 1 << 22; // 1048576 个 float 元素
    const int block_size = 256;
    const int grid_size = (N + block_size - 1) / block_size;

    size_t input_bytes = N * sizeof(float);
    size_t output_bytes = grid_size * sizeof(float);

    std::cout << "Data size: " << N << " elements" << std::endl;
    std::cout << "Grid size: " << grid_size << ", Block size: " << block_size << std::endl;

    // 2. 主机端 (CPU) 内存分配与初始化
    std::vector<float> h_input(N, 1.0f); // 填充全 1，预期总和为 N
    std::vector<float> h_output(grid_size, 0.0f);

    // 3. 设备端 (GPU) 内存分配
    float *d_input = nullptr;
    float *d_output = nullptr;
    CHECK_CUDA(cudaMalloc(&d_input, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_output, output_bytes));

    // 4. 将数据从 Host 拷贝到 Device (H2D)
    CHECK_CUDA(cudaMemcpy(d_input, h_input.data(), input_bytes, cudaMemcpyHostToDevice));

    // 5. 启动 Kernel
    // 注意：第三个参数传入 shared memory 的字节大小 (block_size * sizeof(float))
    size_t shared_mem_size = block_size * sizeof(float);
    switch (block_size) {
        case 512: reduce<512><<<grid_size, 512, 512*sizeof(float)>>>(d_input, d_output, N); break;
        case 256: reduce<256><<<grid_size, 256, 256*sizeof(float)>>>(d_input, d_output, N); break;
        case 128: reduce<128><<<grid_size, 128, 128*sizeof(float)>>>(d_input, d_output, N); break;
    }
    
    // 检查 Kernel 启动与执行错误
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // 6. 将各 Block 的规约结果拷贝回 Host (D2H)
    CHECK_CUDA(cudaMemcpy(h_output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost));

    // 7. CPU 侧进行第二阶段规约 (累加所有 Block 的局部和)
    float gpu_result = 0.0f;
    for (int i = 0; i < grid_size; ++i) {
        gpu_result += h_output[i];
    }

    // 8. CPU 侧计算真值并比对验证
    float cpu_result = 0.0f;
    for (int i = 0; i < N; ++i) {
        cpu_result += h_input[i];
    }

    std::cout << "GPU Reduce Result: " << gpu_result << std::endl;
    std::cout << "CPU Reference    : " << cpu_result << std::endl;

    if (std::abs(gpu_result - cpu_result) < 1e-3f) {
        std::cout << "Validation: PASSED!" << std::endl;
    } else {
        std::cout << "Validation: FAILED!" << std::endl;
    }

    // 9. 释放 GPU 内存
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));

    return 0;
}