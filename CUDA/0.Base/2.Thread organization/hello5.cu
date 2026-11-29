#include <cstdio>

__global__ void hello_from_gpu() 
{
    const int bid = blockIdx.x;
    const int tidx = threadIdx.x;
    const int tidy = threadIdx.y;
    printf("Hello World from block %d, thread-(%d, %d)!\n", bid, tidx, tidy);
}

int main() 
{
    const dim3 block_size(2, 4);

    // Launch kernel with 2 blocks, each with a 2D grid of 2x4 threads
    hello_from_gpu<<<2, block_size>>>();

    // Wait for GPU to finish before accessing on host
    cudaDeviceSynchronize();
    
    return 0;
}