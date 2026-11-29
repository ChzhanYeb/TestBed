#include <stdio.h>

__global__ void hello_from_gpu() 
{
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    printf("Hello World from block %d, thread %d!\n", bid, tid);
}

int main() 
{
    // Launch kernel with 2 blocks and 4 threads per block
    hello_from_gpu<<<2, 4>>>();
    
    // Wait for GPU to finish before accessing on host
    cudaDeviceSynchronize();
    
    return 0;
}