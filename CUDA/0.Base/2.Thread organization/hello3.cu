#include <stdio.h>

__global__ void hello_from_gpu() 
{
  printf("Hello World from GPU!\n");
}

int main(void) 
{
  // Launch kernel
  hello_from_gpu<<<2, 4>>>();

  // Wait for GPU to finish before accessing on host
  cudaDeviceSynchronize();

  printf("Hello World from CPU!\n");
  return 0;
}