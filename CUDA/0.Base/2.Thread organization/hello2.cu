#include <cstdio>
#include <iostream>

__global__ void hello_from_gpu() 
{
  printf("Hello World from GPU!\n");
}

int main(void) 
{
  // Launch kernel
  hello_from_gpu<<<1, 1>>>();

  // Wait for GPU to finish before accessing on host
  cudaDeviceSynchronize();

  std::cout << "Hello World from CPU!" << std::endl;
  return 0;
}