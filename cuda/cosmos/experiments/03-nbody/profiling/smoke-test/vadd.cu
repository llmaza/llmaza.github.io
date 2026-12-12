#include <cstdio>
#include <cuda_runtime.h>
__global__ void vadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
int main() {
  const int n = 1 << 20; size_t bytes = n * sizeof(float);
  float *a, *b, *c;
  cudaMallocManaged(&a, bytes); cudaMallocManaged(&b, bytes); cudaMallocManaged(&c, bytes);
  for (int i = 0; i < n; ++i) { a[i] = 1.0f * i; b[i] = 2.0f; }
  vadd<<<(n + 255) / 256, 256>>>(a, b, c, n);
  cudaError_t e = cudaDeviceSynchronize();
  int bad = 0; for (int i = 0; i < n; ++i) if (c[i] != a[i] + 2.0f) ++bad;
  cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
  printf("device=%s sm_%d%d err=%s mismatches=%d\n", p.name, p.major, p.minor, cudaGetErrorString(e), bad);
  return (e != cudaSuccess || bad) ? 1 : 0;
}
