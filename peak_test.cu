#include <iostream>

#define CHECK_CUDA(x)                                                \
  do {                                                               \
    cudaError_t err = (x);                                           \
    if (err != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error %s:%d: %s\\n", __FILE__, __LINE__, \
              cudaGetErrorString(err));                              \
      exit(1);                                                       \
    }                                                                \
  } while (0)

#define UNROLL 8

template <typename DataT, typename AccumT>
__global__ void peak_test(const DataT * __restrict__ X, const DataT * __restrict__ Y, DataT * __restrict__ Z, uint32_t iters) {
  size_t idx = threadIdx.x + blockDim.x * blockIdx.x;

  volatile DataT X_val = X[idx];
  volatile DataT Y_val = Y[idx];

  volatile AccumT acc[UNROLL];
  for (uint32_t i = 0; i < iters; i++) {
    // ROI
#pragma unroll
    for (uint32_t j = 0; j < UNROLL; j++) {
      acc[j] += (AccumT)X_val * (AccumT)Y_val;
    }
  }

  for (uint32_t j = 0; j < UNROLL; j++) {
    Z[idx * UNROLL + j] = acc[j];
  }
}

int main() {
  using DataT = uint32_t;
  using AccumT = uint64_t;
  size_t grid = 16384;
  size_t block = 256;
  size_t iters = 10000;

  DataT *dX, *dY, *dZ;
  CHECK_CUDA(cudaMalloc(&dX, grid * block * sizeof(DataT)));
  CHECK_CUDA(cudaMalloc(&dY, grid * block * sizeof(DataT)));
  CHECK_CUDA(cudaMalloc(&dZ, UNROLL * grid * block * sizeof(DataT)));
  
  cudaEvent_t evStart, evStop;
  CHECK_CUDA(cudaEventCreate(&evStart));
  CHECK_CUDA(cudaEventCreate(&evStop));

  CHECK_CUDA(cudaEventRecord(evStart));
  peak_test<DataT, AccumT><<<grid, block>>>(dX, dY, dZ, iters);

  CHECK_CUDA(cudaEventRecord(evStop));
    CHECK_CUDA(cudaEventSynchronize(evStop));
    float elapsed;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed, evStart, evStop));
    CHECK_CUDA(cudaEventDestroy(evStart));
    CHECK_CUDA(cudaEventDestroy(evStop));
    float avg_gflops = (grid * block * iters * UNROLL) / (elapsed * 1.0e6f);

    std::cout << "Average GFLOPS: " << avg_gflops << " GFLOPS" << std::endl;

  return 0;
}
