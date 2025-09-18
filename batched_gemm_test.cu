#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <type_traits>

#include "cuda_intrinsic.cuh"

template <typename IdxT>
inline __device__ IdxT smem_swizzle(IdxT idx) {
  constexpr IdxT swizzle_mask = 0xE0;
  return idx ^ ((idx & swizzle_mask) >> 3);
}

#define TILE_K 32

// 128 threads are organized as:
// (2 * WARP_TILE_M * WARP_TILE_N, NUM_WARPS_M, NUM_WARPS_N)
#define WARP_TILE_M 4
#define WARP_TILE_N 4
#define NUM_WARPS_M 4
#define NUM_WARPS_N 4

// Each thread will handle (LOCAL_ITER_M, LOCAL_ITER_N) output at once
#define LOCAL_ITER_M 2
#define LOCAL_ITER_N 2

// For this implementation, M * sizeof(DataT) and N * sizeof(DataT) need to be
// a multiple of 16
template <typename DataT = uint32_t, typename IdxT = uint32_t>
__global__ void gemm_batched(const DataT *__restrict__ X,
                             const DataT *__restrict__ Y, DataT *__restrict__ Z,
                             IdxT B, IdxT M, IdxT N, IdxT K,
                             PrimeInfo<DataT> prinfo) {
  // Column-major layout
  // X (DB):     B x M x K (b, m, k) -> b + m * B + k * (M * B)
  // Y (query):  B x N x K (b, n, k) -> b + n * B + k * (N * B)
  // Z (result): B x M x N (b, m, n) -> b + m * B + n * (M * B)
  constexpr IdxT TILE_B = 32 / sizeof(DataT);
  constexpr IdxT TILE_M = WARP_TILE_M * NUM_WARPS_M * LOCAL_ITER_M;
  constexpr IdxT TILE_N = WARP_TILE_N * NUM_WARPS_N * LOCAL_ITER_N;

  // we copy in 128b granularity
  constexpr IdxT COPY_GRANULARITY = 16 / sizeof(DataT);
  static_assert(TILE_B == COPY_GRANULARITY * 2);

  constexpr IdxT BLOCKDIM_X = 2 * WARP_TILE_M * WARP_TILE_N;
  constexpr IdxT BLOCKDIM_Y = NUM_WARPS_M;
  constexpr IdxT BLOCKDIM_Z = NUM_WARPS_N;
  constexpr IdxT NUM_THREADS =
      BLOCKDIM_X * BLOCKDIM_Y * BLOCKDIM_Z;  // 128--256, typically

  // Some requirements
#ifdef DEBUG
  assert(M % TILE_M == 0 && N % TILE_N == 0 && K % TILE_K == 0);
#endif
  static_assert(TILE_B % COPY_GRANULARITY == 0);
  static_assert(BLOCKDIM_X == 32);
  static_assert(NUM_THREADS % (2 * TILE_M) == 0);
  static_assert(NUM_THREADS % (2 * TILE_N) == 0);

  size_t tile_b = blockIdx.x * TILE_B;

  X += tile_b;
  Y += tile_b;
  Z += tile_b;

  IdxT tile_m = blockIdx.y * TILE_M;
  IdxT tile_n = blockIdx.z * TILE_N;

  size_t MB = static_cast<size_t>(M * B);
  size_t NB = static_cast<size_t>(N * B);

  X += tile_m * B;
  Y += tile_n * B;
  Z += tile_m * B + tile_n * MB;

  // assume that the prime sizes are smaller than 2^29.
  // Their product would be smaller than 2^58, allowing for upto 2^5 = 32
  // accumulations In practice, we just set TILE_K <= 32 and perform modular
  // reduction for each K iter
  using AccumT = make_double_t<DataT>;

  // acc(b, m, n) ->
  // b + m * COPY_GRANULARITY + n * (LOCAL_ITER_M * COPY_GRANULARITY)
  AccumT acc[COPY_GRANULARITY * LOCAL_ITER_M * LOCAL_ITER_N] = {0};

  extern __shared__ unsigned char smem_raw[];
  DataT *sX = reinterpret_cast<DataT *>(smem_raw);
  DataT *sY = sX + TILE_B * TILE_M * TILE_K;

  // __shared__ alignas(256) DataT sX[TILE_B * TILE_M * TILE_K];
  // __shared__ alignas(256) DataT sY[TILE_B * TILE_N * TILE_K];

  IdxT th_idx_in_warp = threadIdx.x;
  IdxT b_idx = (threadIdx.x % 2) * COPY_GRANULARITY;
  IdxT th_idx_m_in_warp = (threadIdx.x / 2) % WARP_TILE_M;
  IdxT th_idx_n_in_warp = threadIdx.x / (2 * WARP_TILE_M);

  IdxT th_idx_in_block =
      th_idx_in_warp + 32 * threadIdx.y + (32 * NUM_WARPS_M) * threadIdx.z;

  constexpr IdxT SMEM_COPY_M_PARTITION = TILE_M / COPY_GRANULARITY;
  constexpr IdxT SMEM_COPY_N_PARTITION = TILE_N / COPY_GRANULARITY;

  static_assert(NUM_THREADS % SMEM_COPY_M_PARTITION == 0);
  static_assert(NUM_THREADS % SMEM_COPY_N_PARTITION == 0);

  // Precalculate relevant SMEM m and n indices for each thread

  IdxT sX_m_idx[LOCAL_ITER_M];
  for (IdxT m = 0; m < LOCAL_ITER_M; m++) {
    sX_m_idx[m] = th_idx_m_in_warp + threadIdx.y * WARP_TILE_M +
                  m * (NUM_WARPS_M * WARP_TILE_M);
#ifdef DEBUG
    assert(sX_m_idx[m] < TILE_M);
#endif
  }
  IdxT sY_n_idx[LOCAL_ITER_N];
  for (IdxT n = 0; n < LOCAL_ITER_N; n++) {
    sY_n_idx[n] = th_idx_n_in_warp + threadIdx.z * WARP_TILE_N +
                  n * (NUM_WARPS_N * WARP_TILE_N);
#ifdef DEBUG
    assert(sY_n_idx[n] < TILE_N);
#endif
  }

  for (IdxT kk = 0; kk < K; kk += TILE_K) {
    // Copy into SMEM
    {
      IdxT m = (th_idx_in_block / 2) % TILE_M;
      for (IdxT k = (th_idx_in_block / (2 * TILE_M)); k < TILE_K;
           k += (NUM_THREADS / (2 * TILE_M))) {
        copy_async_128b(sX + b_idx + m * TILE_B + k * (TILE_B * TILE_M),
                        X + b_idx + m * B + (k + kk) * MB);
      }

      IdxT n = (th_idx_in_block / 2) % TILE_N;
      for (IdxT k = (th_idx_in_block / (2 * TILE_N)); k < TILE_K;
           k += (NUM_THREADS / (2 * TILE_N))) {
        copy_async_128b(sY + b_idx + n * TILE_B + k * (TILE_B * TILE_N),
                        Y + b_idx + n * B + (k + kk) * NB);
      }
    }
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();

    // Compute GEMM
    for (IdxT k = 0; k < TILE_K; k++) {
#pragma unroll
      for (IdxT m = 0; m < LOCAL_ITER_M; m++) {
        alignas(16) DataT tX[COPY_GRANULARITY];
        copy_128b(tX,
                  sX + b_idx + sX_m_idx[m] * TILE_B + k * (TILE_B * TILE_M));
#pragma unroll
        for (IdxT n = 0; n < LOCAL_ITER_N; n++) {
          alignas(16) DataT tY[COPY_GRANULARITY];
          copy_128b(tY,
                    sY + b_idx + sY_n_idx[n] * TILE_B + k * (TILE_B * TILE_N));
#pragma unroll
          for (IdxT i = 0; i < COPY_GRANULARITY; i++) {
            acc[i + m * COPY_GRANULARITY +
                n * (LOCAL_ITER_M * COPY_GRANULARITY)] +=
                (AccumT)tX[i] * (AccumT)tY[i];
          }
        }
      }
    }

#pragma unroll
    for (IdxT i = 0; i < COPY_GRANULARITY * LOCAL_ITER_M * LOCAL_ITER_N; i++) {
      acc[i] = prinfo.prevent_overflow(acc[i]);
    }
    __syncthreads();
  }

  // Write back
#pragma unroll
  for (IdxT n = 0; n < LOCAL_ITER_N; n++) {
#pragma unroll
    for (IdxT m = 0; m < LOCAL_ITER_M; m++) {
      alignas(16) DataT tmp[COPY_GRANULARITY];
#pragma unroll
      for (IdxT i = 0; i < COPY_GRANULARITY; i++) {
        tmp[i] = prinfo.reduce(acc[i + m * COPY_GRANULARITY +
                                   n * (LOCAL_ITER_M * COPY_GRANULARITY)]);
      }
      copy_128b(Z + b_idx + sX_m_idx[m] * B + sY_n_idx[n] * MB, tmp);
    }
  }
}

template <typename DataT = uint32_t, typename IdxT = uint32_t>
void host_gemm_batched(const DataT *X, const DataT *Y, DataT *Z, IdxT B, IdxT M,
                       IdxT N, IdxT K, PrimeInfo<DataT> prinfo) {
  // X (DB):     B x M x K (b, m, k) -> b + m * B + k * (M * B)
  // Y (query):  B x N x K (b, n, k) -> b + n * B + k * (N * B)
  // Z (result): B x M x N (b, m, n) -> b + m * B + n * (M * B)
  using AccumT = make_double_t<DataT>;
  size_t MB = static_cast<size_t>(M * B);
  size_t NB = static_cast<size_t>(N * B);

  for (IdxT b = 0; b < B; b++) {
    const DataT *X_b = X + b;
    const DataT *Y_b = Y + b;
    DataT *Z_b = Z + b;
    for (IdxT m = 0; m < M; m++) {
      for (IdxT n = 0; n < N; n++) {
        AccumT acc = 0;
        for (IdxT k = 0; k < K; k += TILE_K) {
          for (IdxT ki = 0; ki < TILE_K; ki++) {
            DataT x_val = X_b[m * B + (k + ki) * MB];
            DataT y_val = Y_b[n * B + (k + ki) * NB];
            acc += (AccumT)x_val * (AccumT)y_val;
          }
          acc = prinfo.prevent_overflow(acc);
        }
        Z_b[m * B + n * MB] = prinfo.reduce(acc);
      }
    }
  }
}

int main(int argc, char **argv) {
  using DataT = uint32_t;
  using IdxT = uint32_t;

  IdxT B = argc > 1 ? atoi(argv[1]) : 32;
  IdxT M = argc > 2 ? atoi(argv[2]) : 256;
  IdxT N = argc > 3 ? atoi(argv[3]) : 256;
  IdxT K = argc > 4 ? atoi(argv[4]) : 256;
  int test_iters = argc > 5 ? atoi(argv[5]) : 100;

  DataT prime = 268042241;  // roughly 2^27.998
  std::cout << "B=" << B << " M=" << M << " N=" << N << " K=" << K
            << " prime=" << prime << std::endl;

  constexpr IdxT TILE_B = 32 / sizeof(DataT);
  constexpr IdxT TILE_M = WARP_TILE_M * NUM_WARPS_M * LOCAL_ITER_M;
  constexpr IdxT TILE_N = WARP_TILE_N * NUM_WARPS_N * LOCAL_ITER_N;

  assert(B % TILE_B == 0 && M % TILE_M == 0 && N % TILE_N == 0 &&
         K % TILE_K == 0);

  size_t size_X = static_cast<size_t>(B) * static_cast<size_t>(M * K);
  size_t size_Y = static_cast<size_t>(B) * static_cast<size_t>(N * K);
  size_t size_Z = static_cast<size_t>(B) * static_cast<size_t>(M * N);

  PrimeInfo<DataT> prinfo(prime);

  DataT *hX = (DataT *)malloc(size_X * sizeof(DataT));
  DataT *hY = (DataT *)malloc(size_Y * sizeof(DataT));
  DataT *hZ = (DataT *)malloc(size_Z * sizeof(DataT));
  DataT *hZ_ref = (DataT *)malloc(size_Z * sizeof(DataT));

  std::mt19937 rng(123);
  std::uniform_int_distribution<DataT> dist(0, prime - 1);

  std::generate(hX, hX + size_X, [&]() { return dist(rng); });
  std::generate(hY, hY + size_Y, [&]() { return dist(rng); });

  host_gemm_batched(hX, hY, hZ_ref, B, M, N, K, prinfo);

  DataT *dX, *dY, *dZ;
  CHECK_CUDA(cudaMalloc(&dX, size_X * sizeof(DataT)));
  CHECK_CUDA(cudaMalloc(&dY, size_Y * sizeof(DataT)));
  CHECK_CUDA(cudaMalloc(&dZ, size_Z * sizeof(DataT)));

  CHECK_CUDA(
      cudaMemcpy(dX, hX, size_X * sizeof(DataT), cudaMemcpyHostToDevice));
  CHECK_CUDA(
      cudaMemcpy(dY, hY, size_Y * sizeof(DataT), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(dZ, 0, size_Z * sizeof(DataT)));

  dim3 block(32, NUM_WARPS_M, NUM_WARPS_N);
  dim3 grid(B / TILE_B, M / TILE_M, N / TILE_N);
  IdxT smem_size =
      (TILE_B * TILE_M * TILE_K + TILE_B * TILE_N * TILE_K) * sizeof(DataT);

  CHECK_CUDA(cudaFuncSetAttribute(
      gemm_batched<DataT, IdxT>, cudaFuncAttributePreferredSharedMemoryCarveout,
      100));
  CHECK_CUDA(cudaFuncSetAttribute(gemm_batched<DataT, IdxT>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  64 * 1024));
  CHECK_CUDA(cudaDeviceSynchronize());

  gemm_batched<DataT, IdxT>
      <<<grid, block, smem_size>>>(dX, dY, dZ, B, M, N, K, prinfo);
  CHECK_CUDA(cudaDeviceSynchronize());

  // Verify
  CHECK_CUDA(
      cudaMemcpy(hZ, dZ, size_Z * sizeof(DataT), cudaMemcpyDeviceToHost));
  int print_limit = 10;
  int error_count = 0;
  for (size_t i = 0; i < size_Z; i++) {
    if (hZ[i] != hZ_ref[i]) {
      if (error_count < print_limit) {
        std::cout << "Mismatch at " << i << ": " << hZ[i] << " (device) vs "
                  << hZ_ref[i] << " (host)" << std::endl;
      }
      error_count++;
    }
  }

  if (error_count == 0) {
    std::cout << "Result: PASS" << std::endl;
  } else {
    std::cout << "Result: FAIL (num errors: " << error_count << ")"
              << std::endl;
    cudaFree(dZ);
    cudaFree(dY);
    cudaFree(dX);
    free(hZ_ref);
    free(hZ);
    free(hY);
    free(hX);
    return 1;
  }

  if (test_iters >= 1) {
    CUDATimer timer;
    timer.start();
    for (int i = 0; i < test_iters; i++) {
      gemm_batched<DataT, IdxT>
          <<<grid, block, smem_size>>>(dX, dY, dZ, B, M, N, K, prinfo);
    }
    float elapsed = timer.stop_and_record();

    float avg_ms = elapsed / test_iters;
    float avg_gflops = ((float)B) * ((float)M) * ((float)N) * ((float)K) *
                       2.0f / (avg_ms * 1.0e6f);

    std::cout << "Average time for " << test_iters
              << " iters: " << elapsed / test_iters << " ms" << std::endl;
    std::cout << "Average GFLOPS: " << avg_gflops << " GFLOPS" << std::endl;
  }
  cudaFree(dZ);
  cudaFree(dY);
  cudaFree(dX);
  free(hZ_ref);
  free(hZ);
  free(hY);
  free(hX);
  return 0;
}
