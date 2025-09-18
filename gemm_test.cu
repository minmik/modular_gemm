#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <type_traits>

#include "cuda_intrinsic.cuh"

template <typename DataT, typename IdxT>
inline __device__ void outer_product(make_double_t<DataT> *dst,
                                     IdxT dst_row_size, const DataT *tX,
                                     const DataT *tY) {
  using AccumT = make_double_t<DataT>;

  constexpr IdxT iters = 16 / sizeof(DataT);
#pragma unroll
  for (IdxT j = 0; j < iters; j++) {
#pragma unroll
    for (IdxT i = 0; i < iters; i++) {
      dst[i + j * dst_row_size] += (AccumT)tX[i] * (AccumT)tY[j];
      // AccumT &dst_ij = dst[i + j * dst_row_size];
      // mad_wide_general<DataT>(dst_ij, tX[i], tY[j]);
    }
  }
}

template <typename IdxT>
inline __device__ IdxT smem_swizzle(IdxT idx) {
  constexpr IdxT swizzle_mask = 0xE0;
  return idx ^ ((idx & swizzle_mask) >> 3);
}

#define TILE_K 64

// 128 threads are organized as:
// (WARP_TILE_M * WARP_TILE_N, NUM_WARPS_M, NUM_WARPS_N)
#define WARP_TILE_M 8
#define WARP_TILE_N 4
#define NUM_WARPS_M 2
#define NUM_WARPS_N 4

// Each thread will handle (LOCAL_ITER_M, LOCAL_ITER_N) output at once
#define LOCAL_ITER_M 4
#define LOCAL_ITER_N 4

// For this implementation, M * sizeof(DataT) and N * sizeof(DataT) need to be
// a multiple of 16
template <typename DataT = uint32_t, typename IdxT = uint32_t>
__global__ void gemm_basic(const DataT *__restrict__ X,
                           const DataT *__restrict__ Y, DataT *__restrict__ Z,
                           IdxT B, IdxT M, IdxT N, IdxT K,
                           PrimeInfo<DataT> prinfo) {
  // We use a somewhat arbitrary data layout here
  // as we can just choose the best layout for the hardware
  // and transform the data beforehand.
  // X (DB):     B x M x K (b, m, k) -> (b * M * K) + (k * M) + m
  // Y (query):  B x N x K (b, n, k) -> (b * N * K) + (k * N) + n
  // Z (result): B x M x N (b, m, n) -> (b * M * N) + (n * M) + m
  constexpr IdxT TILE_M = WARP_TILE_M * NUM_WARPS_M * LOCAL_ITER_M;
  constexpr IdxT TILE_N = WARP_TILE_N * NUM_WARPS_N * LOCAL_ITER_N;
  // we copy in 128b granularity
  constexpr IdxT COPY_GRANULARITY = 16 / sizeof(DataT);

  constexpr IdxT BLOCKDIM_X = WARP_TILE_M * WARP_TILE_N;
  constexpr IdxT BLOCKDIM_Y = NUM_WARPS_M;
  constexpr IdxT BLOCKDIM_Z = NUM_WARPS_N;
  constexpr IdxT NUM_THREADS =
      BLOCKDIM_X * BLOCKDIM_Y * BLOCKDIM_Z;  // 128--256, typically

  // Some requirements
#ifdef DEBUG
  assert(M % TILE_M == 0 && N % TILE_N == 0 && K % TILE_K == 0);
#endif
  static_assert(TILE_K % COPY_GRANULARITY == 0);
  static_assert(BLOCKDIM_X == 32);
  static_assert(LOCAL_ITER_M % COPY_GRANULARITY == 0);
  static_assert(LOCAL_ITER_N % COPY_GRANULARITY == 0);

  size_t b = blockIdx.z;

  X += b * static_cast<size_t>(M * K);
  Y += b * static_cast<size_t>(N * K);
  Z += b * static_cast<size_t>(M * N);

  IdxT tile_m = blockIdx.x * TILE_M;
  IdxT tile_n = blockIdx.y * TILE_N;

  X += tile_m;
  Y += tile_n;
  Z += tile_m + tile_n * M;

  // assume that the prime sizes are smaller than 2^29.
  // Their product would be smaller than 2^58, allowing for upto 2^5 = 32
  // accumulations In practice, we just set TILE_K <= 32 and perform modular
  // reduction for each K iter
  using AccumT = make_double_t<DataT>;
  AccumT acc[LOCAL_ITER_M * LOCAL_ITER_N] = {0};

  __shared__ alignas(256) DataT sX[TILE_M * TILE_K];
  __shared__ alignas(256) DataT sY[TILE_N * TILE_K];

  IdxT th_idx_in_warp = threadIdx.x;
  IdxT th_idx_m_in_warp = threadIdx.x % WARP_TILE_M;
  IdxT th_idx_n_in_warp = threadIdx.x / WARP_TILE_M;

  IdxT th_idx_in_block =
      th_idx_in_warp + 32 * threadIdx.y + (32 * NUM_WARPS_M) * threadIdx.z;

  constexpr IdxT SMEM_COPY_M_PARTITION = TILE_M / COPY_GRANULARITY;
  constexpr IdxT SMEM_COPY_N_PARTITION = TILE_N / COPY_GRANULARITY;

  static_assert(NUM_THREADS % SMEM_COPY_M_PARTITION == 0);
  static_assert(NUM_THREADS % SMEM_COPY_N_PARTITION == 0);

  IdxT sX_m_idx[LOCAL_ITER_M / COPY_GRANULARITY];
  for (IdxT m = 0; m < LOCAL_ITER_M / COPY_GRANULARITY; m++) {
    sX_m_idx[m] = th_idx_m_in_warp * COPY_GRANULARITY +
                  threadIdx.y * (WARP_TILE_M * COPY_GRANULARITY) +
                  m * (NUM_WARPS_M * WARP_TILE_M * COPY_GRANULARITY);
#ifdef DEBUG
    assert(sX_m_idx[m] < TILE_M);
#endif
  }
  IdxT sY_n_idx[LOCAL_ITER_N / COPY_GRANULARITY];
  for (IdxT n = 0; n < LOCAL_ITER_N / COPY_GRANULARITY; n++) {
    sY_n_idx[n] = th_idx_n_in_warp * COPY_GRANULARITY +
                  threadIdx.z * (WARP_TILE_N * COPY_GRANULARITY) +
                  n * (NUM_WARPS_N * WARP_TILE_N * COPY_GRANULARITY);
#ifdef DEBUG
    assert(sY_n_idx[n] < TILE_N);
#endif
  }

  for (IdxT kk = 0; kk < K; kk += TILE_K) {
    // TODO: implement double/triple buffering
    {
      IdxT m = (th_idx_in_block % SMEM_COPY_M_PARTITION) * COPY_GRANULARITY;
#ifdef DEBUG
      assert(m < TILE_M);
#endif
      for (IdxT k = (th_idx_in_block / SMEM_COPY_M_PARTITION); k < TILE_K;
           k += (NUM_THREADS / SMEM_COPY_M_PARTITION)) {
        copy_async_128b(sX + k * TILE_M + m, X + (k + kk) * M + m);
      }
    }
    {
      IdxT n = (th_idx_in_block % SMEM_COPY_N_PARTITION) * COPY_GRANULARITY;
#ifdef DEBUG
      assert(n < TILE_N);
#endif
      for (IdxT k = (th_idx_in_block / SMEM_COPY_N_PARTITION); k < TILE_K;
           k += (NUM_THREADS / SMEM_COPY_N_PARTITION)) {
        copy_async_128b(sY + k * TILE_N + n, Y + (k + kk) * N + n);
      }
    }
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();

    for (IdxT k = 0; k < TILE_K; k++) {
      for (IdxT m = 0; m < LOCAL_ITER_M / COPY_GRANULARITY; m++) {
        alignas(16) DataT tX[COPY_GRANULARITY];
        copy_128b(tX, sX + k * TILE_M + sX_m_idx[m]);
        for (IdxT n = 0; n < LOCAL_ITER_N / COPY_GRANULARITY; n++) {
          alignas(16) DataT tY[COPY_GRANULARITY];
          copy_128b(tY, sY + k * TILE_N + sY_n_idx[n]);
          outer_product<DataT, IdxT>(acc +
                                         n * (LOCAL_ITER_M * COPY_GRANULARITY) +
                                         m * COPY_GRANULARITY,
                                     LOCAL_ITER_M, tX, tY);
        }
      }
    }

#pragma unroll
    for (IdxT i = 0; i < LOCAL_ITER_M * LOCAL_ITER_N; i++) {
      acc[i] = prinfo.prevent_overflow(acc[i]);
    }
    __syncthreads();
  }

  for (IdxT n = 0; n < LOCAL_ITER_N / COPY_GRANULARITY; n++) {
    for (IdxT m = 0; m < LOCAL_ITER_M / COPY_GRANULARITY; m++) {
      alignas(16) DataT tmp[COPY_GRANULARITY];
#pragma unroll
      for (IdxT ni = 0; ni < COPY_GRANULARITY; ni++) {
        IdxT eff_n = n * COPY_GRANULARITY + ni;
#pragma unroll
        for (IdxT mi = 0; mi < COPY_GRANULARITY; mi++) {
          IdxT eff_m = m * COPY_GRANULARITY + mi;
          tmp[mi] = prinfo.reduce(acc[eff_m + eff_n * LOCAL_ITER_M]);
        }
        copy_128b(Z + sX_m_idx[m] + (sY_n_idx[n] + ni) * M, tmp);
      }
    }
  }
}

template <typename DataT = uint32_t, typename IdxT = uint32_t>
void host_gemm_basic(const DataT *X, const DataT *Y, DataT *Z, IdxT B, IdxT M,
                     IdxT N, IdxT K, PrimeInfo<DataT> prinfo) {
  // X (DB):     B x M x K (b, m, k) -> (b * M * K) + (k * M) + m
  // Y (query):  B x N x K (b, n, k) -> (b * N * K) + (k * N) + n
  // Z (result): B x M x N (b, m, n) -> (b * M * N) + (n * M) + m
  using AccumT = make_double_t<DataT>;
  for (size_t b = 0; b < B; b++) {
    const DataT *X_b = X + b * static_cast<size_t>(M * K);
    const DataT *Y_b = Y + b * static_cast<size_t>(N * K);
    DataT *Z_b = Z + b * static_cast<size_t>(M * N);
    for (IdxT m = 0; m < M; m++) {
      for (IdxT n = 0; n < N; n++) {
        AccumT acc = 0;
        for (IdxT k = 0; k < K; k += TILE_K) {
          for (IdxT ki = 0; ki < TILE_K; ki++) {
            DataT x_val = X_b[(k + ki) * M + m];
            DataT y_val = Y_b[(k + ki) * N + n];
            acc += (AccumT)x_val * (AccumT)y_val;
          }
          acc = prinfo.prevent_overflow(acc);
        }
        Z_b[n * M + m] = prinfo.reduce(acc);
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

  constexpr IdxT TILE_M = WARP_TILE_M * NUM_WARPS_M * LOCAL_ITER_M;
  constexpr IdxT TILE_N = WARP_TILE_N * NUM_WARPS_N * LOCAL_ITER_N;

  assert(M % TILE_M == 0 && N % TILE_N == 0 && K % TILE_K == 0);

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

  host_gemm_basic(hX, hY, hZ_ref, B, M, N, K, prinfo);

  DataT *dX, *dY, *dZ;
  CHECK_CUDA(cudaMalloc(&dX, size_X * sizeof(DataT)));
  CHECK_CUDA(cudaMalloc(&dY, size_Y * sizeof(DataT)));
  CHECK_CUDA(cudaMalloc(&dZ, size_Z * sizeof(DataT)));

  CHECK_CUDA(
      cudaMemcpy(dX, hX, size_X * sizeof(DataT), cudaMemcpyHostToDevice));
  CHECK_CUDA(
      cudaMemcpy(dY, hY, size_Y * sizeof(DataT), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(dZ, 0, size_Z * sizeof(DataT)));

  dim3 block(WARP_TILE_M * WARP_TILE_N, NUM_WARPS_M, NUM_WARPS_N);
  dim3 grid(M / TILE_M, N / TILE_N, B);

  CHECK_CUDA(cudaFuncSetAttribute(
      gemm_basic<DataT, IdxT>, cudaFuncAttributePreferredSharedMemoryCarveout,
      100));
  CHECK_CUDA(cudaDeviceSynchronize());

  gemm_basic<DataT, IdxT><<<grid, block>>>(dX, dY, dZ, B, M, N, K, prinfo);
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
      gemm_basic<DataT, IdxT><<<grid, block>>>(dX, dY, dZ, B, M, N, K, prinfo);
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
