// batched_gemm_mod_p.cu
// Two CUDA kernels for batched GEMM with 32-bit integer inputs and modular
// reduction Situation A (column-major with batch as fastest dim): each
// thread-block processes multiple batches to get coalesced accesses. Situation
// B (row-major): each thread-block processes a single batch (standard tiled
// GEMM). Z[b,m,n] = sum_k X[b,m,k] * Y[b,n,k] (mod P)

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <type_traits>

#define CHECK_CUDA(x)                                                \
  do {                                                               \
    cudaError_t err = (x);                                           \
    if (err != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error %s:%d: %s\\n", __FILE__, __LINE__, \
              cudaGetErrorString(err));                              \
      exit(1);                                                       \
    }                                                                \
  } while (0)

// BlockDim = (WARP_TILE_M * WARP_TILE_N, NUM_WARPS_M, NUM_WARPS_N)

// Each thread will handle (LOCAL_ITER_M_INNER, LOCAL_ITER_N_INNER) output at
// once And repeat (LOCAL_ITER_M_OUTER, LOCAL_ITER_N_OUTER) times for the entire
// tile

template <typename T>
struct DoubleT;

// Specializations for standard integer types
template <>
struct DoubleT<std::int8_t> {
  using type = std::int16_t;
};
template <>
struct DoubleT<std::uint8_t> {
  using type = std::uint16_t;
};
template <>
struct DoubleT<std::int16_t> {
  using type = std::int32_t;
};
template <>
struct DoubleT<std::uint16_t> {
  using type = std::uint32_t;
};
template <>
struct DoubleT<std::int32_t> {
  using type = std::int64_t;
};
template <>
struct DoubleT<std::uint32_t> {
  using type = std::uint64_t;
};

#if defined(__GNUC__) || defined(__clang__) || defined(__NVCC__) || \
    defined(__CUDACC__)
template <>
struct DoubleT<std::int64_t> {
  using type = __int128_t;
};
template <>
struct DoubleT<std::uint64_t> {
  using type = __uint128_t;
};
#else
#error "No 128-bit integer type available"
#endif

template <typename DataT>
inline __device__ void copy_128b(DataT *dst, const DataT *src) {
  *reinterpret_cast<int4 *>(dst) = *reinterpret_cast<const int4 *>(src);
}

template <typename DataT>
__forceinline__ __device__ void copy_async_128b(DataT *dst, const DataT *src) {
#if defined(__CUDA_ARCH__)
#if (__CUDA_ARCH__ >= 800)
  size_t dst_cast = __cvta_generic_to_shared(dst);
  asm("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
      :
      : "l"(dst_cast), "l"(src));
#else
#error "cp.async is not supported on this architecture"
#endif
#endif
}

// Stripped from CUTLASS

__forceinline__ __device__ void cp_async_fence() {
#if defined(__CUDA_ARCH__)
#if (__CUDA_ARCH__ >= 800)
  asm("cp.async.commit_group;\n" ::);
#else
#error "cp.async is not supported on this architecture"
#endif
#endif
}

/// Blocks until all but <N> previous cp.async.commit_group operations have
/// committed.
template <int N>
__forceinline__ __device__ void cp_async_wait() {
#if defined(__CUDA_ARCH__)
#if (__CUDA_ARCH__ >= 800)
  asm("cp.async.wait_group %0;\n" ::"n"(N));
#else
#error "cp.async is not supported on this architecture"
#endif
#endif
}

/// Blocks until all previous cp.async.commit_group operations have committed.
template <>
__forceinline__ __device__ void cp_async_wait<0>() {
#if defined(__CUDA_ARCH__)
#if (__CUDA_ARCH__ >= 800)
  asm("cp.async.wait_all;\n" ::);
#else
#error "cp.async is not supported on this architecture"
#endif
#endif
}

template <typename AccumT, typename DataT, typename IdxT>
inline __device__ void outer_product(AccumT *dst, IdxT dst_row_size,
                                     const DataT *tX, const DataT *tY) {
  constexpr IdxT iters = 16 / sizeof(DataT);
#pragma unroll
  for (IdxT j = 0; j < iters; j++) {
#pragma unroll
    for (IdxT i = 0; i < iters; i++) {
      dst[i + j * dst_row_size] += (AccumT)tX[i] * (AccumT)tY[j];
    }
  }
}

template <typename DataT>
inline __host__ __device__ DataT mulhi_general(DataT a, DataT b) {
#if defined(__CUDA_ARCH__)
  using CleanDataT = std::remove_reference_t<std::remove_cv_t<DataT>>;
  if constexpr (std::is_same_v<CleanDataT, int32_t>) {
    return __mulhi(a, b);
  } else if constexpr (std::is_same_v<CleanDataT, uint32_t>) {
    return __umulhi(a, b);
  } else if constexpr (std::is_same_v<CleanDataT, int64_t>) {
    return __mul64hi(a, b);
  } else if constexpr (std::is_same_v<CleanDataT, uint64_t>) {
    return __umul64hi(a, b);
  } else {
    using DoubleT = typename DoubleT<DataT>::type;
    return (DataT)(((DoubleT)a * (DoubleT)b) >> (sizeof(DataT) * 8));
  }
#else
  using DoubleT = typename DoubleT<DataT>::type;
  return (DataT)(((DoubleT)a * (DoubleT)b) >> (sizeof(DataT) * 8));
#endif
}

template <typename DataT>
struct PrimeInfo {
  static_assert(std::is_integral_v<DataT> && std::is_unsigned_v<DataT>,
                "DataT must be an unsigned integer type");

  using AccumT = typename DoubleT<DataT>::type;
  static constexpr uint8_t bits = sizeof(DataT) * 8;

  // For bits == 32,
  DataT prime_;
  // 2^r < prime < 2^{r + 1}
  uint8_t r_;
  // mu_ = ceil(2^{64 + r} / prime)
  AccumT mu_;
  // overflow_subtrahend_ = floor(2^63 / prime) * prime
  AccumT overflow_subtrahend_;

  static constexpr AccumT calc_mu(DataT prime, uint8_t r) {
    AccumT hi = ((AccumT)1) << (bits + r);
    // dividend = hi * 2^32 + 0
    // using a schoolbook division to compute mu_
    AccumT hi_quot = hi / prime;
    AccumT hi_rem = hi - hi_quot * prime;
    AccumT lo_quot = (hi_rem << bits) / prime;
    return (hi_quot << bits) + lo_quot + 1;
  }

  constexpr PrimeInfo(DataT p)
      : prime_(p),
        r_{static_cast<uint8_t>(std::log2(static_cast<double>(p)))},
        mu_{calc_mu(p,
                    static_cast<uint8_t>(std::log2(static_cast<double>(p))))},
        overflow_subtrahend_{((((AccumT)1) << (bits * 2 - 1)) / p) * p} {}

  inline __host__ __device__ DataT reduce(AccumT x) const {
    // Barrett reduction without correction
    // When, 2^r < q < 2^{r+1}, we set mu = ceil(2^{64 + r} / prime)
    // Then, for any x < 2^{64 + r} / q
    // The following reduction produces x mod q
    // Note that x < 2^{}
    return x - (mulhi_general<AccumT>(x, mu_) >> r_) * prime_;
  }

  inline __host__ __device__ AccumT prevent_overflow(AccumT x) const {
    AccumT mask = -(x >> (bits * 2 - 1));
    return x - (overflow_subtrahend_ & mask);
  }
};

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
  using AccumT = typename DoubleT<DataT>::type;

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
  using AccumT = typename DoubleT<DataT>::type;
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

  IdxT B = argc > 1 ? atoi(argv[1]) : 128;
  IdxT M = argc > 2 ? atoi(argv[2]) : 128;
  IdxT N = argc > 3 ? atoi(argv[3]) : 128;
  IdxT K = argc > 4 ? atoi(argv[4]) : 128;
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
    cudaEvent_t evStart, evStop;
    CHECK_CUDA(cudaEventCreate(&evStart));
    CHECK_CUDA(cudaEventCreate(&evStop));

    CHECK_CUDA(cudaEventRecord(evStart));
    for (int i = 0; i < test_iters; i++) {
      gemm_batched<DataT, IdxT>
          <<<grid, block, smem_size>>>(dX, dY, dZ, B, M, N, K, prinfo);
    }
    CHECK_CUDA(cudaEventRecord(evStop));
    CHECK_CUDA(cudaEventSynchronize(evStop));
    float elapsed;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed, evStart, evStop));
    CHECK_CUDA(cudaEventDestroy(evStart));
    CHECK_CUDA(cudaEventDestroy(evStop));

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
