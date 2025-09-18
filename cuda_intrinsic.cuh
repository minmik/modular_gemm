#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <type_traits>

#include "double_type.h"

#define CHECK_CUDA(x)                                                   \
  do {                                                                  \
    cudaError_t err = (x);                                              \
    if (err != cudaSuccess) {                                           \
      std::cout << "CUDA error " << __FILE__ << ":" << __LINE__ << ": " \
                << cudaGetErrorString(err) << std::endl;                \
      exit(1);                                                          \
    }                                                                   \
  } while (0)

// A simple RAII timer using cudaEvent
struct CUDATimer {
  cudaEvent_t start_, stop_;

  CUDATimer() {
    CHECK_CUDA(cudaEventCreate(&start_));
    CHECK_CUDA(cudaEventCreate(&stop_));
  }

  ~CUDATimer() {
    CHECK_CUDA(cudaEventDestroy(start_));
    CHECK_CUDA(cudaEventDestroy(stop_));
  }

  void start(cudaStream_t stream = 0) {
    CHECK_CUDA(cudaEventRecord(start_, stream));
  }

  float stop_and_record(cudaStream_t stream = 0) {
    CHECK_CUDA(cudaEventRecord(stop_, stream));
    CHECK_CUDA(cudaEventSynchronize(stop_));
    float ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }
};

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

template <typename DataT>
inline __host__ __device__ DataT mulhi_general(DataT a, DataT b) {
  using CleanDataT = std::remove_reference_t<std::remove_cv_t<DataT>>;
#if defined(__CUDA_ARCH__)
  if constexpr (std::is_same_v<CleanDataT, int32_t>) {
    return __mulhi(a, b);
  } else if constexpr (std::is_same_v<CleanDataT, uint32_t>) {
    return __umulhi(a, b);
  } else if constexpr (std::is_same_v<CleanDataT, int64_t>) {
    return __mul64hi(a, b);
  } else if constexpr (std::is_same_v<CleanDataT, uint64_t>) {
    return __umul64hi(a, b);
  } else {
    using DDT = make_double_t<CleanDataT>;
    return (DataT)(((DDT)a * (DDT)b) >> (sizeof(DataT) * 8));
  }
#else
  using DDT = make_double_t<CleanDataT>;
  return (DataT)(((DDT)a * (DDT)b) >> (sizeof(DataT) * 8));
#endif
}

template <typename DataT>
inline __host__ __device__ void mad_wide_general(make_double_t<DataT> &dst,
                                                 const DataT a, const DataT b) {
  using CleanDataT = std::remove_reference_t<std::remove_cv_t<DataT>>;
#if defined(__CUDA_ARCH__)
  if constexpr (std::is_same_v<CleanDataT, int32_t>) {
    asm("mad.wide.s32 %0, %1, %2, %0;" : "+l"(dst) : "r"(a), "r"(b));
  } else if constexpr (std::is_same_v<CleanDataT, uint32_t>) {
    asm("mad.wide.u32 %0, %1, %2, %0;" : "+l"(dst) : "r"(a), "r"(b));
  } else {
    using DDT = make_double_t<CleanDataT>;
    dst += ((DDT)a * (DDT)b);
  }
#else
  using DDT = make_double_t<CleanDataT>;
  dst += ((DDT)a * (DDT)b);
#endif
}

template <typename DataT>
struct PrimeInfo {
  static_assert(std::is_integral_v<DataT> && std::is_unsigned_v<DataT>,
                "DataT must be an unsigned integer type");
  using AccumT = make_double_t<DataT>;
  static constexpr uint8_t bits = sizeof(DataT) * 8;

  // For bits == 32,
  DataT prime_;
  // 2^r < prime < 2^{r + 1}
  uint8_t r_;
  // mu_ = ceil(2^{64 + r} / prime)
  AccumT mu_;
  // overflow_subtrahend_ = floor(2^63 / prime) * prime
  AccumT overflow_subtrahend_;

  static constexpr uint8_t calc_r(DataT prime) {
    return static_cast<uint8_t>(std::log2(static_cast<double>(prime)));
  }

  static constexpr AccumT calc_mu(DataT prime) {
    AccumT hi = ((AccumT)1) << (bits + calc_r(prime));
    // dividend = hi * 2^32 + 0
    // using a schoolbook division to compute mu_
    AccumT hi_quot = hi / prime;
    AccumT hi_rem = hi - hi_quot * prime;
    AccumT lo_quot = (hi_rem << bits) / prime;
    return (hi_quot << bits) + lo_quot + 1;
  }

  constexpr PrimeInfo(DataT p)
      : prime_(p),
        r_{calc_r(p)},
        mu_{calc_mu(p)},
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
