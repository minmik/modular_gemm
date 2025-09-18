#pragma once 

#include <cstdint>

namespace detail {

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

}  // namespace detail

template <typename T>
using make_double_t = typename detail::DoubleT<T>::type;
