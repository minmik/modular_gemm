project(gemm_test_project CXX CUDA)

cmake_minimum_required(VERSION 3.24)
enable_language(CUDA)

add_executable(gemm_test gemm_test.cu)
add_executable(batched_gemm_test batched_gemm_test.cu)
add_executable(peak_test peak_test.cu)

set_target_properties(gemm_test PROPERTIES
    CUDA_ARCHITECTURES native
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)
set_target_properties(batched_gemm_test PROPERTIES
    CUDA_ARCHITECTURES native
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)
set_target_properties(peak_test PROPERTIES
    CUDA_ARCHITECTURES native
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)

if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    target_compile_definitions(gemm_test PRIVATE DEBUG)
    target_compile_options(gemm_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info --device-debug>
    )
    target_compile_definitions(batched_gemm_test PRIVATE DEBUG)
    target_compile_options(batched_gemm_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info --device-debug>
    )
    target_compile_definitions(peak_test PRIVATE DEBUG)
    target_compile_options(peak_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info --device-debug>
    )
endif()
