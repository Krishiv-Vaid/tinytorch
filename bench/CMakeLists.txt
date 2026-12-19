add_executable(bench_gemm bench_gemm.cpp)
target_link_libraries(bench_gemm PRIVATE tinytorch)

add_executable(bench_alloc bench_alloc.cpp)
target_link_libraries(bench_alloc PRIVATE tinytorch)

# OpenBLAS is optional: without it bench_gemm reports TinyTorch numbers only.
find_path(OPENBLAS_INCLUDE_DIR NAMES cblas.h PATH_SUFFIXES openblas openblas-pthread x86_64-linux-gnu/openblas-pthread)
find_library(OPENBLAS_LIBRARY NAMES openblas)
if(OPENBLAS_INCLUDE_DIR AND OPENBLAS_LIBRARY)
  message(STATUS "bench_gemm: comparing against OpenBLAS (${OPENBLAS_LIBRARY})")
  target_compile_definitions(bench_gemm PRIVATE TT_HAVE_OPENBLAS=1)
  target_include_directories(bench_gemm PRIVATE ${OPENBLAS_INCLUDE_DIR})
  target_link_libraries(bench_gemm PRIVATE ${OPENBLAS_LIBRARY})
else()
  message(STATUS "bench_gemm: OpenBLAS not found, comparison disabled")
endif()
