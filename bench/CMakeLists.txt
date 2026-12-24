execute_process(COMMAND git rev-parse --short HEAD WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                OUTPUT_VARIABLE TT_GIT_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT TT_GIT_COMMIT)
  set(TT_GIT_COMMIT unknown)
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" _bt)
set(_flags "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_bt}}")
string(STRIP "${_flags}" _flags)

file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/bench_config.h
  "#pragma once\n#define TT_GIT_COMMIT \"${TT_GIT_COMMIT}\"\n#define TT_BENCH_FLAGS \"${_flags} (${CMAKE_BUILD_TYPE})\"\n")
foreach(b bench_gemm bench_alloc bench_attention bench_ops bench_inference bench_compile bench_distributed bench_serving)
  add_executable(${b} ${b}.cpp)
  target_link_libraries(${b} PRIVATE tinytorch)
  target_include_directories(${b} PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
endforeach()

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
