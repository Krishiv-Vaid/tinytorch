cmake_minimum_required(VERSION 3.20)
project(TinyTorch VERSION 1.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(TT_OPENMP "Multithread kernels with OpenMP" ON)
option(TT_NATIVE "Compile everything with -march=native (kernels are runtime-dispatched either way)" OFF)
option(TT_BUILD_TESTS "Build the test suite" ON)
option(TT_BUILD_BENCHMARKS "Build the benchmarks" ON)
option(TT_BUILD_EXAMPLES "Build the examples" ON)
option(TT_BUILD_RESEARCH "Build the programs of the studies in research/" ON)
option(TT_BUILD_PYTHON "Build the Python module (needs pybind11)" OFF)
option(TT_WERROR "Treat warnings as errors" OFF)
set(TT_SANITIZE "" CACHE STRING "Sanitizers to enable, e.g. address,undefined")

add_library(tinytorch
  src/allocator.cpp
  src/autograd.cpp
  src/compile.cpp
  src/distributed.cpp
  src/dtype.cpp
  src/engine.cpp
  src/fused.cpp
  src/gemm.cpp
  src/gemm_x86.cpp
  src/gradcheck.cpp
  src/json.cpp
  src/nn.cpp
  src/ops_attention.cpp
  src/ops_conv.cpp
  src/ops_elementwise.cpp
  src/ops_index.cpp
  src/ops_linalg.cpp
  src/ops_nn.cpp
  src/ops_reduce.cpp
  src/optim.cpp
  src/parallel.cpp
  src/quant.cpp
  src/random.cpp
  src/safetensors.cpp
  src/schedule.cpp
  src/shape.cpp
  src/tensor.cpp
  src/tokenizer.cpp
  src/trace.cpp
  src/transformer.cpp
  src/vecmath.cpp)
add_library(TinyTorch::tinytorch ALIAS tinytorch)
target_include_directories(tinytorch PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(tinytorch PUBLIC cxx_std_20)

if(MSVC)
  target_compile_options(tinytorch PRIVATE /W4)
else()
  target_compile_options(tinytorch PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
  if(TT_WERROR)
    target_compile_options(tinytorch PRIVATE -Werror)
  endif()
endif()

if(TT_BUILD_PYTHON)
  set_target_properties(tinytorch PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

if(TT_NATIVE)
  target_compile_options(tinytorch PUBLIC -march=native)
endif()

if(TT_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(tinytorch PUBLIC OpenMP::OpenMP_CXX)
  else()
    message(STATUS "OpenMP not found: kernels run single-threaded")
  endif()
endif()

if(TT_SANITIZE)
  add_compile_options(-fsanitize=${TT_SANITIZE} -fno-omit-frame-pointer)
  add_link_options(-fsanitize=${TT_SANITIZE})
  target_compile_options(tinytorch PUBLIC -fsanitize=${TT_SANITIZE} -fno-omit-frame-pointer)
  target_link_options(tinytorch PUBLIC -fsanitize=${TT_SANITIZE})
endif()

if(TT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
if(TT_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
if(TT_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(TT_BUILD_RESEARCH)
  add_subdirectory(research)
endif()

if(TT_BUILD_PYTHON)
  add_subdirectory(python)
endif()
if(SKBUILD)
  return()  # a wheel holds the module only, not the C++ library
endif()

include(GNUInstallDirs)
install(TARGETS tinytorch EXPORT TinyTorchTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/tinytorch DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
include(CMakePackageConfigHelpers)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/TinyTorchConfig.cmake
"include(CMakeFindDependencyMacro)
if(\"${OpenMP_CXX_FOUND}\")
  find_dependency(OpenMP COMPONENTS CXX)
endif()
include(\"\${CMAKE_CURRENT_LIST_DIR}/TinyTorchTargets.cmake\")
")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/TinyTorchConfigVersion.cmake COMPATIBILITY SameMajorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/TinyTorchConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/TinyTorchConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/TinyTorch)
install(EXPORT TinyTorchTargets NAMESPACE TinyTorch:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/TinyTorch)
