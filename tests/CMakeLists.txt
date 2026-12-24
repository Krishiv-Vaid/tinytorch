add_executable(tinytorch_tests
  main.cpp
  test_allocator.cpp
  test_attention.cpp
  test_audit.cpp
  test_audit2.cpp
  test_autograd.cpp
  test_compile.cpp
  test_distributed.cpp
  test_engine.cpp
  test_forward.cpp
  test_gemm.cpp
  test_gradcheck.cpp
  test_higher_order.cpp
  test_index.cpp
  test_nn.cpp
  test_ops.cpp
  test_schedule.cpp
  test_shape.cpp
  test_tensor.cpp
  test_threads.cpp
  test_training.cpp
  test_transformer.cpp
  test_vecmath.cpp)
target_link_libraries(tinytorch_tests PRIVATE tinytorch)
target_include_directories(tinytorch_tests PRIVATE third_party)
add_test(NAME tinytorch_tests COMMAND tinytorch_tests)
# The portable kernel must pass the same suite.
add_test(NAME tinytorch_tests_generic_gemm COMMAND tinytorch_tests -tc=*gemm*,*matmul*,*conv*,*linear*)
set_tests_properties(tinytorch_tests_generic_gemm PROPERTIES ENVIRONMENT TT_GEMM_KERNEL=generic)
# Containers and OMP_DYNAMIC can deliver fewer threads than a region requests.
add_test(NAME tinytorch_tests_thread_limit COMMAND tinytorch_tests)
set_tests_properties(tinytorch_tests_thread_limit PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4;OMP_THREAD_LIMIT=2")
# Each run uses every core; running them side by side only makes OpenMP teams spin.
set_tests_properties(tinytorch_tests tinytorch_tests_generic_gemm tinytorch_tests_thread_limit PROPERTIES PROCESSORS 4)

# Data parallelism over real processes; forks before any tensor work, so it has its own program.
if(UNIX)
  add_executable(distributed_check distributed_check.cpp)
  target_link_libraries(distributed_check PRIVATE tinytorch)
  add_test(NAME distributed_check COMMAND distributed_check)
endif()

# Comparison with PyTorch on pretrained weights; needs files made by tools/make_reference.py.
add_executable(reference_check reference_check.cpp)
target_link_libraries(reference_check PRIVATE tinytorch)
# With no model directory nothing can be checked, and that must not look like a pass.
add_test(NAME reference_check_requires_input COMMAND reference_check)
set_tests_properties(reference_check_requires_input PROPERTIES WILL_FAIL TRUE)
