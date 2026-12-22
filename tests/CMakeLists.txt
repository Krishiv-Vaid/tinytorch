add_executable(tinytorch_tests
  main.cpp
  test_allocator.cpp
  test_attention.cpp
  test_audit.cpp
  test_autograd.cpp
  test_gemm.cpp
  test_gradcheck.cpp
  test_higher_order.cpp
  test_index.cpp
  test_nn.cpp
  test_ops.cpp
  test_shape.cpp
  test_tensor.cpp
  test_transformer.cpp
  test_vecmath.cpp)
target_link_libraries(tinytorch_tests PRIVATE tinytorch)
target_include_directories(tinytorch_tests PRIVATE third_party)
add_test(NAME tinytorch_tests COMMAND tinytorch_tests)
# The portable kernel must pass the same suite.
add_test(NAME tinytorch_tests_generic_gemm COMMAND tinytorch_tests -tc=*gemm*,*matmul*,*conv*,*linear*)
set_tests_properties(tinytorch_tests_generic_gemm PROPERTIES ENVIRONMENT TT_GEMM_KERNEL=generic)

# Comparison with PyTorch on pretrained weights; needs files made by tools/make_reference.py.
add_executable(reference_check reference_check.cpp)
target_link_libraries(reference_check PRIVATE tinytorch)
