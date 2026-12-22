foreach(ex quickstart spiral mnist char_lm generate)
  add_executable(${ex} ${ex}.cpp)
  target_link_libraries(${ex} PRIVATE tinytorch)
endforeach()
