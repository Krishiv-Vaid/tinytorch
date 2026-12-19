foreach(name quickstart spiral mnist)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE tinytorch)
endforeach()
