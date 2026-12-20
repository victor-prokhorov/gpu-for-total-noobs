# Builds every CUDA chapter and registers its tests with CTest.
#
#   cmake -B build
#   cmake --build build --config Release
#   ctest --test-dir build -C Release --output-on-failure
#
cmake_minimum_required(VERSION 3.24)

# Compile for the GPU in this machine. Override with e.g.
#   cmake -B build -DCMAKE_CUDA_ARCHITECTURES=86
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

# Single-config generators (Makefiles, Ninja) ignore `--config Release`, which
# would leave the CPU reference code in chapters 05 and 08 unoptimized and make
# the GPU look several times better than it is. Default to Release.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

project(gpu_for_total_noobs LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
find_package(CUDAToolkit REQUIRED)
enable_testing()

# add_chapter(<dir>)
#   <dir>/main.cu  -> executable "<dir>"         -> integration test (must print PASS)
#   <dir>/test.cu  -> executable "<dir>_test"    -> unit tests (must exit 0)
function(add_chapter dir)
  set(src ${CMAKE_CURRENT_SOURCE_DIR}/chapters/${dir})
  add_executable(${dir} ${src}/main.cu)
  add_executable(${dir}_test ${src}/test.cu)
  foreach(t ${dir} ${dir}_test)
    target_include_directories(${t} PRIVATE ${src} ${CMAKE_CURRENT_SOURCE_DIR}/chapters/common)
    target_link_libraries(${t} PRIVATE ${ARGN})
    target_compile_definitions(${t} PRIVATE CHAPTER_DIR="${src}")
  endforeach()
  add_test(NAME ${dir}.unit COMMAND ${dir}_test)
  add_test(NAME ${dir}.integration COMMAND ${dir} WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(${dir}.integration PROPERTIES
    PASS_REGULAR_EXPRESSION "PASS" FAIL_REGULAR_EXPRESSION "FAIL|CUDA error")
endfunction()

add_chapter(01-hello-gpu)
add_chapter(02-threads-and-blocks)
add_chapter(03-vector-add)
add_chapter(04-error-checking)
add_chapter(05-timing)
add_chapter(06-2d-image)
add_chapter(07-reduction)
add_chapter(08-matmul CUDA::cublas)
add_chapter(09-ptx-assembly CUDA::cuda_driver)
