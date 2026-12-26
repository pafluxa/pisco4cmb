# CPU-only build of PISCO, included from the main CMakeLists.txt when
# PISCO_CPU_ONLY is ON. Needs: a C++ compiler, HEALPix C++, LAPACKE and Eigen.
# OpenMP is optional, but without it only one core is used.
project(pisco LANGUAGES CXX VERSION 0.2
        DESCRIPTION "Compiles PIxel Space COnvolution library (CPU only).")

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_path(HEALPIX_INCLUDE_DIR healpix_base.h
    PATHS ~/.local/include PATH_SUFFIXES healpix_cxx)
find_library(HEALPIX_LIBRARY healpix_cxx PATHS ~/.local/lib)
find_path(LAPACKE_INCLUDE_DIR lapacke.h PATH_SUFFIXES lapacke openblas)
find_library(LAPACKE_LIBRARY NAMES lapacke openblas)
foreach(v HEALPIX_INCLUDE_DIR HEALPIX_LIBRARY LAPACKE_INCLUDE_DIR LAPACKE_LIBRARY)
    if(NOT ${v})
        message(FATAL_ERROR "${v} not found. Set it with -D${v}=<path>")
    endif()
endforeach()
find_package(OpenMP)
find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)

add_library(pisco_cpu STATIC
    src/Sky/sky.cpp
    src/Scanning/scanning.cpp
    src/Mapper/mapper.cpp
    src/Polbeam/polbeam.cpp
    src/Sphtrigo/sphtrigo.cpp
    src/Convolution/convolution_engine_cpu.cpp
    src/Convolution/rotation_batch.cpp
    src/Convolution/rotation_kernel.cpp
    src/Convolution/beam_sky_multiplier.cpp
    src/Convolution/streaming_engine.cpp)
# rotation_kernel is written to be vectorized. Only that file is tuned for a CPU:
# "native" is the machine doing the build, and an empty string is any CPU
set(PISCO_KERNEL_ARCH "native" CACHE STRING "Value of -march used for rotation_kernel.cpp")
set(KERNEL_FLAGS "-O3 -fno-math-errno -fno-trapping-math")
if(PISCO_KERNEL_ARCH)
    set(KERNEL_FLAGS "${KERNEL_FLAGS} -march=${PISCO_KERNEL_ARCH}")
endif()
if(OpenMP_CXX_FOUND)
    set(KERNEL_FLAGS "${KERNEL_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()
set_source_files_properties(src/Convolution/rotation_kernel.cpp
    PROPERTIES COMPILE_FLAGS "${KERNEL_FLAGS}")

# the streaming engine has its own threads, Eigen must not add more of them
target_compile_definitions(pisco_cpu PUBLIC PISCO_CPU_ONLY EIGEN_DONT_PARALLELIZE)
target_include_directories(pisco_cpu PUBLIC src/ ${HEALPIX_INCLUDE_DIR} ${LAPACKE_INCLUDE_DIR})
target_link_libraries(pisco_cpu PUBLIC
    ${HEALPIX_LIBRARY} ${LAPACKE_LIBRARY} Eigen3::Eigen Threads::Threads)
if(OpenMP_CXX_FOUND)
    target_link_libraries(pisco_cpu PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(gauss_beam_full_sky_cpu.x programs/gauss_beam_full_sky_cpu.cpp)
target_link_libraries(gauss_beam_full_sky_cpu.x pisco_cpu)

enable_testing()
add_executable(test_cpu_engine.x tests/test_cpu_engine.cpp)
target_link_libraries(test_cpu_engine.x pisco_cpu)
add_test(NAME cpu_engine COMMAND test_cpu_engine.x)
add_executable(test_streaming_engine.x tests/test_streaming_engine.cpp)
target_link_libraries(test_streaming_engine.x pisco_cpu)
add_test(NAME streaming_engine COMMAND test_streaming_engine.x)
add_executable(test_rotation_kernel.x tests/test_rotation_kernel.cpp)
target_link_libraries(test_rotation_kernel.x pisco_cpu)
add_test(NAME rotation_kernel COMMAND test_rotation_kernel.x)

# speed of the ways of building R, using a single core
add_executable(bench_rotation.x programs/bench_rotation.cpp)
target_link_libraries(bench_rotation.x pisco_cpu)
