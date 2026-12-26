# PISCO
The PIxel Space COnvolver (refactored)

# Disclaimer
As March 27th 2020, this project is still not stable. There is no documentation, the CMakeLists has
a few hard-coded things and the code is a little messy. If you still want to try things out, please
post an issue on the repository. 

As March 27th 2021, this project is still not stable. There is no documentation, the CMakeLists has
a few hard-coded things and the code is a little messy. If you still want to try things out, please
post an issue on the repository

As March 30th 2023, this project is still not stable. There is no documentation, the CMakeLists has
a few hard-coded things and the code is a little messy. If you still want to try things out, please
post an issue on the repository. 

I did implement a new formalism though, that should count as progress :D

# CPU-only version
Runs the full-sky example without CUDA, MKL or oneAPI. It needs a C++ compiler, CMake, HEALPix C++
and LAPACKE. On Ubuntu:

    sudo apt install g++ cmake libhealpix-cxx-dev liblapacke-dev

Build, test and run from the root of the repository:

    cmake -S . -B build -DPISCO_CPU_ONLY=ON
    cmake --build build -j
    ctest --test-dir build --output-on-failure
    ./build/gauss_beam_full_sky_cpu.x workdir/full_sky/128/config.json

The last command overwrites `workdir/full_sky/128/output_map.txt`. Change `output_map_path` in the
configuration file to write somewhere else.

This version only makes elliptical Gaussian beams without cross-pol. The engine itself uses the full
I, Q and U beams, so it will also take beams loaded with `PolBeam::load_beam_data_from_txt`.
The number of threads is set with `OMP_NUM_THREADS`.
