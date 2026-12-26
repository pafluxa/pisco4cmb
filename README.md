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
Runs the full-sky example without CUDA, MKL or oneAPI. It needs a C++ compiler, CMake, HEALPix C++,
LAPACKE and Eigen. On Ubuntu:

    sudo apt install g++ cmake libhealpix-cxx-dev liblapacke-dev libeigen3-dev

Build, test and run from the root of the repository:

    cmake -S . -B build -DPISCO_CPU_ONLY=ON
    cmake --build build -j
    ctest --test-dir build --output-on-failure
    ./build/gauss_beam_full_sky_cpu.x workdir/full_sky/128/config.json

The last command overwrites `workdir/full_sky/128/output_map.txt`. Change `output_map_path` in the
configuration file to write somewhere else.

This version only makes elliptical Gaussian beams without cross-pol. The engine itself uses the full
I, Q and U beams, so it will also take beams loaded with `PolBeam::load_beam_data_from_txt`.

`PolBeam` only stores the beam up to its extension (`rhoMax`), so fine beams are cheap: NSIDE 8192 up to 1.2
degrees takes 3 MB, instead of 26 GB for the whole sphere. Use them. The beam is interpolated, and that is
usually what limits the accuracy: for a 30 arcmin beam on a NSIDE 1024 sky, going from NSIDE 2048 to 8192
reduces the error in polarization from 1.5e-3 to 2e-4 of the signal. `PolBeam::normalize` makes the integral of
the interpolated beam up to `rhoMax` equal to 1. Power beyond `rhoMax` does not count.
The number of threads is set with `OMP_NUM_THREADS`.

## Streaming matrix R
By default no matrix is stored. Adding this to the configuration file uses the sparse matrix formalism
instead (see `src/Convolution/streaming_engine.hpp`):

    "engine": "streaming", "builders": 8, "multipliers": 3

Builder threads write batches of R directly in CSR format (see `src/Convolution/rotation_batch.hpp`) and
pass them through a bounded queue to multiplier threads, which compute "R times beam, dot sky" using Eigen.
Batches carry everything that depends on the pointing, and nothing about the beam nor the sky. How busy each
kind of thread was, and the size of the stream, are printed at the end. Use them to choose the number of
threads.

By default R is built with `rho_sigma_chi_pix` and HEALPix, one row at a time. There is also a vectorized
version of both (see `src/Convolution/rotation_kernel.hpp`), in double and in single precision:

    "r_method": "fast"
    "r_method": "fast_single"

`./build/bench_rotation.x` tells how many samples per second a single core gets with each of them. The
vectorized code is compiled for the CPU of the machine doing the build. Use `-DPISCO_KERNEL_ARCH=` to
choose another one (any value of `-march`), or to leave it empty if it must run on any CPU.

The position angle of the reference version must be between -2 pi and 2 pi.

# Building R on the GPU
Everything in the CPU-only version, plus an engine that builds matrix R on the GPU, in single precision (see
`src/CudaConvolution/cuda_engine.hpp`). The CPU only finds which sky pixels are inside the beam, so R never
goes through the PCIe bus. It needs CUDA and CMake 3.18 or newer, besides the dependencies of the CPU-only
version, but not MKL:

    cmake -S . -B build -DPISCO_CUDA=ON
    cmake --build build -j
    ctest --test-dir build --output-on-failure
    ./build/bench_cuda.x 512 2048 20

With CMake 3.24 or newer this compiles for the GPUs of the machine. Otherwise, or to choose others, add
`-DCMAKE_CUDA_ARCHITECTURES=86` (that is a RTX 3080). CUDA 13 cannot compile for Pascal GPUs, such as the
Tesla P40 (61), so those need CUDA 12.

`bench_cuda.x` takes NSIDE of the sky, NSIDE of the beam, radius of the beam in degrees, and GPU number. It
tries our own kernel and cuSPARSE, with one batch at a time to measure each stage, and then with three. To use
the engine in `gauss_beam_full_sky_cpu.x`, add this to the configuration file:

    "engine": "cuda", "cusparse": false
