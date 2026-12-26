/* Launches the kernels in kernels.cu. They return immediately: the kernel runs
 * after everything that is already in the stream. */

#ifndef PISCO_KERNELSH
#define PISCO_KERNELSH

#include <cuda_runtime.h>

#include "device_rows.hpp"

/* Builds R */
void launch_build(const BuildRow& build, cudaStream_t stream);

/* Adds the rows of each sample. a and b must be zero before */
void launch_sum(const MultiplyRow& row, const Recipe& recipe, double* a, double* b,
    cudaStream_t stream);
void launch_sum(const DotRow& row, const Recipe& recipe, double* a, double* b,
    cudaStream_t stream);

#endif
