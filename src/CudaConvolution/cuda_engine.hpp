/*
 * cuda_engine.hpp
 *
 * Pixel space convolution that builds matrix R on the GPU.
 *
 *  CPU:  find pixels in the beam (recipe)                 collect results
 *            |                                                  ^
 *            v                                                  |
 *  GPU:  copy recipe -> build R -> R times beam, dot sky -> copy results
 *
 * Batches go through "slots". A slot has all the memory that a batch needs in
 * the CPU and in the GPU, and its own CUDA stream. At any time it belongs to a
 * single thread or to the GPU, so batches never step on each other. While the
 * GPU works on a slot, the CPU is already preparing the next ones.
 *
 * This header does not need CUDA.
 */

#ifndef PISCO_CUDAENGINEH
#define PISCO_CUDAENGINEH

#include <memory>

#include "Sky/sky.hpp"
#include "Polbeam/polbeam.hpp"

class CudaEngine
{
    public:
        struct Options
        {
            int gpu;            // which GPU to use
            int slots;          // batches in flight
            int recipeThreads;  // CPU threads finding pixels in the beam
            int maxRows;        // rows of R per batch. Each slot needs 44 bytes
                                // of GPU memory per row, or 68 with cuSPARSE
            bool cusparse;      // use cuSPARSE instead of our own kernel
            Options()
            : gpu(0), slots(3), recipeThreads(1), maxRows(1 << 22), cusparse(false) {}
        };

        /* Times in seconds. Stages of the GPU are added over all batches, and
         * overlap if there is more than one slot. */
        struct Stats
        {
            int batchSamples;
            double wall;
            double recipes;     // CPU time finding pixels in the beam
            double copy, build, multiply;
            double bytes;       // total size of the recipes
            double rows;        // total rows of R
        };

        /* Copies everything to the GPU, so sky and beam can be freed later.
         * The beam must be normalized with PolBeam::normalize. */
        CudaEngine(const Sky& sky, const PolBeam& beam, const Options& options = Options());
        ~CudaEngine();

        /* angles in radians. Not safe to call from several threads. */
        Stats convolve(
            long nSamples,
            const float* ra, const float* dec, const float* psi,
            float* a, float* b);

    private:
        CudaEngine(const CudaEngine&);
        CudaEngine& operator=(const CudaEngine&);

        struct Impl;
        std::unique_ptr<Impl> impl;
};

#endif
