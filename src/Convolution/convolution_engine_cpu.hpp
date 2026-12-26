/*
 * convolution_engine_cpu.hpp
 *
 * CPU-only pixel space convolution. Same formalism as ConvolutionEngine
 * (see doc/tex/report.tex), but the rotated beam is evaluated on the fly for
 * every sky pixel inside the beam, so no sparse matrix is ever stored.
 * Samples are independent and are distributed among OpenMP threads.
 */

#ifndef PISCO_CONVOLUTIONENGINECPUH
#define PISCO_CONVOLUTIONENGINECPUH

#include <vector>

#include "Sky/sky.hpp"
#include "Polbeam/polbeam.hpp"

class ConvolutionEngineCPU
{
    public:
        /* Sky and beam must outlive the engine. The beam must already be
         * normalized with PolBeam::normalize(sky.get_nside()). */
        ConvolutionEngineCPU(const Sky& sky, const PolBeam& beam);

        /* Computes the signal of detectors a and b for a single pointing.
         * Angles in radians, psi as in SphericalTransformations. */
        void convolve_sample(
            double ra, double dec, double psi, float* a, float* b) const;

        /* Computes nSamples samples of detectors a and b. */
        void convolve(
            long nSamples,
            const float* ra, const float* dec, const float* psi,
            float* a, float* b) const;

    private:
        const Sky& sky;
        const PolBeam& beam;
        /* coordinates of sky pixels, in radians. */
        std::vector<double> raPixSky;
        std::vector<double> decPixSky;
};

#endif
