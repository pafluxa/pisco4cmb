/*
 * beam_sky_multiplier.hpp
 *
 * Computes "R times beam, dot sky" for batches of R. Only knows about the
 * beam and the sky, not about pointings. The sparse product is done by Eigen.
 */

#ifndef PISCO_BEAMSKYMULTIPLIERH
#define PISCO_BEAMSKYMULTIPLIERH

#include <vector>

#include <Eigen/Core>

#include "Sky/sky.hpp"
#include "Polbeam/polbeam.hpp"
#include "rotation_batch.hpp"

class BeamSkyMultiplier
{
    public:
        /* I, Q and U beams of detectors a and b. Row-major, so that the 6
         * beams are multiplied by a row of R in a single go. */
        typedef Eigen::Matrix<float, Eigen::Dynamic, 6, Eigen::RowMajor> Beams;

        /* Memory needed by apply(). Each thread must have its own. */
        struct Workspace
        {
            std::vector<int> rowPtr;
            Beams aligned;
        };

        /* The sky must outlive the multiplier. The beam is copied, and must
         * already be normalized with PolBeam::normalize(sky.get_nside()). */
        BeamSkyMultiplier(const Sky& sky, const PolBeam& beam);

        /* a and b point to the start of the whole stream, not of the batch */
        void apply(const RotationBatch& R, Workspace& work, float* a, float* b) const;

    private:
        const Sky& sky;
        Beams beams;
};

#endif
