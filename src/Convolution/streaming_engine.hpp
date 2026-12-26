/*
 * streaming_engine.hpp
 *
 *   builders --(batches of R)--> bounded queue --> multipliers --> a, b
 *       ^                                               |
 *       +--------------- empty batches <----------------+
 *
 * Builders turn pointings into batches of R. Multipliers compute
 * "R times beam, dot sky". Both run at the same time in their own threads. A
 * batch is owned by exactly one thread at any time, and there is a fixed
 * number of them, so builders wait if multipliers fall behind.
 */

#ifndef PISCO_STREAMINGENGINEH
#define PISCO_STREAMINGENGINEH

#include "beam_sky_multiplier.hpp"
#include "rotation_batch.hpp"

class StreamingEngine
{
    public:
        struct Options
        {
            int builders;       // threads building R. 0: one per core
            int multipliers;    // threads computing R times beam, dot sky
            int batchSamples;   // samples per batch. Lowered for wide beams
            int batches;        // batches in flight. 0: two per thread
            Options() : builders(0), multipliers(1), batchSamples(256), batches(0) {}
        };

        /* Times are in seconds, added over all threads of the same kind. */
        struct Stats
        {
            int builders, multipliers, batchSamples, batches;
            double wall;
            double building, multiplying;
            double bytes;       // total size of the stream of R
        };

        StreamingEngine(const RotationBuilder& builder, const BeamSkyMultiplier& multiplier);

        /* angles in radians. Rethrows the first error found by any thread. */
        Stats convolve(
            long nSamples,
            const float* ra, const float* dec, const float* psi,
            float* a, float* b, const Options& options = Options()) const;

    private:
        const RotationBuilder& builder;
        const BeamSkyMultiplier& multiplier;
};

#endif
