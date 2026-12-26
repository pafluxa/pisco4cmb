/*
 * recipe_builder.hpp
 *
 * The only part of building R that is left to the CPU: finding which sky
 * pixels are inside the beam, using HEALPix. Also makes the tables of the GPU.
 */

#ifndef PISCO_RECIPEBUILDERH
#define PISCO_RECIPEBUILDERH

#include <vector>

#include <healpix_base.h>

#include "device_rows.hpp"

/* Safe to share by threads */
class RecipeBuilder
{
    public:
        RecipeBuilder(int nsideSky, double rhoMax);

        /* No sample can ever have more rows or runs than this */
        long max_rows_per_sample() const { return maxRows; }
        long max_runs_per_sample() const { return maxRuns; }

        /* Fills the arrays of the recipe, which must have room for nSamples
         * samples of the maximum size. Angles in radians. */
        void build(
            int nSamples, const float* ra, const float* dec, const float* psi,
            Recipe& recipe) const;

        /* size of a recipe in bytes */
        static size_t bytes(const Recipe& recipe);

    private:
        Healpix_Base hpxSky;
        double rhoMax;
        long maxRows;
        long maxRuns;
};

/* cos and sin of longitude and co-latitude of every sky pixel */
std::vector<Vec4> sky_angles_table(const Healpix_Base& sky);

/* Rings of the beam. Entry i is ring i, entry 0 is not used */
std::vector<rotation::Ring<float> > ring_table(const Healpix_Base& beam);

/* Number of beam pixels, starting from the beam center, that are needed to
 * interpolate the beam up to a distance rhoMax. The rest is never read. */
int beam_pixels_within(const Healpix_Base& beam, double rhoMax);

#endif
