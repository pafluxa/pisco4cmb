/*
 * rotation_batch.hpp
 *
 * Matrix R for a batch of consecutive samples, built directly in CSR format.
 *
 * R has one row per (sample, sky pixel inside the beam) pair, and one column
 * per beam pixel. Rows of the same sample are contiguous, and are sorted by
 * sky pixel. Sky pixels outside of the beam have no row at all: the sky pixel
 * of row r is skyPix[r]. This is what makes building the CSR arrays trivial,
 * because every row then has exactly 4 entries (bi-linear interpolation), so
 *
 *     rowPtr[r] = 4 * r
 *
 * is known before computing anything. It is not even stored in the batch.
 *
 * Note that r counts rows, it is NOT a sky pixel number. To have one row per
 * pixel of the whole sky instead, rowPtr[p] would have to be 4 times the
 * number of in-beam pixels smaller than p, for pixels outside the beam too.
 *
 * A batch only has flat arrays and knows nothing about the beam or the sky,
 * so it can be handed to another thread, a GPU, or another machine.
 */

#ifndef PISCO_ROTATIONBATCHH
#define PISCO_ROTATIONBATCHH

#include <cstddef>
#include <vector>

#include <healpix_base.h>

#include "rotation_kernel.hpp"

struct RotationBatch
{
    /* index of the first sample in the whole stream */
    long firstSample;
    /* rows of sample s are sampleBegin[s] to sampleBegin[s + 1] - 1 */
    std::vector<int> sampleBegin;
    /* one entry per row */
    std::vector<int> skyPix;
    std::vector<float> c2chi;
    std::vector<float> s2chi;
    /* CSR arrays: 4 entries per row, columns in ascending order */
    std::vector<int> colInd;
    std::vector<float> val;

    int samples() const { return int(sampleBegin.size()) - 1; }
    int rows() const { return int(skyPix.size()); }
    /* size of the data that has to travel from builder to multiplier */
    size_t bytes() const
    {
        return sizeof(int) * (sampleBegin.size() + skyPix.size() + colInd.size())
             + sizeof(float) * (c2chi.size() + s2chi.size() + val.size());
    }
};

/* Builds batches of R. Only depends on geometry. Safe to share by threads. */
class RotationBuilder
{
    public:
        enum Method
        {
            REFERENCE,      // rho_sigma_chi_pix and Healpix_Base::get_interpol
            FAST_DOUBLE,    // rotation_kernel, in double precision
            FAST_SINGLE     // rotation_kernel, in single precision
        };

        RotationBuilder(int nsideSky, int nsideBeam, double rhoMax, Method method = REFERENCE);

        /* angles in radians. Memory already owned by the batch is re-used. */
        void build(
            long firstSample, int nSamples,
            const float* ra, const float* dec, const float* psi,
            RotationBatch& batch) const;

        /* approximate number of rows needed by a sample */
        long rows_per_sample() const;
        int beam_pixels() const { return hpxBeam.Npix(); }

    private:
        /* what rotation_kernel needs, in the precision in use */
        template <typename T>
        struct FastTables
        {
            RingTables<T> rings;
            SkyPixels<T> sky;
        };

        template <typename T>
        void fill_tables(FastTables<T>& tables) const;
        void fill_reference(
            double ra, double dec, double psi, int row, RotationBatch& batch) const;
        template <typename T>
        void fill_fast(
            const FastTables<T>& tables, int nSamples,
            const float* ra, const float* dec, const float* psi,
            RotationBatch& batch) const;

        Method method;
        FastTables<float> single;
        FastTables<double> dbl;
        Healpix_Base hpxSky;
        Healpix_Base hpxBeam;
        double rhoMax;
        /* coordinates of sky pixels, in radians */
        std::vector<double> raPixSky;
        std::vector<double> decPixSky;
};

#endif
