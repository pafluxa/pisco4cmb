/*
 * device_rows.hpp
 *
 * What the GPU does for a single row of R. These are plain functions of the
 * row number, without anything that is specific to CUDA, so that tests can run
 * exactly the same code on the CPU.
 */

#ifndef PISCO_DEVICEROWSH
#define PISCO_DEVICEROWSH

#include "Convolution/rotation_math.hpp"

/* 4 floats that a GPU reads in one go */
struct alignas(16) Vec4
{
    float x, y, z, w;
};

/* All that is needed to build a batch of R. Sky pixels inside the beam are
 * given as runs of consecutive pixels, which is what Healpix_Base::query_disc
 * returns. This is about 1000 times smaller than R for a large beam. */
struct Recipe
{
    int samples;
    int runs;
    int rows;
    int maxRowsPerSample;
    rotation::Basis<float>* basis;  // antenna basis of each sample
    int* sampleBegin;               // first row of each sample, plus total rows
    int* runBegin;                  // first row of each run, plus total rows
    int* runPixel;                  // first sky pixel of each run
    int* runSample;                 // sample of each run
};

/* R, in CSR format. The row pointer is 4 * row, see rotation_batch.hpp */
struct Matrix
{
    int* col;
    float* val;
    int* skyPix;
    float* c2chi;
    float* s2chi;
};

/* Tables that never change */
struct Tables
{
    int nsideBeam;
    const rotation::Ring<float>* rings; // rings 1 to 4 nside - 1
    const Vec4* skyAngles;              // cos and sin of longitude, and of co-latitude
    const Vec4* sky;                    // I, Q, U
    const Vec4* beamA;                  // I, Q, U
    const Vec4* beamB;
};

/* Computes a row of R */
struct BuildRow
{
    Tables tables;
    Recipe recipe;
    Matrix matrix;

    PISCO_HD void operator()(int row) const
    {
        // last run that begins at or before this row
        int run = 0;
        int end = recipe.runs;
        while(end - run > 1)
        {
            const int middle = run + (end - run) / 2;
            if(recipe.runBegin[middle] <= row) { run = middle; }
            else { end = middle; }
        }
        const int pix = recipe.runPixel[run] + (row - recipe.runBegin[run]);
        const Vec4 angles = tables.skyAngles[pix];

        float c2, s2, theta, phi;
        int above;
        rotation::locate(recipe.basis[recipe.runSample[run]], tables.nsideBeam,
            angles.x, angles.y, angles.z, angles.w, c2, s2, theta, phi, above);

        int* const col = matrix.col + 4 * size_t(row);
        float* const val = matrix.val + 4 * size_t(row);
        const int lastRing = 4 * tables.nsideBeam - 1;
        if(above >= 1 && above < lastRing)
        {
            rotation::interpolate(
                tables.rings[above], tables.rings[above + 1], theta, phi, col, val);
        }
        else
        {
            const bool north = above < 1;
            rotation::interpolate_pole(
                tables.rings[north ? 1 : lastRing], north, theta, phi, col, val);
        }
        matrix.skyPix[row] = pix;
        matrix.c2chi[row] = c2;
        matrix.s2chi[row] = s2;
    }
};

/* Contribution of a row to detectors a and b, given its rotated beams */
PISCO_HD void dot_sky(
    const Vec4& sky, float c2, float s2,
    float Ia, float Qa, float Ua, float Ib, float Qb, float Ub, float& a, float& b)
{
    // sky rotated to the co-polarization direction at this pixel.
    // detector b is orthogonal to a, hence the minus sign.
    const float Q =  c2 * sky.y + s2 * sky.z;
    const float U = -s2 * sky.y + c2 * sky.z;
    a = sky.x * Ia + Q * Qa + U * Ua;
    b = sky.x * Ib - Q * Qb - U * Ub;
}

/* Row of "R times beam, dot sky", taking advantage of the 4 entries per row */
struct MultiplyRow
{
    Tables tables;
    Matrix matrix;

    PISCO_HD void operator()(int row, float& a, float& b) const
    {
        const int* const col = matrix.col + 4 * size_t(row);
        const float* const val = matrix.val + 4 * size_t(row);
        float x[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for(int k = 0; k < 4; k++)
        {
            const Vec4 p = tables.beamA[col[k]];
            const Vec4 q = tables.beamB[col[k]];
            x[0] += val[k] * p.x;
            x[1] += val[k] * p.y;
            x[2] += val[k] * p.z;
            x[3] += val[k] * q.x;
            x[4] += val[k] * q.y;
            x[5] += val[k] * q.z;
        }
        dot_sky(tables.sky[matrix.skyPix[row]], matrix.c2chi[row], matrix.s2chi[row],
            x[0], x[1], x[2], x[3], x[4], x[5], a, b);
    }
};

/* Row of "dot sky", when "R times beam" was computed by cuSPARSE */
struct DotRow
{
    Tables tables;
    Matrix matrix;
    const float* aligned;   // 6 columns, row-major

    PISCO_HD void operator()(int row, float& a, float& b) const
    {
        const float* const x = aligned + 6 * size_t(row);
        dot_sky(tables.sky[matrix.skyPix[row]], matrix.c2chi[row], matrix.s2chi[row],
            x[0], x[1], x[2], x[3], x[4], x[5], a, b);
    }
};

#endif
