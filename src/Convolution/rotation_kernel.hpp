/*
 * rotation_kernel.hpp
 *
 * Fast computation of the rows of R that belong to one sample. Gives the same
 * as SphericalTransformations::rho_sigma_chi_pix (Mike Brewer) followed by
 * Healpix_Base::get_interpol, written so that the compiler can vectorize it:
 *
 *  - Position in the beam. The unit vector of the sky pixel is projected on
 *    the 3 axes of the antenna basis. This replaces acos and 2 atan2.
 *
 *  - Polarization angle. Ludwig's 3rd definition is the same as moving the
 *    co-polarization vector along the great circle from the beam center to
 *    the pixel. Doing that with vectors gives cos(2 chi) and sin(2 chi)
 *    without computing any angle. It has no singularity at the beam center.
 *
 *  - Interpolation. Same algorithm as HEALPix (RING ordering), using tables
 *    for the properties of the rings and polynomials for the arctangents.
 *
 * Everything works in single and double precision (type T).
 */

#ifndef PISCO_ROTATIONKERNELH
#define PISCO_ROTATIONKERNELH

#include <vector>

/* Properties of the rings of the beam. Rings go from 1 to 4 nside - 1.
 * Entries 0 and 4 nside only exist to make look-ups safe. */
template <typename T>
struct RingTables
{
    int nside;
    std::vector<int> start;         // first pixel of the ring
    std::vector<int> length;        // number of pixels in the ring
    std::vector<T> pixPerRadian;    // length / 2 pi
    std::vector<T> offset;          // longitude of first pixel, in pixels
    std::vector<T> theta;           // co-latitude
    std::vector<T> perTheta;        // 1 / (theta[ring + 1] - theta[ring])
};

/* Sky pixels of one sample. All arrays have n entries. */
template <typename T>
struct SkyPixels
{
    std::vector<T> cosPhi, sinPhi, cosTheta, sinTheta;
};

/* Computes n rows: cos and sin of 2 chi, and 4 columns and weights per row.
 * Rows that fall in the polar caps of the beam grid, i.e. between the first
 * (last) ring and the pole, are NOT valid: polar[i] is set to 1 for those, and
 * to 0 for the rest. Returns how many there are. */
template <typename T>
int rotation_kernel(
    const RingTables<T>& rings, int n,
    double ra, double dec, double psi, const SkyPixels<T>& sky,
    float* c2chi, float* s2chi, int* col, float* val, int* polar);

#endif
