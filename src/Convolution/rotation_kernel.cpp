/* This file is compiled with its own flags, see cmake_modules/PiscoCPU.cmake.
 * To keep it that way, it must not include HEALPix nor Eigen headers. */
#include "rotation_kernel.hpp"

#include "rotation_math.hpp"

// rows are processed in blocks that fit in the L1 cache
static const int BLOCK = 256;

template <typename T>
int rotation_kernel(
    const RingTables<T>& rings, int n,
    double ra, double dec, double psi, const SkyPixels<T>& sky,
    float* __restrict__ c2chi, float* __restrict__ s2chi,
    int* __restrict__ col, float* __restrict__ val, int* __restrict__ polar)
{
    const int nside = rings.nside;
    const int lastRing = 4 * nside - 1;
    const int* __restrict__ start = rings.start.data();
    const int* __restrict__ length = rings.length.data();
    const T* __restrict__ pixPerRadian = rings.pixPerRadian.data();
    const T* __restrict__ offset = rings.offset.data();
    const T* __restrict__ ringTheta = rings.theta.data();
    const T* __restrict__ perTheta = rings.perTheta.data();

    const rotation::Basis<T> basis = rotation::antenna_basis<T>(ra, dec, psi);
    T theta[BLOCK];
    T phi[BLOCK];
    int ring[BLOCK];
    int nPolar = 0;

    for(int first = 0; first < n; first += BLOCK)
    {
        const int m = n - first < BLOCK ? n - first : BLOCK;
        const T* __restrict__ cosPhi = sky.cosPhi.data() + first;
        const T* __restrict__ sinPhi = sky.sinPhi.data() + first;
        const T* __restrict__ cosTheta = sky.cosTheta.data() + first;
        const T* __restrict__ sinTheta = sky.sinTheta.data() + first;
        float* __restrict__ c2 = c2chi + first;
        float* __restrict__ s2 = s2chi + first;

        #pragma omp simd
        for(int i = 0; i < m; i++)
        {
            T c, s;
            rotation::locate(basis, nside, cosPhi[i], sinPhi[i], cosTheta[i], sinTheta[i],
                c, s, theta[i], phi[i], ring[i]);
            c2[i] = float(c);
            s2[i] = float(s);
        }

        int* __restrict__ c = col + 4 * first;
        float* __restrict__ f = val + 4 * first;
        int* __restrict__ p = polar + first;
        #pragma omp simd reduction(+:nPolar)
        for(int i = 0; i < m; i++)
        {
            const int r1 = ring[i];
            const int r2 = r1 + 1;
            p[i] = (r1 < 1) | (r2 > lastRing);
            nPolar += p[i];
            const rotation::Ring<T> above = {
                start[r1], length[r1], pixPerRadian[r1], offset[r1], ringTheta[r1], perTheta[r1]};
            const rotation::Ring<T> below = {
                start[r2], length[r2], pixPerRadian[r2], offset[r2], ringTheta[r2], perTheta[r2]};
            rotation::interpolate(above, below, theta[i], phi[i], c + 4 * i, f + 4 * i);
        }
    }
    return nPolar;
}

template int rotation_kernel<float>(const RingTables<float>&, int, double, double, double,
    const SkyPixels<float>&, float*, float*, int*, float*, int*);
template int rotation_kernel<double>(const RingTables<double>&, int, double, double, double,
    const SkyPixels<double>&, float*, float*, int*, float*, int*);
