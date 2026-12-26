/* This file is compiled with its own flags, see cmake_modules/PiscoCPU.cmake.
 * To keep it that way, it must not include HEALPix nor Eigen headers. */
#include "rotation_kernel.hpp"

#include <cmath>

namespace
{

// rows are processed in blocks that fit in the L1 cache
const int BLOCK = 256;

/* arctan(x) for 0 <= x <= 1, from Cephes (S. Moshier). There are no branches,
 * only selections, because branches cannot be vectorized. */
inline float atan01(float x)
{
    const bool big = x > 0.4142135623730950f;
    const float y = big ? (x - 1.0f) / (x + 1.0f) : x;
    const float z = y * y;
    const float p = ((8.05374449538e-2f * z - 1.38776856032e-1f) * z
                     + 1.99777106478e-1f) * z - 3.33329491539e-1f;
    return (big ? 0.785398163397448f : 0.0f) + (p * z * y + y);
}

inline double atan01(double x)
{
    const bool big = x > 0.4142135623730950488;
    const double y = big ? (x - 1.0) / (x + 1.0) : x;
    const double z = y * y;
    const double p = (((-8.750608600031904122785e-1 * z
                        - 1.615753718733365076637e1) * z
                        - 7.500855792314704667340e1) * z
                        - 1.228866684490136173410e2) * z
                        - 6.485021904942025371773e1;
    const double q = ((((z + 2.485846490142306297962e1) * z
                        + 1.650270098316988542046e2) * z
                        + 4.328810604912902668951e2) * z
                        + 4.853903996359136964868e2) * z
                        + 1.945506571482613964425e2;
    return (big ? 0.78539816339744830962 : 0.0) + (y * z * p / q + y);
}

/* atan2 with result in [0, 2 pi) */
template <typename T>
inline T atan2_positive(T y, T x)
{
    const T ax = std::fabs(x);
    const T ay = std::fabs(y);
    const T hi = ax > ay ? ax : ay;
    const T lo = ax > ay ? ay : ax;
    // hi = 0 only at the beam center, where any angle will do
    T r = atan01(lo / (hi > T(0) ? hi : T(1)));
    r = ay > ax ? T(M_PI_2) - r : r;
    r = x < T(0) ? T(M_PI) - r : r;
    r = y < T(0) ? T(2.0 * M_PI) - r : r;
    return r;
}

} // namespace

template <typename T>
int rotation_kernel(
    const RingTables<T>& rings, int n,
    double ra, double dec, double psi, const SkyPixels<T>& sky,
    float* __restrict__ c2chi, float* __restrict__ s2chi,
    int* __restrict__ col, float* __restrict__ val, int* __restrict__ polar)
{
    const int nside = rings.nside;
    const T ns = T(nside);
    const int lastRing = 4 * nside - 1;
    const int* __restrict__ start = rings.start.data();
    const int* __restrict__ length = rings.length.data();
    const T* __restrict__ pixPerRadian = rings.pixPerRadian.data();
    const T* __restrict__ offset = rings.offset.data();
    const T* __restrict__ ringTheta = rings.theta.data();
    const T* __restrict__ perTheta = rings.perTheta.data();

    // antenna basis: x is the co-polarization direction, z is the beam center
    const double cr = cos(ra), sr = sin(ra), cd = cos(dec), sd = sin(dec);
    const double cp = cos(psi), sp = sin(psi);
    const T xx = T(sd * cr * cp - sr * sp), xy = T(sd * sr * cp + cr * sp), xz = T(-cd * cp);
    const T yx = T(-sd * cr * sp - sr * cp), yy = T(-sd * sr * sp + cr * cp), yz = T(cd * sp);
    const T zx = T(cd * cr), zy = T(cd * sr), zz = T(sd);
    // only matters for pixels opposite to the beam center
    const T tiny = sizeof(T) == 4 ? T(1e-6) : T(1e-12);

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
            const T cf = cosPhi[i], sf = sinPhi[i], ct = cosTheta[i], st = sinTheta[i];
            // unit vector of the pixel, in the antenna basis
            const T px = st * cf, py = st * sf;
            const T u = px * xx + py * xy + ct * xz;
            const T v = px * yx + py * yy + ct * yz;
            const T w = px * zx + py * zy + ct * zz;

            // co-polarization vector at the pixel, projected on its local
            // South and East. This is (cos chi, sin chi)
            const T d = T(1) + w;
            const T k = u / (d > tiny ? d : tiny);
            const T ax = xx - k * zx, ay = xy - k * zy, az = xz - k * zz;
            const T south = ct * (cf * ax + sf * ay) - st * az;
            const T east = cf * ay - sf * ax;
            c2[i] = float(south * south - east * east);
            s2[i] = float(T(2) * south * east);

            // position in the beam
            const T rho2 = u * u + v * v;
            theta[i] = atan2_positive(std::sqrt(rho2), w);
            phi[i] = atan2_positive(v, u);

            // ring just above. Same as Healpix_Base::ring_above, but
            // 1 - |w| is computed without losing digits close to the poles
            const T aw = std::fabs(w);
            const int cap = int(ns * std::sqrt(T(3) * rho2 / (T(1) + aw)));
            const int belt = int(ns * (T(2) - T(1.5) * w));
            ring[i] = aw <= T(2.0 / 3.0) ? belt : (w > T(0) ? cap : 4 * nside - cap - 1);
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

            T wt = (theta[i] - ringTheta[r1]) * perTheta[r1];
            wt = wt < T(0) ? T(0) : (wt > T(1) ? T(1) : wt);

            // two closest pixels in the ring above. They wrap around at phi = 0
            const T x1 = phi[i] * pixPerRadian[r1] - offset[r1];
            const T f1 = std::floor(x1);
            const T w1 = x1 - f1;
            const int n1 = length[r1];
            int a1 = int(f1);
            a1 = a1 < 0 ? a1 + n1 : (a1 >= n1 ? a1 - n1 : a1);
            const int b1 = a1 + 1 == n1 ? 0 : a1 + 1;
            // two closest pixels in the ring below
            const T x2 = phi[i] * pixPerRadian[r2] - offset[r2];
            const T f2 = std::floor(x2);
            const T w2 = x2 - f2;
            const int n2 = length[r2];
            int a2 = int(f2);
            a2 = a2 < 0 ? a2 + n2 : (a2 >= n2 ? a2 - n2 : a2);
            const int b2 = a2 + 1 == n2 ? 0 : a2 + 1;

            // CSR wants columns in ascending order. Rings already are, so
            // pixels only have to be swapped if they wrap around
            const bool s1 = b1 < a1;
            const bool s2 = b2 < a2;
            const T va1 = (T(1) - wt) * (T(1) - w1), vb1 = (T(1) - wt) * w1;
            const T va2 = wt * (T(1) - w2), vb2 = wt * w2;
            c[4 * i + 0] = start[r1] + (s1 ? b1 : a1);
            c[4 * i + 1] = start[r1] + (s1 ? a1 : b1);
            c[4 * i + 2] = start[r2] + (s2 ? b2 : a2);
            c[4 * i + 3] = start[r2] + (s2 ? a2 : b2);
            f[4 * i + 0] = float(s1 ? vb1 : va1);
            f[4 * i + 1] = float(s1 ? va1 : vb1);
            f[4 * i + 2] = float(s2 ? vb2 : va2);
            f[4 * i + 3] = float(s2 ? va2 : vb2);
        }
    }
    return nPolar;
}

template int rotation_kernel<float>(const RingTables<float>&, int, double, double, double,
    const SkyPixels<float>&, float*, float*, int*, float*, int*);
template int rotation_kernel<double>(const RingTables<double>&, int, double, double, double,
    const SkyPixels<double>&, float*, float*, int*, float*, int*);
