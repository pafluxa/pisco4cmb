/*
 * rotation_math.hpp
 *
 * Computes one row of R: where a sky pixel falls in the beam, its polarization
 * angle, and the 4 beam pixels and weights that interpolate the beam there.
 * Gives the same as SphericalTransformations::rho_sigma_chi_pix (Mike Brewer)
 * followed by Healpix_Base::get_interpol.
 *
 * This is the only implementation of the fast method. It is used by both the
 * CPU (rotation_kernel.cpp) and the GPU (CudaConvolution/device_rows.hpp), so
 * testing it on the CPU also tests what the GPU computes.
 *
 * There are no branches in locate() and interpolate(), only selections. CPU
 * compilers cannot vectorize branches, and GPUs do not like them either.
 */

#ifndef PISCO_ROTATIONMATHH
#define PISCO_ROTATIONMATHH

#include <cmath>

#ifdef __CUDACC__
#define PISCO_HD __host__ __device__ inline
#else
#define PISCO_HD inline
#endif

namespace rotation
{

/* Antenna basis: x is the co-polarization direction, z is the beam center. */
template <typename T>
struct Basis
{
    T xx, xy, xz;
    T yx, yy, yz;
    T zx, zy, zz;
};

/* Computed in double precision, and only once per sample. Angles in radians. */
template <typename T>
inline Basis<T> antenna_basis(double ra, double dec, double psi)
{
    const double cr = cos(ra), sr = sin(ra), cd = cos(dec), sd = sin(dec);
    const double cp = cos(psi), sp = sin(psi);
    Basis<T> b;
    b.xx = T(sd * cr * cp - sr * sp);
    b.xy = T(sd * sr * cp + cr * sp);
    b.xz = T(-cd * cp);
    b.yx = T(-sd * cr * sp - sr * cp);
    b.yy = T(-sd * sr * sp + cr * cp);
    b.yz = T(cd * sp);
    b.zx = T(cd * cr);
    b.zy = T(cd * sr);
    b.zz = T(sd);
    return b;
}

/* Properties of a ring of the beam map. */
template <typename T>
struct Ring
{
    int start;          // first pixel of the ring
    int length;         // number of pixels in the ring
    T pixPerRadian;     // length / 2 pi
    T offset;           // longitude of first pixel, in pixels
    T theta;            // co-latitude
    T perTheta;         // 1 / (theta of next ring - theta)
};

/* arctan(x) for 0 <= x <= 1, from Cephes (S. Moshier). */
PISCO_HD float atan01(float x)
{
    const bool big = x > 0.4142135623730950f;
    const float y = big ? (x - 1.0f) / (x + 1.0f) : x;
    const float z = y * y;
    const float p = ((8.05374449538e-2f * z - 1.38776856032e-1f) * z
                     + 1.99777106478e-1f) * z - 3.33329491539e-1f;
    return (big ? 0.785398163397448f : 0.0f) + (p * z * y + y);
}

PISCO_HD double atan01(double x)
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
PISCO_HD T atan2_positive(T y, T x)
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

/* Position of a sky pixel in the beam, given the cosine and sine of its
 * longitude (cf, sf) and co-latitude (ct, st). */
template <typename T>
PISCO_HD void locate(
    const Basis<T>& b, int nside, T cf, T sf, T ct, T st,
    T& c2chi, T& s2chi, T& theta, T& phi, int& ringAbove)
{
    // unit vector of the pixel, in the antenna basis
    const T px = st * cf, py = st * sf;
    const T u = px * b.xx + py * b.xy + ct * b.xz;
    const T v = px * b.yx + py * b.yy + ct * b.yz;
    const T w = px * b.zx + py * b.zy + ct * b.zz;

    // Ludwig's 3rd definition is the same as moving the co-polarization vector
    // along the great circle from the beam center to the pixel. Projected on
    // the local South and East of the pixel, it is (cos chi, sin chi).
    // tiny only matters for pixels opposite to the beam center
    const T tiny = sizeof(T) == 4 ? T(1e-6) : T(1e-12);
    const T d = T(1) + w;
    const T k = u / (d > tiny ? d : tiny);
    const T ax = b.xx - k * b.zx, ay = b.xy - k * b.zy, az = b.xz - k * b.zz;
    const T south = ct * (cf * ax + sf * ay) - st * az;
    const T east = cf * ay - sf * ax;
    c2chi = south * south - east * east;
    s2chi = T(2) * south * east;

    const T rho2 = u * u + v * v;
    theta = atan2_positive(std::sqrt(rho2), w);
    phi = atan2_positive(v, u);

    // ring just above. Same as Healpix_Base::ring_above, but 1 - |w| is
    // computed without losing digits close to the poles
    const T aw = std::fabs(w);
    const int cap = int(T(nside) * std::sqrt(T(3) * rho2 / (T(1) + aw)));
    const int belt = int(T(nside) * (T(2) - T(1.5) * w));
    ringAbove = aw <= T(2.0 / 3.0) ? belt : (w > T(0) ? cap : 4 * nside - cap - 1);
}

/* Closest pixels of a ring to longitude phi: a is to the West of phi and b is
 * to the East, and the weight of b is w. They wrap around at phi = 0. */
template <typename T>
PISCO_HD void neighbors(const Ring<T>& ring, T phi, int& a, int& b, T& w)
{
    const T x = phi * ring.pixPerRadian - ring.offset;
    const T f = std::floor(x);
    w = x - f;
    a = int(f);
    a = a < 0 ? a + ring.length : (a >= ring.length ? a - ring.length : a);
    b = a + 1 == ring.length ? 0 : a + 1;
}

/* Bi-linear interpolation between two rings. Columns are in ascending order. */
template <typename T>
PISCO_HD void interpolate(
    const Ring<T>& above, const Ring<T>& below, T theta, T phi, int* col, float* val)
{
    T wt = (theta - above.theta) * above.perTheta;
    wt = wt < T(0) ? T(0) : (wt > T(1) ? T(1) : wt);
    int a1, b1, a2, b2;
    T w1, w2;
    neighbors(above, phi, a1, b1, w1);
    neighbors(below, phi, a2, b2, w2);

    // pixels are already in ascending order, unless they wrap around
    const bool s1 = b1 < a1;
    const bool s2 = b2 < a2;
    const T va1 = (T(1) - wt) * (T(1) - w1), vb1 = (T(1) - wt) * w1;
    const T va2 = wt * (T(1) - w2), vb2 = wt * w2;
    col[0] = above.start + (s1 ? b1 : a1);
    col[1] = above.start + (s1 ? a1 : b1);
    col[2] = below.start + (s2 ? b2 : a2);
    col[3] = below.start + (s2 ? a2 : b2);
    val[0] = float(s1 ? vb1 : va1);
    val[1] = float(s1 ? va1 : vb1);
    val[2] = float(s2 ? vb2 : va2);
    val[3] = float(s2 ? va2 : vb2);
}

/* Between a pole and the ring closest to it, which always has 4 pixels, the
 * value at the pole is the average of those 4 pixels. */
template <typename T>
PISCO_HD void interpolate_pole(
    const Ring<T>& ring, bool north, T theta, T phi, int* col, float* val)
{
    // 1 at the ring, 0 at the pole
    const T wt = north ? theta / ring.theta
                       : (T(M_PI) - theta) / (T(M_PI) - ring.theta);
    int a, b;
    T w;
    neighbors(ring, phi, a, b, w);
    for(int i = 0; i < 4; i++)
    {
        col[i] = ring.start + i;
        val[i] = float(T(0.25) * (T(1) - wt)
            + (i == a ? wt * (T(1) - w) : T(0)) + (i == b ? wt * w : T(0)));
    }
}

} // namespace rotation

#endif
