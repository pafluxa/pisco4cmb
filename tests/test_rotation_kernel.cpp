/* Checks the fast ways of building R against rho_sigma_chi_pix + get_interpol. */
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

#include <Convolution/rotation_batch.hpp>

static int failures = 0;

static void check(const char* what, double value, double limit)
{
    const bool ok = value <= limit;   // false for NaN too
    printf("%s  %-46s %.2e (limit %.0e)\n", ok ? "ok  " : "FAIL", what, value, limit);
    failures += !ok;
}

static void compare(const char* name, int nsideSky, int nsideBeam, double rhoMax,
    RotationBuilder::Method method, double limitWeights, double limitChi)
{
    std::mt19937 g(3);
    std::uniform_real_distribution<double> flat;
    // poles, edges of RA, pixel centers (beam center on a sky pixel), random
    std::vector<float> ra = {0, 1, 0, float(2 * M_PI), 3.5f, 3.5f, float(M_PI_4), 0};
    std::vector<float> dec = {float(M_PI_2), float(-M_PI_2), 0, 0, 1.565f, -1.565f, 0, 0.3f};
    std::vector<float> psi = {0, 0.4f, 0, 0, 1, -2, float(M_PI_4), float(M_PI_2)};
    Healpix_Base sky(nsideSky, RING, SET_NSIDE);
    for(int i = 0; i < 60; i++) {
        const pointing p = sky.pix2ang(int(flat(g) * sky.Npix()));
        ra.push_back(p.phi);
        dec.push_back(M_PI_2 - p.theta);
        psi.push_back(M_PI_4 * (i % 8));   // the reference needs |psi| <= 2 pi
    }
    while(ra.size() < 300) {
        ra.push_back(2 * M_PI * flat(g));
        dec.push_back(asin(2 * flat(g) - 1));
        psi.push_back(4 * M_PI * flat(g) - 2 * M_PI);
    }

    RotationBatch x, y;
    RotationBuilder(nsideSky, nsideBeam, rhoMax)
        .build(0, ra.size(), ra.data(), dec.data(), psi.data(), x);
    RotationBuilder(nsideSky, nsideBeam, rhoMax, method)
        .build(0, ra.size(), ra.data(), dec.data(), psi.data(), y);

    double weights = 0, chi = 0;
    long unsorted = 0, different = 0;
    for(int r = 0; r < x.rows(); r++)
    {
        // rows are compared as vectors: a point that is on top of a ring or of
        // a pixel can use other neighbors, as long as their weight is zero
        std::map<int, double> d;
        bool same = true;
        for(int k = 4 * r; k < 4 * r + 4; k++) {
            d[x.colInd[k]] += x.val[k];
            d[y.colInd[k]] -= y.val[k];
            same = same && x.colInd[k] == y.colInd[k];
            unsorted += k > 4 * r && y.colInd[k] <= y.colInd[k - 1];
        }
        different += !same;
        double sum = 0;
        for(std::map<int, double>::iterator i = d.begin(); i != d.end(); ++i) {
            sum += std::abs(i->second);
        }
        if(!(sum <= weights)) { weights = sum; }
        const double c = std::max(std::abs(x.c2chi[r] - y.c2chi[r]),
                                  std::abs(x.s2chi[r] - y.s2chi[r]));
        if(!(c <= chi)) { chi = c; }
    }
    printf("%s: NSIDE %d and %d, %.1f rad, %d rows, %ld use other neighbors\n",
        name, nsideSky, nsideBeam, rhoMax, x.rows(), different);
    check("  same number of rows", std::abs(x.rows() - y.rows()), 0);
    check("  columns out of order", unsorted, 0);
    check("  weights, largest error of a row", weights, limitWeights);
    check("  cos and sin of 2 chi, largest error", chi, limitChi);
}

int main()
{
    const RotationBuilder::Method D = RotationBuilder::FAST_DOUBLE;
    const RotationBuilder::Method S = RotationBuilder::FAST_SINGLE;
    compare("double", 128, 512, 0.2, D, 1e-6, 1e-6);
    compare("double", 32, 64, 3.1, D, 1e-6, 1e-6);
    compare("double", 256, 2048, 0.05, D, 1e-6, 1e-6);
    compare("single", 128, 512, 0.2, S, 5e-3, 1e-5);
    compare("single", 32, 64, 3.1, S, 5e-3, 1e-3);
    compare("single", 256, 2048, 0.05, S, 5e-3, 1e-5);
    return failures != 0;
}
